# src/train.py
from __future__ import annotations
import json
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import TimeSeriesSplit, ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from joblib import dump

from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE

from .utils import load_config
from .metrics import qwk  # Quadratic Weighted Kappa

# ----------------------------
# utilities
# ----------------------------
def ensure_dirs(*paths: str) -> None:
    for p in paths:
        os.makedirs(p, exist_ok=True)

def get_feature_columns(df: pd.DataFrame, label_col: str) -> list[str]:
    """
    Build the feature list.
    - Drop label, Year
    - Drop any severity-like columns and same-year slope (leakage risk)
    - Keep lags (past info) and everything else numeric
    """
    cfg = load_config()
    schema = cfg.get("schema", {})

    ignore = {label_col, "Year"}

    # columns that look like severity or direct rate proxies
    severity_like = {
        c for c in [
            schema.get("smr_col"),
            schema.get("easr_col"),
            "EASR", "SMR", "AgeStandardisedRate", "ASR", "Rate", "MortalityRate"
        ] if c in df.columns
    }
    # anything starting with 'severity' (our cross-sectional severity)
    severity_like |= {c for c in df.columns if c.lower().startswith("severity")}

    # same-year slope depends on same-year severity; exclude it
    leakage = severity_like | {"SMR_Slope3y"}

    drop = ignore | leakage
    feats = [c for c in df.columns
             if c not in drop and pd.api.types.is_numeric_dtype(df[c])]

    return feats

def get_splits(df: pd.DataFrame, n_splits: int):
    """Time-series splits by Year (monotonic)."""
    years = np.sort(df["Year"].unique())
    n_splits = max(1, min(n_splits, len(years) - 1))
    tscv = TimeSeriesSplit(n_splits=n_splits)
    for train_idx, val_idx in tscv.split(years):
        train_years = years[train_idx]
        val_years = years[val_idx]
        tr = df[df["Year"].isin(train_years)]
        va = df[df["Year"].isin(val_years)]
        yield tr, va

def maybe_resample(X: pd.DataFrame, y: np.ndarray, smote_k_neighbors: int = 5):
    """SMOTEENN with safe k for small minorities. Falls back if minority too tiny."""
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        return X, y, "skip_single_class"
    min_count = int(counts.min())
    if min_count <= 2:
        return X, y, "skip_too_few_minority"
    k = max(1, min(smote_k_neighbors, min_count - 1))
    smote = SMOTE(k_neighbors=k, random_state=42)
    sm = SMOTEENN(random_state=42, smote=smote)
    try:
        X_res, y_res = sm.fit_resample(X, y)
        return X_res, y_res, f"smoteenn_k={k}"
    except Exception as e:
        return X, y, f"skip_err_{type(e).__name__}"

def train_and_eval_model(name: str, params: dict, X_tr: pd.DataFrame, y_tr: np.ndarray,
                         X_va: pd.DataFrame, y_va: np.ndarray):
    if name == "lr":
        pipe = Pipeline([
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("clf", LogisticRegression(
                multi_class="multinomial",
                class_weight="balanced",
                C=params.get("C", 1.0),
                max_iter=params.get("max_iter", 2000),
                n_jobs=None,
                random_state=42,
            ))
        ])
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_va)
        pred = proba.argmax(axis=1)
        return pipe, pred, proba

    elif name == "rf":
        clf = RandomForestClassifier(
            n_estimators=params.get("n_estimators", 600),
            max_depth=params.get("max_depth", None),
            min_samples_leaf=params.get("min_samples_leaf", 1),
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        )
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_va)
        pred = proba.argmax(axis=1)
        return clf, pred, proba

    else:
        raise ValueError(f"Unknown model '{name}'")

# ----------------------------
# main
# ----------------------------
def main():
    cfg = load_config()
    ensure_dirs(cfg["paths"]["artifacts"], cfg["paths"]["models"])

    df = pd.read_csv(cfg["paths"]["processed"])

    # ---- Debug: show label distribution overall and in train window ----
    label_col = cfg.get("label_col", "ordinal_label")
    if label_col not in df.columns:
        raise KeyError(f"Label column '{label_col}' not found in data. Check feature_engineering step.")

    print("\n[DEBUG] Label counts overall:")
    print(df[label_col].value_counts(dropna=False).sort_index())

    final_year = int(df["Year"].max())
    train_mask = df["Year"] < final_year
    print(f"\n[DEBUG] Train years = {sorted(df.loc[train_mask,'Year'].unique())}")
    print("[DEBUG] Label counts in train years:")
    print(df.loc[train_mask, label_col].value_counts(dropna=False).sort_index())

    print("\n[DEBUG] Per-year label counts:")
    per_year = df.groupby("Year")[label_col].value_counts().unstack(fill_value=0)
    print(per_year)

    # ---- Feature matrix ----
    feat_cols = get_feature_columns(df, label_col)
    X = df[feat_cols]
    y = df[label_col].astype(int).to_numpy()

    # ---- Model spaces ----
    spaces = {
        "lr": {
            "C": [0.25, 1.0, 4.0],
            "max_iter": [2000],
        },
        "rf": {
            "n_estimators": [400, 800],
            "max_depth": [None, 8, 16],
            "min_samples_leaf": [1, 3, 5],
        },
    }

    # ---- Time-series CV over years ----
    cv_results = []
    best = {"score": -1.0}

    n_splits = int(cfg.get("cv", {}).get("n_splits", 4))
    for model_name, grid in spaces.items():
        for params in ParameterGrid(grid):
            fold_scores = []

            for tr, va in get_splits(df, n_splits=n_splits):
                X_tr, y_tr = tr[feat_cols], tr[label_col].astype(int).to_numpy()
                X_va, y_va = va[feat_cols], va[label_col].astype(int).to_numpy()

                # If train fold has <2 classes, use majority baseline for that fold
                if len(np.unique(y_tr)) < 2:
                    majority = int(pd.Series(y_tr).mode()[0])
                    pred = np.full(len(y_va), majority, dtype=int)
                    fold_scores.append(qwk(y_va, pred))
                    continue

                # Resample (safe SMOTEENN)
                Xtr_res, ytr_res, tag = maybe_resample(
                    X_tr, y_tr, smote_k_neighbors=cfg.get("imbalance", {}).get("smote_k_neighbors", 5)
                )

                # Fit & evaluate
                model, pred, _ = train_and_eval_model(model_name, params, Xtr_res, ytr_res, X_va, y_va)
                fold_scores.append(qwk(y_va, pred))

            mean_qwk = float(np.nanmean(fold_scores)) if len(fold_scores) else -1.0
            if not np.isfinite(mean_qwk):
                mean_qwk = -1.0

            cv_results.append({"model": model_name, "params": params, "qwk": mean_qwk})
            if mean_qwk > best["score"]:
                best = {"score": mean_qwk, "model": model_name, "params": params}

    # ---- Final fit on all years except final year ----
    X_tr = df.loc[train_mask, feat_cols]
    y_tr = df.loc[train_mask, label_col].astype(int).to_numpy()

    if len(np.unique(y_tr)) < 2:
        # Fall back to Dummy (most frequent) if train window is single-class
        print("[WARN] Final training split is single-class. Saving DummyClassifier (most_frequent).")
        model = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
        best = {"model": "dummy", "params": {}, "score": 0.0}
    else:
        Xtr_res, ytr_res, tag = maybe_resample(
            X_tr, y_tr, smote_k_neighbors=cfg.get("imbalance", {}).get("smote_k_neighbors", 5)
        )
        # Fit final model using best CV choice
        model, _, _ = train_and_eval_model(
            best["model"], best["params"], Xtr_res, ytr_res,
            df.loc[~train_mask, feat_cols],  # not used, just to match signature
            df.loc[~train_mask, label_col].astype(int).to_numpy()
        )

    # ---- Save artifacts ----
    dump({"model": model, "features": feat_cols, "config": best},
         os.path.join(cfg["paths"]["models"], "best_model.joblib"))

    with open(os.path.join(cfg["paths"]["artifacts"], "cv_results.json"), "w") as f:
        json.dump(cv_results, f, indent=2)
    with open(os.path.join(cfg["paths"]["artifacts"], "best_config.json"), "w") as f:
        json.dump(best, f, indent=2)

    print(f"Best model: {best.get('model','dummy')} (QWK_cv={best.get('score',0.0):.3f}) saved -> models/best_model.joblib")

if __name__ == "__main__":
    main()
