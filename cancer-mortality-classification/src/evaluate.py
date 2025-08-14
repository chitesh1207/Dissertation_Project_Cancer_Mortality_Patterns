# src/evaluate.py
from __future__ import annotations
import argparse
import os
import warnings
import numpy as np
import pandas as pd
from joblib import load
import matplotlib.pyplot as plt
import shap
from lime import lime_tabular
from sklearn.inspection import PartialDependenceDisplay
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    balanced_accuracy_score, matthews_corrcoef
)

from .utils import load_config
from .metrics import (
    qwk, macro_f1, per_class_f1, macro_ovr_auc, multiclass_brier,
    plot_cm_ordered, plot_roc_pr, plot_calibration
)

# ----------------------------
# helpers
# ----------------------------
N_CLASSES = 3  # classes {0,1,2}

def export_data_overview(df: pd.DataFrame, cfg):
    out = {
        "Rows": [len(df)],
        "Year range": [f"{df['Year'].min()}–{df['Year'].max()}"],
        "# Cancer sites": [len([c for c in df.columns if c.startswith('Site_')])],
    }
    counts = df[cfg["label_col"]].value_counts(normalize=True).sort_index()
    for k in range(N_CLASSES):
        out[f"Class {k} (%)"] = [round(100 * counts.get(k, 0.0), 2)]
    pd.DataFrame(out).to_csv(os.path.join(cfg["paths"]["artifacts"], "data_overview.csv"), index=False)

def get_test_slice(df: pd.DataFrame, cfg):
    years = sorted(df["Year"].unique())
    base_span = int(cfg.get("evaluation", {}).get("test_years", 1))
    label_col = cfg["label_col"]
    for span in range(base_span, len(years) + 1):
        test_years = years[-span:]
        test_df = df[df["Year"].isin(test_years)].copy()
        uniq = np.sort(test_df[label_col].astype(int).unique())
        if len(uniq) == 3:
            print(f"[INFO] Using last {span} years for test to cover classes {uniq.tolist()}.")
            return test_df
    # fallback: most diverse single recent year
    best_df, best_k, best_year = None, 0, None
    for y in reversed(years):
        sub = df[df["Year"] == y].copy()
        k = sub[label_col].nunique()
        if k > best_k:
            best_df, best_k, best_year = sub, k, y
        if k == 3:
            print(f"[INFO] Using year {y} for test (all classes present).")
            return sub
    print(f"[WARN] No recent suffix had all classes; using most diverse recent year {best_year} (k={best_k}).")
    return best_df

def get_model_classes(model) -> np.ndarray | None:
    if hasattr(model, "classes_"):
        try:
            return np.array(model.classes_, dtype=int)
        except Exception:
            return np.array(model.classes_)
    if isinstance(model, Pipeline):
        for _, step in reversed(model.steps):
            if hasattr(step, "classes_"):
                try:
                    return np.array(step.classes_, dtype=int)
                except Exception:
                    return np.array(step.classes_)
    return None

def align_proba_to_012(y_true: np.ndarray, proba: np.ndarray, model) -> tuple[np.ndarray, np.ndarray]:
    classes = get_model_classes(model)
    if classes is not None:
        argmax_idx = proba.argmax(axis=1)
        y_pred = np.array([classes[i] for i in argmax_idx], dtype=int)
        P = np.zeros((proba.shape[0], N_CLASSES), dtype=float)
        for j, c in enumerate(classes):
            c_int = int(c)
            if 0 <= c_int < N_CLASSES:
                P[:, c_int] = proba[:, j]
        return P, y_pred

    # Fallbacks (rare)
    try:
        y_pred = model.predict(pd.DataFrame(index=range(len(y_true))))
    except Exception:
        y_pred = proba.argmax(axis=1)

    if proba.shape[1] == N_CLASSES:
        return proba, y_pred

    P = np.zeros((proba.shape[0], N_CLASSES), dtype=float)
    if proba.shape[1] == 1:
        uniq = np.unique(y_pred)
        target_class = int(uniq[0]) if len(uniq) == 1 and 0 <= int(uniq[0]) < N_CLASSES else 0
        P[:, target_class] = proba[:, 0]
        return P, y_pred

    P[:, :min(N_CLASSES, proba.shape[1])] = proba[:, :min(N_CLASSES, proba.shape[1])]
    return P, y_pred

def pct(x: float) -> float:
    return round(100.0 * float(x), 2)

def per_class_precision_recall(y_true: np.ndarray, y_pred: np.ndarray):
    out = {}
    for k in range(N_CLASSES):
        pk = precision_score((y_true == k).astype(int), (y_pred == k).astype(int), zero_division=0)
        rk = recall_score((y_true == k).astype(int), (y_pred == k).astype(int), zero_division=0)
        out[f"Precision_c{k}_pct"] = pct(pk)
        out[f"Recall_c{k}_pct"] = pct(rk)
    return out

def get_final_estimator(model):
    return model.steps[-1][1] if isinstance(model, Pipeline) else model

# ----------------------------
# SHAP helpers + PDP feature selection
# ----------------------------
def _mean_abs_shap_by_feature(shap_vals, feature_names):
    """
    Return pd.Series of mean|SHAP| per feature, robust to:
    - list of arrays (one per class),
    - 2D array (n_samples, n_features) or (n_features, n_samples),
    - 3D array with feature axis in any position.
    """
    nfeat = len(feature_names)

    def agg_arr(arr: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr)
        if arr.ndim == 2:
            # (n_samples, n_features) or (n_features, n_samples)
            if arr.shape[1] == nfeat:
                return np.abs(arr).mean(axis=0)
            if arr.shape[0] == nfeat:
                return np.abs(arr).mean(axis=1)
            raise ValueError(f"Unexpected 2D SHAP shape: {arr.shape}")
        elif arr.ndim == 3:
            # try to find the feature axis
            if arr.shape[-1] == nfeat:
                return np.abs(arr).mean(axis=tuple(range(arr.ndim - 1)))
            if arr.shape[1] == nfeat:
                return np.abs(arr).mean(axis=(0, 2))
            if arr.shape[0] == nfeat:
                return np.abs(arr).mean(axis=(1, 2))
            raise ValueError(f"Unexpected 3D SHAP shape: {arr.shape}")
        else:
            raise ValueError(f"Unsupported SHAP ndim: {arr.ndim}")

    if isinstance(shap_vals, list):
        mats = [agg_arr(v) for v in shap_vals]  # each -> (n_features,)
        M = np.mean(np.vstack(mats), axis=0)    # average across classes
    else:
        M = agg_arr(shap_vals)

    return pd.Series(M, index=feature_names).sort_values(ascending=False)

def _filter_continuous_candidates(
    X: pd.DataFrame,
    feats: list[str],
    min_unique: int = 5,
    exclude_prefixes: tuple[str, ...] = ("Site_",),
) -> list[str]:
    """Keep numeric, reasonably continuous features; drop sparse one-hots like Site_*."""
    keep = []
    for f in feats:
        if f not in X.columns:
            continue
        if not pd.api.types.is_numeric_dtype(X[f]):
            continue
        if any(f.startswith(p) for p in exclude_prefixes):
            continue
        if X[f].nunique(dropna=True) >= min_unique:
            keep.append(f)
    return keep

def select_top_pdp_features_via_shap(model, X: pd.DataFrame, art_dir: str, max_features: int = 6) -> list[str]:
    """
    Compute SHAP on a sample and return top-N feature names, preferring continuous features for PDP.
    Saves CSV with importances. Falls back to tree importances / LR coefficients / variance ranking.
    """
    final_est = get_final_estimator(model)
    is_tree = final_est.__class__.__name__ in {
        "RandomForestClassifier","DecisionTreeClassifier","ExtraTreesClassifier",
        "GradientBoostingClassifier","XGBClassifier","LGBMClassifier","CatBoostClassifier"
    }

    # sample to keep it snappy
    n_bg   = min(200, len(X))
    n_eval = min(200 if is_tree else 80, len(X))
    X_bg   = X.sample(n_bg, random_state=42) if len(X) > n_bg else X.copy()
    X_eval = X.sample(n_eval, random_state=7)  if len(X) > n_eval else X.copy()

    # ---------- Try SHAP ----------
    try:
        if is_tree:
            explainer = shap.TreeExplainer(final_est)
            shap_vals = explainer.shap_values(X_eval)
        else:
            f = lambda A: model.predict_proba(pd.DataFrame(A, columns=X.columns))
            explainer = shap.KernelExplainer(f, X_bg, link="identity")
            shap_vals = explainer.shap_values(X_eval, nsamples="auto")

        s = _mean_abs_shap_by_feature(shap_vals, X.columns)
        s.to_csv(os.path.join(art_dir, "shap_feature_importance.csv"), header=["mean_abs_shap"])

        # prefer continuous candidates for PDP
        cont = _filter_continuous_candidates(X, s.index.tolist())
        feats = cont[:max_features]
        if feats:
            print(f"[INFO] Top PDP features from SHAP (continuous): {feats}")
            return feats

        # if all top features were one-hots, fall back to the top overall anyway (still cap N)
        feats = s.index.tolist()[:max_features]
        print(f"[INFO] Top PDP features from SHAP (unfiltered): {feats}")
        return feats
    except Exception as e:
        print("SHAP selection failed, falling back to model importances:", e)

    # ---------- Fallback 1: tree feature_importances_ ----------
    try:
        if hasattr(final_est, "feature_importances_"):
            s = pd.Series(final_est.feature_importances_, index=X.columns).sort_values(ascending=False)
            s.to_csv(os.path.join(art_dir, "model_feature_importance.csv"), header=["importance"])
            cont = _filter_continuous_candidates(X, s.index.tolist())
            feats = (cont or s.index.tolist())[:max_features]
            print(f"[INFO] Top PDP features from feature_importances_: {feats}")
            return feats
    except Exception:
        pass

    # ---------- Fallback 2: LR coefficients ----------
    try:
        if hasattr(final_est, "coef_"):
            coef = np.abs(final_est.coef_)
            imp = coef.mean(axis=0) if coef.ndim == 2 else coef
            s = pd.Series(imp, index=X.columns).sort_values(ascending=False)
            s.to_csv(os.path.join(art_dir, "model_coef_importance.csv"), header=["coef_abs"])
            cont = _filter_continuous_candidates(X, s.index.tolist())
            feats = (cont or s.index.tolist())[:max_features]
            print(f"[INFO] Top PDP features from coefficients: {feats}")
            return feats
    except Exception:
        pass

    # ---------- Last resort: variance ranking over continuous features ----------
    cont_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and X[c].nunique() >= 5 and not c.startswith("Site_")]
    if cont_cols:
        var_rank = X[cont_cols].var().sort_values(ascending=False).index.tolist()
        feats = var_rank[:max_features]
        print(f"[WARN] Using variance-ranked continuous features for PDP: {feats}")
        return feats

    # absolute last resort: first N
    feats = list(X.columns[:max_features])
    print(f"[WARN] Using first {max_features} features for PDP (no importance available).")
    return feats

# ----------------------------
# evaluation
# ----------------------------
def evaluate_test(df: pd.DataFrame, model_pack, cfg):
    art = cfg["paths"]["artifacts"]
    feat_cols = model_pack["features"]
    model = model_pack["model"]

    test_df = get_test_slice(df, cfg)
    X_test = test_df[feat_cols]
    y_test = test_df[cfg["label_col"]].astype(int).to_numpy()

    raw_proba = model.predict_proba(X_test)
    proba, y_pred = align_proba_to_012(y_test, raw_proba, model)

    # Base metrics
    acc = float((y_test == y_pred).mean())
    f1s = per_class_f1(y_test, y_pred)
    prec_macro = precision_score(y_test, y_pred, average="macro", labels=[0,1,2], zero_division=0)
    rec_macro  = recall_score(y_test, y_pred,  average="macro", labels=[0,1,2], zero_division=0)

    # Collect
    res = {
        "QWK": qwk(y_test, y_pred, n_classes=N_CLASSES),
        "Accuracy": acc,
        "Accuracy_pct": pct(acc),
        "Precision_macro": float(prec_macro),
        "Precision_macro_pct": pct(prec_macro),
        "Recall_macro": float(rec_macro),
        "Recall_macro_pct": pct(rec_macro),
        "MacroF1": macro_f1(y_test, y_pred),
        "F1_c0": float(f1s[0]) if len(f1s) > 0 else 0.0,
        "F1_c1": float(f1s[1]) if len(f1s) > 1 else 0.0,
        "F1_c2": float(f1s[2]) if len(f1s) > 2 else 0.0,
        "AUC_macro": macro_ovr_auc(y_test, proba),
        "Brier": multiclass_brier(y_test, proba)
    }
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    mcc     = matthews_corrcoef(y_test, y_pred)
    res.update({
        "BalancedAccuracy": float(bal_acc),
        "BalancedAccuracy_pct": pct(bal_acc),
        "MCC": float(mcc)
    })

    counts = pd.Series(y_test).value_counts().sort_index()
    print("Test class distribution:", counts.to_dict())
    counts.to_csv(os.path.join(art, "test_class_distribution.csv"), header=["count"])

    res.update(per_class_precision_recall(y_test, y_pred))

    # Save CSV
    pd.DataFrame([res]).to_csv(os.path.join(art, "test_metrics.csv"), index=False)

    # Pretty console
    print("\n=== Test Metrics (Percentages) ===")
    print(f"Accuracy:          {res['Accuracy_pct']:.2f}%")
    print(f"Precision (macro): {res['Precision_macro_pct']:.2f}%")
    print(f"Recall    (macro): {res['Recall_macro_pct']:.2f}%")
    print(f"Precision per class: "
          f"c0={res['Precision_c0_pct']:.2f}%, c1={res['Precision_c1_pct']:.2f}%, c2={res['Precision_c2_pct']:.2f}%")
    print(f"Recall per class:    "
          f"c0={res['Recall_c0_pct']:.2f}%, c1={res['Recall_c1_pct']:.2f}%, c2={res['Recall_c2_pct']:.2f}%")

    # Plots
    plot_cm_ordered(y_test, y_pred, os.path.join(art, "cm_ordered.png"))
    plot_roc_pr(y_test, proba, os.path.join(art, "roc_curve.png"), os.path.join(art, "pr_curve.png"))
    plot_calibration(y_test, proba, os.path.join(art, "calibration_curve.png"))

    # Fairness by Sex
    fairness = []
    for sex_val, sub in test_df.groupby("Sex"):
        Xs = sub[feat_cols]
        ys = sub[cfg["label_col"]].astype(int).to_numpy()
        ps_raw = model.predict_proba(Xs)
        ps, yp = align_proba_to_012(ys, ps_raw, model)
        acc_g = float((ys == yp).mean())
        fairness.append({
            "Sex": int(sex_val),
            "QWK": qwk(ys, yp, n_classes=N_CLASSES),
            "MacroF1": macro_f1(ys, yp),
            "Accuracy_pct": pct(acc_g),
            "Precision_macro_pct": pct(precision_score(ys, yp, average="macro", labels=[0,1,2], zero_division=0)),
            "Recall_macro_pct":    pct(recall_score(ys,  yp, average="macro", labels=[0,1,2], zero_division=0)),
        })
    pd.DataFrame(fairness).to_csv(os.path.join(art, "fairness_by_group.csv"), index=False)

    if len(fairness) > 0:
        fdf = pd.DataFrame(fairness)
        plt.figure(figsize=(5, 4))
        plt.bar(fdf["Sex"].astype(str), fdf["QWK"].values)
        plt.xlabel("Sex (0=Female, 1=Male)")
        plt.ylabel("QWK")
        plt.title("Fairness by Sex")
        plt.tight_layout()
        plt.savefig(os.path.join(art, "fairness_sex.png"), dpi=200)
        plt.close()

    return test_df, X_test, y_test, proba, y_pred

def metrics_by_year(df: pd.DataFrame, model_pack, cfg):
    art = cfg["paths"]["artifacts"]
    feat_cols = model_pack["features"]
    model = model_pack["model"]

    rows = []
    for y in sorted(df["Year"].unique()):
        sub = df[df["Year"] == y]
        Xs = sub[feat_cols]
        ys = sub[cfg["label_col"]].astype(int).to_numpy()
        ps_raw = model.predict_proba(Xs)
        ps, yp = align_proba_to_012(ys, ps_raw, model)
        acc = float((ys == yp).mean())
        rows.append({
            "Year": y,
            "QWK": qwk(ys, yp, n_classes=N_CLASSES),
            "MacroF1": macro_f1(ys, yp),
            "Accuracy_pct": pct(acc),
            "Precision_macro_pct": pct(precision_score(ys, yp, average="macro", labels=[0,1,2], zero_division=0)),
            "Recall_macro_pct":    pct(recall_score(ys,  yp, average="macro", labels=[0,1,2], zero_division=0)),
        })
    mdf = pd.DataFrame(rows)
    mdf.to_csv(os.path.join(art, "metrics_by_year.csv"), index=False)

    plt.figure(figsize=(6, 4))
    plt.plot(mdf["Year"], mdf["QWK"], marker="o", label="QWK")
    plt.plot(mdf["Year"], mdf["MacroF1"], marker="s", label="MacroF1")
    plt.legend()
    plt.xlabel("Year")
    plt.ylabel("Score")
    plt.title("Metrics by Year")
    plt.tight_layout()
    plt.savefig(os.path.join(art, "metrics_by_year.png"), dpi=200)
    plt.close()

# ----------------------------
# explainability
# ----------------------------
def explainability(test_df, X_test, model_pack, cfg):
    art = cfg["paths"]["artifacts"]
    feat_cols = model_pack["features"]
    model = model_pack["model"]
    final_est = get_final_estimator(model)

    # ---- SHAP SUMMARY (saved) ----
    try:
        is_tree_model = final_est.__class__.__name__ in {
            "RandomForestClassifier","DecisionTreeClassifier","ExtraTreesClassifier",
            "GradientBoostingClassifier","XGBClassifier","LGBMClassifier","CatBoostClassifier"
        }
        if is_tree_model:
            explainer = shap.TreeExplainer(final_est)
            shap_values = explainer.shap_values(X_test)
            if isinstance(shap_values, list):
                for k, sv in enumerate(shap_values[:N_CLASSES]):
                    plt.figure()
                    shap.summary_plot(sv, X_test, show=False)
                    plt.tight_layout()
                    plt.savefig(os.path.join(art, f"shap_summary_class{k}.png"), dpi=200)
                    plt.close()
            else:
                plt.figure()
                shap.summary_plot(shap_values, X_test, show=False)
                plt.tight_layout()
                plt.savefig(os.path.join(art, "shap_summary.png"), dpi=200)
                plt.close()
        else:
            # KernelExplainer fallback (works with Pipelines & LR)
            bg = X_test.sample(min(200, len(X_test)), random_state=42)
            f = lambda X: model.predict_proba(pd.DataFrame(X, columns=X_test.columns))
            kexp = shap.KernelExplainer(f, bg, link="identity")
            Xs = X_test.sample(min(50, len(X_test)), random_state=7)
            shap_values = kexp.shap_values(Xs, nsamples="auto")
            if isinstance(shap_values, list):
                for k, sv in enumerate(shap_values[:N_CLASSES]):
                    plt.figure()
                    shap.summary_plot(sv, Xs, show=False)
                    plt.tight_layout()
                    plt.savefig(os.path.join(art, f"shap_summary_kernel_class{k}.png"), dpi=200)
                    plt.close()
            else:
                plt.figure()
                shap.summary_plot(shap_values, Xs, show=False)
                plt.tight_layout()
                plt.savefig(os.path.join(art, "shap_summary_kernel.png"), dpi=200)
                plt.close()
    except Exception as e:
        print("SHAP failed:", e)

    # ---- LIME (wrap predict_fn to preserve feature names) ----
    try:
        lime_exp = lime_tabular.LimeTabularExplainer(
            training_data=np.array(X_test),
            feature_names=list(X_test.columns),
            class_names=["0", "1", "2"],
            mode='classification'
        )
        predict_fn = lambda A: model.predict_proba(pd.DataFrame(A, columns=X_test.columns))
        for i in range(min(cfg["plots"].get("lime_instances", 2), len(X_test))):
            exp = lime_exp.explain_instance(
                data_row=np.array(X_test.iloc[i]),
                predict_fn=predict_fn
            )
            exp.save_to_file(os.path.join(art, f"lime_local_{i}.html"))
    except Exception as e:
        print("LIME failed:", e)

    # ---- PDP / ICE: auto-pick top-N features from SHAP (with fallbacks) ----
    try:
        top_n = int(cfg.get("plots", {}).get("pdp_top_n_from_shap", 6))
    except Exception:
        top_n = 6

    try:
        pdp_feats = select_top_pdp_features_via_shap(model, X_test, art, max_features=top_n)
    except Exception as e:
        print("Auto PDP feature selection failed; using config/default list:", e)
        pdp_feats = cfg["plots"].get("pdp_features", ["Year_centered"])

    # De-dup and only keep those present
    pdp_feats = [f for f in dict.fromkeys(pdp_feats) if f in X_test.columns]
    if not pdp_feats:
        pdp_feats = [f for f in ["Year_centered"] if f in X_test.columns]

    print(f"[INFO] PDP features: {pdp_feats}")

    # Draw PDPs per class; silence flat-ylims warnings
    for feat in pdp_feats:
        for k in range(N_CLASSES):
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message="Attempting to set identical low and high ylims.*",
                        category=UserWarning,
                    )
                    disp = PartialDependenceDisplay.from_estimator(
                        model, X_test, [feat], target=k, grid_resolution=25
                    )
                    disp.figure_.suptitle(f"PDP: {feat} (class {k})")
                    outp = os.path.join(art, f"pdp_{feat}_class{k}.png")
                    disp.figure_.savefig(outp, dpi=200, bbox_inches="tight")
                    plt.close(disp.figure_)
            except Exception as e:
                print(f"PDP failed for feature '{feat}', class {k}:", e)

# ----------------------------
# main
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["evaluate", "explain"], default="evaluate")
    args = parser.parse_args()

    cfg = load_config()
    model_pack = load(os.path.join(cfg["paths"]["models"], "best_model.joblib"))
    df = pd.read_csv(cfg["paths"]["processed"])

    if args.stage == "evaluate":
        export_data_overview(df, cfg)
        _ = evaluate_test(df, model_pack, cfg)
        metrics_by_year(df, model_pack, cfg)
    elif args.stage == "explain":
        test_df = get_test_slice(df, cfg)
        X_test = test_df[model_pack["features"]]
        explainability(test_df, X_test, model_pack, cfg)

if __name__ == "__main__":
    main()
