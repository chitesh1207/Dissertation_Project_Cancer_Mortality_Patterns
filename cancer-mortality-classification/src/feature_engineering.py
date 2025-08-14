# src/feature_engineering.py
from __future__ import annotations
import numpy as np
import pandas as pd
from .utils import load_config

# ----------------------------
# helpers
# ----------------------------
def shannon_entropy(proportions: np.ndarray, eps: float = 1e-12) -> float:
    p = proportions[proportions > 0]
    return float(-np.sum(p * np.log(p + eps)))

def compute_rolling_slope(g: pd.DataFrame, sev_col: str) -> pd.Series:
    """
    Past-only 3-year slope for year t, computed from [t-3, t-2, t-1].
    No look-ahead.
    """
    years = g["Year"].to_numpy()
    sev = g[sev_col].to_numpy()
    slope = np.full_like(sev, fill_value=np.nan, dtype=float)
    for i in range(len(g)):
        # need three past points: indices i-3, i-2, i-1
        if i >= 3:
            xs = years[i-3:i]   # 3 past years
            ys = sev[i-3:i]
            x_bar, y_bar = xs.mean(), ys.mean()
            denom = ((xs - x_bar) ** 2).sum()
            slope[i] = 0.0 if denom == 0 else ((xs - x_bar) * (ys - y_bar)).sum() / denom
    return pd.Series(slope, index=g.index, name="SMR_Slope3y")

def make_label(row, sev_col_name, midpoint, near_width, trend_pos, trend_neg):
    """
    3-class ordinal target:
      0 = Low side / decreasing, 1 = Moderate/Stable, 2 = High side / increasing
    """
    sev = float(row[sev_col_name])
    slope = float(row.get("SMR_Slope3y", 0.0))

    if sev <= midpoint and slope <= trend_neg:
        return 0
    if sev >= midpoint and slope >= trend_pos:
        return 2
    if abs(sev - midpoint) <= near_width and (trend_neg < slope < trend_pos):
        return 1
    if sev < midpoint and slope >= trend_pos:
        return 1
    if sev > midpoint and slope <= trend_neg:
        return 1
    return 0 if sev < midpoint else 2

def pick_existing_severity(df: pd.DataFrame, schema: dict) -> tuple[str | None, pd.Series | None, str]:
    """
    Try to pick a varying severity column from the dataset.
    """
    eps = 1e-12
    candidates = []
    for c in [schema.get("smr_col"), schema.get("easr_col")]:
        if c and c in df.columns:
            candidates.append(c)
    for alt in ["EASR", "SMR", "AgeStandardisedRate", "ASR", "Rate", "MortalityRate"]:
        if alt in df.columns and alt not in candidates:
            candidates.append(alt)

    for c in candidates:
        s = pd.to_numeric(df[c], errors="coerce")
        if s.nunique(dropna=True) > 1 and float(s.std(skipna=True)) > eps:
            return c, s, f"column:{c}"
    return None, None, "none"

def build_cross_sectional_severity(df: pd.DataFrame, base_col: str | None) -> tuple[str, pd.Series, str]:
    """
    Build a severity that varies within each (Year, Sex) across sites.
    Prefer z-score of a rate column across sites in that year; else TotalDeaths; else rank percentile.
    """
    use_col = base_col if base_col in df.columns else ("TotalDeaths" if "TotalDeaths" in df.columns else None)
    if use_col is None:
        raise KeyError("No suitable base column for cross-sectional severity.")

    def zscore(s: pd.Series):
        s = pd.to_numeric(s, errors="coerce")
        std = s.std(ddof=0)
        return (s - s.mean()) / (std if std and std > 0 else 1.0)

    cs_z = df.groupby(["Year", "Sex"])[use_col].transform(zscore)
    if cs_z.nunique(dropna=True) > 1 and float(cs_z.std(skipna=True)) > 0:
        return "severity_cs", cs_z, f"cs_zscore:{use_col}"

    cs_rank = df.groupby(["Year", "Sex"])[use_col].rank(pct=True)  # 0..1
    if cs_rank.nunique(dropna=True) > 1 and float(cs_rank.std(skipna=True)) > 0:
        return "severity_cs", cs_rank, f"cs_rankpct:{use_col}"

    # Last resort: zeros (we’ll still enforce diversity with tertiles using TotalDeaths later)
    return "severity_cs", pd.Series(0.0, index=df.index), f"cs_zero:{use_col}"

# ----------------------------
# main
# ----------------------------
def main():
    cfg = load_config()
    schema = cfg["schema"]

    df = pd.read_csv(cfg["paths"]["processed"])

    # Age proportions & summary stats
    age_cols = schema["age_band_cols"]
    total = df[age_cols].sum(axis=1).replace(0, np.nan)
    for c in age_cols:
        df[f"{c}_prop"] = (pd.to_numeric(df[c], errors="coerce") / total).fillna(0.0)

    old_cols = [c for c in age_cols if any(k in c for k in ["Age65", "Age70", "Age75", "Age80", "Age85", "Age90"])]
    df["old_age_ratio"] = (df[old_cols].sum(axis=1) / total).fillna(0.0)

    prop_cols = [f"{c}_prop" for c in age_cols]
    df["age_entropy"] = [shannon_entropy(r.to_numpy()) for _, r in df[prop_cols].iterrows()]

    # -------- choose / build a severity that actually varies --------
    sev_name, sev_series, sev_src = pick_existing_severity(df, schema)
    if sev_name is None:  # nothing varied globally; build cross-sectional severity
        sev_name, sev_series, sev_src = build_cross_sectional_severity(df, schema.get("smr_col"))

    df[sev_name] = pd.to_numeric(sev_series, errors="coerce")

    print(f"[INFO] Using severity = {sev_name} ({sev_src})")
    desc = df[sev_name].describe()
    print(f"[DEBUG] {sev_name} stats: min={desc['min']:.6g} max={desc['max']:.6g} mean={desc['mean']:.6g} std={desc['std']:.6g} nunique={df[sev_name].nunique()}")

    # Sort and group (site × sex) for lags/slopes
    df = df.sort_values(["CancerSite", "Sex", "Year"]).reset_index(drop=True)
    groups = df.groupby(["CancerSite", "Sex"], group_keys=False)

    # Rolling slope and lags (past-only slope; silence future pandas warning via include_groups=False)
    try:
        df["SMR_Slope3y"] = groups.apply(lambda g: compute_rolling_slope(g, sev_name), include_groups=False)
    except TypeError:
        df["SMR_Slope3y"] = groups.apply(lambda g: compute_rolling_slope(g, sev_name))

    df["SMR_Lag1"]  = groups[sev_name].shift(1)
    df["SMR_Lag2"]  = groups[sev_name].shift(2)
    df["Deaths_Lag1"] = groups["TotalDeaths"].shift(1)
    df["Deaths_Lag2"] = groups["TotalDeaths"].shift(2)

    # Forward-fill within group (no look-ahead), then fill remaining with 0
    for c in ["SMR_Lag1", "SMR_Lag2", "Deaths_Lag1", "Deaths_Lag2", "SMR_Slope3y"]:
        df[c] = groups[c].apply(lambda s: s.ffill())
    df[["SMR_Lag1", "SMR_Lag2", "Deaths_Lag1", "Deaths_Lag2", "SMR_Slope3y"]] = \
        df[["SMR_Lag1", "SMR_Lag2", "Deaths_Lag1", "Deaths_Lag2", "SMR_Slope3y"]].fillna(0.0)

    # Center Year (helps linear models)
    df["Year_centered"] = df["Year"] - df["Year"].mean()

    # ---- Ordinal label with safeguards ----
    mid_cfg = cfg["labeling"]["smr_midpoint"]
    midpoint = float(df[sev_name].median()) if str(mid_cfg).strip().lower() == "auto" else float(mid_cfg)
    near = float(cfg["labeling"]["smr_near_width"])
    pos  = float(cfg["labeling"]["trend_pos"])
    neg  = float(cfg["labeling"]["trend_neg"])

    # First pass labels
    df["ordinal_label"] = df.apply(
        lambda r: make_label(r, sev_name, midpoint, near, pos, neg), axis=1
    )
    print(f"Label midpoint used from '{sev_name}': {midpoint:.6g}")

    # If training window collapses, tune thresholds using spread
    final_year = df["Year"].max()
    train_mask = df["Year"] < final_year
    if df.loc[train_mask, "ordinal_label"].nunique() < 2:
        sev_train   = df.loc[train_mask, sev_name]
        slope_train = df.loc[train_mask, "SMR_Slope3y"]
        iqr = float(sev_train.quantile(0.75) - sev_train.quantile(0.25))
        widened_near = max(near, 0.25 * iqr) if np.isfinite(iqr) else near
        q30 = float(slope_train.quantile(0.30))
        q70 = float(slope_train.quantile(0.70))
        tuned_neg = min(neg, q30 if np.isfinite(q30) else neg)
        tuned_pos = max(pos, q70 if np.isfinite(q70) else pos)
        df["ordinal_label"] = df.apply(
            lambda r: make_label(r, sev_name, midpoint, widened_near, tuned_pos, tuned_neg), axis=1
        )
        print(f"[INFO] Auto-tuned thresholds: mid={midpoint:.6g}, near={widened_near:.6g}, trend_pos={tuned_pos:.6g}, trend_neg={tuned_neg:.6g}")

    # ---- Guarantee diversity within each (Year, Sex) if any group lacks 0/1/2 ----
    per_group_nu = df.groupby(["Year", "Sex"])["ordinal_label"].nunique()
    if (per_group_nu < 3).any():
        def enforce_group_tertiles(g: pd.DataFrame) -> pd.Series:
            # Prefer severity for cross-sectional variation; fall back to TotalDeaths if too tied
            base = g[sev_name]
            if base.nunique(dropna=True) < 3 and "TotalDeaths" in g.columns:
                base = g["TotalDeaths"]

            # Try qcut tertiles (handles skew)
            r = base.rank(method="first")  # deterministic tie-break
            try:
                out = pd.qcut(r, q=3, labels=[0, 1, 2], duplicates="drop").astype(int)
                if out.nunique() == 3:
                    return out
            except Exception:
                pass

            # Fallback: percentile bins via rank(pct=True)
            r_pct = base.rank(method="first", pct=True)  # (0,1]
            bins = (np.ceil(r_pct * 3) - 1).astype(int)  # 0..2
            return bins.clip(0, 2)

        df["ordinal_label"] = df.groupby(["Year", "Sex"], group_keys=False).apply(enforce_group_tertiles)
        print("[INFO] Enforced per-(Year, Sex) tertile labels to guarantee classes 0/1/2 each year.")

        print("\n[DEBUG] Per-year label counts after enforcement:")
        print(df.groupby("Year")["ordinal_label"].value_counts().unstack(fill_value=0).sort_index())

    # Debug (overall)
    print("\n[DEBUG] Final label counts overall:")
    print(df["ordinal_label"].value_counts(dropna=False).sort_index())

    # One-hot encode CancerSite
    site_dummies = pd.get_dummies(df["CancerSite"], prefix="Site")
    df = pd.concat([df.drop(columns=["CancerSite"]), site_dummies], axis=1)

    # Save
    df.to_csv(cfg["paths"]["processed"], index=False)
    print(f"Engineered -> {cfg['paths']['processed']} (rows={len(df)})")

if __name__ == "__main__":
    main()
