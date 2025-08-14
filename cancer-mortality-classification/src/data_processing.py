from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import mstats
from .utils import load_config

def winsorize_cols(df: pd.DataFrame, cols: list[str], limits=(0.01, 0.99)) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        arr = out[c].to_numpy()
        w = mstats.winsorize(arr, limits=limits)
        out[c] = np.asarray(w)
    return out

def main():
    cfg = load_config()
    schema = cfg["schema"]

    df = pd.read_csv(cfg["paths"]["interim"])

    # Construct total deaths from age bands (if not present)
    age_cols = schema["age_band_cols"]
    df["TotalDeaths"] = df[age_cols].sum(axis=1)

    # Flags
    df["is_imputed"] = 0
    df["winsorized"] = 0

    # Handle missing age-band cells with proportional fill where totals > 0
    mask_missing = df[age_cols].isna().any(axis=1)
    for idx in df[mask_missing].index:
        row = df.loc[idx, age_cols]
        total = row.sum(skipna=True)
        n_missing = row.isna().sum()
        if total > 0 and n_missing > 0:
            fill_val = total / (len(age_cols))
            df.loc[idx, age_cols] = row.fillna(fill_val)
            df.loc[idx, "is_imputed"] = 1
        else:
            df.loc[idx, age_cols] = row.fillna(0)
            df.loc[idx, "is_imputed"] = 1

    # Winsorize numeric distributions if requested
    if cfg["preprocess"].get("winsorize", True):
        num_cols = [schema["smr_col"], schema["easr_col"], "TotalDeaths"] + age_cols
        df = winsorize_cols(df, num_cols, tuple(cfg["preprocess"].get("winsor_limits", [0.01, 0.99])))
        df["winsorized"] = 1

    # Clamp year range if needed
    min_y, max_y = cfg["preprocess"]["min_year"], cfg["preprocess"]["max_year"]
    df = df[(df["Year"] >= min_y) & (df["Year"] <= max_y)].copy()

    df.to_csv(cfg["paths"]["processed"], index=False)
    print(f"Processed -> {cfg['paths']['processed']} (rows={len(df)})")

if __name__ == "__main__":
    main()