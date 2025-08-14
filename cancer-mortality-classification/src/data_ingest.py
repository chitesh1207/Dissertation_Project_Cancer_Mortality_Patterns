from __future__ import annotations
import pandas as pd
from .utils import load_config, ensure_dirs


def main():
    cfg = load_config()
    raw_path = cfg["paths"]["raw"]
    interim_path = cfg["paths"]["interim"]

    ensure_dirs("data/interim", "data/processed", cfg["paths"]["artifacts"], cfg["paths"]["models"])

    # Read with BOM-safe encoding
    df = pd.read_csv(raw_path, encoding="utf-8-sig")

    # Basic schema checks
    schema = cfg["schema"]
    required = set(schema["id_cols"] + [schema["smr_col"], schema["easr_col"]] + schema["age_band_cols"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # Normalize Sex and drop rows not Male/Female (e.g., 'All')
    s_norm = df["Sex"].astype(str).str.strip().str.lower()
    keep = s_norm.isin(["male", "m", "female", "f"])
    dropped = int((~keep).sum())
    if dropped:
        print(f"Dropping {dropped} rows with Sex not in [Male/Female] (e.g., 'All').")
    df = df[keep].copy()
    s_norm = s_norm[keep]
    df["Sex"] = s_norm.map({"male": 1, "m": 1, "female": 0, "f": 0}).astype("int8")

    # Year must be integer
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
    bad_years = int(df["Year"].isna().sum())
    if bad_years:
        raise ValueError(f"{bad_years} rows have invalid Year values; please fix in raw data.")
    df["Year"] = df["Year"].astype(int)

    # Optional: drop helper columns you don't use downstream
    for col in ["_id"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    df.to_csv(interim_path, index=False)
    print(f"Ingested -> {interim_path} (rows={len(df)})")


if __name__ == "__main__":
    main()
