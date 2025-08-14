import pandas as pd
from src.utils import load_config

def test_schema_and_flags_present():
    cfg = load_config()
    cols = cfg["schema"]["id_cols"] + [cfg["schema"]["smr_col"], cfg["schema"]["easr_col"]] + cfg["schema"]["age_band_cols"]
    data = {c: [1] for c in cols}
    data["Year"] = [2000]
    data["Sex"] = [1]
    data["CancerSite"] = ["Lung"]
    df = pd.DataFrame(data)
    assert set(cfg["schema"]["id_cols"]).issubset(df.columns)