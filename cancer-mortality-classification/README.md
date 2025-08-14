# Cancer Mortality Classification (Ordinal)

End-to-end, reproducible pipeline to predict ordinal mortality risk levels across Year × Sex × CancerSite using explainable ML.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Put your CSV at data/raw/Cancer.csv (must include EASR, SMR, Year, Sex, CancerSite, and age-band death columns)

make preprocess
make train
make evaluate
make explain
```

Artifacts will be saved under `artifacts/`.