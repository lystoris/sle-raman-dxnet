# Weights

Download the trained 5-seed ensemble weights from the figshare models record
https://doi.org/10.6084/m9.figshare.32925230 and unpack so this folder contains one subdirectory per
task, each laid out as:

```
Group1_noCT/
  seed_models/
    model_seed42_Group1_noCT.keras
    model_seed123_Group1_noCT.keras
    model_seed456_Group1_noCT.keras
    model_seed789_Group1_noCT.keras
    model_seed2024_Group1_noCT.keras
  ensemble_scaler_Group1_noCT.joblib
  ensemble_le_Group1_noCT.joblib
  ensemble_hp_Group1_noCT.joblib
  best_params_Group1_noCT.json
SLE5_noCT/
  (same layout, with _SLE5_noCT suffixes)
```

`python reproduce.py --data data/ --weights weights/ --out repro_out/` then
regenerates the headline numbers and figures.
