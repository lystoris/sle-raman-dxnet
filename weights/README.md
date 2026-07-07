# Weights

Download the trained 5-seed ensemble weights from the figshare models record
[FIGSHARE_MODELS_DOI] and unpack so this folder contains:

- Group1_noCT/model_seed{42,123,456,789,2024}_Group1_noCT.keras + ensemble_{scaler,le,hp}_Group1_noCT.joblib + best_params_Group1_noCT.json
- SLE5_noCT/...

`reproduce.py --weights weights/` then regenerates the headline numbers.
