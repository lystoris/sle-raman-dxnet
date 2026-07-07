# SLE-DxNet

SLE-DxNet is a single-cell Raman deep-learning pipeline for diagnosing
systemic lupus erythematosus (SLE) and stratifying patients by organ
involvement. It takes single-cell Raman spectra (peripheral blood
mononuclear cells) and trains attention-gated windowed neural networks that
pool cell-level predictions to a patient-level diagnosis (healthy control
versus SLE, "Group1") and a five-way organ-involvement stratification among
SLE patients ("SLE5": Mucocutaneous, Cardiopulmonary, Hematologic, Renal,
Neuropsychiatric).

This repository ships the frozen, trained 5-seed ensemble weights alongside
the full training pipeline, so results can be reproduced either from the
weights directly (minutes) or by retraining from scratch (48 to 72 hours).

## Install

```bash
pip install -r requirements.txt
```

Package versions are pinned to the environment used to produce the results in
`docs/EXPECTED_RESULTS.md`, including `tensorflow==2.20.0` and
`optuna==4.8.0`.

## Data and weights

Neither the raw data nor the trained weights are committed to this
repository. Download them separately:

- Data: single-cell Raman CSVs from the figshare data record
  https://doi.org/10.6084/m9.figshare.32925173. See `data/README.md` for the expected filenames and
  column layout.
- Weights: the trained 5-seed ensemble bundle from the figshare models
  record https://doi.org/10.6084/m9.figshare.32925230. See `weights/README.md` for the expected
  folder layout.

## Quickstart: fast reproduction path

Once `data/` and `weights/` are populated as described above:

```bash
python reproduce.py --data data/ --weights weights/ --out repro_out/
```

This loads the shipped ensemble weights and regenerates the headline
metrics without retraining. Expected metrics (full breakdown in
`docs/EXPECTED_RESULTS.md`):

| Task  | Metric              | Expected | Status |
|-------|---------------------|----------|--------|
| Group1 | Validation AUC       | 1.000   | PASS   |
| Group1 | Balanced accuracy     | 1.000   | PASS   |
| Group1 | Sensitivity           | 1.000   | PASS   |
| Group1 | Specificity           | 1.000   | PASS   |
| SLE5   | Balanced accuracy     | 0.888   | PASS   |
| SLE5   | Macro F1              | 0.887   | PASS   |
| SLE5   | Macro one-vs-rest AUC | 0.987   | PASS   |

See `docs/EXPECTED_RESULTS.md` for the full per-class breakdown and the
frozen hyperparameters behind each task.

## Full retrain

To retrain both tasks from scratch instead of using the shipped weights:

```bash
cd src && ./run_all.sh
```

Place the two figshare CSVs in `data/` first (or `export DXNET_DATA=/path/to/data`);
`run_all.sh` reads `data/` by default.

This runs the complete pipeline (hyperparameter search, cross-validation,
5-seed ensemble training, ROC analysis, biological interpretation, and
figure generation) and takes approximately 48 to 72 hours. Because
TensorFlow training is not fully deterministic, a full retrain matches the
numbers in `docs/EXPECTED_RESULTS.md` within bootstrap confidence intervals
rather than bitwise.

## Documentation

Full frozen hyperparameters, target metrics, and a note on the limits of the
cell-type attention panel are in `docs/EXPECTED_RESULTS.md`.

## Licence and citation

This project is released under the MIT licence (see `LICENSE`).

If you use this software, please cite it as described in `CITATION.cff`.
The archived source code release DOI is `[ZENODO_CODE_DOI]`.
