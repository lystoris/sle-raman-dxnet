# Expected results

Frozen hyperparameters and target metrics for the two released tasks. The fast
path (`reproduce.py`) reproduces these exactly from the shipped weights. Full
retraining (`run_all.sh`) matches within bootstrap confidence intervals, not
bitwise, because TensorFlow training is not fully deterministic.

## Group1 (diagnosis: HC vs SLE)
- HPs: w_len=60, dw=5, window_units=40, fc1=256, fc2=128, median_epoch=50
- Validation (121 patients): patient AUC = 1.000, balanced accuracy = 1.000,
  sensitivity = 1.000, specificity = 1.000 (Youden threshold ~0.838)

## SLE5 (stratification: 5 organ-involvement subtypes)
- HPs: w_len=60, dw=10, window_units=36, fc1=640, fc2=256, median_epoch=40
- Validation (99 SLE patients): balanced accuracy = 0.888, macro F1 = 0.887,
  macro one-vs-rest AUC = 0.987
- Per-class OVR AUC: Mucocutaneous 0.995, Cardiopulmonary 0.993,
  Hematologic 0.988, Renal 0.986, Neuropsychiatric 0.974

## Note on the cell-type attention panel
Panel C (attention by cell type) in `06_bio_interpretation.py` is not a
headline result: attention is over spectral windows, not cells, so the
cell-type aggregation is degenerate. The spectral-biomarker panels are the
valid interpretability output.
