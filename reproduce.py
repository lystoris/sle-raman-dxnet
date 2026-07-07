#!/usr/bin/env python
"""Inference-only reproduction of SLE-DxNet headline results.

Loads the shipped 5-seed ensemble weights and the figshare data, regenerates
the ensemble predictions, then runs ROC (05), biological interpretation (06),
and paper figures (07). Prints a PASS/FAIL table against expected numbers.

Usage:
  python reproduce.py --data data/ --weights weights/ --out repro_out/

The --weights directory must contain one subdirectory per task, each holding
a seed_models/ folder with the five model_seed*_<tag>.keras files plus
ensemble_scaler_<tag>.joblib, ensemble_le_<tag>.joblib and
ensemble_hp_<tag>.joblib. See weights/README.md.
"""
import argparse, os, subprocess, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))
from sle_dxnet_core import run_ensemble_from_weights

EXPECT = {  # tag: (metric_key, low, high)
    'Group1_noCT': ('pat_bal_acc', 0.99, 1.001),
    'SLE5_noCT':   ('pat_bal_acc', 0.878, 0.898),
}


def main():
    ap = argparse.ArgumentParser(description='Inference-only reproduction of SLE-DxNet headline results')
    ap.add_argument('--data', required=True, help='dir with the two figshare CSVs')
    ap.add_argument('--weights', required=True, help='dir with one subdir per task (see weights/README.md)')
    ap.add_argument('--out', default='repro_out')
    args = ap.parse_args()

    rows = []
    for tag, (mkey, lo, hi) in EXPECT.items():
        target = tag.split('_')[0]
        wdir = os.path.join(args.weights, tag)
        metrics = run_ensemble_from_weights(wdir, args.data, target, False, args.out)
        v = metrics[mkey]
        rows.append((tag, mkey, v, lo <= v <= hi))

    # Downstream scripts run as subprocesses; DXNET_DATA points their data
    # loader (per-subtype ROC, cell-type attention) at the figshare CSVs.
    env = {**os.environ, 'DXNET_DATA': os.path.abspath(args.data)}
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src')
    for script in ['05_roc_analysis.py', '06_bio_interpretation.py', '07_paper_figures.py']:
        subprocess.run([sys.executable, os.path.join(src, script),
                        '--results-dir', os.path.abspath(args.out)],
                       check=True, env=env)

    print("\n=== REPRODUCTION SUMMARY ===")
    allok = True
    for tag, mkey, v, ok in rows:
        print(f"  {tag:14s} {mkey}={v:.3f}  {'PASS' if ok else 'FAIL'}")
        allok &= ok
    print("ALL PASS" if allok else "SOME FAILED")
    sys.exit(0 if allok else 1)


if __name__ == '__main__':
    main()
