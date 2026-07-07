#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
01 — Train Binary Diagnosis Model (HC vs SLE)
==============================================
Runs the full v1 pipeline (Optuna HPO + repeated CV + retrain + validate)
for the Group1 binary classification task.

Usage:
  python 01_train_diagnosis.py --outdir Results_Paper_20260418
  python 01_train_diagnosis.py --outdir Results_Paper_20260418 --celltype without
  python 01_train_diagnosis.py --outdir Results_Paper_20260418 --trials 5  # smoke test

Overnight:
  caffeinate -s python 01_train_diagnosis.py --outdir Results_Paper_20260418
"""

import argparse, json, os
from datetime import datetime

import pandas as pd
from sle_dxnet_core import (
    CONFIG, run_one_setting, _save_df, _ensure_dir
)


def main():
    parser = argparse.ArgumentParser(
        description='01 — Binary HC vs SLE diagnosis (Group1)')
    parser.add_argument('--outdir', type=str, required=True,
                        help='Parent output directory for all paper results')
    parser.add_argument('--celltype', choices=['with', 'without', 'both'],
                        default='both',
                        help='CT setting (default: both)')
    parser.add_argument('--trials', type=int, default=None,
                        help='Override number of Optuna trials (default: 50)')
    args = parser.parse_args()

    if args.trials is not None:
        CONFIG['n_optuna_trials'] = args.trials

    ct_settings = {
        'both': [False, True],
        'without': [False],
        'with': [True],
    }[args.celltype]

    results = {}
    for include_ct in ct_settings:
        key = f"Group1_{'withCT' if include_ct else 'noCT'}"
        print(f"\n{'='*70}")
        print(f"  TASK: {key}")
        print(f"{'='*70}")
        results[key] = run_one_setting('Group1', include_ct, args.outdir)

    # Summary
    comp = []
    for key, res in results.items():
        row = {'setting': key}
        row.update(res['val_metrics'])
        row['median_epoch'] = res['median_epoch']
        row['best_hp'] = json.dumps(res['best_hp'])
        comp.append(row)
    comp_df = pd.DataFrame(comp)
    # Merge with existing comparison CSV (don't overwrite prior runs)
    import os
    comp_path = os.path.join(args.outdir, 'comparison_Group1.csv')
    if os.path.exists(comp_path):
        prev = pd.read_csv(comp_path)
        prev = prev[~prev['setting'].isin(comp_df['setting'])]
        comp_df = pd.concat([prev, comp_df], ignore_index=True)
    _save_df(comp_df, 'comparison_Group1.csv', args.outdir)

    print(f"\n{'='*70}")
    print("01 — DIAGNOSIS TRAINING COMPLETE")
    print(f"{'='*70}")
    cols = ['setting', 'pat_bal_acc', 'pat_macro_f1', 'median_epoch']
    print(comp_df[[c for c in cols if c in comp_df.columns]]
          .to_string(index=False))


if __name__ == '__main__':
    main()
