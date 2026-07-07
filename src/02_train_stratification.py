#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
02 — Train 5-Class Stratification Model (SLE subtypes only)
=============================================================
Runs the full v1 pipeline for the SLE5 target:
  5 SLE subtypes (Hematologic, Renal, Neuropsychiatric,
  Cardiopulmonary, Mucocutaneous) — HC excluded.

Usage:
  python 02_train_stratification.py --outdir Results_Paper_20260418
  python 02_train_stratification.py --outdir Results_Paper_20260418 --trials 5  # smoke
"""

import argparse, json
import pandas as pd
from sle_dxnet_core import CONFIG, run_one_setting, _save_df


def main():
    parser = argparse.ArgumentParser(
        description='02 — 5-class SLE subtype stratification (SLE5)')
    parser.add_argument('--outdir', type=str, required=True)
    parser.add_argument('--celltype', choices=['with', 'without', 'both'],
                        default='both')
    parser.add_argument('--trials', type=int, default=None)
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
        key = f"SLE5_{'withCT' if include_ct else 'noCT'}"
        print(f"\n{'='*70}")
        print(f"  TASK: {key}")
        print(f"{'='*70}")
        results[key] = run_one_setting('SLE5', include_ct, args.outdir)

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
    comp_path = os.path.join(args.outdir, 'comparison_SLE5.csv')
    if os.path.exists(comp_path):
        prev = pd.read_csv(comp_path)
        prev = prev[~prev['setting'].isin(comp_df['setting'])]
        comp_df = pd.concat([prev, comp_df], ignore_index=True)
    _save_df(comp_df, 'comparison_SLE5.csv', args.outdir)

    print(f"\n{'='*70}")
    print("02 — STRATIFICATION TRAINING COMPLETE")
    print(f"{'='*70}")
    cols = ['setting', 'pat_bal_acc', 'pat_macro_f1', 'median_epoch']
    print(comp_df[[c for c in cols if c in comp_df.columns]]
          .to_string(index=False))


if __name__ == '__main__':
    main()
