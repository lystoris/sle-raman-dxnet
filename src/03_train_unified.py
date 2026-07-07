#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
03 — Train 6-Class Unified Model (HC + 5 SLE subtypes) — Supplementary
========================================================================
Runs the full v1 pipeline for Group2 (6-class).
This model goes to Supplementary as the "unified" comparison.

Usage:
  python 03_train_unified.py --outdir Results_Paper_20260418
"""

import argparse, json
import pandas as pd
from sle_dxnet_core import CONFIG, run_one_setting, _save_df


def main():
    parser = argparse.ArgumentParser(
        description='03 — 6-class unified model (Group2, supplementary)')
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
        key = f"Group2_{'withCT' if include_ct else 'noCT'}"
        results[key] = run_one_setting('Group2', include_ct, args.outdir)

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
    comp_path = os.path.join(args.outdir, 'comparison_Group2.csv')
    if os.path.exists(comp_path):
        prev = pd.read_csv(comp_path)
        prev = prev[~prev['setting'].isin(comp_df['setting'])]
        comp_df = pd.concat([prev, comp_df], ignore_index=True)
    _save_df(comp_df, 'comparison_Group2.csv', args.outdir)

    print(f"\n{'='*70}")
    print("03 — UNIFIED (6-CLASS) TRAINING COMPLETE")
    print(f"{'='*70}")
    cols = ['setting', 'pat_bal_acc', 'pat_macro_f1', 'median_epoch']
    print(comp_df[[c for c in cols if c in comp_df.columns]]
          .to_string(index=False))


if __name__ == '__main__':
    main()
