#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
04 — v3 Soft-Averaged Deep Ensemble
=====================================
Runs the ensemble for one or all configurations using v1 artefacts.
Reads best_params and median_epoch from v1 results.

Usage (single):
  python 04_ensemble.py --from Results_Paper/Group1_noCT \\
      --target Group1 --celltype without --epochs 15 \\
      --outdir Results_Paper

Usage (all configs from v1 results):
  python 04_ensemble.py --all-from Results_Paper --outdir Results_Paper
"""

import argparse, json, os, glob
import pandas as pd
from sle_dxnet_core import (
    run_ensemble_setting, DEFAULT_SEEDS, _save_df, _ensure_dir
)


def _read_median_epoch(v1_dir, tag):
    """Read median epoch from v1 comparison CSV or best_params JSON."""
    # Strategy 1: comparison CSV in parent dir
    parent = os.path.dirname(v1_dir)
    for name in ['comparison_Group1.csv', 'comparison_SLE5.csv',
                  'comparison_Group2.csv', 'comparison_all_settings.csv']:
        p = os.path.join(parent, name)
        if os.path.exists(p):
            comp = pd.read_csv(p)
            row = comp[comp['setting'] == tag]
            if len(row) > 0 and 'median_epoch' in row.columns:
                val = row['median_epoch'].iloc[0]
                if pd.notna(val):
                    return int(val)
            # Also check fixed_epochs (same meaning)
            if len(row) > 0 and 'fixed_epochs' in row.columns:
                val = row['fixed_epochs'].iloc[0]
                if pd.notna(val):
                    return int(val)

    # Strategy 2: best_params JSON has best_value but not epoch;
    # read from the training curve or cv_summary
    cv_summary = os.path.join(v1_dir, f'cv_summary_{tag}.csv')
    if os.path.exists(cv_summary):
        # cv_summary doesn't store epoch directly, but comparison CSV
        # written by 01/02/03 scripts does. If comparison was overwritten
        # by a later --celltype run, fall back to best_params.
        pass

    # Strategy 3: best_params JSON — look for median_epoch key
    bp_path = os.path.join(v1_dir, f'best_params_{tag}.json')
    if os.path.exists(bp_path):
        import json as _json
        with open(bp_path) as f:
            bp = _json.load(f)
        if 'median_epoch' in bp:
            return int(bp['median_epoch'])

    raise ValueError(f"Cannot determine median_epoch for {tag}. "
                     f"Use --epochs to specify manually.")


def main():
    parser = argparse.ArgumentParser(
        description='04 — v3 Soft-Averaged Deep Ensemble')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--from', dest='from_dir', type=str,
                       help='Path to single v1 results dir')
    group.add_argument('--all-from', dest='all_from', type=str,
                       help='Parent dir containing all v1 results subdirs')
    parser.add_argument('--target', choices=['Group1', 'SLE5', 'Group2'])
    parser.add_argument('--celltype', choices=['with', 'without'])
    parser.add_argument('--epochs', type=int, default=None,
                        help='Median epoch (auto-detected if omitted)')
    parser.add_argument('--seeds', nargs='+', type=int, default=DEFAULT_SEEDS)
    parser.add_argument('--outdir', type=str, required=True)
    args = parser.parse_args()

    if args.all_from:
        # Auto-discover all v1 result subdirs
        configs = []
        for subdir in sorted(os.listdir(args.all_from)):
            full_path = os.path.join(args.all_from, subdir)
            if not os.path.isdir(full_path):
                continue
            # Parse target and celltype from dir name
            for target in ['Group1', 'SLE5', 'Group2']:
                for ct_tag in ['noCT', 'withCT']:
                    tag = f'{target}_{ct_tag}'
                    if subdir == tag:
                        bp_path = os.path.join(full_path,
                                               f'best_params_{tag}.json')
                        if os.path.exists(bp_path):
                            configs.append((target, ct_tag == 'withCT',
                                            full_path, tag))

        print(f"Found {len(configs)} v1 configurations to ensemble")
        all_metrics = {}
        for target, include_ct, v1_dir, tag in configs:
            # Read median epoch
            try:
                med_ep = _read_median_epoch(v1_dir, tag)
            except (FileNotFoundError, ValueError) as e:
                print(f"  [SKIP] {tag}: {e}")
                continue

            print(f"\n  Ensembling {tag} (median_epoch={med_ep})...")
            metrics = run_ensemble_setting(
                from_dir=v1_dir,
                target_col=target,
                include_ct=include_ct,
                seeds=args.seeds,
                median_epoch=med_ep,
                parent_outdir=args.outdir)
            all_metrics[tag] = metrics

        # Summary
        rows = []
        for tag, m in all_metrics.items():
            rows.append({
                'setting': f'{tag}_ensemble',
                'pat_bal_acc': m['pat_bal_acc'],
                'pat_macro_f1': m['pat_macro_f1'],
                'n_seeds': m['n_seeds'],
            })
        if rows:
            _save_df(pd.DataFrame(rows), 'comparison_ensemble.csv',
                     args.outdir)

    else:
        # Single config
        if not args.target or not args.celltype:
            parser.error("--target and --celltype required with --from")

        include_ct = args.celltype == 'with'
        ct_tag = 'withCT' if include_ct else 'noCT'
        tag = f'{args.target}_{ct_tag}'

        if args.epochs is None:
            args.epochs = _read_median_epoch(args.from_dir, tag)

        metrics = run_ensemble_setting(
            from_dir=args.from_dir,
            target_col=args.target,
            include_ct=include_ct,
            seeds=args.seeds,
            median_epoch=args.epochs,
            parent_outdir=args.outdir)

        print(f"\nEnsemble val bal_acc: {metrics['pat_bal_acc']:.3f}")

    print(f"\n{'='*70}")
    print("04 — ENSEMBLE COMPLETE")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
