#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
05 — ROC/AUC Analysis for All Model Configurations
====================================================
Post-hoc script: reads saved probabilities from v1 and ensemble results,
computes ROC curves, AUC with bootstrap CIs, and per-subtype analysis.

Usage:
  python 05_roc_analysis.py --results-dir Results_Paper_20260418
  python 05_roc_analysis.py --results-dir Results_Paper --config Group1_noCT
"""

import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sle_dxnet_core import (
    CONFIG, _ensure_dir, _save_fig, _save_df,
    patient_mean_proba, load_v1_proba, load_ensemble_proba,
    load_label_encoder, binary_roc_analysis, per_subtype_binary_roc,
    multiclass_ovr_roc, SUBTYPE_COLORS,
)
import joblib


# =============================================================================
# ROC FIGURE — BINARY DIAGNOSIS
# =============================================================================
def plot_binary_roc(roc_data, outdir, tag):
    """Plot overall binary ROC curve with AUC and operating point."""
    fig, ax = plt.subplots(1, 1, figsize=(6, 6))

    fpr = np.array(roc_data['fpr'])
    tpr = np.array(roc_data['tpr'])
    auc_val = roc_data['auc']
    ci = roc_data['auc_ci']

    ax.plot(fpr, tpr, color='#C94040', lw=2,
            label=f'AUC = {auc_val:.3f} [{ci[0]:.3f}-{ci[1]:.3f}]')
    ax.plot([0, 1], [0, 1], 'k--', lw=0.8, alpha=0.5)

    # Operating point (Youden's J)
    sens = roc_data['sensitivity']
    spec = roc_data['specificity']
    ax.plot(1 - spec, sens, 'ko', markersize=8, zorder=5)
    ax.annotate(f'Sens={sens:.2f}\nSpec={spec:.2f}',
                xy=(1 - spec, sens), xytext=(1 - spec + 0.05, sens - 0.1),
                fontsize=9, arrowprops=dict(arrowstyle='->', color='black'))

    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(f'Binary ROC — HC vs SLE ({tag})', fontsize=13)
    ax.legend(loc='lower right', fontsize=10)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_aspect('equal')

    _save_fig(f'roc_binary_{tag}.png', outdir)
    plt.close()


def plot_per_subtype_roc(subtype_data, overall_auc, outdir, tag):
    """Plot per-subtype ROC curves overlaid."""
    fig, ax = plt.subplots(1, 1, figsize=(7, 6))

    for subtype, data in subtype_data.items():
        color = SUBTYPE_COLORS.get(subtype, '#888888')
        fpr = np.array(data['fpr'])
        tpr = np.array(data['tpr'])
        auc_s = data['auc']
        ci = data['auc_ci']
        label = f'{subtype} (n={data["n_subtype"]}) AUC={auc_s:.3f} [{ci[0]:.2f}-{ci[1]:.2f}]'
        ax.plot(fpr, tpr, color=color, lw=2, label=label)

    ax.plot([0, 1], [0, 1], 'k--', lw=0.8, alpha=0.5)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(f'Per-Subtype Diagnosis ROC ({tag})\n'
                 f'Overall AUC = {overall_auc:.3f}', fontsize=13)
    ax.legend(loc='lower right', fontsize=8)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_aspect('equal')

    _save_fig(f'roc_per_subtype_{tag}.png', outdir)
    plt.close()


# =============================================================================
# ROC FIGURE — MULTICLASS (ONE-VS-REST)
# =============================================================================
def plot_multiclass_roc(ovr_data, outdir, tag):
    """Plot one-vs-rest ROC curves for multiclass."""
    fig, ax = plt.subplots(1, 1, figsize=(7, 6))

    for cls, data in ovr_data.items():
        if cls == 'macro_auc':
            continue
        color = SUBTYPE_COLORS.get(cls, '#888888')
        fpr = np.array(data['fpr'])
        tpr = np.array(data['tpr'])
        auc_c = data['auc']
        ci = data['auc_ci']
        label = f'{cls} (n={data["n_positive"]}) AUC={auc_c:.3f} [{ci[0]:.2f}-{ci[1]:.2f}]'
        ax.plot(fpr, tpr, color=color, lw=2, label=label)

    ax.plot([0, 1], [0, 1], 'k--', lw=0.8, alpha=0.5)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    macro = ovr_data.get('macro_auc', 0)
    ax.set_title(f'One-vs-Rest ROC ({tag})\n'
                 f'Macro AUC = {macro:.3f}', fontsize=13)
    ax.legend(loc='lower right', fontsize=8)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_aspect('equal')

    _save_fig(f'roc_multiclass_{tag}.png', outdir)
    plt.close()


# =============================================================================
# ANALYSIS RUNNER
# =============================================================================
def analyze_one_config(results_dir, tag, target, roc_outdir):
    """Run ROC analysis for one (target, celltype) config."""
    _ensure_dir(roc_outdir)

    # Try ensemble first, fall back to v1
    ensemble_dir = os.path.join(results_dir, 'ensemble')
    if os.path.exists(os.path.join(ensemble_dir,
                                   f'ensemble_attention_{tag}.npz')):
        print(f"  Loading ensemble probabilities for {tag}...")
        cell_proba, y_true, pids = load_ensemble_proba(ensemble_dir, tag)
        le = load_label_encoder(ensemble_dir, tag, source='ensemble')
        source = 'ensemble'
    elif os.path.exists(os.path.join(results_dir,
                                     f'val_cell_proba_{tag}.npz')):
        print(f"  Loading v1 probabilities for {tag}...")
        cell_proba, y_true, pids = load_v1_proba(results_dir, tag)
        le = load_label_encoder(results_dir, tag, source='v1')
        source = 'v1'
    else:
        print(f"  [SKIP] No saved probabilities found for {tag}")
        return None

    class_names = list(le.classes_)
    print(f"  Source: {source}, classes: {class_names}")

    # Patient-level mean probabilities
    pat_pids, pat_proba, pat_labels = patient_mean_proba(
        cell_proba, y_true, pids)
    print(f"  {len(pat_pids)} validation patients")

    suffix = f'{tag}_{source}'

    if target == 'Group1':
        # Binary ROC
        roc = binary_roc_analysis(pat_proba, pat_labels, class_names)
        with open(os.path.join(roc_outdir,
                               f'roc_metrics_{suffix}.json'), 'w') as f:
            json.dump({k: v for k, v in roc.items()
                      if k not in ['fpr', 'tpr']}, f, indent=2)
        print(f"  AUC = {roc['auc']:.3f} "
              f"[{roc['auc_ci'][0]:.3f}-{roc['auc_ci'][1]:.3f}]")
        print(f"  Sens = {roc['sensitivity']:.3f}, "
              f"Spec = {roc['specificity']:.3f}")
        print(f"  PPV = {roc['ppv']:.3f}, NPV = {roc['npv']:.3f}")

        plot_binary_roc(roc, roc_outdir, suffix)

        # Per-subtype ROC
        subtype_roc = per_subtype_binary_roc(
            pat_proba, pat_labels, pat_pids, class_names)
        with open(os.path.join(roc_outdir,
                               f'per_subtype_roc_{suffix}.json'), 'w') as f:
            json.dump({k: {sk: sv for sk, sv in v.items()
                          if sk not in ['fpr', 'tpr']}
                      for k, v in subtype_roc.items()}, f, indent=2)

        for st, sd in subtype_roc.items():
            print(f"    {st}: AUC={sd['auc']:.3f} "
                  f"[{sd['auc_ci'][0]:.3f}-{sd['auc_ci'][1]:.3f}] "
                  f"(n={sd['n_subtype']})")

        plot_per_subtype_roc(subtype_roc, roc['auc'], roc_outdir, suffix)

        # Save summary table
        rows = [{'metric': 'AUC', 'value': roc['auc'],
                 'ci_lo': roc['auc_ci'][0], 'ci_hi': roc['auc_ci'][1]},
                {'metric': 'Sensitivity', 'value': roc['sensitivity'],
                 'ci_lo': roc['sens_ci'][0], 'ci_hi': roc['sens_ci'][1]},
                {'metric': 'Specificity', 'value': roc['specificity'],
                 'ci_lo': roc['spec_ci'][0], 'ci_hi': roc['spec_ci'][1]},
                {'metric': 'PPV', 'value': roc['ppv']},
                {'metric': 'NPV', 'value': roc['npv']},
                {'metric': "Youden's J", 'value': roc['youden_j']},
                {'metric': 'Threshold', 'value': roc['threshold']}]
        _save_df(pd.DataFrame(rows), f'roc_summary_{suffix}.csv', roc_outdir)

        return roc

    else:
        # Multiclass one-vs-rest ROC (SLE5 or Group2)
        ovr = multiclass_ovr_roc(pat_proba, pat_labels, class_names)
        with open(os.path.join(roc_outdir,
                               f'ovr_roc_{suffix}.json'), 'w') as f:
            json.dump({k: {sk: sv for sk, sv in v.items()
                          if sk not in ['fpr', 'tpr']}
                      if isinstance(v, dict) else v
                      for k, v in ovr.items()}, f, indent=2)

        print(f"  Macro AUC = {ovr['macro_auc']:.3f}")
        for cls in class_names:
            if cls in ovr:
                d = ovr[cls]
                print(f"    {cls}: AUC={d['auc']:.3f} "
                      f"[{d['auc_ci'][0]:.3f}-{d['auc_ci'][1]:.3f}]")

        plot_multiclass_roc(ovr, roc_outdir, suffix)

        return ovr


def main():
    parser = argparse.ArgumentParser(
        description='05 — ROC/AUC analysis for all model configurations')
    parser.add_argument('--results-dir', type=str, required=True,
                        help='Parent results directory')
    parser.add_argument('--config', type=str, default=None,
                        help='Analyze single config (e.g., Group1_noCT)')
    args = parser.parse_args()

    roc_outdir = os.path.join(args.results_dir, 'roc')
    _ensure_dir(roc_outdir)

    if args.config:
        # Single config
        parts = args.config.split('_')
        target = parts[0]
        config_dir = os.path.join(args.results_dir, args.config)
        analyze_one_config(config_dir, args.config, target, roc_outdir)
    else:
        # Auto-discover all configs
        all_results = {}
        for target in ['Group1', 'SLE5', 'Group2']:
            for ct_tag in ['noCT', 'withCT']:
                tag = f'{target}_{ct_tag}'
                config_dir = os.path.join(args.results_dir, tag)
                if os.path.isdir(config_dir):
                    print(f"\n{'='*50}")
                    print(f"  ROC Analysis: {tag}")
                    print(f"{'='*50}")
                    result = analyze_one_config(
                        config_dir, tag, target, roc_outdir)
                    if result is not None:
                        all_results[tag] = result

        print(f"\n{'='*70}")
        print("05 — ROC ANALYSIS COMPLETE")
        print(f"{'='*70}")
        print(f"Results saved to: {roc_outdir}")
        print(f"Configs analyzed: {len(all_results)}")


if __name__ == '__main__':
    main()
