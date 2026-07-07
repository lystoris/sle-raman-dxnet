#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
07 — Assemble Publication Figure Panels
=========================================
Reads outputs from scripts 05 and 06, assembles multi-panel
publication-ready figures.

Usage:
  python 07_paper_figures.py --results-dir Results_Paper_20260418
"""

import argparse, json, os, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sle_dxnet_core import (
    _ensure_dir, _save_fig, SUBTYPE_COLORS, CELLTYPE_COLORS,
    patient_mean_proba, load_ensemble_proba, load_v1_proba,
    load_label_encoder,
)
import joblib


def _load_roc_json(roc_dir, prefix, tag):
    """Load ROC metrics JSON."""
    for suffix in [f'{tag}_ensemble', f'{tag}_v1', tag]:
        path = os.path.join(roc_dir, f'{prefix}_{suffix}.json')
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    return None


# =============================================================================
# COMPARISON TABLE
# =============================================================================
def build_master_comparison(results_dir, fig_outdir):
    """Build the master comparison table across all settings."""
    rows = []

    for target in ['Group1', 'SLE5', 'Group2']:
        for ct_tag in ['noCT', 'withCT']:
            tag = f'{target}_{ct_tag}'

            # v1 metrics
            v1_dir = os.path.join(results_dir, tag)
            v1_report = os.path.join(v1_dir,
                                     f'classif_report_val_{tag}.csv')
            if os.path.exists(v1_report):
                rpt = pd.read_csv(v1_report)
                acc_row = rpt[rpt['class'] == 'accuracy']
                row = {'setting': tag, 'model': 'v1'}
                if len(acc_row) > 0:
                    row['val_accuracy'] = acc_row['precision'].iloc[0]
                rows.append(row)

            # Ensemble metrics
            ens_dir = os.path.join(v1_dir, 'ensemble')
            ens_json = os.path.join(ens_dir, f'ensemble_metrics_{tag}.json')
            if os.path.exists(ens_json):
                with open(ens_json) as f:
                    m = json.load(f)
                rows.append({
                    'setting': tag,
                    'model': 'v3_ensemble',
                    'pat_bal_acc': m.get('pat_bal_acc'),
                    'pat_macro_f1': m.get('pat_macro_f1'),
                    'pat_accuracy': m.get('pat_accuracy'),
                    'n_seeds': m.get('n_seeds'),
                })

    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(fig_outdir, 'comparison_all_paper.csv'),
                  index=False)
        print(f"\n  Master comparison table:")
        print(df.to_string(index=False))
        return df
    return None


# =============================================================================
# noCT vs withCT COMPARISON
# =============================================================================
def plot_noct_vs_withct(results_dir, fig_outdir):
    """Bar chart comparing noCT vs withCT across all targets."""
    rows = []
    for target in ['Group1', 'SLE5', 'Group2']:
        for ct_tag in ['noCT', 'withCT']:
            tag = f'{target}_{ct_tag}'
            ens_dir = os.path.join(results_dir, tag, 'ensemble')
            ens_json = os.path.join(ens_dir, f'ensemble_metrics_{tag}.json')
            if os.path.exists(ens_json):
                with open(ens_json) as f:
                    m = json.load(f)
                rows.append({
                    'Target': target,
                    'CT': ct_tag,
                    'Balanced Accuracy': m.get('pat_bal_acc', 0),
                })

    if not rows:
        print("  No ensemble results found for noCT vs withCT comparison")
        return

    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(8, 5))
    targets = df['Target'].unique()
    x = np.arange(len(targets))
    width = 0.35

    noct = df[df['CT'] == 'noCT'].set_index('Target')['Balanced Accuracy']
    withct = df[df['CT'] == 'withCT'].set_index('Target')['Balanced Accuracy']

    bars1 = ax.bar(x - width/2, [noct.get(t, 0) for t in targets],
                   width, label='noCT', color='#4A7FBA', alpha=0.8)
    bars2 = ax.bar(x + width/2, [withct.get(t, 0) for t in targets],
                   width, label='withCT', color='#E0922A', alpha=0.8)

    ax.set_ylabel('Patient Balanced Accuracy')
    ax.set_title('noCT vs withCT Comparison (Ensemble)')
    ax.set_xticks(x)
    ax.set_xticklabels(targets)
    ax.legend()
    ax.set_ylim(0, 1.05)

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.annotate(f'{h:.3f}', xy=(bar.get_x() + bar.get_width()/2, h),
                            xytext=(0, 3), textcoords="offset points",
                            ha='center', va='bottom', fontsize=8)

    _save_fig('supp_noct_vs_withct.png', fig_outdir)
    plt.close()


# =============================================================================
# PATIENT SOFTMAX HEATMAP
# =============================================================================
def plot_patient_softmax_heatmap(results_dir, tag, target, fig_outdir):
    """Patient x class softmax probability heatmap."""
    config_dir = os.path.join(results_dir, tag)
    ensemble_dir = os.path.join(config_dir, 'ensemble')

    if os.path.exists(os.path.join(ensemble_dir,
                                   f'ensemble_attention_{tag}.npz')):
        cell_proba, y_true, pids = load_ensemble_proba(ensemble_dir, tag)
        le = load_label_encoder(ensemble_dir, tag, source='ensemble')
    elif os.path.exists(os.path.join(config_dir,
                                     f'val_cell_proba_{tag}.npz')):
        cell_proba, y_true, pids = load_v1_proba(config_dir, tag)
        le = load_label_encoder(config_dir, tag, source='v1')
    else:
        return

    pat_pids, pat_proba, pat_labels = patient_mean_proba(
        cell_proba, y_true, pids)

    class_names = list(le.classes_)

    # Sort patients by true label, then by max probability
    sort_idx = np.lexsort((pat_proba.max(axis=1), pat_labels))
    pat_proba_sorted = pat_proba[sort_idx]
    pat_labels_sorted = pat_labels[sort_idx]

    fig, ax = plt.subplots(figsize=(8, max(6, len(pat_pids) * 0.08)))
    sns.heatmap(pat_proba_sorted, cmap='YlOrRd',
                xticklabels=class_names,
                yticklabels=False, ax=ax)
    ax.set_xlabel('Predicted Class Probability')
    ax.set_ylabel('Patients (sorted by true label)')
    ax.set_title(f'Patient Softmax Heatmap — {tag}')

    # Add true label color bar on the left
    for i, label in enumerate(pat_labels_sorted):
        color = SUBTYPE_COLORS.get(class_names[label], '#888')
        ax.plot(-0.5, i + 0.5, 's', color=color, markersize=2,
                transform=ax.transData, clip_on=False)

    _save_fig(f'patient_softmax_heatmap_{tag}.png', fig_outdir)
    plt.close()


# =============================================================================
# MAIN
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description='07 — Assemble publication figure panels')
    parser.add_argument('--results-dir', type=str, required=True)
    args = parser.parse_args()

    fig_outdir = os.path.join(args.results_dir, 'figures')
    _ensure_dir(fig_outdir)

    # Master comparison table
    print("\n  Building master comparison table...")
    build_master_comparison(args.results_dir, fig_outdir)

    # noCT vs withCT
    print("\n  Plotting noCT vs withCT comparison...")
    plot_noct_vs_withct(args.results_dir, fig_outdir)

    # Patient softmax heatmaps
    for target in ['SLE5', 'Group2']:
        for ct_tag in ['noCT', 'withCT']:
            tag = f'{target}_{ct_tag}'
            if os.path.isdir(os.path.join(args.results_dir, tag)):
                print(f"\n  Plotting patient heatmap for {tag}...")
                plot_patient_softmax_heatmap(
                    args.results_dir, tag, target, fig_outdir)

    print(f"\n{'='*70}")
    print("07 — PAPER FIGURES COMPLETE")
    print(f"{'='*70}")
    print(f"Figures saved to: {fig_outdir}")


if __name__ == '__main__':
    main()
