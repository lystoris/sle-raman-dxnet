#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
06 — Biological Interpretation from Attention Maps
====================================================
Post-hoc analysis of cell-type contributions and discriminative
spectral signatures from saved attention maps.

Usage:
  python 06_bio_interpretation.py --results-dir Results_Paper_20260418
"""

import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sle_dxnet_core import (
    CONFIG, _ensure_dir, _save_fig, _save_df, _resolve_dataframe,
    RAMAN_START, RAMAN_STEP, RAMAN_BANDS,
    SUBTYPE_COLORS, CELLTYPE_COLORS,
)
import joblib


# =============================================================================
# A. CELL-TYPE CONTRIBUTION ANALYSIS
# =============================================================================
def celltype_attention_analysis(attn_npz_path, data_csv_path,
                                le_group, hp, outdir, tag):
    """Which cell types does the model attend to most, per subtype?

    Groups total window attention by PBMCNet-predicted cell type
    and disease subtype.
    """
    data = np.load(attn_npz_path, allow_pickle=True)

    # Use mean_win_attn if ensemble, window_attn if v1
    if 'mean_win_attn' in data:
        win_attn = data['mean_win_attn']
    else:
        win_attn = data['window_attn']
    y_true = data['y_true']
    pids = data['pids']

    # Load original data for cell type info
    df = _resolve_dataframe(data_csv_path)
    # Get validation cells in same order
    df_val = df[df['Cohort'] == 'Validation'].reset_index(drop=True)

    # Align: if SLE5, filter HC
    classes = list(le_group.classes_)
    if 'HC' not in classes:
        df_val = df_val[df_val['Group1'] != 'HC'].reset_index(drop=True)

    if len(df_val) != len(y_true):
        print(f"  [WARN] Cell count mismatch: data={len(df_val)} vs "
              f"attn={len(y_true)}. Skipping celltype analysis.")
        return

    celltypes = df_val['CellType'].values

    # Total attention per cell = sum across windows
    total_attn = win_attn.sum(axis=1)  # (n_cells,)

    # Build dataframe
    rows = []
    for i in range(len(y_true)):
        rows.append({
            'class': classes[y_true[i]],
            'cell_type': celltypes[i],
            'total_attention': total_attn[i],
            'pid': pids[i],
        })
    df_attn = pd.DataFrame(rows)

    # Mean attention by (class, cell_type)
    pivot = df_attn.groupby(['class', 'cell_type'])['total_attention'] \
                   .mean().unstack(fill_value=0)

    # Normalize within each class (row-normalize)
    pivot_norm = pivot.div(pivot.sum(axis=1), axis=0)

    # Heatmap
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(pivot_norm, annot=True, fmt='.3f', cmap='YlOrRd',
                linewidths=0.5, ax=ax)
    ax.set_title(f'Cell-Type Attention Contribution (row-normalized) — {tag}')
    ax.set_ylabel('Disease Subtype')
    ax.set_xlabel('Cell Type')
    _save_fig(f'celltype_attention_heatmap_{tag}.png', outdir)
    plt.close()

    # Bar chart: mean total attention by cell type, per subtype
    fig, axes = plt.subplots(1, len(classes),
                             figsize=(3.5 * len(classes), 4),
                             sharey=True)
    if len(classes) == 1:
        axes = [axes]
    for idx, cls in enumerate(classes):
        cls_data = df_attn[df_attn['class'] == cls]
        ct_means = cls_data.groupby('cell_type')['total_attention'].mean()
        ct_stds = cls_data.groupby('cell_type')['total_attention'].std()
        colors = [CELLTYPE_COLORS.get(ct, '#888') for ct in ct_means.index]
        axes[idx].bar(ct_means.index, ct_means.values, yerr=ct_stds.values,
                      color=colors, capsize=3, edgecolor='black', linewidth=0.5)
        axes[idx].set_title(cls, fontsize=10)
        axes[idx].tick_params(axis='x', rotation=45)
    axes[0].set_ylabel('Mean total attention')
    fig.suptitle(f'Cell-Type Attention by Subtype — {tag}', fontsize=12)
    _save_fig(f'celltype_attention_bars_{tag}.png', outdir)
    plt.close()

    # Save stats
    _save_df(df_attn.groupby(['class', 'cell_type'])['total_attention']
             .agg(['mean', 'std', 'count']).reset_index(),
             f'celltype_attention_stats_{tag}.csv', outdir)

    print(f"  Cell-type attention analysis complete for {tag}")


# =============================================================================
# B. DISCRIMINATIVE SPECTRAL SIGNATURE
# =============================================================================
def spectral_biomarker_analysis(attn_npz_path, hp, le_group,
                                outdir, tag, std_attn=None):
    """Which Raman bands are most discriminative per subtype?

    Computes fine-grained spectral importance per class and
    differential importance (subtype vs others).
    """
    data = np.load(attn_npz_path, allow_pickle=True)

    if 'mean_win_attn' in data:
        win_attn = data['mean_win_attn']
        wn_attn = data['mean_wn_attn']
    else:
        win_attn = data['window_attn']
        wn_attn = data['wn_attn']
    y_true = data['y_true']

    classes = list(le_group.classes_)
    w_len, dw = hp['w_len'], hp['dw']
    n_windows = win_attn.shape[1]
    n_total = (n_windows - 1) * dw + w_len
    wavenumbers = RAMAN_START + np.arange(n_total) * RAMAN_STEP

    # Compute full-spectrum importance per class
    importance_by_class = {}
    for ci, cls in enumerate(classes):
        mask = y_true == ci
        if not mask.any():
            continue
        wa_mean = win_attn[mask].mean(axis=0)
        wn_mean = wn_attn[mask].mean(axis=0)

        imp = np.zeros(n_total)
        counts = np.zeros(n_total)
        for wi in range(n_windows):
            start = wi * dw
            imp[start:start + w_len] += wa_mean[wi] * wn_mean[wi]
            counts[start:start + w_len] += 1
        counts[counts == 0] = 1
        imp /= counts
        importance_by_class[cls] = imp

    # Line plot: per-subtype spectral importance
    sle_classes = [c for c in classes if c != 'HC']
    n_show = min(len(sle_classes), 5)

    fig, axes = plt.subplots(n_show, 1,
                             figsize=(14, 2.5 * n_show),
                             sharex=True)
    if n_show == 1:
        axes = [axes]

    for ax_idx, cls in enumerate(sle_classes[:n_show]):
        ax = axes[ax_idx]
        imp = importance_by_class[cls]
        color = SUBTYPE_COLORS.get(cls, 'C0')
        ax.fill_between(wavenumbers, imp, alpha=0.3, color=color)
        ax.plot(wavenumbers, imp, lw=1.0, color=color, label=cls)
        ax.set_ylabel(cls, fontsize=9)
        ax.set_xlim(wavenumbers[0], wavenumbers[-1])
        ax.legend(loc='upper right', fontsize=8)

        # Annotate known Raman bands
        ymax = imp.max()
        for band_wn, label in RAMAN_BANDS.items():
            if wavenumbers[0] <= band_wn <= wavenumbers[-1]:
                ax.axvline(band_wn, color='gray', ls='--', lw=0.5, alpha=0.6)
                ax.text(band_wn, ymax * 0.92, label,
                        fontsize=6, ha='center', va='top', rotation=90)

    axes[-1].set_xlabel('Wavenumber (cm-1)')
    fig.suptitle(f'Discriminative Spectral Signatures — {tag}', fontsize=12)
    _save_fig(f'spectral_biomarkers_{tag}.png', outdir)
    plt.close()

    # Differential heatmap: each subtype vs mean of others
    if len(sle_classes) > 1:
        mean_all = np.mean([importance_by_class[c] for c in sle_classes
                           if c in importance_by_class], axis=0)
        diff_mat = []
        for cls in sle_classes:
            if cls in importance_by_class:
                diff = importance_by_class[cls] - mean_all
                diff_mat.append(diff)

        # Bin wavenumbers for heatmap readability
        bin_size = 20  # ~70 cm-1 per bin
        n_bins = n_total // bin_size
        diff_binned = np.zeros((len(sle_classes), n_bins))
        wn_bin_labels = []
        for b in range(n_bins):
            start = b * bin_size
            end = min(start + bin_size, n_total)
            for ci in range(len(sle_classes)):
                diff_binned[ci, b] = diff_mat[ci][start:end].mean()
            wn_bin_labels.append(f'{int(wavenumbers[start])}')

        fig, ax = plt.subplots(figsize=(16, 4))
        sns.heatmap(diff_binned, cmap='RdBu_r', center=0,
                    yticklabels=sle_classes[:len(diff_mat)],
                    xticklabels=wn_bin_labels, ax=ax)
        ax.set_xlabel('Wavenumber (cm-1)')
        ax.set_ylabel('Subtype')
        ax.set_title(f'Differential Spectral Importance (subtype - mean) — {tag}')
        # Show every 5th label
        for label in ax.get_xticklabels():
            idx = wn_bin_labels.index(label.get_text()) if label.get_text() in wn_bin_labels else -1
            if idx % 5 != 0:
                label.set_visible(False)
        _save_fig(f'differential_spectral_heatmap_{tag}.png', outdir)
        plt.close()

    # Save top discriminative regions per subtype
    rows = []
    for cls in sle_classes:
        if cls not in importance_by_class:
            continue
        imp = importance_by_class[cls]
        top_idx = np.argsort(imp)[-10:][::-1]
        for rank, idx in enumerate(top_idx, 1):
            rows.append({
                'subtype': cls,
                'rank': rank,
                'wavenumber_cm1': float(wavenumbers[idx]),
                'importance': float(imp[idx]),
            })
    _save_df(pd.DataFrame(rows),
             f'top_spectral_regions_{tag}.csv', outdir)

    print(f"  Spectral biomarker analysis complete for {tag}")


# =============================================================================
# MAIN
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description='06 — Biological interpretation from attention maps')
    parser.add_argument('--results-dir', type=str, required=True)
    parser.add_argument('--config', type=str, default=None,
                        help='Single config (e.g., SLE5_withCT)')
    args = parser.parse_args()

    bio_outdir = os.path.join(args.results_dir, 'biology')
    _ensure_dir(bio_outdir)

    configs_to_analyze = []
    if args.config:
        configs_to_analyze = [args.config]
    else:
        for target in ['Group1', 'SLE5', 'Group2']:
            for ct_tag in ['noCT', 'withCT']:
                tag = f'{target}_{ct_tag}'
                if os.path.isdir(os.path.join(args.results_dir, tag)):
                    configs_to_analyze.append(tag)

    for tag in configs_to_analyze:
        print(f"\n{'='*50}")
        print(f"  Biology: {tag}")
        print(f"{'='*50}")

        config_dir = os.path.join(args.results_dir, tag)
        ensemble_dir = os.path.join(config_dir, 'ensemble')

        # Find attention npz (prefer ensemble)
        attn_path = None
        le = None
        hp = None
        if os.path.exists(os.path.join(ensemble_dir,
                                       f'ensemble_attention_{tag}.npz')):
            attn_path = os.path.join(ensemble_dir,
                                     f'ensemble_attention_{tag}.npz')
            le = joblib.load(os.path.join(ensemble_dir,
                                          f'ensemble_le_{tag}.joblib'))
            hp = joblib.load(os.path.join(ensemble_dir,
                                          f'ensemble_hp_{tag}.joblib'))
        elif os.path.exists(os.path.join(config_dir,
                                         f'attention_maps_{tag}.npz')):
            attn_path = os.path.join(config_dir,
                                     f'attention_maps_{tag}.npz')
            le = joblib.load(os.path.join(config_dir,
                                          f'label_encoder_{tag}.joblib'))
            hp = joblib.load(os.path.join(config_dir,
                                          f'best_hp_{tag}.joblib'))

        if attn_path is None:
            print(f"  [SKIP] No attention maps found for {tag}")
            continue

        # Cell-type contribution
        celltype_attention_analysis(
            attn_path, CONFIG['file_path'], le, hp, bio_outdir, tag)

        # Spectral biomarkers
        spectral_biomarker_analysis(
            attn_path, hp, le, bio_outdir, tag)

    print(f"\n{'='*70}")
    print("06 — BIOLOGICAL INTERPRETATION COMPLETE")
    print(f"{'='*70}")
    print(f"Results saved to: {bio_outdir}")


if __name__ == '__main__':
    main()
