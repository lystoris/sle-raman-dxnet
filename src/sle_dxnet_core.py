# -*- coding: utf-8 -*-
"""
SLE-DxNet Core — Standalone Engine for Paper Pipeline
======================================================
Self-contained module with ALL functions needed for training,
evaluation, and analysis.  No external DxNet scripts required.

Supports three classification targets:
  Group1 — Binary HC vs SLE (diagnosis)
  SLE5   — 5-class SLE subtypes only (stratification)
  Group2 — 6-class HC + 5 SLE subtypes (supplementary)

Imported by numbered scripts 01–07.  NOT run directly.
"""

import os, json, gc, random

# Disable XLA auto-jit before TF import to prevent TSL monitoring
# counter overflow on repeated clear_session() calls (TF 2.20 bug).
os.environ['TF_XLA_FLAGS'] = '--tf_xla_auto_jit=0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    confusion_matrix, accuracy_score, balanced_accuracy_score, f1_score,
    classification_report, roc_curve, roc_auc_score,
)
from sklearn.utils import class_weight

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dropout, Dense, BatchNormalization, concatenate, LeakyReLU,
    Multiply, Softmax, Reshape, Lambda
)
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.metrics import CategoricalAccuracy
from tensorflow.keras.utils import to_categorical
from tensorflow.keras import regularizers

import optuna
from optuna.samplers import TPESampler

import joblib
import warnings
warnings.filterwarnings('ignore')

tf.get_logger().setLevel('ERROR')

print(f"TensorFlow: {tf.__version__}")
print(f"Optuna: {optuna.__version__}")

# =============================================================================
# CONFIGURATION
# =============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

CONFIG = {
    # DXNET_DATA overrides the data source (e.g. the figshare directory holding
    # the two single-cell CSVs); defaults to the internal predicted-celltype file.
    'file_path': os.environ.get('DXNET_DATA', os.path.join(
        SCRIPT_DIR, '..', 'PBMCNet', 'Results_PBMCNet_prediction',
        'dataPBMC_celltype_predicted.csv')),
    'cohort_col': 'Cohort',
    'discovery_label': 'Discovery',
    'validation_label': 'Validation',

    # Optuna HPO
    'n_optuna_trials': 50,
    'optuna_inner_splits': 3,
    'optuna_max_epochs': 150,
    'optuna_timeout': None,

    # Final CV evaluation
    'cv_n_splits': 5,
    'cv_n_repeats': 3,
    'cv_max_epochs': 300,
    'bootstrap_iters': 5000,

    'random_state': 42,
    'verbose': 0,
}

DEFAULT_SEEDS = [42, 123, 456, 789, 2024]

RAMAN_START = 350.0
RAMAN_STEP  = 3.5

RAMAN_BANDS = {
    1003: 'Phe',
    1260: 'Amide III',
    1450: r'CH$_2$ bend',
    1655: 'Amide I',
    2850: r'CH$_2$ sym',
    2930: r'CH$_3$',
}

SUBTYPE_COLORS = {
    'Renal':            '#4A7FBA',
    'Hematologic':      '#C94040',
    'Mucocutaneous':    '#E0922A',
    'Neuropsychiatric': '#7A52A0',
    'Cardiopulmonary':  '#3A9E78',
    'HC':               '#909090',
    'SLE':              '#D04040',
}

CELLTYPE_COLORS = {
    'B':  '#7CB4E8',
    'T4': '#88CC99',
    'T8': '#F2B77C',
    'MO': '#B99CE6',
    'NK': '#F29699',
}

# =============================================================================
# IO HELPERS
# =============================================================================
def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def _save_df(df, fname, outdir):
    _ensure_dir(outdir)
    fpath = os.path.join(outdir, fname)
    df.to_csv(fpath, index=False)
    print(f"[saved] {fpath}")

def _save_fig(fname, outdir, dpi=300):
    _ensure_dir(outdir)
    fpath = os.path.join(outdir, fname)
    plt.tight_layout()
    plt.savefig(fpath, dpi=dpi, bbox_inches='tight')
    print(f"[saved] {fpath}")


# =============================================================================
# DATA
# =============================================================================
def segment_spectrum_batch(spectra, w=60, dw=10):
    """Overlapping spectral windows (inclusive end)."""
    return [spectra[:, i:i + w]
            for i in range(0, spectra.shape[1] - w + 1, dw)]


def load_public_data(disc_csv, val_csv):
    """Assemble the internal-contract DataFrame from the two figshare CSVs.

    Public files carry columns: PatientID, Group1, Group2, CellType, <spectra>.
    Internal pipeline expects: Cohort, Batch, RamanID (+ Group1/Group2/CellType).
    """
    frames = []
    for path, cohort in [(disc_csv, CONFIG['discovery_label']),
                         (val_csv,  CONFIG['validation_label'])]:
        d = pd.read_csv(path)
        d = d.rename(columns={'PatientID': 'RamanID'})
        d['Cohort'] = cohort
        if 'Batch' not in d.columns:
            d['Batch'] = 'NA'
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def _resolve_dataframe(file_path):
    """Return the raw merged DataFrame from any accepted data source.

    file_path may be:
      - a path to the internal merged predicted-celltype CSV, or
      - a directory holding the two figshare CSVs
        (SLE_Raman_singlecell_Discovery.csv / _Validation.csv), or
      - a (discovery_csv, validation_csv) tuple.
    """
    if isinstance(file_path, (tuple, list)):
        return load_public_data(file_path[0], file_path[1])
    if os.path.isdir(file_path):
        return load_public_data(
            os.path.join(file_path, 'SLE_Raman_singlecell_Discovery.csv'),
            os.path.join(file_path, 'SLE_Raman_singlecell_Validation.csv'))
    return pd.read_csv(file_path)


def load_data(file_path, target_col):
    """Load CSV -> Discovery / Validation DataFrames + encoders.

    Supports target_col = 'Group1', 'Group2', or 'SLE5'.
    SLE5 filters out HC rows and uses Group2 as the 5-class target.
    file_path accepts any source understood by _resolve_dataframe.
    """
    df = _resolve_dataframe(file_path)

    # SLE5: exclude HC, use Group2 as target (5 SLE subtypes only)
    if target_col == 'SLE5':
        df = df[df['Group1'] != 'HC'].reset_index(drop=True)
        actual_target = 'Group2'
    else:
        actual_target = target_col

    for col in ['Cell', 'Filename']:
        if col in df.columns:
            df = df.drop(columns=[col])

    metadata_cols = {'Batch', 'CellType', 'Cohort',
                     'Group1', 'Group2', 'RamanID',
                     'Group_enc', 'CT_enc'}
    raman_cols = [c for c in df.columns if c not in metadata_cols]

    le_group = LabelEncoder()
    df['Group_enc'] = le_group.fit_transform(df[actual_target])

    le_cell = LabelEncoder()
    df['CT_enc'] = le_cell.fit_transform(df['CellType'])

    cc = CONFIG['cohort_col']
    df_disc = df[df[cc] == CONFIG['discovery_label']].reset_index(drop=True)
    df_val  = df[df[cc] == CONFIG['validation_label']].reset_index(drop=True)

    print(f"Target: {target_col} -> {actual_target} - {list(le_group.classes_)}")
    print(f"Discovery: {df_disc['RamanID'].nunique()} patients, "
          f"{len(df_disc)} cells")
    print(f"Validation: {df_val['RamanID'].nunique()} patients, "
          f"{len(df_val)} cells")

    return df_disc, df_val, raman_cols, le_group, le_cell


# =============================================================================
# MODEL ARCHITECTURE
# =============================================================================
class _EntropyReg(tf.keras.layers.Layer):
    """Pass-through layer that adds attention entropy regularization loss."""
    def __init__(self, weight=0.0, **kwargs):
        super().__init__(**kwargs)
        self.weight = weight

    def call(self, attn_weights):
        if self.weight > 0:
            import keras.ops as kops
            flat = kops.squeeze(attn_weights, axis=-1)
            entropy = -kops.sum(flat * kops.log(flat + 1e-8), axis=-1)
            self.add_loss(-self.weight * kops.mean(entropy))
        return attn_weights


def build_dxnet(hp, n_windows, n_classes, n_celltypes, include_ct):
    """Build Attention-Gated SLE-DxNet from hyperparameter dict."""
    attn_dim = hp.get('attn_dim', 64)
    ent_lambda = hp.get('attn_entropy_lambda', 0.0)

    inps, feats = [], []
    for i in range(n_windows):
        inp = Input(shape=(hp['w_len'],), name=f'win_{i}')
        inps.append(inp)
        wn_attn = Dense(hp['w_len'], activation='softmax',
                        name=f'wn_attn_{i}')(inp)
        inp_gated = Multiply()([inp, wn_attn])
        x = Dense(hp['window_units'])(inp_gated)
        x = BatchNormalization()(x)
        x = LeakyReLU()(x)
        feats.append(x)

    feats_3d = [Reshape((1, hp['window_units']))(f) for f in feats]
    stacked = concatenate(feats_3d, axis=1)

    V = Dense(attn_dim, activation='tanh', name='attn_V')(stacked)
    U = Dense(attn_dim, activation='sigmoid', name='attn_U')(stacked)
    VU = Multiply()([V, U])
    attn_scores = Dense(1, name='attn_score')(VU)
    win_attn = Softmax(axis=1, name='window_attn')(attn_scores)
    win_attn = _EntropyReg(weight=ent_lambda, name='entropy_reg')(win_attn)

    import keras.ops as kops
    context = Lambda(lambda args: kops.sum(args[0] * args[1], axis=1),
                     name='attn_context')([stacked, win_attn])

    if include_ct:
        ct_in = Input(shape=(n_celltypes,), name='celltype_input')
        inps.append(ct_in)
        context = concatenate([context, ct_in])

    comb = Dropout(hp['drop_concat'])(context)
    x = Dense(hp['fc1'], kernel_regularizer=regularizers.l2(hp['l2']))(comb)
    x = BatchNormalization()(x); x = LeakyReLU()(x)
    x = Dropout(hp['drop_fc1'])(x)
    x = Dense(hp['fc2'], kernel_regularizer=regularizers.l2(hp['l2']))(x)
    x = BatchNormalization()(x); x = LeakyReLU()(x)
    x = Dropout(hp['drop_fc2'])(x)
    out = Dense(n_classes, activation='softmax')(x)

    model = Model(inputs=inps, outputs=out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=hp['lr']),
        loss='categorical_crossentropy',
        metrics=[CategoricalAccuracy()]
    )
    return model


def predict_dxnet(model, windows, ct=None, extract_attention=False,
                  return_proba=False):
    """Predict class labels; optionally extract attention maps & probabilities.

    Returns (backward-compatible when return_proba=False):
        Without attention: y_pred
        With attention: (y_pred, attn_dict)
    When return_proba=True:
        Without attention: (proba, y_pred)
        With attention: (proba, y_pred, attn_dict)
    """
    inputs = windows + [ct] if ct is not None else windows

    if not extract_attention:
        proba = model.predict(inputs, verbose=0)
        y_pred = np.argmax(proba, axis=1)
        return (proba, y_pred) if return_proba else y_pred

    wn_names = sorted(
        [l.name for l in model.layers if l.name.startswith('wn_attn_')])
    win_layer = model.get_layer('window_attn')

    extra_outputs = [model.get_layer(n).output for n in wn_names]
    extra_outputs.append(win_layer.output)

    extract_model = Model(inputs=model.inputs,
                          outputs=[model.output] + extra_outputs)
    results = extract_model.predict(inputs, verbose=0)

    proba = results[0]
    wn_attns = np.stack(results[1:-1], axis=1)
    win_attn = results[-1].squeeze(-1)

    y_pred = np.argmax(proba, axis=1)
    attn_dict = {'window_attn': win_attn, 'wn_attn': wn_attns}
    if return_proba:
        return proba, y_pred, attn_dict
    return y_pred, attn_dict


# =============================================================================
# HELPERS
# =============================================================================
def majority_vote(y_pred, y_true, pids):
    """Patient-level majority-vote predictions."""
    dfp = pd.DataFrame({'pid': pids, 'y_pred': y_pred, 'y_true': y_true})
    agg = dfp.groupby('pid').agg({
        'y_pred': lambda s: s.mode().iloc[0],
        'y_true': 'first'
    })
    return agg.index.values, agg['y_pred'].values, agg['y_true'].values


def patient_soft_vote(soft_probas, y_true, pids):
    """Patient-level prediction from mean softmax (soft vote)."""
    dfp = pd.DataFrame({'pid': pids, 'y_true': y_true})
    pid_u = dfp['pid'].unique()
    y_pred_p, y_true_p = [], []
    for pid in pid_u:
        mask = pids == pid
        mean_prob = soft_probas[mask].mean(axis=0)
        y_pred_p.append(int(np.argmax(mean_prob)))
        y_true_p.append(int(y_true[mask][0]))
    return pid_u, np.array(y_pred_p), np.array(y_true_p)


def patient_mean_proba(cell_probs, y_true, pids):
    """Mean softmax across cells per patient.  Returns continuous probs for ROC."""
    dfp = pd.DataFrame({'pid': pids, 'y_true': y_true})
    pid_u = dfp['pid'].unique()
    proba_list, label_list = [], []
    for pid in pid_u:
        mask = pids == pid
        proba_list.append(cell_probs[mask].mean(axis=0))
        label_list.append(int(y_true[mask][0]))
    return pid_u, np.array(proba_list), np.array(label_list)


def bootstrap_ci(values, iters=5000, alpha=0.05, seed=42):
    rs = np.random.RandomState(seed)
    vals = np.array(values)
    if len(vals) == 0:
        return np.nan, np.nan, np.nan
    boots = [np.mean(rs.choice(vals, size=len(vals), replace=True))
             for _ in range(iters)]
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(np.mean(vals)), float(lo), float(hi)


def _patient_label_map(y, pids):
    df = pd.DataFrame({'pid': pids, 'y': y})
    return df.groupby('pid')['y'].first().to_dict()


def set_all_seeds(seed):
    """Deterministic seeding for Python, NumPy, TensorFlow."""
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# =============================================================================
# PHASE 0 — OPTUNA HPO
# =============================================================================
def _train_one_fold(hp, X_tr, y_tr, X_va, y_va, ct_tr, ct_va,
                    n_classes, n_celltypes, include_ct, max_epochs,
                    batch_size, use_lr_plateau=True,
                    collect_attention=False):
    """Train one fold; return (yhat, scaler, best_epoch, fold_mean_attn)."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)

    Xtr_w = segment_spectrum_batch(X_tr_s, hp['w_len'], hp['dw'])
    Xva_w = segment_spectrum_batch(X_va_s, hp['w_len'], hp['dw'])
    n_windows = len(Xtr_w)

    cw = class_weight.compute_class_weight(
        class_weight='balanced', classes=np.unique(y_tr), y=y_tr)
    cw_dict = dict(enumerate(cw))

    model = build_dxnet(hp, n_windows, n_classes, n_celltypes, include_ct)

    tr_in = Xtr_w + ([ct_tr] if include_ct and ct_tr is not None else [])
    va_in = Xva_w + ([ct_va] if include_ct and ct_va is not None else [])

    cbs = [EarlyStopping(monitor='val_loss', patience=15,
                         restore_best_weights=True, verbose=0)]
    if use_lr_plateau:
        cbs.append(ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                                     patience=7, min_lr=1e-6, verbose=0))

    history = model.fit(
        tr_in, to_categorical(y_tr, n_classes),
        validation_data=(va_in, to_categorical(y_va, n_classes)),
        epochs=max_epochs,
        batch_size=batch_size,
        callbacks=cbs,
        class_weight=cw_dict,
        verbose=0
    )

    best_epoch = int(np.argmin(history.history['val_loss'])) + 1

    fold_mean_attn = None
    ct_va_arg = ct_va if include_ct else None
    if collect_attention:
        yhat, attn_dict = predict_dxnet(
            model, Xva_w, ct=ct_va_arg, extract_attention=True)
        fold_mean_attn = attn_dict['window_attn'].mean(axis=0)
    else:
        yhat = predict_dxnet(model, Xva_w, ct=ct_va_arg)

    del model
    tf.keras.backend.clear_session()
    gc.collect()
    return yhat, scaler, best_epoch, fold_mean_attn


def _optuna_objective(trial, X, y, ct, pids,
                      n_classes, n_celltypes, include_ct):
    hp = {
        'w_len':        trial.suggest_categorical('w_len', [40, 60, 80]),
        'dw':           trial.suggest_categorical('dw', [5, 10, 15]),
        'window_units': trial.suggest_int('window_units', 8, 40, step=4),
        'fc1':          trial.suggest_categorical('fc1', [256, 384, 512, 640]),
        'fc2':          trial.suggest_categorical('fc2', [128, 192, 256, 320]),
        'drop_concat':  trial.suggest_float('drop_concat', 0.25, 0.60),
        'drop_fc1':     trial.suggest_float('drop_fc1', 0.15, 0.50),
        'drop_fc2':     trial.suggest_float('drop_fc2', 0.05, 0.30),
        'l2':           trial.suggest_float('l2', 1e-4, 1e-2, log=True),
        'lr':           trial.suggest_float('lr', 5e-5, 5e-3, log=True),
        'batch_size':   trial.suggest_categorical('batch_size', [128, 256, 512]),
        'attn_dim':             trial.suggest_categorical('attn_dim', [32, 64, 128]),
        'attn_entropy_lambda':  trial.suggest_float('attn_entropy_lambda', 0.0, 0.1),
    }
    if hp['fc2'] >= hp['fc1']:
        raise optuna.TrialPruned()

    p2l = _patient_label_map(y, pids)
    y_strat = np.array([p2l[p] for p in pids])

    sgkf = StratifiedGroupKFold(
        n_splits=CONFIG['optuna_inner_splits'],
        shuffle=True, random_state=CONFIG['random_state'])

    scores = []
    for tr_idx, va_idx in sgkf.split(X, y_strat, pids):
        yhat, _, _, _ = _train_one_fold(
            hp, X[tr_idx], y[tr_idx], X[va_idx], y[va_idx],
            ct[tr_idx] if ct is not None else None,
            ct[va_idx] if ct is not None else None,
            n_classes, n_celltypes, include_ct,
            max_epochs=CONFIG['optuna_max_epochs'],
            batch_size=hp['batch_size'],
            use_lr_plateau=False)
        _, yhat_p, ytrue_p = majority_vote(yhat, y[va_idx], pids[va_idx])
        scores.append(balanced_accuracy_score(ytrue_p, yhat_p))

    gc.collect()
    return np.mean(scores)


def run_hpo(X, y, ct, pids, n_classes, n_celltypes, include_ct, outdir, tag):
    """Run Optuna -> return best HP dict."""
    print(f"\n{'='*70}")
    print(f"PHASE 0: Optuna HPO — {tag}")
    print(f"  {CONFIG['n_optuna_trials']} trials, "
          f"{CONFIG['optuna_inner_splits']}-fold inner CV")
    print(f"{'='*70}")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction='maximize',
        sampler=TPESampler(seed=CONFIG['random_state']),
        study_name=f'DxNet_{tag}')

    study.optimize(
        lambda trial: _optuna_objective(
            trial, X, y, ct, pids,
            n_classes, n_celltypes, include_ct),
        n_trials=CONFIG['n_optuna_trials'],
        timeout=CONFIG['optuna_timeout'],
        show_progress_bar=True)

    best = study.best_trial
    print(f"\nBest trial #{best.number}: "
          f"patient bal_acc = {best.value:.4f}")
    print(f"Params: {json.dumps(best.params, indent=2)}")

    _ensure_dir(outdir)
    _save_df(study.trials_dataframe(), f'optuna_trials_{tag}.csv', outdir)
    bp = best.params.copy()
    bp['best_value'] = best.value
    bp['best_trial'] = best.number
    with open(os.path.join(outdir, f'best_params_{tag}.json'), 'w') as f:
        json.dump(bp, f, indent=2)
    print(f"[saved] best_params_{tag}.json")

    return best.params


# =============================================================================
# PHASE 1 — REPEATED CV
# =============================================================================
def run_cv(hp, X, y, ct, pids, n_classes, n_celltypes, include_ct,
           le_group, outdir, tag):
    """Full repeated grouped CV -> bootstrap CIs + median best epoch."""
    n_splits = CONFIG['cv_n_splits']
    n_reps   = CONFIG['cv_n_repeats']
    print(f"\n{'='*70}")
    print(f"PHASE 1: CV Evaluation — {tag}")
    print(f"  {n_splits}-fold x {n_reps}-repeat")
    print(f"{'='*70}")

    p2l = _patient_label_map(y, pids)
    y_strat = np.array([p2l[p] for p in pids])

    fold_metrics = defaultdict(list)
    best_epochs = []
    fold_mean_attns = []
    oof = {'y_true': [], 'y_pred': [], 'pid': []}

    seeds = [CONFIG['random_state'] + r for r in range(n_reps)]
    fc = 0

    for rep, seed in enumerate(seeds, start=1):
        sgkf = StratifiedGroupKFold(n_splits=n_splits,
                                    shuffle=True, random_state=seed)
        for tr_idx, va_idx in sgkf.split(X, y_strat, pids):
            fc += 1
            yhat, _, best_ep, fold_attn = _train_one_fold(
                hp, X[tr_idx], y[tr_idx], X[va_idx], y[va_idx],
                ct[tr_idx] if ct is not None else None,
                ct[va_idx] if ct is not None else None,
                n_classes, n_celltypes, include_ct,
                max_epochs=CONFIG['cv_max_epochs'],
                batch_size=hp['batch_size'],
                collect_attention=True)
            if fold_attn is not None:
                fold_mean_attns.append(fold_attn)

            best_epochs.append(best_ep)
            y_va = y[va_idx]
            pid_va = pids[va_idx]

            oof['y_true'].append(y_va)
            oof['y_pred'].append(yhat)
            oof['pid'].append(pid_va)

            fold_metrics[('cell', 'accuracy')].append(
                accuracy_score(y_va, yhat))
            fold_metrics[('cell', 'balanced_accuracy')].append(
                balanced_accuracy_score(y_va, yhat))
            fold_metrics[('cell', 'macro_f1')].append(
                f1_score(y_va, yhat, average='macro'))

            _, yp, ytp = majority_vote(yhat, y_va, pid_va)
            fold_metrics[('patient', 'accuracy')].append(
                accuracy_score(ytp, yp))
            fold_metrics[('patient', 'balanced_accuracy')].append(
                balanced_accuracy_score(ytp, yp))
            fold_metrics[('patient', 'macro_f1')].append(
                f1_score(ytp, yp, average='macro'))

            pat_bal = fold_metrics[('patient', 'balanced_accuracy')][-1]
            print(f"  [Rep {rep} Fold {fc}] "
                  f"best_ep={best_ep:3d}  pat_bal={pat_bal:.3f}")

    for k in oof:
        oof[k] = np.concatenate(oof[k])

    rows = []
    for level in ['cell', 'patient']:
        for metric in ['accuracy', 'balanced_accuracy', 'macro_f1']:
            vals = fold_metrics[(level, metric)]
            mean, lo, hi = bootstrap_ci(vals, iters=CONFIG['bootstrap_iters'],
                                        seed=CONFIG['random_state'])
            rows.append({'level': level, 'metric': metric,
                         'mean': round(mean, 4),
                         'ci95_lo': round(lo, 4),
                         'ci95_hi': round(hi, 4),
                         'n_folds': len(vals)})
    summary = pd.DataFrame(rows)
    _save_df(summary, f'cv_summary_{tag}.csv', outdir)

    fold_rows = []
    for (level, metric), vals in fold_metrics.items():
        for i, v in enumerate(vals, 1):
            fold_rows.append({'level': level, 'metric': metric,
                              'fold': i, 'value': v})
    _save_df(pd.DataFrame(fold_rows), f'cv_perfold_{tag}.csv', outdir)

    print(f"\n--- CV Summary ({tag}) ---")
    print(summary.to_string(index=False))

    median_ep = int(np.median(best_epochs))
    print(f"\nMedian best epoch: {median_ep} "
          f"(range {min(best_epochs)}-{max(best_epochs)})")

    # OOF patient confusion matrix
    dfp = pd.DataFrame(oof)
    yt_p = dfp.groupby('pid')['y_true'].first()
    yh_p = dfp.groupby('pid')['y_pred'].agg(lambda s: s.mode().iloc[0])
    classes = list(le_group.classes_)
    cm_row = confusion_matrix(yt_p.values, yh_p.values,
                              labels=np.arange(n_classes), normalize='true')
    plt.figure(figsize=(6.6, 5.6))
    sns.heatmap(cm_row * 100, annot=True, fmt='.1f', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title(f'OOF Discovery Patient CM — {tag} (row %)')
    plt.ylabel('True'); plt.xlabel('Predicted')
    _save_fig(f'cm_oof_patient_{tag}.png', outdir)
    plt.close()

    return summary, median_ep, oof, fold_mean_attns


# =============================================================================
# PHASE 2+3 — RETRAIN + VALIDATE
# =============================================================================
def retrain_and_validate(hp, median_epoch,
                         X_disc, y_disc, ct_disc, pid_disc,
                         X_val, y_val, ct_val, pid_val,
                         n_classes, n_celltypes, include_ct,
                         le_group, outdir, tag,
                         fold_mean_attns=None, df_val=None):
    """Retrain on full Discovery (fixed epochs) + evaluate on Validation."""
    print(f"\n{'='*70}")
    print(f"PHASE 2+3: Retrain ({median_epoch} fixed epochs) + "
          f"Validation — {tag}")
    print(f"{'='*70}")

    scaler = StandardScaler()
    X_disc_s = scaler.fit_transform(X_disc)
    X_val_s  = scaler.transform(X_val)

    Xd_w = segment_spectrum_batch(X_disc_s, hp['w_len'], hp['dw'])
    Xv_w = segment_spectrum_batch(X_val_s, hp['w_len'], hp['dw'])
    n_windows = len(Xd_w)

    cw = class_weight.compute_class_weight(
        class_weight='balanced', classes=np.unique(y_disc), y=y_disc)
    cw_dict = dict(enumerate(cw))

    model = build_dxnet(hp, n_windows, n_classes, n_celltypes, include_ct)
    disc_in = Xd_w + ([ct_disc] if include_ct else [])

    cbs = [ReduceLROnPlateau(monitor='loss', factor=0.5,
                             patience=7, min_lr=1e-6, verbose=0)]
    history = model.fit(
        disc_in, to_categorical(y_disc, n_classes),
        epochs=median_epoch,
        batch_size=hp['batch_size'],
        callbacks=cbs,
        class_weight=cw_dict,
        verbose=1)

    # Save artefacts
    _ensure_dir(outdir)
    model.save(os.path.join(outdir, f'final_model_{tag}.keras'))
    joblib.dump(scaler, os.path.join(outdir, f'final_scaler_{tag}.joblib'))
    joblib.dump(le_group, os.path.join(outdir, f'label_encoder_{tag}.joblib'))
    joblib.dump(hp, os.path.join(outdir, f'best_hp_{tag}.joblib'))
    print(f"[saved] final artefacts -> {outdir}")

    # ---- Discovery (train set) evaluation ----
    ct_disc_arg = ct_disc if include_ct else None
    yhat_disc = predict_dxnet(model, Xd_w, ct=ct_disc_arg)
    pid_d_u, yh_d_p, yt_d_p = majority_vote(yhat_disc, y_disc, pid_disc)
    disc_acc_p = accuracy_score(yt_d_p, yh_d_p)
    disc_bal_p = balanced_accuracy_score(yt_d_p, yh_d_p)
    disc_f1_p  = f1_score(yt_d_p, yh_d_p, average='macro')

    print(f"\n  Discovery (train, {len(pid_d_u)} patients):")
    print(f"    Patient — acc={disc_acc_p:.3f}  bal={disc_bal_p:.3f}"
          f"  F1={disc_f1_p:.3f}")

    # ---- Validation (with attention + probability extraction) ----
    ct_arg = ct_val if include_ct else None
    proba_val, yhat_val, attn_dict = predict_dxnet(
        model, Xv_w, ct=ct_arg, extract_attention=True, return_proba=True)

    # Save cell-level probabilities for downstream ROC analysis
    np.savez_compressed(
        os.path.join(outdir, f'val_cell_proba_{tag}.npz'),
        proba=proba_val, y_true=y_val, pids=pid_val)
    print(f"[saved] val_cell_proba_{tag}.npz")

    acc_c  = accuracy_score(y_val, yhat_val)
    bal_c  = balanced_accuracy_score(y_val, yhat_val)
    f1_c   = f1_score(y_val, yhat_val, average='macro')

    pid_u, yh_p, yt_p = majority_vote(yhat_val, y_val, pid_val)
    acc_p  = accuracy_score(yt_p, yh_p)
    bal_p  = balanced_accuracy_score(yt_p, yh_p)
    f1_p   = f1_score(yt_p, yh_p, average='macro')

    metrics = {
        'tag': tag,
        'disc_pat_accuracy': disc_acc_p, 'disc_pat_bal_acc': disc_bal_p,
        'disc_pat_macro_f1': disc_f1_p,
        'cell_accuracy': acc_c, 'cell_bal_acc': bal_c, 'cell_macro_f1': f1_c,
        'pat_accuracy': acc_p, 'pat_bal_acc': bal_p, 'pat_macro_f1': f1_p,
        'n_cells': len(y_val), 'n_patients': len(pid_u),
        'fixed_epochs': median_epoch,
    }

    print(f"\n  Validation ({tag}):")
    print(f"    Cell    — acc={acc_c:.3f}  bal={bal_c:.3f}  F1={f1_c:.3f}")
    print(f"    Patient — acc={acc_p:.3f}  bal={bal_p:.3f}  F1={f1_p:.3f}")
    print(f"\n  Train->Val gap: bal_acc {disc_bal_p:.3f} -> {bal_p:.3f} "
          f"(D={disc_bal_p - bal_p:+.3f})")

    # ---- Confusion matrices & reports ----
    classes = list(le_group.classes_)

    cm_disc = confusion_matrix(yt_d_p, yh_d_p, labels=np.arange(n_classes),
                               normalize='true')
    plt.figure(figsize=(6.6, 5.6))
    sns.heatmap(cm_disc * 100, annot=True, fmt='.1f', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title(f'Discovery (train) Patient CM — {tag} (row %)')
    plt.ylabel('True'); plt.xlabel('Predicted')
    _save_fig(f'cm_disc_patient_{tag}.png', outdir)
    plt.close()

    disc_report = classification_report(
        yt_d_p, yh_d_p, target_names=classes,
        labels=np.arange(n_classes), output_dict=True)
    _save_df(pd.DataFrame(disc_report).T.reset_index().rename(
        columns={'index': 'class'}),
        f'classif_report_disc_{tag}.csv', outdir)

    cm = confusion_matrix(yt_p, yh_p, labels=np.arange(n_classes))
    cm_row = confusion_matrix(yt_p, yh_p, labels=np.arange(n_classes),
                              normalize='true')
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))
    sns.heatmap(cm.astype(int), annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes, ax=axes[0])
    axes[0].set_title(f'Validation Patient CM — {tag} (counts)')
    axes[0].set_ylabel('True'); axes[0].set_xlabel('Predicted')
    sns.heatmap(cm_row * 100, annot=True, fmt='.1f', cmap='Blues',
                xticklabels=classes, yticklabels=classes, ax=axes[1])
    axes[1].set_title(f'Validation Patient CM — {tag} (row %)')
    axes[1].set_ylabel('True'); axes[1].set_xlabel('Predicted')
    _save_fig(f'cm_val_patient_{tag}.png', outdir)
    plt.close()

    report = classification_report(yt_p, yh_p, target_names=classes,
                                   labels=np.arange(n_classes),
                                   output_dict=True)
    _save_df(pd.DataFrame(report).T.reset_index().rename(
        columns={'index': 'class'}),
        f'classif_report_val_{tag}.csv', outdir)

    # Training curve
    plt.figure(figsize=(7, 4))
    plt.plot(history.history['loss'], label='Train loss')
    plt.xlabel('Epoch'); plt.ylabel('Loss')
    plt.title(f'Final Training — {tag} ({median_epoch} epochs, no ES)')
    plt.legend()
    _save_fig(f'training_curve_final_{tag}.png', outdir)
    plt.close()

    # ---- Attention analysis ----
    win_attn = attn_dict['window_attn']
    wn_attn  = attn_dict['wn_attn']

    np.savez_compressed(
        os.path.join(outdir, f'attention_maps_{tag}.npz'),
        window_attn=win_attn, wn_attn=wn_attn,
        y_true=y_val, y_pred=yhat_val, pids=pid_val)
    print(f"[saved] attention_maps_{tag}.npz")

    wn_centers = np.array([
        RAMAN_START + (i * hp['dw'] + hp['w_len'] / 2) * RAMAN_STEP
        for i in range(win_attn.shape[1])])

    plot_window_attention_heatmap(
        win_attn, y_val, wn_centers, le_group, outdir, tag)
    plot_spectral_importance(
        win_attn, wn_attn, y_val, hp, le_group, outdir, tag)
    if df_val is not None and 'CellType' in df_val.columns:
        plot_attention_by_celltype(
            win_attn, wn_centers, df_val['CellType'].values, outdir, tag)
    if fold_mean_attns and len(fold_mean_attns) > 1:
        plot_attention_consistency(fold_mean_attns, outdir, tag)

    return metrics, model, scaler


# =============================================================================
# ATTENTION VISUALIZATION (Panels A-D for v1)
# =============================================================================
def plot_window_attention_heatmap(win_attn, y_true, wn_centers,
                                 le_group, outdir, tag):
    """Panel A — mean window attention per class."""
    classes = le_group.classes_
    n_classes = len(classes)
    mat = np.zeros((n_classes, win_attn.shape[1]))
    for ci in range(n_classes):
        mask = y_true == ci
        if mask.any():
            mat[ci] = win_attn[mask].mean(axis=0)

    plt.figure(figsize=(12, 4))
    sns.heatmap(mat, xticklabels=50, yticklabels=classes, cmap='YlOrRd')
    step = max(1, len(wn_centers) // 10)
    ax = plt.gca()
    ax.set_xticks(np.arange(0, len(wn_centers), step))
    ax.set_xticklabels([f'{int(wn_centers[i])}'
                        for i in range(0, len(wn_centers), step)], rotation=45)
    plt.xlabel('Wavenumber center (cm-1)')
    plt.ylabel('Class')
    plt.title(f'Window Attention by Subtype — {tag}')
    _save_fig(f'panel_A_window_attn_{tag}.png', outdir)
    plt.close()


def plot_spectral_importance(win_attn, wn_attn, y_true, hp,
                             le_group, outdir, tag):
    """Panel B — full-spectrum importance (window x wavenumber attention)."""
    classes = le_group.classes_
    n_classes = len(classes)
    w_len, dw = hp['w_len'], hp['dw']
    n_windows = win_attn.shape[1]
    n_total = (n_windows - 1) * dw + w_len

    fig, axes = plt.subplots(min(n_classes, 3), 1,
                             figsize=(14, 3.5 * min(n_classes, 3)),
                             sharex=True)
    if min(n_classes, 3) == 1:
        axes = [axes]

    wavenumbers = RAMAN_START + np.arange(n_total) * RAMAN_STEP
    show_classes = [i for i, c in enumerate(classes) if c != 'HC'][:3]

    for ax_idx, ci in enumerate(show_classes):
        mask = y_true == ci
        if not mask.any():
            continue
        wa_mean = win_attn[mask].mean(axis=0)
        wn_mean = wn_attn[mask].mean(axis=0)

        importance = np.zeros(n_total)
        counts = np.zeros(n_total)
        for wi in range(n_windows):
            start = wi * dw
            importance[start:start + w_len] += wa_mean[wi] * wn_mean[wi]
            counts[start:start + w_len] += 1
        counts[counts == 0] = 1
        importance /= counts

        ax = axes[ax_idx]
        ax.fill_between(wavenumbers, importance, alpha=0.4, color='C0')
        ax.plot(wavenumbers, importance, lw=0.8, color='C0')
        ax.set_ylabel(f'{classes[ci]}')
        ax.set_xlim(wavenumbers[0], wavenumbers[-1])

        ymax = importance.max()
        for band_wn, label in RAMAN_BANDS.items():
            if wavenumbers[0] <= band_wn <= wavenumbers[-1]:
                ax.axvline(band_wn, color='gray', ls='--', lw=0.6, alpha=0.7)
                ax.text(band_wn, ymax * 0.95, label,
                        fontsize=7, ha='center', va='top', rotation=90)

    axes[-1].set_xlabel('Wavenumber (cm-1)')
    fig.suptitle(f'Spectral Importance — {tag}', fontsize=12)
    _save_fig(f'panel_B_spectral_importance_{tag}.png', outdir)
    plt.close()


def plot_attention_by_celltype(win_attn, wn_centers, celltypes, outdir, tag):
    """Panel C — window attention distribution split by cell type."""
    mean_attn = win_attn.mean(axis=0)
    top_k = min(5, len(mean_attn))
    top_idx = np.argsort(mean_attn)[-top_k:]

    rows = []
    for idx in top_idx:
        for ci, ct in enumerate(celltypes):
            rows.append({
                'window': f'{int(wn_centers[idx])} cm-1',
                'cell_type': ct,
                'attention': win_attn[ci, idx]
            })
    dfp = pd.DataFrame(rows)

    plt.figure(figsize=(10, 5))
    sns.violinplot(data=dfp, x='window', y='attention', hue='cell_type',
                   cut=0, inner='quartile', palette='Set2')
    plt.title(f'Window Attention by Cell Type (top {top_k} windows) — {tag}')
    plt.xlabel('Window center'); plt.ylabel('Attention weight')
    plt.legend(title='Cell Type', bbox_to_anchor=(1.02, 1), loc='upper left')
    _save_fig(f'panel_C_attn_by_celltype_{tag}.png', outdir)
    plt.close()


def plot_attention_consistency(fold_mean_attns, outdir, tag):
    """Panel D — pairwise correlation of fold-level mean window attention."""
    mat = np.stack(fold_mean_attns)
    n_folds = mat.shape[0]
    corr = np.corrcoef(mat)

    plt.figure(figsize=(6, 5))
    sns.heatmap(corr, annot=False, cmap='RdYlGn', vmin=0, vmax=1,
                xticklabels=5, yticklabels=5)
    plt.title(f'Attention Consistency Across {n_folds} CV Folds — {tag}')
    plt.xlabel('Fold'); plt.ylabel('Fold')

    mask = ~np.eye(n_folds, dtype=bool)
    mean_r = corr[mask].mean()
    plt.text(0.5, -0.08, f'Mean pairwise r = {mean_r:.3f}',
             transform=plt.gca().transAxes, ha='center', fontsize=10)
    _save_fig(f'panel_D_attn_consistency_{tag}.png', outdir)
    plt.close()
    print(f"  Attention consistency: mean pairwise r = {mean_r:.3f}")


# =============================================================================
# v1 ORCHESTRATOR
# =============================================================================
def run_one_setting(target_col, include_ct, parent_outdir):
    """Full v1 pipeline for one (target, celltype) configuration."""
    ct_tag = 'withCT' if include_ct else 'noCT'
    tag = f'{target_col}_{ct_tag}'
    outdir = os.path.join(parent_outdir, tag)

    print(f"\n{'#'*70}")
    print(f"# {tag}")
    print(f"# -> {outdir}")
    print(f"{'#'*70}")

    df_disc, df_val, raman_cols, le_group, le_cell = load_data(
        CONFIG['file_path'], target_col)

    n_classes   = len(le_group.classes_)
    n_celltypes = len(le_cell.classes_)

    X_disc  = df_disc[raman_cols].values
    y_disc  = df_disc['Group_enc'].values
    ct_disc = (to_categorical(df_disc['CT_enc'].values, n_celltypes)
               if include_ct else None)
    pid_disc = df_disc['RamanID'].values

    X_val  = df_val[raman_cols].values
    y_val  = df_val['Group_enc'].values
    ct_val = (to_categorical(df_val['CT_enc'].values, n_celltypes)
              if include_ct else None)
    pid_val = df_val['RamanID'].values

    best_hp = run_hpo(X_disc, y_disc, ct_disc, pid_disc,
                      n_classes, n_celltypes, include_ct, outdir, tag)

    cv_summary, median_ep, oof, fold_mean_attns = run_cv(
        best_hp, X_disc, y_disc, ct_disc, pid_disc,
        n_classes, n_celltypes, include_ct, le_group, outdir, tag)

    val_metrics, final_model, scaler_obj = retrain_and_validate(
        best_hp, median_ep,
        X_disc, y_disc, ct_disc, pid_disc,
        X_val, y_val, ct_val, pid_val,
        n_classes, n_celltypes, include_ct,
        le_group, outdir, tag,
        fold_mean_attns=fold_mean_attns,
        df_val=df_val)

    return {
        'tag': tag,
        'best_hp': best_hp,
        'cv_summary': cv_summary,
        'median_epoch': median_ep,
        'val_metrics': val_metrics,
        'outdir': outdir,
    }


# =============================================================================
# ENSEMBLE (v3) — TRAIN ONE SEED
# =============================================================================
def ensemble_train_one_seed(seed, hp, median_epoch,
                            X_disc, y_disc, ct_disc,
                            X_val, ct_val,
                            n_classes, n_celltypes, include_ct,
                            save_dir=None, tag=None):
    """Train v1 model with a specific seed; return probas + attention maps."""
    set_all_seeds(seed)
    print(f"\n  [seed={seed}] training model ({median_epoch} epochs)...")

    Xd_w = segment_spectrum_batch(X_disc, hp['w_len'], hp['dw'])
    Xv_w = segment_spectrum_batch(X_val,  hp['w_len'], hp['dw'])
    n_windows = len(Xd_w)

    cw = class_weight.compute_class_weight(
        class_weight='balanced', classes=np.unique(y_disc), y=y_disc)
    cw_dict = dict(enumerate(cw))

    model = build_dxnet(hp, n_windows, n_classes, n_celltypes, include_ct)

    disc_in = Xd_w + ([ct_disc] if include_ct else [])
    val_in  = Xv_w + ([ct_val]  if include_ct else [])

    cbs = [ReduceLROnPlateau(monitor='loss', factor=0.5,
                             patience=7, min_lr=1e-6, verbose=0)]
    history = model.fit(
        disc_in, to_categorical(y_disc, n_classes),
        epochs=median_epoch,
        batch_size=hp['batch_size'],
        callbacks=cbs,
        class_weight=cw_dict,
        verbose=0)
    final_loss = history.history['loss'][-1]
    print(f"  [seed={seed}] final train loss = {final_loss:.4f}")

    # Extraction model for probs + attention
    wn_names = sorted([l.name for l in model.layers
                       if l.name.startswith('wn_attn_')])
    win_layer = model.get_layer('window_attn')
    extra_outputs = [model.get_layer(n).output for n in wn_names]
    extra_outputs.append(win_layer.output)

    extract_model = Model(inputs=model.inputs,
                          outputs=[model.output] + extra_outputs)

    val_results = extract_model.predict(val_in, verbose=0)
    val_probas = val_results[0]
    wn_attn    = np.stack(val_results[1:-1], axis=1)
    win_attn   = val_results[-1].squeeze(-1)

    disc_probas = model.predict(disc_in, verbose=0)

    if save_dir is not None:
        _ensure_dir(save_dir)
        model.save(os.path.join(save_dir, f'model_seed{seed}_{tag}.keras'))
        print(f"  [seed={seed}] saved weights")

    del model, extract_model
    tf.keras.backend.clear_session()
    gc.collect()

    return val_probas, win_attn, wn_attn, disc_probas


def ensemble_predict_one_seed(model_path, hp,
                              X_disc, ct_disc, X_val, ct_val,
                              n_classes, n_celltypes, include_ct):
    """Load a saved seed model and return the same outputs as training."""
    Xd_w = segment_spectrum_batch(X_disc, hp['w_len'], hp['dw'])
    Xv_w = segment_spectrum_batch(X_val,  hp['w_len'], hp['dw'])
    n_windows = len(Xd_w)
    # Rebuild the graph from code and load weights, rather than deserialising
    # the saved graph: the architecture contains a Lambda layer whose output
    # shape Keras 3 cannot infer on full-model reload. build_dxnet uses the
    # same layer names, so weight loading and layer lookups below still work.
    model = build_dxnet(hp, n_windows, n_classes, n_celltypes, include_ct)
    model.load_weights(model_path)
    disc_in = Xd_w + ([ct_disc] if include_ct else [])
    val_in  = Xv_w + ([ct_val]  if include_ct else [])
    wn_names = sorted([l.name for l in model.layers
                       if l.name.startswith('wn_attn_')])
    win_layer = model.get_layer('window_attn')
    extra_outputs = [model.get_layer(n).output for n in wn_names]
    extra_outputs.append(win_layer.output)
    extract_model = Model(inputs=model.inputs,
                          outputs=[model.output] + extra_outputs)
    val_results = extract_model.predict(val_in, verbose=0)
    val_probas = val_results[0]
    wn_attn    = np.stack(val_results[1:-1], axis=1)
    win_attn   = val_results[-1].squeeze(-1)
    disc_probas = model.predict(disc_in, verbose=0)
    del model, extract_model
    tf.keras.backend.clear_session()
    gc.collect()
    return val_probas, win_attn, wn_attn, disc_probas


# =============================================================================
# ENSEMBLE AGGREGATION
# =============================================================================
def ensemble_aggregate(all_val_probas, all_disc_probas,
                       all_win_attn, all_wn_attn,
                       y_val, pid_val, y_disc, pid_disc,
                       n_classes, le_group, outdir, tag):
    """Compute ensemble metrics from per-seed outputs."""
    stack_val  = np.stack(all_val_probas,  axis=0)
    stack_disc = np.stack(all_disc_probas, axis=0)
    stack_win  = np.stack(all_win_attn,    axis=0)
    stack_wn   = np.stack(all_wn_attn,     axis=0)

    mean_val_prob  = stack_val.mean(axis=0)
    mean_disc_prob = stack_disc.mean(axis=0)
    mean_win_attn  = stack_win.mean(axis=0)
    std_win_attn   = stack_win.std(axis=0)
    mean_wn_attn   = stack_wn.mean(axis=0)

    ens_val_pred  = np.argmax(mean_val_prob,  axis=1)
    ens_disc_pred = np.argmax(mean_disc_prob, axis=1)

    pid_u_v, yh_p_v, yt_p_v = patient_soft_vote(mean_val_prob, y_val, pid_val)
    pid_u_d, yh_p_d, yt_p_d = patient_soft_vote(mean_disc_prob, y_disc, pid_disc)

    cell_acc = accuracy_score(y_val, ens_val_pred)
    cell_bal = balanced_accuracy_score(y_val, ens_val_pred)
    cell_f1  = f1_score(y_val, ens_val_pred, average='macro')

    pat_acc = accuracy_score(yt_p_v, yh_p_v)
    pat_bal = balanced_accuracy_score(yt_p_v, yh_p_v)
    pat_f1  = f1_score(yt_p_v, yh_p_v, average='macro')

    disc_acc = accuracy_score(yt_p_d, yh_p_d)
    disc_bal = balanced_accuracy_score(yt_p_d, yh_p_d)
    disc_f1  = f1_score(yt_p_d, yh_p_d, average='macro')

    metrics = {
        'tag': tag,
        'n_seeds': len(all_val_probas),
        'disc_pat_accuracy': disc_acc, 'disc_pat_bal_acc': disc_bal,
        'disc_pat_macro_f1': disc_f1,
        'cell_accuracy': cell_acc, 'cell_bal_acc': cell_bal,
        'cell_macro_f1': cell_f1,
        'pat_accuracy': pat_acc, 'pat_bal_acc': pat_bal,
        'pat_macro_f1': pat_f1,
        'n_val_cells': len(y_val), 'n_val_patients': len(pid_u_v),
    }

    per_seed = []
    for i, vp in enumerate(all_val_probas):
        yp_cell = np.argmax(vp, axis=1)
        _, yp_pat, yt_pat = patient_soft_vote(vp, y_val, pid_val)
        per_seed.append({
            'seed_idx': i,
            'cell_bal_acc': balanced_accuracy_score(y_val, yp_cell),
            'pat_bal_acc':  balanced_accuracy_score(yt_pat, yp_pat),
            'pat_macro_f1': f1_score(yt_pat, yp_pat, average='macro'),
        })
    per_seed_df = pd.DataFrame(per_seed)
    _save_df(per_seed_df, f'per_seed_metrics_{tag}.csv', outdir)

    print(f"\n  Per-seed patient bal_acc: "
          f"{per_seed_df['pat_bal_acc'].min():.3f} - "
          f"{per_seed_df['pat_bal_acc'].max():.3f} "
          f"(mean {per_seed_df['pat_bal_acc'].mean():.3f})")
    print(f"  Ensemble patient bal_acc: {pat_bal:.3f}  "
          f"(D vs best seed: {pat_bal - per_seed_df['pat_bal_acc'].max():+.3f})")

    return (metrics, mean_val_prob, mean_win_attn, std_win_attn,
            mean_wn_attn, stack_win, yh_p_v, yt_p_v, yh_p_d, yt_p_d)


# =============================================================================
# ENSEMBLE VISUALIZATION
# =============================================================================
def plot_ensemble_cms(yt_p, yh_p, yt_d_p, yh_d_p,
                      classes, n_classes, outdir, tag):
    """Save validation (counts + row%) and discovery (row%) CMs."""
    cm = confusion_matrix(yt_p, yh_p, labels=np.arange(n_classes))
    cm_row = confusion_matrix(yt_p, yh_p, labels=np.arange(n_classes),
                              normalize='true')
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))
    sns.heatmap(cm.astype(int), annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes, ax=axes[0])
    axes[0].set_title(f'Validation Patient CM — {tag} (counts)')
    axes[0].set_ylabel('True'); axes[0].set_xlabel('Predicted')
    sns.heatmap(cm_row * 100, annot=True, fmt='.1f', cmap='Blues',
                xticklabels=classes, yticklabels=classes, ax=axes[1])
    axes[1].set_title(f'Validation Patient CM — {tag} (row %)')
    axes[1].set_ylabel('True'); axes[1].set_xlabel('Predicted')
    _save_fig(f'cm_val_patient_{tag}.png', outdir)
    plt.close()

    cm_disc = confusion_matrix(yt_d_p, yh_d_p, labels=np.arange(n_classes),
                               normalize='true')
    plt.figure(figsize=(6.6, 5.6))
    sns.heatmap(cm_disc * 100, annot=True, fmt='.1f', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title(f'Discovery (train) Patient CM — {tag} (row %)')
    plt.ylabel('True'); plt.xlabel('Predicted')
    _save_fig(f'cm_disc_patient_{tag}.png', outdir)
    plt.close()


def plot_ensemble_panel_A(mean_attn, std_attn, y_true, wn_centers,
                          le_group, outdir, tag):
    """Panel A — ensemble window attention with uncertainty."""
    classes = le_group.classes_
    n_classes = len(classes)
    mat_mean = np.zeros((n_classes, mean_attn.shape[1]))
    mat_std  = np.zeros((n_classes, std_attn.shape[1]))
    for ci in range(n_classes):
        mask = y_true == ci
        if mask.any():
            mat_mean[ci] = mean_attn[mask].mean(axis=0)
            mat_std[ci]  = std_attn[mask].mean(axis=0)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    sns.heatmap(mat_mean, xticklabels=50, yticklabels=classes,
                cmap='YlOrRd', ax=axes[0], cbar_kws={'label': 'Mean attention'})
    axes[0].set_title(f'Window Attention by Subtype (ensemble mean) — {tag}')
    axes[0].set_ylabel('Class')

    sns.heatmap(mat_std, xticklabels=50, yticklabels=classes,
                cmap='Greys', ax=axes[1], cbar_kws={'label': 'Std (seeds)'})
    axes[1].set_title('Per-seed std (uncertainty)')
    axes[1].set_ylabel('Class')

    step = max(1, len(wn_centers) // 10)
    for ax in axes:
        ax.set_xticks(np.arange(0, len(wn_centers), step))
        ax.set_xticklabels([f'{int(wn_centers[i])}'
                            for i in range(0, len(wn_centers), step)],
                           rotation=45)
    axes[1].set_xlabel('Wavenumber center (cm-1)')
    _save_fig(f'panel_A_window_attn_{tag}.png', outdir)
    plt.close()


def plot_ensemble_panel_B(mean_win_attn, mean_wn_attn, y_true, hp,
                          le_group, outdir, tag):
    """Panel B — ensemble spectral importance."""
    classes = le_group.classes_
    n_classes = len(classes)
    w_len, dw = hp['w_len'], hp['dw']
    n_windows = mean_win_attn.shape[1]
    n_total = (n_windows - 1) * dw + w_len

    fig, axes = plt.subplots(min(n_classes, 3), 1,
                             figsize=(14, 3.5 * min(n_classes, 3)),
                             sharex=True)
    if min(n_classes, 3) == 1:
        axes = [axes]

    wavenumbers = RAMAN_START + np.arange(n_total) * RAMAN_STEP
    show_classes = [i for i, c in enumerate(classes) if c != 'HC'][:3]

    for ax_idx, ci in enumerate(show_classes):
        mask = y_true == ci
        if not mask.any():
            continue
        wa_mean = mean_win_attn[mask].mean(axis=0)
        wn_mean = mean_wn_attn[mask].mean(axis=0)

        importance = np.zeros(n_total)
        counts = np.zeros(n_total)
        for wi in range(n_windows):
            start = wi * dw
            importance[start:start + w_len] += wa_mean[wi] * wn_mean[wi]
            counts[start:start + w_len] += 1
        counts[counts == 0] = 1
        importance /= counts

        ax = axes[ax_idx]
        ax.fill_between(wavenumbers, importance, alpha=0.4, color='C0')
        ax.plot(wavenumbers, importance, lw=0.8, color='C0')
        ax.set_ylabel(f'{classes[ci]}')
        ax.set_xlim(wavenumbers[0], wavenumbers[-1])

        ymax = importance.max()
        for band_wn, label in RAMAN_BANDS.items():
            if wavenumbers[0] <= band_wn <= wavenumbers[-1]:
                ax.axvline(band_wn, color='gray', ls='--', lw=0.6, alpha=0.7)
                ax.text(band_wn, ymax * 0.95, label,
                        fontsize=7, ha='center', va='top', rotation=90)

    axes[-1].set_xlabel('Wavenumber (cm-1)')
    fig.suptitle(f'Spectral Importance — ensemble — {tag}', fontsize=12)
    _save_fig(f'panel_B_spectral_importance_{tag}.png', outdir)
    plt.close()


def plot_ensemble_panel_D(stack_win, outdir, tag):
    """Panel D — seed consistency."""
    per_seed_mean = stack_win.mean(axis=1)
    n_seeds = per_seed_mean.shape[0]
    if n_seeds < 2:
        print(f"  [panel D] only 1 seed — skipping")
        return

    corr = np.corrcoef(per_seed_mean)
    plt.figure(figsize=(5, 4))
    sns.heatmap(corr, annot=True, fmt='.3f', cmap='RdYlGn', vmin=0, vmax=1,
                xticklabels=[f's{i+1}' for i in range(n_seeds)],
                yticklabels=[f's{i+1}' for i in range(n_seeds)])
    plt.title(f'Attention Consistency Across {n_seeds} Seeds — {tag}')
    plt.xlabel('Seed'); plt.ylabel('Seed')

    mask = ~np.eye(n_seeds, dtype=bool)
    mean_r = corr[mask].mean()
    plt.text(0.5, -0.15, f'Mean pairwise r = {mean_r:.3f}',
             transform=plt.gca().transAxes, ha='center', fontsize=10)
    _save_fig(f'panel_D_seed_consistency_{tag}.png', outdir)
    plt.close()
    print(f"  Attention consistency across seeds: mean pairwise r = {mean_r:.3f}")


# =============================================================================
# ENSEMBLE ORCHESTRATOR
# =============================================================================
def run_ensemble_setting(from_dir, target_col, include_ct, seeds,
                         median_epoch, parent_outdir):
    """Full ensemble pipeline for one (target, celltype) configuration."""
    ct_tag = 'withCT' if include_ct else 'noCT'
    tag = f'{target_col}_{ct_tag}'
    outdir = os.path.join(parent_outdir, tag, 'ensemble')

    print(f"\n{'#'*70}")
    print(f"# ENSEMBLE: {tag} (N={len(seeds)} seeds)")
    print(f"# Base: {from_dir}")
    print(f"# Median epoch: {median_epoch}")
    print(f"# Seeds: {seeds}")
    print(f"# -> {outdir}")
    print(f"{'#'*70}")

    # Load v1 best HP
    best_params_path = os.path.join(from_dir, f'best_params_{tag}.json')
    with open(best_params_path) as f:
        best_hp = json.load(f)
    for k in ['best_value', 'best_trial']:
        best_hp.pop(k, None)
    print(f"  Loaded HP: {json.dumps(best_hp, indent=2)}")

    # Load data
    df_disc, df_val, raman_cols, le_group, le_cell = load_data(
        CONFIG['file_path'], target_col)

    n_classes   = len(le_group.classes_)
    n_celltypes = len(le_cell.classes_)

    X_disc_raw = df_disc[raman_cols].values
    y_disc     = df_disc['Group_enc'].values
    pid_disc   = df_disc['RamanID'].values
    X_val_raw  = df_val[raman_cols].values
    y_val      = df_val['Group_enc'].values
    pid_val    = df_val['RamanID'].values

    ct_disc = (to_categorical(df_disc['CT_enc'].values, n_celltypes)
               if include_ct else None)
    ct_val  = (to_categorical(df_val['CT_enc'].values, n_celltypes)
               if include_ct else None)

    # Fit scaler on Discovery ONCE
    scaler = StandardScaler()
    X_disc_s = scaler.fit_transform(X_disc_raw)
    X_val_s  = scaler.transform(X_val_raw)

    _ensure_dir(outdir)
    joblib.dump(scaler, os.path.join(outdir, f'ensemble_scaler_{tag}.joblib'))
    joblib.dump(le_group, os.path.join(outdir, f'ensemble_le_{tag}.joblib'))
    joblib.dump(best_hp, os.path.join(outdir, f'ensemble_hp_{tag}.joblib'))

    # Train each seed
    all_val_probas, all_disc_probas = [], []
    all_win_attn, all_wn_attn = [], []

    seed_dir = os.path.join(outdir, 'seed_models')
    for seed in seeds:
        val_p, wa, wn_a, disc_p = ensemble_train_one_seed(
            seed, best_hp, median_epoch,
            X_disc_s, y_disc, ct_disc,
            X_val_s, ct_val,
            n_classes, n_celltypes, include_ct,
            save_dir=seed_dir, tag=tag)
        all_val_probas.append(val_p)
        all_disc_probas.append(disc_p)
        all_win_attn.append(wa)
        all_wn_attn.append(wn_a)

    # Aggregate
    print(f"\n{'='*70}")
    print(f"AGGREGATING ENSEMBLE ({len(seeds)} seeds)")
    print(f"{'='*70}")

    (metrics, mean_val_prob, mean_win_attn, std_win_attn,
     mean_wn_attn, stack_win, yh_p_v, yt_p_v,
     yh_p_d, yt_p_d) = ensemble_aggregate(
        all_val_probas, all_disc_probas, all_win_attn, all_wn_attn,
        y_val, pid_val, y_disc, pid_disc,
        n_classes, le_group, outdir, tag)

    print(f"\n  Validation ({tag}, {metrics['n_val_patients']} patients):")
    print(f"    Patient — acc={metrics['pat_accuracy']:.3f}  "
          f"bal={metrics['pat_bal_acc']:.3f}  F1={metrics['pat_macro_f1']:.3f}")

    # Save metrics
    with open(os.path.join(outdir, f'ensemble_metrics_{tag}.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"[saved] ensemble_metrics_{tag}.json")

    # Save raw ensemble attention + probas
    np.savez_compressed(
        os.path.join(outdir, f'ensemble_attention_{tag}.npz'),
        mean_win_attn=mean_win_attn,
        std_win_attn=std_win_attn,
        mean_wn_attn=mean_wn_attn,
        stack_win=stack_win,
        mean_val_prob=mean_val_prob,
        y_true=y_val, pids=pid_val,
        seeds=np.array(seeds))
    print(f"[saved] ensemble_attention_{tag}.npz")

    # Classification reports
    classes = list(le_group.classes_)
    val_report = classification_report(
        yt_p_v, yh_p_v, target_names=classes,
        labels=np.arange(n_classes), output_dict=True)
    _save_df(pd.DataFrame(val_report).T.reset_index().rename(
        columns={'index': 'class'}),
        f'classif_report_val_{tag}.csv', outdir)

    disc_report = classification_report(
        yt_p_d, yh_p_d, target_names=classes,
        labels=np.arange(n_classes), output_dict=True)
    _save_df(pd.DataFrame(disc_report).T.reset_index().rename(
        columns={'index': 'class'}),
        f'classif_report_disc_{tag}.csv', outdir)

    # Confusion matrices
    plot_ensemble_cms(yt_p_v, yh_p_v, yt_p_d, yh_p_d,
                      classes, n_classes, outdir, tag)

    # Compute wavenumber centers
    n_windows = mean_win_attn.shape[1]
    wn_centers = np.array([
        RAMAN_START + (i * best_hp['dw'] + best_hp['w_len'] / 2) * RAMAN_STEP
        for i in range(n_windows)])

    # Panels
    plot_ensemble_panel_A(
        mean_win_attn, std_win_attn, y_val, wn_centers,
        le_group, outdir, tag)
    plot_ensemble_panel_B(
        mean_win_attn, mean_wn_attn, y_val, best_hp,
        le_group, outdir, tag)
    plot_ensemble_panel_D(stack_win, outdir, tag)

    return metrics


def run_ensemble_from_weights(weights_dir, data_source, target_col,
                              include_ct, parent_outdir):
    """Inference-only ensemble: load seed weights, aggregate, write artefacts
    that 05/06/07 consume. Mirrors run_ensemble_setting's aggregate+save half."""
    import glob
    ct_tag = 'withCT' if include_ct else 'noCT'
    tag = f'{target_col}_{ct_tag}'
    outdir = os.path.join(parent_outdir, tag, 'ensemble')
    _ensure_dir(outdir)

    scaler = joblib.load(os.path.join(weights_dir, f'ensemble_scaler_{tag}.joblib'))
    le_group = joblib.load(os.path.join(weights_dir, f'ensemble_le_{tag}.joblib'))
    best_hp = joblib.load(os.path.join(weights_dir, f'ensemble_hp_{tag}.joblib'))
    # copy artefacts forward so downstream loaders find them
    for suff in ['scaler', 'le', 'hp']:
        joblib.dump({'scaler': scaler, 'le': le_group, 'hp': best_hp}[suff],
                    os.path.join(outdir, f'ensemble_{suff}_{tag}.joblib'))

    df_disc, df_val, raman_cols, le2, le_cell = load_data(data_source, target_col)
    n_classes   = len(le_group.classes_)
    n_celltypes = len(le_cell.classes_)
    X_disc_s = scaler.transform(df_disc[raman_cols].values)
    X_val_s  = scaler.transform(df_val[raman_cols].values)
    y_disc = df_disc['Group_enc'].values; pid_disc = df_disc['RamanID'].values
    y_val  = df_val['Group_enc'].values;  pid_val  = df_val['RamanID'].values
    ct_disc = (to_categorical(df_disc['CT_enc'].values, n_celltypes) if include_ct else None)
    ct_val  = (to_categorical(df_val['CT_enc'].values, n_celltypes) if include_ct else None)

    model_paths = sorted(glob.glob(os.path.join(weights_dir, 'seed_models',
                                                f'model_seed*_{tag}.keras')))
    if not model_paths:
        raise FileNotFoundError(f"no seed weights under {weights_dir}/seed_models for {tag}")
    seeds = [int(os.path.basename(p).split('seed')[1].split('_')[0]) for p in model_paths]

    all_val_probas, all_disc_probas, all_win_attn, all_wn_attn = [], [], [], []
    for p in model_paths:
        vp, wa, wn_a, dp = ensemble_predict_one_seed(
            p, best_hp, X_disc_s, ct_disc, X_val_s, ct_val,
            n_classes, n_celltypes, include_ct)
        all_val_probas.append(vp); all_disc_probas.append(dp)
        all_win_attn.append(wa);  all_wn_attn.append(wn_a)

    (metrics, mean_val_prob, mean_win_attn, std_win_attn,
     mean_wn_attn, stack_win, yh_p_v, yt_p_v,
     yh_p_d, yt_p_d) = ensemble_aggregate(
        all_val_probas, all_disc_probas, all_win_attn, all_wn_attn,
        y_val, pid_val, y_disc, pid_disc, n_classes, le_group, outdir, tag)

    with open(os.path.join(outdir, f'ensemble_metrics_{tag}.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    np.savez_compressed(
        os.path.join(outdir, f'ensemble_attention_{tag}.npz'),
        mean_win_attn=mean_win_attn, std_win_attn=std_win_attn,
        mean_wn_attn=mean_wn_attn, stack_win=stack_win,
        mean_val_prob=mean_val_prob, y_true=y_val, pids=pid_val,
        seeds=np.array(seeds))
    print(f"[from-weights] {tag}: pat_bal_acc={metrics['pat_bal_acc']:.3f} "
          f"pat_acc={metrics['pat_accuracy']:.3f}")
    return metrics


# =============================================================================
# ROC ANALYSIS — BINARY
# =============================================================================
def bootstrap_metric(y_true, y_score, metric_fn, n_boot=2000, seed=42):
    """Bootstrap 95% CI for a metric function.  Resamples patients."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        try:
            vals.append(metric_fn(y_true[idx], y_score[idx]))
        except (ValueError, ZeroDivisionError):
            continue
    if len(vals) == 0:
        return np.nan, np.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def binary_roc_analysis(patient_proba, patient_labels, class_names):
    """Full binary ROC analysis with bootstrap CIs."""
    class_list = list(class_names)
    pos_idx = class_list.index('SLE') if 'SLE' in class_list else 1
    y_score = patient_proba[:, pos_idx]
    y_true_bin = (patient_labels == pos_idx).astype(int)

    fpr, tpr, thresholds = roc_curve(y_true_bin, y_score)
    auc_val = roc_auc_score(y_true_bin, y_score)
    auc_ci = bootstrap_metric(y_true_bin, y_score, roc_auc_score)

    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    best_thresh = float(thresholds[best_idx])
    sensitivity = float(tpr[best_idx])
    specificity = float(1 - fpr[best_idx])

    y_pred_bin = (y_score >= best_thresh).astype(int)
    tp = np.sum((y_pred_bin == 1) & (y_true_bin == 1))
    fp = np.sum((y_pred_bin == 1) & (y_true_bin == 0))
    tn = np.sum((y_pred_bin == 0) & (y_true_bin == 0))
    fn = np.sum((y_pred_bin == 0) & (y_true_bin == 1))

    ppv = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    npv = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0

    def _sens_at_thresh(yt, ys):
        yp = (ys >= best_thresh).astype(int)
        pos = yt == 1
        return float(np.sum(yp[pos] == 1) / np.sum(pos)) if np.sum(pos) > 0 else 0.0

    def _spec_at_thresh(yt, ys):
        yp = (ys >= best_thresh).astype(int)
        neg = yt == 0
        return float(np.sum(yp[neg] == 0) / np.sum(neg)) if np.sum(neg) > 0 else 0.0

    sens_ci = bootstrap_metric(y_true_bin, y_score, _sens_at_thresh)
    spec_ci = bootstrap_metric(y_true_bin, y_score, _spec_at_thresh)

    return {
        'auc': auc_val, 'auc_ci': list(auc_ci),
        'sensitivity': sensitivity, 'sens_ci': list(sens_ci),
        'specificity': specificity, 'spec_ci': list(spec_ci),
        'ppv': ppv, 'npv': npv,
        'youden_j': sensitivity + specificity - 1,
        'threshold': best_thresh,
        'fpr': fpr.tolist(), 'tpr': tpr.tolist(),
        'n_positive': int(np.sum(y_true_bin)),
        'n_negative': int(np.sum(1 - y_true_bin)),
    }


# =============================================================================
# ROC ANALYSIS — PER-SUBTYPE BINARY
# =============================================================================
def per_subtype_binary_roc(patient_proba, patient_labels, patient_pids,
                           class_names, data_csv_path=None):
    """Per-subtype ROC from a binary (Group1) model."""
    class_list = list(class_names)
    pos_idx = class_list.index('SLE') if 'SLE' in class_list else 1
    y_score = patient_proba[:, pos_idx]
    y_true_bin = (patient_labels == pos_idx).astype(int)

    if data_csv_path is None:
        data_csv_path = CONFIG['file_path']
    df = _resolve_dataframe(data_csv_path)
    pid_to_g2 = df.drop_duplicates('RamanID').set_index('RamanID')['Group2'].to_dict()
    patient_g2 = np.array([pid_to_g2.get(str(pid), 'Unknown') for pid in patient_pids])

    hc_mask = y_true_bin == 0

    subtypes = ['Hematologic', 'Renal', 'Neuropsychiatric',
                'Cardiopulmonary', 'Mucocutaneous']

    results = {}
    for subtype in subtypes:
        subtype_mask = patient_g2 == subtype
        combined_mask = hc_mask | subtype_mask
        if np.sum(subtype_mask) == 0:
            continue

        yt_sub = y_true_bin[combined_mask]
        ys_sub = y_score[combined_mask]

        fpr_s, tpr_s, _ = roc_curve(yt_sub, ys_sub)
        auc_s = roc_auc_score(yt_sub, ys_sub)
        auc_ci_s = bootstrap_metric(yt_sub, ys_sub, roc_auc_score)

        results[subtype] = {
            'auc': float(auc_s),
            'auc_ci': [float(auc_ci_s[0]), float(auc_ci_s[1])],
            'n_subtype': int(np.sum(subtype_mask)),
            'n_hc': int(np.sum(hc_mask)),
            'fpr': fpr_s.tolist(), 'tpr': tpr_s.tolist(),
        }
    return results


# =============================================================================
# ROC ANALYSIS — MULTICLASS (ONE-VS-REST)
# =============================================================================
def multiclass_ovr_roc(patient_proba, patient_labels, class_names):
    """One-vs-rest ROC/AUC for each class in a multiclass setting."""
    results = {}
    aucs = []
    for i, cls in enumerate(class_names):
        y_true_bin = (patient_labels == i).astype(int)
        y_score = patient_proba[:, i]
        if np.sum(y_true_bin) == 0 or np.sum(1 - y_true_bin) == 0:
            continue
        fpr_c, tpr_c, _ = roc_curve(y_true_bin, y_score)
        auc_c = roc_auc_score(y_true_bin, y_score)
        auc_ci_c = bootstrap_metric(y_true_bin, y_score, roc_auc_score)

        results[cls] = {
            'auc': float(auc_c),
            'auc_ci': [float(auc_ci_c[0]), float(auc_ci_c[1])],
            'n_positive': int(np.sum(y_true_bin)),
            'n_total': len(y_true_bin),
            'fpr': fpr_c.tolist(), 'tpr': tpr_c.tolist(),
        }
        aucs.append(auc_c)

    results['macro_auc'] = float(np.mean(aucs)) if aucs else 0.0
    return results


# =============================================================================
# LOAD SAVED PROBABILITIES
# =============================================================================
def load_v1_proba(results_dir, tag):
    """Load cell-level proba from v1 retrain+validate."""
    npz = np.load(os.path.join(results_dir, f'val_cell_proba_{tag}.npz'),
                  allow_pickle=True)
    return npz['proba'], npz['y_true'], npz['pids']


def load_ensemble_proba(results_dir, tag):
    """Load cell-level proba from ensemble."""
    npz = np.load(os.path.join(results_dir, f'ensemble_attention_{tag}.npz'),
                  allow_pickle=True)
    return npz['mean_val_prob'], npz['y_true'], npz['pids']


def load_label_encoder(results_dir, tag, source='v1'):
    """Load label encoder from saved artefacts."""
    if source == 'v1':
        path = os.path.join(results_dir, f'label_encoder_{tag}.joblib')
    else:
        path = os.path.join(results_dir, f'ensemble_le_{tag}.joblib')
    return joblib.load(path)
