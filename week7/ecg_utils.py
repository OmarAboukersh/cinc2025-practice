"""Shared helpers for the PhysioNet Chagas practice notebooks (Week 8 set).

Import in Colab with:
    import sys; sys.path.insert(0, '/content/drive/MyDrive/Physionet project cl')
    from ecg_utils import *
"""
import random
from math import gcd

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy import signal as sps
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, roc_curve, f1_score, confusion_matrix, average_precision_score

ALL_LEADS = ['I', 'II', 'III', 'AVR', 'AVL', 'AVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------------------------
# Signal processing
# ----------------------------------------------------------------------------------------------
def resample(x, fs_in, fs_out):
    """Resample along the last axis (polyphase, with anti-alias filter)."""
    if int(fs_in) == int(fs_out):
        return x.astype(np.float64)
    g = gcd(int(fs_out), int(fs_in))
    return sps.resample_poly(x.astype(np.float64), int(fs_out) // g, int(fs_in) // g, axis=-1)


def standard_preprocess(x, fs):
    """Week 7 pipeline: 400 Hz, band-pass 0.5-40 Hz (order 3). x: (leads, n). Returns float16."""
    x = resample(x, fs, 400)
    sos = sps.butter(3, (0.5, 40.0), btype='bandpass', fs=400, output='sos')
    return sps.sosfiltfilt(sos, x, axis=-1).astype(np.float16)


HARM_FS = 100
def harmonize_preprocess(x, fs):
    """Harmonization steps 1+2: to 400 Hz, steep band 0.5-35 Hz (order 8 low-pass), then down to 100 Hz.
    x: (leads, n). Returns float32 at 100 Hz."""
    x = resample(x, fs, 400)
    lp = sps.butter(8, 35.0, btype='lowpass', fs=400, output='sos')
    hp = sps.butter(2, 0.5, btype='highpass', fs=400, output='sos')
    x = sps.sosfiltfilt(hp, sps.sosfiltfilt(lp, x, axis=-1), axis=-1)
    return resample(x, 400, HARM_FS).astype(np.float32)


# ---- Harmonization step 3: spectrum matching --------------------------------------------------
EQ_NPERSEG = 256
def mean_log_psd(signals, names, fs=HARM_FS):
    """Average log power spectrum per lead over the given records. Returns (freqs, (leads, nfreq))."""
    acc = None
    for n in names:
        x = np.asarray(signals[n], dtype=np.float64)
        f, p = sps.welch(x - x.mean(axis=-1, keepdims=True), fs=fs, nperseg=min(EQ_NPERSEG, x.shape[-1]), axis=-1)
        if p.shape[-1] != EQ_NPERSEG // 2 + 1:          # short record: put on the standard grid
            fg = np.linspace(0, fs / 2, EQ_NPERSEG // 2 + 1)
            p = np.stack([np.interp(fg, f, pi) for pi in p]); f = fg
        lp = np.log(p + 1e-12)
        acc = lp if acc is None else acc + lp
    return f, acc / len(names)


def fit_spectrum_eq(signals, meta, fit_split='train', fs=HARM_FS, max_gain=10.0):
    """Learn one gain curve per source and lead that maps the source's average spectrum to the
    shared average (geometric mean over sources). Uses only the records in fit_split."""
    curves, logs = {}, {}
    for src, g in meta[meta.split == fit_split].groupby('source'):
        f, logs[src] = mean_log_psd(signals, g.name.tolist(), fs)
    target = np.mean(list(logs.values()), axis=0)
    for src, lp in logs.items():
        gain = np.exp((target - lp) / 2)                       # amplitude gain = sqrt(power ratio)
        gain = np.clip(gain, 1 / max_gain, max_gain)
        gain = np.apply_along_axis(lambda r: np.convolve(np.pad(r, 2, mode='edge'), np.ones(5) / 5, mode='valid'), -1, gain)
        curves[src] = gain
    return {'freqs': f, 'curves': curves, 'fs': fs}


def apply_spectrum_eq(x, eq, source):
    """Multiply the spectrum of x (leads, n) by the source's gain curve (zero phase)."""
    if source not in eq['curves']:
        return x
    n = x.shape[-1]
    X = np.fft.rfft(x, axis=-1)
    fr = np.fft.rfftfreq(n, d=1 / eq['fs'])
    G = np.stack([np.interp(fr, eq['freqs'], c) for c in eq['curves'][source]])
    return np.fft.irfft(X * G, n=n, axis=-1).astype(np.float32)


# ----------------------------------------------------------------------------------------------
# Split
# ----------------------------------------------------------------------------------------------
def patient_split(meta, seed=42, strat_col='label'):
    """60/20/20 patient-level split, stratified by strat_col. Returns a Series of 'train'/'val'/'test'."""
    split = pd.Series('train', index=meta.index)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    rest_idx, test_idx = next(sgkf.split(meta, meta[strat_col], groups=meta.patient_id))
    split.iloc[test_idx] = 'test'
    rest = meta.iloc[rest_idx]
    sgkf2 = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    _, val_pos = next(sgkf2.split(rest, rest[strat_col], groups=rest.patient_id))
    split.loc[rest.index[val_pos]] = 'val'
    return split


def update_split(meta, csv_path, seed=42):
    """Load a saved split if it exists, and keep it fixed. ECGs that are not in it yet (for example from
    CODE-15% parts downloaded later) get the split of their patient if the patient is known, else a new
    patient-level split. Saves the result. Returns meta with a 'split' column."""
    from pathlib import Path
    csv_path = Path(csv_path)
    meta = meta.drop(columns='split', errors='ignore').copy()
    if csv_path.exists():
        sp = pd.read_csv(csv_path, dtype={'name': str})
        meta = meta.merge(sp[['name', 'split']], on='name', how='left')
    else:
        meta['split'] = None
    meta['split'] = meta['split'].astype(object)
    new = meta.split.isna()
    if new.any():
        known = dict(zip(meta.loc[~new, 'patient_id'], meta.loc[~new, 'split']))
        meta.loc[new, 'split'] = meta.loc[new, 'patient_id'].map(known)
        still = meta.split.isna()
        if still.sum() >= 50 and meta.loc[still, 'label'].nunique() == 2:
            sub = meta[still].reset_index(drop=True)
            meta.loc[still, 'split'] = patient_split(sub, seed=seed).values
        elif still.any():
            meta.loc[still, 'split'] = 'train'          # too few new ECGs for a stratified split
        print(f'split: {int(new.sum())} ECGs were new and got a split; {int((~new).sum())} kept their saved split')
        meta[['name', 'patient_id', 'label', 'split']].to_csv(csv_path, index=False)
    else:
        print(f'split: loaded from {csv_path.name}, nothing new')
    check_no_leak(meta)
    return meta


def check_no_leak(meta):
    s = {k: set(meta.loc[meta.split == k, 'patient_id']) for k in ['train', 'val', 'test']}
    assert not (s['train'] & s['val'] or s['train'] & s['test'] or s['val'] & s['test']), 'PATIENT LEAKAGE'
    return True


# ----------------------------------------------------------------------------------------------
# Dataset and model
# ----------------------------------------------------------------------------------------------
class WindowDataset(Dataset):
    """signals: dict name -> array (12, n). Returns a (len(leads), win) z-scored window and the label.
    Train: random window. Val/test: center window."""
    def __init__(self, df, signals, leads, win, train):
        self.names = df['name'].tolist()
        self.labels = df['label'].values.astype(np.float32)
        self.signals, self.idx, self.win, self.train = signals, [ALL_LEADS.index(l) for l in leads], win, train

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        x = self.signals[self.names[i]]
        extra = x.shape[-1] - self.win
        s = np.random.randint(0, extra + 1) if self.train else extra // 2
        w = np.asarray(x[self.idx, s:s + self.win], dtype=np.float32)
        w = (w - w.mean(axis=1, keepdims=True)) / (w.std(axis=1, keepdims=True) + 1e-6)
        return torch.from_numpy(w), torch.tensor(self.labels[i])


def make_loaders(meta, signals, leads, win, batch_size=64):
    out = {}
    for s in ['train', 'val', 'test']:
        df = meta[meta.split == s].reset_index(drop=True)
        out[s] = DataLoader(WindowDataset(df, signals, leads, win, s == 'train'), batch_size=batch_size,
                            shuffle=(s == 'train'),
                            drop_last=(s == 'train' and len(df) > batch_size))
    return out


class CNN1D(nn.Module):
    """Same CNN as Week 7. pool=4 for 400 Hz input, pool=3 for 100 Hz input."""
    def __init__(self, n_leads=1, bn_dropout=True, channels=(16, 32, 64, 64), kernel=7, pool=4):
        super().__init__()
        layers, in_ch = [], n_leads
        for out_ch in channels:
            layers.append(nn.Conv1d(in_ch, out_ch, kernel, padding=kernel // 2))
            if bn_dropout: layers.append(nn.BatchNorm1d(out_ch))
            layers += [nn.ReLU(), nn.MaxPool1d(pool)]
            if bn_dropout: layers.append(nn.Dropout(0.1))
            in_ch = out_ch
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(0.3) if bn_dropout else nn.Identity()
        self.fc = nn.Linear(in_ch, 1)

    def forward(self, x):
        return self.fc(self.drop(self.pool(self.features(x)).flatten(1))).squeeze(1)


# ----------------------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def predict(model, loader, criterion=None):
    model.eval(); ps, ys, losses = [], [], []
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        logits = model(xb)
        if criterion is not None:
            losses.append(criterion(logits, yb).item() * len(yb))
        ps.append(torch.sigmoid(logits).cpu().numpy()); ys.append(yb.cpu().numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return y, p, (sum(losses) / len(y) if losses else None)


def train_model(model, loaders, epochs=40, lr=1e-3, patience=8, verbose=True):
    y_tr = loaders['train'].dataset.labels
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(1 - y_tr).sum() / max(y_tr.sum(), 1)], device=DEVICE))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = {'train_loss': [], 'val_loss': [], 'val_auroc': []}
    best, state, best_ep, bad = -1, None, 0, 0
    for ep in range(1, epochs + 1):
        model.train(); tot, n = 0.0, 0
        for xb, yb in loaders['train']:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(); loss = crit(model(xb), yb); loss.backward(); opt.step()
            tot += loss.item() * len(yb); n += len(yb)
        yv, pv, vl = predict(model, loaders['val'], crit)
        auc = roc_auc_score(yv, pv)
        hist['train_loss'].append(tot / n); hist['val_loss'].append(vl); hist['val_auroc'].append(auc)
        flag = ''
        if auc > best:
            best, best_ep, bad, flag = auc, ep, 0, '  <- best'
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if verbose:
            print(f'  epoch {ep:02d} | train {tot / n:.4f} | val {vl:.4f} | val AUROC {auc:.4f}{flag}')
        if bad >= patience:
            if verbose: print(f'  early stop: no gain for {patience} epochs')
            break
    model.load_state_dict(state)
    return model, hist, best_ep


# ----------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------
def challenge_score(labels, outputs, fraction_capacity=0.05, num_permutations=200, seed=12345):
    """Same logic as compute_challenge_score() in helper_code.py (fewer permutations, for speed)."""
    labels = np.asarray(labels, dtype=float); outputs = np.asarray(outputs, dtype=float)
    n = len(labels); cap = int(fraction_capacity * n)
    rng = np.random.RandomState(seed); tp = fn = 0.0
    for _ in range(num_permutations):
        idx = rng.permutation(n)
        o = labels[idx][np.argsort(outputs[idx], kind='stable')[::-1]]
        tp += np.sum(o[:cap] == 1); fn += np.sum(o[cap:] == 1)
    return tp / (tp + fn) if tp + fn > 0 else float('nan')


def challenge_at_prevalence(labels, outputs, prevalence=0.02, n_rep=100, seed=0):
    """Challenge score if positives were only `prevalence` of the data (like the real Challenge):
    keep all negatives, sample positives, repeat and average."""
    labels = np.asarray(labels); outputs = np.asarray(outputs)
    pos, neg = np.where(labels == 1)[0], np.where(labels == 0)[0]
    n_pos = max(1, int(round(prevalence * len(neg) / (1 - prevalence))))
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    rng = np.random.RandomState(seed); scores = []
    for _ in range(n_rep):
        pi = rng.choice(pos, size=min(n_pos, len(pos)), replace=False)
        idx = np.concatenate([pi, neg])
        scores.append(challenge_score(labels[idx], outputs[idx], num_permutations=20, seed=rng.randint(1 << 30)))
    return float(np.mean(scores))


def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def evaluate(y, p, thr):
    y = np.asarray(y); p = np.asarray(p)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    two = len(np.unique(y)) > 1
    return {'N': len(y), 'Positives': int(y.sum()),
            'AUROC': roc_auc_score(y, p) if two else np.nan,
            'AUPRC': average_precision_score(y, p) if two else np.nan,
            'Sensitivity': tp / (tp + fn) if tp + fn else np.nan,
            'Specificity': tn / (tn + fp) if tn + fp else np.nan,
            'F1': f1_score(y, pred, zero_division=0),
            'Challenge @2%': challenge_at_prevalence(y, p) if two else np.nan,
            'Threshold': thr}


# ----------------------------------------------------------------------------------------------
# Fingerprint features (non-heart numbers)
# ----------------------------------------------------------------------------------------------
def band_fingerprint(x, fs):
    """Spectral-shape and texture numbers for one lead (1D). Works at any fs >= 70 Hz."""
    x = np.asarray(x, dtype=np.float64)
    f, p = sps.welch(x - x.mean(), fs=fs, nperseg=min(256, len(x)))
    def bp(lo, hi): return p[(f >= lo) & (f < hi)].sum()
    tot = bp(0.5, 35) + 1e-12
    d = np.abs(np.diff(x))
    return {'pow_0.5-5': np.log10(bp(0.5, 5) / tot + 1e-12), 'pow_5-15': np.log10(bp(5, 15) / tot + 1e-12),
            'pow_15-25': np.log10(bp(15, 25) / tot + 1e-12), 'pow_25-35': np.log10(bp(25, 35) / tot + 1e-12),
            'repeat_frac': float(np.mean(d < 1e-9 * (np.abs(x).max() + 1e-9))),
            'roughness': float(np.log10(np.std(np.diff(x, 2)) / (np.std(x) + 1e-12) + 1e-12))}


# ----------------------------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------------------------
def load_code15(c15_dir, preprocess, min_samples_out):
    """Load every code15_partN.pkl in c15_dir, run preprocess(x, fs) on each ECG, and drop records
    shorter than min_samples_out after preprocessing. Names get the prefix 'c15_' (no clash with SaMi-Trop IDs)."""
    import pickle, time
    from pathlib import Path
    metas, sigs = [], {}
    files = sorted(Path(c15_dir).glob('code15_part*.pkl'), key=lambda p: int(p.stem.replace('code15_part', '')))
    assert files, f'No code15_part*.pkl files in {c15_dir}. Run code15_download first.'
    t0 = time.time()
    for fpath in files:
        with open(fpath, 'rb') as fh:
            d = pickle.load(fh)
        m = d['meta'].copy()
        m['name'] = 'c15_' + m['name'].astype(str)
        for old, new in zip(d['meta']['name'].astype(str), m['name']):
            y = preprocess(np.asarray(d['signals'][old], dtype=np.float32), 400)
            if y.shape[-1] >= min_samples_out:
                sigs[new] = y
        del d
        metas.append(m[m.name.isin(sigs)])
        print(f'  {fpath.name}: {len(metas[-1])} ECGs ({int(metas[-1].label.sum())} positives)  [{time.time() - t0:.0f} s]')
    meta = pd.concat(metas, ignore_index=True)
    meta['source'] = 'CODE-15'
    return meta, sigs
