# figure one
import numpy as np
from scipy import signal
from scipy.stats import rankdata


def turn_angles(w, delay=2, dim=None):
    """Angles between successive steps of the delay-embedded trajectory.

    w: (n,) or (clips, n). dim defaults to n // 4. Angles next to a
    zero-length step are NaN.
    """
    w = np.atleast_2d(np.asarray(w, float))
    n = w.shape[1]
    dim = dim or max(2, n // 4)
    m = n - (dim - 1) * delay
    if m < 3:
        return np.full((len(w), 1), np.nan)
    idx = np.arange(m)[:, None] + delay * np.arange(dim)[None, :]
    steps = np.diff(w[:, idx], axis=1)
    norm = np.linalg.norm(steps, axis=-1)
    a, b = steps[:, :-1], steps[:, 1:]
    den = norm[:, :-1] * norm[:, 1:]
    valid = (norm[:, :-1] > 1e-10) & (norm[:, 1:] > 1e-10)
    cos = (a * b).sum(-1) / np.where(valid, den, 1.0)
    return np.where(valid, np.arccos(np.clip(cos, -1, 1)), np.nan)


def curvature(w, delay=2, dim=None):
    """1 - mean(turn angle) / pi. Higher is smoother; white noise is about 1/3."""
    ang = turn_angles(w, delay, dim)
    count = np.isfinite(ang).sum(1)
    mean = np.nansum(ang, axis=1) / np.maximum(count, 1)
    k = np.where(count > 0, 1.0 - mean / np.pi, np.nan)
    return k[0] if np.ndim(w) == 1 else k


def auroc(pos, neg):
    """P(pos > neg), ties counted half. NaNs are ignored."""
    pos, neg = (np.asarray(v, float) for v in (pos, neg))
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if not len(pos) or not len(neg):
        return np.nan
    ranks = rankdata(np.r_[pos, neg])[:len(pos)]
    return (ranks.sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def folded_auroc(pos, neg):
    """Direction-free separability, max(AUROC, 1 - AUROC)."""
    a = auroc(pos, neg)
    return max(a, 1 - a) if np.isfinite(a) else np.nan


def mad_sigma(x):
    return np.median(np.abs(x - np.median(x))) / 0.6745


def highpass_normalize(x, fs, cutoff=300.0):
    """Zero-phase high-pass (None = raw), centred, in units of MAD sigma."""
    y = np.asarray(x, float)
    if cutoff is not None:
        sos = signal.butter(3, cutoff, "high", fs=fs, output="sos")
        y = signal.sosfiltfilt(sos, y)
    return (y - np.median(y)) / mad_sigma(y)
