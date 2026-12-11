# figure two + three

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import false_discovery_control, mannwhitneyu

from common import curvature, folded_auroc

ARTIFACTS = ("time_permuted", "spike_collision", "high_amplitude_noise",
             "electrical_transient")


def centred_curvature(w, delay=2, dim=25):
    """Curvature with the embedding window centred on the clip."""
    w = np.atleast_2d(w)
    start = max(0, (w.shape[1] - (dim - 1) * delay) // 2)
    return curvature(w[:, start:], delay, dim)


def shape_metrics(w, fs, noise_std=None):
    """Curvature plus standard waveform-shape baselines for one clip."""
    w = np.asarray(w, float)
    peak = np.abs(w).max()
    prominence = max(0.2 * peak, 1e-10)
    trough = int(np.argmin(w))
    post = w[trough:]
    edge = w[:max(1, int(0.1 * len(w)))]
    has_post = len(post) >= 2
    return dict(
        waveform_curvature=centred_curvature(w)[0],
        n_peaks=len(find_peaks(w, prominence=prominence)[0]),
        n_troughs=len(find_peaks(-w, prominence=prominence)[0]),
        repol_ratio=(post.max() / abs(w[trough])
                     if has_post and abs(w[trough]) > 1e-10 else np.nan),
        duration_ms=np.argmax(post) / fs * 1e3 if has_post else np.nan,
        baseline_flatness=np.abs(edge).max() / peak if peak > 1e-10 else np.nan,
        snr=(np.ptp(w) / (2 * noise_std)
             if noise_std and noise_std > 1e-10 else np.nan),
    )


def noise_pool(recording, sorting, channel_id, length, rng, n=200,
               exclusion_ms=2.0, max_tries=6000):
    """Random snippets away from every sorted spike."""
    fs = recording.get_sampling_frequency()
    excl = int(exclusion_ms * fs / 1000)
    trains = [sorting.get_unit_spike_train(u) for u in sorting.get_unit_ids()]
    spikes = np.sort(np.concatenate(trains)) if trains else np.empty(0)
    high = max(excl + 1, recording.get_num_frames() - length - excl)

    pool = []
    for _ in range(max_tries):
        if len(pool) == n:
            break
        start = int(rng.integers(excl, high))
        lo, hi = np.searchsorted(spikes, [start - excl, start + length + excl])
        if hi > lo:
            continue
        seg = recording.get_traces(channel_ids=[channel_id], start_frame=start,
                                   end_frame=start + length).ravel()
        if len(seg) == length:
            pool.append(seg.astype(float))
    return np.stack(pool) if pool else None


def _noise(pool, n, rng, ptp=None):
    if pool is None:
        return np.zeros(n)
    snip = pool[rng.integers(len(pool))][:n].copy()
    snip = np.pad(snip, (0, n - len(snip)), mode="edge")
    if ptp is not None and snip.std() > 1e-10:
        snip *= ptp / 4 / snip.std()
    return snip


def _collision(w, other, pool, rng):
    """Add a second spike with its own kinetics, sub-sample phase and amplitude."""
    n = len(w)
    t = np.arange(n, dtype=float)
    centre = (n - 1) / 2
    second = np.interp(centre + (t - centre) / rng.uniform(0.85, 1.15), t, other)
    second = np.interp(t - rng.uniform(), t, second)
    first_offset = min(6, max(1, n - 3))
    offset = int(rng.integers(first_offset, max(first_offset + 1, n - 2)))
    out = _noise(pool, n, rng) + w
    out[offset:] += rng.uniform(0.5, 1.0) * second[:n - offset]
    return out


def make_artifacts(w, pool, rng, other=None):
    """One artifact of each type. `other` is a second unit's waveform."""
    w = np.asarray(w, float)
    n, ptp = len(w), np.ptp(w)
    t = np.arange(n, dtype=float)
    onset = int(rng.integers(0, max(1, n // 2)))
    tau = max(3.0, (n - onset) / 4)
    step = np.where(t >= onset, ptp * np.exp(-(t - onset) / tau), 0.0)
    return dict(
        time_permuted=rng.permutation(w),
        spike_collision=_collision(w, w if other is None else other, pool, rng),
        high_amplitude_noise=_noise(pool, n, rng, ptp=ptp),
        electrical_transient=_noise(pool, n, rng) + step,
    )


def score_clips(clips, fs, pool, rng, noise_std=None, others=None):
    """Metric table for spike clips and their artifacts."""
    rows = []
    for i, w in enumerate(clips):
        other = None if others is None else others[rng.integers(len(others))]
        classes = {"spike": w, **make_artifacts(w, pool, rng, other)}
        rows += [dict(spike_idx=i, cls=name,
                      **shape_metrics(x, fs, noise_std))
                 for name, x in classes.items()]
    return pd.DataFrame(rows)


def extract_clip(recording, sample, channel_id, ms_before, clip_ms):
    fs = recording.get_sampling_frequency()
    length = int(round(fs * clip_ms / 1000))
    start = int(sample) - int(round(fs * ms_before / 1000))
    if start < 0 or start + length > recording.get_num_frames():
        return None
    return recording.get_traces(channel_ids=[channel_id], start_frame=start,
                                end_frame=start + length).ravel().astype(float)


def alignment_conditions(clip_ms=3.0):
    """(ms_before, clip_ms): move the trough within a fixed-length clip."""
    return [(float(m), clip_ms) for m in np.arange(-2.0, 5.5, 0.5)]


def window_conditions():
    """(ms_before, clip_ms): grow a trough-centred clip from 1 to 6 ms."""
    return [(float(m) / 2, float(m)) for m in np.arange(1.0, 6.5, 0.5)]


def clip_sweep(recording, spike_samples, channel_id, pool, conditions, rng,
               noise_std=None, others=None):
    """All metrics for every (ms_before, clip_ms) condition."""
    fs = recording.get_sampling_frequency()
    tables = []
    for ms_before, clip_ms in conditions:
        clips = [extract_clip(recording, s, channel_id, ms_before, clip_ms)
                 for s in spike_samples]
        clips = [c for c in clips if c is not None]
        if len(clips) >= 5:
            table = score_clips(clips, fs, pool, rng, noise_std, others)
            tables.append(table.assign(ms_before=ms_before, clip_ms=clip_ms))
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def embedding_grid(clips, pool, rng, others=None, dims=range(1, 51),
                   delays=range(1, 11)):
    """Per-clip curvature across embedding dimension and delay."""
    sets = {"spike": np.asarray(clips, float)}
    made = [make_artifacts(
        w, pool, rng,
        None if others is None else others[rng.integers(len(others))])
        for w in sets["spike"]]
    sets.update({a: np.stack([m[a] for m in made]) for a in ARTIFACTS})
    n = sets["spike"].shape[1]
    rows = []
    for dim in dims:
        for delay in delays:
            if (dim - 1) * delay >= n - 2:
                continue
            for cls, x in sets.items():
                k = centred_curvature(x, delay, dim)
                rows.append(pd.DataFrame(dict(dim=dim, delay=delay, cls=cls,
                                              waveform_curvature=k)))
    return pd.concat(rows, ignore_index=True)



def separability(table, metrics, by=()):
    """Folded AUROC of spikes vs each artifact type, within each `by` group."""
    rows = []
    groups = table.groupby(list(by)) if by else [((), table)]
    for key, group in groups:
        spikes = group[group.cls == "spike"]
        for artifact in ARTIFACTS:
            art = group[group.cls == artifact]
            for metric in metrics:
                rows.append(dict(zip(by, key), artifact=artifact, metric=metric,
                                 auroc=folded_auroc(spikes[metric], art[metric])))
    return pd.DataFrame(rows)


def metric_summary(table, metrics):
    """Spikes vs all artifacts pooled: effect sizes and BH-corrected p-values."""
    rows = []
    for m in metrics:
        a = table.loc[table.cls == "spike", m].dropna().to_numpy(float)
        b = table.loc[table.cls != "spike", m].dropna().to_numpy(float)
        if min(len(a), len(b)) < 20:
            continue
        u, p = mannwhitneyu(a, b)
        pooled = np.sqrt((a.var() + b.var()) / 2)
        rows.append(dict(
            metric=m, auroc=folded_auroc(a, b), p=p,
            cohens_d=(a.mean() - b.mean()) / pooled if pooled > 1e-10 else np.nan,
            rank_biserial=1 - 2 * u / (len(a) * len(b))))
    out = pd.DataFrame(rows)
    if len(out):
        out["q"] = false_discovery_control(out.p)
    return out


def snr_quartiles(table):
    """Curvature separability within quartiles of spike SNR."""
    spikes = table[table.cls == "spike"].dropna(subset=["snr"])
    art = table.loc[table.cls != "spike", "waveform_curvature"]
    bins = pd.qcut(spikes.snr, 4, duplicates="drop")
    return pd.DataFrame([
        dict(snr_range=str(b), mean_snr=g.snr.mean(),
             auroc=folded_auroc(g.waveform_curvature, art))
        for b, g in spikes.groupby(bins, observed=True)])
