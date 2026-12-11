# figure three
import importlib
from contextlib import contextmanager

import mountainsort5 as ms5
import numpy as np
from waveform_curvature import waveform_curvature

T1 = T2 = 20
MIN_NULL = 50
SCHEMES = [importlib.import_module(f"mountainsort5.schemes.sorting_scheme{i}")
           for i in (1, 2)]


def neighbor_table(locs, n_neighbors=2):
    d = np.linalg.norm(locs[:, None] - locs[None], axis=2)
    np.fill_diagonal(d, -1.0)
    return np.argsort(d, axis=1)[:, :min(n_neighbors + 1, len(locs))]


def event_curvature(traces, t, c, neighbors, batch=20000):
    """Curvature of the neighbourhood-averaged, amplitude-normalised snippet."""
    offsets = np.arange(-T1, T2)
    out = np.empty(len(t))
    for i in range(0, len(t), batch):
        idx = t[i:i + batch, None] + offsets
        chans = neighbors[c[i:i + batch]][:, None, :]
        w = np.asarray(traces[idx[:, :, None], chans], np.float32).mean(axis=2)
        w /= np.maximum(np.abs(w).max(axis=1, keepdims=True), 1e-12)
        out[i:i + batch] = waveform_curvature(w)
    return out


def fdr_select(scores, null, q):
    """Largest top-k whose (null count >= k-th score) / k is at most q."""
    keep = np.zeros(len(scores), bool)
    idx = np.flatnonzero(np.isfinite(scores))
    null = np.sort(null[np.isfinite(null)])
    order = idx[np.argsort(-scores[idx], kind="stable")]
    n_null = len(null) - np.searchsorted(null, scores[order])
    good = np.flatnonzero(n_null / np.arange(1, len(order) + 1) <= q)
    if len(good):
        keep[order[:good[-1] + 1]] = True
    return keep


def far_from(x, events, zone):
    """True where x is more than `zone` samples from every event (sorted)."""
    if not len(events):
        return np.ones(len(x), bool)
    i = np.searchsorted(events, x)
    left = events[np.clip(i - 1, 0, len(events) - 1)]
    right = events[np.clip(i, 0, len(events) - 1)]
    return np.minimum(np.abs(x - left), np.abs(x - right)) > zone


class Curator:
    """Wraps a detector. mode: "none", "wc", or "amp" (amplitude control)."""

    def __init__(self, detect_spikes, mode, std_thr, q=None, n_bins=3, zone=30):
        self.detect, self.mode, self.std_thr = detect_spikes, mode, std_thr
        self.q, self.n_bins, self.zone = q, n_bins, zone
        self.stats = dict(detected=0, kept=0, band=0, band_kept=0, skipped=0)

    def __call__(self, traces, **kw):
        t, c = self.detect(traces=traces, **kw)
        keep = np.ones(len(t), bool)
        sign = kw["detect_sign"]
        if self.mode != "none" and sign != 0 and len(t):
            t64, c64 = t.astype(np.int64), c.astype(np.int64)
            amp = sign * np.asarray(traces[t64, c64], np.float32)
            band = np.flatnonzero(amp < self.std_thr)
            if len(band):
                strong = np.sort(t64[amp >= self.std_thr])
                selected = self._select(traces, t64[band], c64[band],
                                        amp[band], strong, kw)
                if selected is None:
                    self.stats["skipped"] += 1
                    selected = np.ones(len(band), bool)
                keep[band[~selected]] = False
                self.stats["band"] += len(band)
                self.stats["band_kept"] += int(selected.sum())
        self.stats["detected"] += len(t)
        self.stats["kept"] += int(keep.sum())
        return t[keep], c[keep]

    def _select(self, traces, t, c, amp, strong, kw):
        sign = kw["detect_sign"]
        neighbors = neighbor_table(np.asarray(kw["channel_locations"], float))
        far = far_from(t, strong, self.zone)
        scores = np.full(len(t), np.nan)
        scores[far] = event_curvature(traces, t[far], c[far], neighbors)

        # Null: the same detector on the opposite polarity.
        tn, cn = self.detect(traces=traces, **{**kw, "detect_sign": -sign})
        tn, cn = tn.astype(np.int64), cn.astype(np.int64)
        an = -sign * np.asarray(traces[tn, cn], np.float32)
        ok = (an < self.std_thr) & far_from(tn, strong, self.zone)
        if ok.sum() < MIN_NULL:
            return None
        tn, cn, an = tn[ok], cn[ok], an[ok]
        null = event_curvature(traces, tn, cn, neighbors)

        edges = np.linspace(kw["detect_threshold"], self.std_thr, self.n_bins + 1)
        bin_c, bin_n = (np.clip(np.digitize(a, edges) - 1, 0, self.n_bins - 1)
                        for a in (amp, an))
        selected = np.zeros(len(t), bool)
        for b in range(self.n_bins):
            members = bin_c == b
            matched = null[bin_n == b]
            selected[members] = fdr_select(
                scores[members],
                matched if len(matched) >= MIN_NULL else null, self.q)

        if self.mode == "amp":
            k = selected.sum()
            selected = np.zeros(len(t), bool)
            selected[np.argsort(-amp, kind="stable")[:k]] = True
        return selected


@contextmanager
def patched_detector(curator):
    originals = [s.detect_spikes for s in SCHEMES]
    try:
        for s in SCHEMES:
            s.detect_spikes = curator
        yield curator
    finally:
        for s, f in zip(SCHEMES, originals):
            s.detect_spikes = f


def sort_condition(recording, detect_spikes, mode="none", low=5.5, q=None,
                   std_thr=5.5, n_bins=3, zone_ms=1.0, training_sec=None):
    """Run Mountainsort5 scheme 2 under one curation condition."""
    zone = int(round(zone_ms * 1e-3 * recording.get_sampling_frequency()))
    curator = Curator(detect_spikes, mode, std_thr, q, n_bins, zone)
    params = ms5.Scheme2SortingParameters(
        phase1_detect_channel_radius=200, detect_channel_radius=50,
        phase1_detect_threshold=low, detect_threshold=low,
        snippet_T1=T1, snippet_T2=T2, training_duration_sec=training_sec)
    with patched_detector(curator):
        sorting = ms5.sorting_scheme2(recording=recording,
                                      sorting_parameters=params)
    return sorting, curator.stats


def best_unit_score(sorting, gt_sec, tolerance_sec):
    """Accuracy, recall and precision of the best-matching unit."""
    fs = sorting.get_sampling_frequency()
    gt = np.sort(gt_sec)
    best = dict(accuracy=0.0, recall=0.0, precision=0.0)
    for unit in sorting.unit_ids:
        st = np.sort(sorting.get_unit_spike_train(unit)) / fs
        tp = int((~far_from(gt, st, tolerance_sec)).sum())
        fp = int(far_from(st, gt, tolerance_sec).sum())
        accuracy = tp / max(len(gt) + fp, 1)
        if accuracy > best["accuracy"]:
            best = dict(accuracy=accuracy, recall=tp / max(len(gt), 1),
                        precision=tp / max(tp + fp, 1))
    return best
