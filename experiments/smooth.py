# figure one
import numpy as np
from scipy import signal

from common import auroc, curvature


def extract(x, centres, n):
    return x[np.asarray(centres)[:, None] + np.arange(-n // 2, n - n // 2)]


def align_to_peak(x, times, half=90):
    """Shift ground-truth times onto the spike-triggered average peak."""
    ok = (times > half) & (times < len(x) - half)
    sta = x[times[ok][:2000, None] + np.arange(-half, half)].mean(0)
    return times + int(np.argmax(np.abs(sta))) - half


def spike_noise_clips(x, fs, gt_times, rng, window_ms=2.0, guard_ms=3.0,
                      noise_max=3.5, max_clips=3000):
    """Spike clips on isolated GT spikes, and quiet clips away from all of them."""
    n = int(round(window_ms * 1e-3 * fs))
    gt = np.sort(gt_times)
    t = align_to_peak(x, gt)
    t = t[(t > 2 * n) & (t < len(x) - 2 * n)]
    t = t[np.r_[np.diff(t) > n, True]]
    if len(t) > max_clips:
        t = np.sort(rng.choice(t, max_clips, replace=False))
    spikes = extract(x, t, n)

    cand = rng.integers(2 * n, len(x) - 2 * n, 12 * len(spikes))
    j = np.clip(np.searchsorted(gt, cand), 1, len(gt) - 1)
    dist = np.minimum(np.abs(cand - gt[j - 1]), np.abs(cand - gt[j]))
    noise = extract(x, cand[dist > guard_ms * 1e-3 * fs], n)
    noise = noise[np.abs(noise).max(1) < noise_max][:len(spikes)]
    return spikes, noise, t


def class_summary(spikes, noise, rng):
    k_s, k_n = curvature(spikes), curvature(noise)
    return dict(
        kappa_spike=k_s.mean(), kappa_noise=k_n.mean(),
        kappa_shuffled=curvature(rng.permuted(spikes, axis=1)).mean(),
        auroc=auroc(k_s, k_n))


def smoothness_index(w):
    """Lag-1 cosine of the first difference; independent of the embedding."""
    d = np.diff(np.atleast_2d(w), axis=1)
    a, b = d[:, :-1], d[:, 1:]
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    return (a * b).sum(1) / np.maximum(den, 1e-12)


def kappa_from_smoothness(rho):
    """Theoretical curvature for a given step-to-step cosine."""
    return 1 - np.arccos(np.clip(rho, -1, 1)) / np.pi


def partial_shuffle(w, frac, rng):
    """Permute a random fraction of the sample positions in each clip."""
    out = np.atleast_2d(w).copy()
    m = int(round(frac * out.shape[1]))
    if m >= 2:
        for row in out:
            idx = rng.choice(len(row), m, replace=False)
            row[idx] = row[rng.permutation(idx)]
    return out


def shuffle_dose(w, rng, fracs=(0, 0.1, 0.2, 0.35, 0.5, 0.75, 1)):
    return np.array([curvature(partial_shuffle(w, f, rng)).mean()
                     for f in fracs])


def phase_randomize(w, rng):
    """Surrogate with the same power spectrum and random phases."""
    F = np.fft.rfft(w, axis=1)
    phase = rng.uniform(0, 2 * np.pi, F.shape)
    phase[:, 0] = 0
    if w.shape[1] % 2 == 0:
        phase[:, -1] = 0
    return np.fft.irfft(np.abs(F) * np.exp(1j * phase), n=w.shape[1], axis=1)


def split_half(kappa, rng):
    """Mean curvature of two random halves."""
    p = rng.permutation(len(kappa))
    h = len(kappa) // 2
    return kappa[p[:h]].mean(), kappa[p[h:2 * h]].mean()


def decimation(spikes, factors=(1, 2, 3, 4, 6)):
    """Mean curvature keeping every k-th sample, with no anti-alias filter."""
    offset = spikes.shape[1] // 2
    return {k: curvature(spikes[:, offset % k::k]).mean()
            for k in factors if spikes[:, offset % k::k].shape[1] >= 8}


def power_spectra(x, fs, spike_times, noise_times, n):
    """Mean power spectra on a Nyquist-normalised frequency axis."""
    grid = np.linspace(0, 1, 121)
    out = [grid]
    for times in (spike_times, noise_times):
        f, p = signal.welch(extract(x, times, n), fs, nperseg=n, axis=-1)
        out.append(np.interp(grid, f / (fs / 2), p.mean(0)))
    return out


def autocorrelation(w, max_lag):
    w = w - w.mean(1, keepdims=True)
    den = np.maximum((w * w).sum(1), 1e-12)
    return np.array([((w[:, :w.shape[1] - lag] * w[:, lag:]).sum(1) / den).mean()
                     for lag in range(max_lag + 1)])


def jump_ratio(w):
    """Largest one-sample jump relative to clip range."""
    return (np.abs(np.diff(w, axis=1)).max(1)
            / np.maximum(np.ptp(w, axis=1), 1e-12))


def fwhm_samples(template):
    """Width at half maximum of the dominant deflection, in samples."""
    c = int(np.argmax(np.abs(template)))
    y = np.sign(template[c]) * template
    return signal.peak_widths(y, [c], rel_height=0.5,
                              prominence_data=(np.array([y[c]]),
                                               np.array([0]),
                                               np.array([len(y) - 1])))[0][0]


def same_direction_probability(w):
    """P(consecutive differences share a sign) at each time point."""
    d = np.diff(w, axis=1)
    return (d[:, :-1] * d[:, 1:] > 0).mean(0)
