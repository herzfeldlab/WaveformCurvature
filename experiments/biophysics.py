# figure one
import numpy as np


def _vtrap(x, y):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.abs(x / y) < 1e-6, y * (1 - x / y / 2),
                        x / (1 - np.exp(-x / y)))


def _rates(V):
    return (0.1 * _vtrap(V + 40, 10), 4 * np.exp(-(V + 65) / 18),
            0.07 * np.exp(-(V + 65) / 20), 1 / (1 + np.exp(-(V + 35) / 10)),
            0.01 * _vtrap(V + 55, 10), 0.125 * np.exp(-(V + 65) / 80))


def extracellular_spike(temperature_c, radius_um=2.0, distance_um=40.0,
                        Ra=100.0, length_um=4000.0, dx_um=20.0, dt_ms=0.001,
                        duration_ms=4.0, sigma=0.3):
    """V_e of an unmyelinated axon, sampled at 1/dt. Q10 = 3."""
    phi = 3.0 ** ((temperature_c - 6.3) / 10)
    N = int(length_um / dx_um)
    lam = (radius_um * 1e-4) / (2 * Ra * 1e-6) * 1e8 / 1e3 / dx_um ** 2
    V = np.full(N, -65.0)
    am, bm, ah, bh, an, bn = _rates(V)
    m, h, n = am / (am + bm), ah / (ah + bh), an / (an + bn)
    x = (np.arange(N) - N // 2) * dx_um
    r_cm = np.sqrt(distance_um ** 2 + x ** 2) * 1e-4
    area = 2 * np.pi * (radius_um * 1e-4) * (dx_um * 1e-4)
    weight = area * 1e-6 / (4 * np.pi * (sigma * 1e-2) * r_cm) * 1e6
    stimulus = np.zeros(N)
    stimulus[:10] = 1500.0
    ve = np.zeros(int(duration_ms / dt_ms))
    for k in range(len(ve)):
        am, bm, ah, bh, an, bn = _rates(V)
        m += dt_ms * phi * (am * (1 - m) - bm * m)
        h += dt_ms * phi * (ah * (1 - h) - bh * h)
        n += dt_ms * phi * (an * (1 - n) - bn * n)
        ionic = (120 * m ** 3 * h * (V - 50) + 36 * n ** 4 * (V + 77)
                 + 0.3 * (V + 54.387))
        padded = np.pad(V, 1, mode="edge")
        axial = lam * (padded[2:] - 2 * V + padded[:-2])
        V = V + dt_ms * (axial - ionic + (k * dt_ms < 0.15) * stimulus)
        ve[k] = weight @ axial
    return ve - ve[:50].mean()


def bandwidth_khz(ve, dt_ms=0.001, fraction=0.95):
    """Frequency below which `fraction` of the spike's power lies."""
    c = int(np.argmax(np.abs(ve)))
    half = int(round(1 / dt_ms))
    seg = ve[max(c - half, 0):c + half]
    seg = (seg - seg.mean()) * np.hanning(len(seg))
    power = np.abs(np.fft.rfft(seg, 1 << 16)) ** 2
    freqs = np.fft.rfftfreq(1 << 16, dt_ms)
    return freqs[np.searchsorted(np.cumsum(power) / power.sum(), fraction)]
