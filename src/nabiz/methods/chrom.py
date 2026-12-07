"""CHROM: krominans tabanlı rPPG.

Kaynak: G. de Haan, V. Jeanne, "Robust pulse rate from chrominance-based rPPG",
IEEE Trans. Biomed. Eng. 60(10), 2013.

Pencereli uygulama: her pencerede kanallar ortalamaya bölünür, iki krominans sinyali
``X = 3R - 2G`` ve ``Y = 1.5R + G - 1.5B`` bant geçirenden geçirilir,
``S = Xf - (σ(Xf)/σ(Yf)) Yf`` hesaplanır; pencereler Hann ile ağırlıklandırılıp %50 örtüşmeyle
toplanır (overlap-add).
"""

from __future__ import annotations

import numpy as np

from nabiz.signal.filters import bandpass_zero_phase, butter_bandpass_sos

_EPS = 1e-12


def chrom(
    rgb: np.ndarray, fs: float, window_sec: float, low_hz: float, high_hz: float, order: int
) -> np.ndarray:
    """CHROM nabız sinyali.

    Args:
        rgb: ``(T, 3)`` RGB sinyali (NaN içermez).
        fs: Örnekleme frekansı (Hz).
        window_sec: Pencere uzunluğu (saniye); çift örnek sayısına yuvarlanır.
        low_hz: Pencere içi bant geçirenin alt sınırı.
        high_hz: Pencere içi bant geçirenin üst sınırı.
        order: Butterworth derecesi.

    Returns:
        ``(T,)`` nabız sinyali (son eksik yarım pencere sıfır kalabilir).

    Raises:
        ValueError: Sinyal bir pencereden kısaysa.
    """
    c = np.asarray(rgb, dtype=np.float64)
    n = c.shape[0]
    win = int(np.ceil(window_sec * fs))
    win += win % 2
    if n < win:
        raise ValueError(f"Sinyal ({n}) pencereden ({win}) kısa")
    hop = win // 2
    sos = butter_bandpass_sos(low_hz, high_hz, fs, order)
    hann = np.hanning(win)
    out = np.zeros(n)
    for start in range(0, n - win + 1, hop):
        seg = c[start : start + win]
        cn = seg / (seg.mean(axis=0) + _EPS)
        x = 3.0 * cn[:, 0] - 2.0 * cn[:, 1]
        y = 1.5 * cn[:, 0] + cn[:, 1] - 1.5 * cn[:, 2]
        xf = bandpass_zero_phase(x, sos)
        yf = bandpass_zero_phase(y, sos)
        alpha = xf.std() / (yf.std() + _EPS)
        out[start : start + win] += (xf - alpha * yf) * hann
    return out
