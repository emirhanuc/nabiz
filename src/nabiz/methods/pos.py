"""POS: Plane-Orthogonal-to-Skin rPPG.

Kaynak: W. Wang, A. C. den Brinker, S. Stuijk, G. de Haan, "Algorithmic principles of remote
PPG", IEEE Trans. Biomed. Eng. 64(7), 2017 (Algoritma 1).

Her ``l`` uzunluklu kayan pencerede (1 örnek kaydırmalı): zamansal normalizasyon
``Cn = C / μ(C)``, deri tonuna dik düzleme izdüşüm ``S = P Cn`` (``P = [[0, 1, -1], [-2, 1, 1]]``),
alfa ayarı ``h = S1 + (σ(S1)/σ(S2)) S2``; ortalaması çıkarılmış ``h`` overlap-add ile toplanır.
"""

from __future__ import annotations

import numpy as np

_P = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])
_EPS = 1e-12


def pos(rgb: np.ndarray, fs: float, window_sec: float) -> np.ndarray:
    """POS nabız sinyali.

    Args:
        rgb: ``(T, 3)`` RGB sinyali (NaN içermez).
        fs: Örnekleme frekansı (Hz).
        window_sec: Pencere uzunluğu (saniye); makalede 1.6 s (20 fps'te 32 kare).

    Returns:
        ``(T,)`` nabız sinyali.

    Raises:
        ValueError: Sinyal bir pencereden kısaysa.
    """
    c = np.asarray(rgb, dtype=np.float64)
    n = c.shape[0]
    win = int(np.ceil(window_sec * fs))
    if n < win:
        raise ValueError(f"Sinyal ({n}) pencereden ({win}) kısa")
    h = np.zeros(n)
    for m in range(n - win + 1):
        seg = c[m : m + win]
        cn = seg / (seg.mean(axis=0) + _EPS)
        s = cn @ _P.T  # (win, 2)
        hw = s[:, 0] + (s[:, 0].std() / (s[:, 1].std() + _EPS)) * s[:, 1]
        h[m : m + win] += hw - hw.mean()
    return h
