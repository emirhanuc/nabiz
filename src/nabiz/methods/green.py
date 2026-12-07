"""GREEN: yeşil kanal taban çizgisi yöntemi.

Kaynak: W. Verkruysse, L. O. Svaasand, J. S. Nelson, "Remote plethysmographic imaging using
ambient light", Optics Express 16(26), 2008.
"""

from __future__ import annotations

import numpy as np


def green(rgb: np.ndarray, fs: float) -> np.ndarray:
    """Yeşil kanalı ortalamasına göre normalize ederek nabız sinyali olarak döndürür.

    Args:
        rgb: ``(T, 3)`` RGB sinyali (NaN içermez).
        fs: Örnekleme frekansı (Hz); arayüz uyumu için, kullanılmaz.

    Returns:
        ``(T,)`` ``G / mean(G) - 1``.
    """
    g = np.asarray(rgb, dtype=np.float64)[:, 1]
    return g / g.mean() - 1.0
