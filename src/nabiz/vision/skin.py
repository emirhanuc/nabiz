"""YCrCb renk uzayında eşiklemeyle deri maskesi (saf fonksiyon).

Eşikler ``configs/*.yaml`` içindeki ``vision.skin`` bölümünden gelir.
"""

from __future__ import annotations

import cv2
import numpy as np


def skin_mask(
    frame_bgr: np.ndarray, cr_min: int, cr_max: int, cb_min: int, cb_max: int
) -> np.ndarray:
    """Cr ve Cb kanallarını eşikleyerek deri piksellerini işaretler.

    Parlaklık (Y) eşiklenmez; böylece maske aydınlatma şiddetine daha az duyarlıdır.

    Args:
        frame_bgr: ``(H, W, 3)`` ``uint8`` BGR görüntü.
        cr_min: Cr alt sınırı (dahil).
        cr_max: Cr üst sınırı (dahil).
        cb_min: Cb alt sınırı (dahil).
        cb_max: Cb üst sınırı (dahil).

    Returns:
        ``(H, W)`` ``uint8`` maske: deri 255, diğer 0.
    """
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    lower = np.array([0, cr_min, cb_min], dtype=np.uint8)
    upper = np.array([255, cr_max, cb_max], dtype=np.uint8)
    return cv2.inRange(ycrcb, lower, upper)
