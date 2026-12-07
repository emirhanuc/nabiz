"""Landmark'lardan ROI poligonları ve ikili maskeler (saf fonksiyonlar).

ROI tanımları (landmark indeksleri) ``configs/*.yaml`` içindeki ``vision.rois`` bölümünden gelir.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import cv2
import numpy as np


def roi_polygons(
    landmarks: np.ndarray, roi_indices: Mapping[str, Sequence[int]]
) -> dict[str, np.ndarray]:
    """Landmark dizisinden her ROI için poligon köşelerini seçer.

    Args:
        landmarks: ``(N, 2)`` piksel koordinatları (x, y).
        roi_indices: ROI adı -> sıralı landmark indeksleri.

    Returns:
        ROI adı -> ``(k, 2)`` ``int32`` poligon köşeleri (``roi_indices`` sırasıyla).

    Raises:
        IndexError: Bir indeks landmark sayısını aşarsa.
    """
    pts = np.asarray(landmarks)
    return {name: np.rint(pts[list(idx)]).astype(np.int32) for name, idx in roi_indices.items()}


def polygon_mask(shape: tuple[int, int], polygon: np.ndarray) -> np.ndarray:
    """Poligonun içini dolduran ikili maske üretir.

    Args:
        shape: Maske boyutu ``(yükseklik, genişlik)``.
        polygon: ``(k, 2)`` köşe koordinatları (x, y). Görüntü dışına taşan kısımlar kırpılır.

    Returns:
        ``uint8`` maske: poligon içi 255, dışı 0.
    """
    mask = np.zeros(shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [np.asarray(polygon, dtype=np.int32).reshape(-1, 1, 2)], 255)
    return mask


def roi_masks(shape: tuple[int, int], polygons: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Birden fazla poligon için ikili maskeler üretir.

    Args:
        shape: Maske boyutu ``(yükseklik, genişlik)``.
        polygons: ROI adı -> poligon köşeleri.

    Returns:
        ROI adı -> ``uint8`` maske (aynı sırada).
    """
    return {name: polygon_mask(shape, poly) for name, poly in polygons.items()}
