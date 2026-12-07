"""Maskelenmiş bölgelerden ortalama RGB çıkarımı (saf fonksiyonlar)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np


def valid_mask(roi_mask: np.ndarray, skin: np.ndarray | None) -> np.ndarray:
    """ROI maskesini (varsa) deri maskesiyle kesiştirir.

    Args:
        roi_mask: ``(H, W)`` ``uint8`` ROI maskesi.
        skin: ``(H, W)`` ``uint8`` deri maskesi; ``None`` ise yalnızca ROI kullanılır.

    Returns:
        ``(H, W)`` ``uint8`` geçerli piksel maskesi.
    """
    return roi_mask if skin is None else cv2.bitwise_and(roi_mask, skin)


def mean_rgb(
    frame_bgr: np.ndarray,
    roi_masks: Sequence[np.ndarray],
    skin: np.ndarray | None,
    min_pixels: int,
) -> np.ndarray:
    """Her ROI'nin geçerli piksellerinin ortalama rengini hesaplar.

    Geçerli piksel = ROI maskesi ∩ deri maskesi (``skin`` ``None`` değilse).

    Args:
        frame_bgr: ``(H, W, 3)`` BGR görüntü.
        roi_masks: ROI başına ``(H, W)`` ``uint8`` maskeler.
        skin: ``(H, W)`` ``uint8`` deri maskesi ya da ``None``.
        min_pixels: Bundan az geçerli piksel varsa o ROI ``NaN`` olur.

    Returns:
        ``(n_roi, 3)`` ``float64`` dizi, kanal sırası **RGB**.
    """
    out = np.full((len(roi_masks), 3), np.nan, dtype=np.float64)
    for i, roi in enumerate(roi_masks):
        m = valid_mask(roi, skin)
        if cv2.countNonZero(m) < min_pixels:
            continue
        b, g, r, _ = cv2.mean(frame_bgr, mask=m)
        out[i] = (r, g, b)
    return out


def skin_coverage(roi_masks: Sequence[np.ndarray], skin: np.ndarray) -> np.ndarray:
    """Her ROI'de deri maskesinden geçen piksel oranı: ``|ROI ∩ deri| / |ROI|``.

    Args:
        roi_masks: ROI başına ``(H, W)`` ``uint8`` maskeler.
        skin: ``(H, W)`` ``uint8`` deri maskesi.

    Returns:
        ``(n_roi,)`` oranlar ``[0, 1]``; boş ROI için NaN.
    """
    out = np.full(len(roi_masks), np.nan)
    for i, roi in enumerate(roi_masks):
        n = cv2.countNonZero(roi)
        if n:
            out[i] = cv2.countNonZero(cv2.bitwise_and(roi, skin)) / n
    return out


@dataclass(frozen=True)
class MaskVariants:
    """Aynı kareden iki maske varyantı.

    Attributes:
        rgb_skin: ``(n_roi, 3)`` ROI ∩ deri maskesiyle ortalama RGB.
        rgb_noskin: ``(n_roi, 3)`` yalnızca ROI maskesiyle ortalama RGB.
        skin_coverage: ``(n_roi,)`` deri kapsama oranı.
    """

    rgb_skin: np.ndarray
    rgb_noskin: np.ndarray
    skin_coverage: np.ndarray


def extract_variants(
    frame_bgr: np.ndarray, roi_masks: Sequence[np.ndarray], skin: np.ndarray, min_pixels: int
) -> MaskVariants:
    """Maskeli ve maskesiz varyantları ve deri kapsamasını hesaplar.

    Bilinçli olarak arayüzde "maske açık mı" bilgisi yoktur: skin varyantı her zaman
    ``skin`` ile, noskin varyantı her zaman maskesiz hesaplanır. Canlı aç/kapa durumu yalnızca
    ``select_active`` ile hangi varyantın kullanılacağını seçer.

    Args:
        frame_bgr: ``(H, W, 3)`` BGR görüntü.
        roi_masks: ROI başına maskeler.
        skin: ``(H, W)`` ``uint8`` deri maskesi (``None`` olamaz).
        min_pixels: ``mean_rgb`` eşiği.

    Returns:
        İki varyant ve kapsama.
    """
    return MaskVariants(
        rgb_skin=mean_rgb(frame_bgr, roi_masks, skin, min_pixels),
        rgb_noskin=mean_rgb(frame_bgr, roi_masks, None, min_pixels),
        skin_coverage=skin_coverage(roi_masks, skin),
    )


def select_active(variants: MaskVariants, skin_on: bool) -> np.ndarray:
    """Canlı maske durumuna göre aktif varyantı seçer.

    Args:
        variants: ``extract_variants`` çıktısı.
        skin_on: Deri maskesi açık mı.

    Returns:
        ``(n_roi, 3)`` aktif RGB.
    """
    return variants.rgb_skin if skin_on else variants.rgb_noskin
