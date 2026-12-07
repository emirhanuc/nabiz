"""Tek karelik işleme: yüz takibi -> ROI maskeleri -> deri maskesi -> ortalama RGB.

``roi_viewer`` ve ``live_bpm`` demoları bu sınıfı paylaşır. Kameradan bağımsızdır; yüz izleyici
``track(frame_bgr, timestamp_ms)`` arayüzüne uyan herhangi bir nesne olabilir (testlerde sahte).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from nabiz.vision.extract import MaskVariants, extract_variants, mean_rgb
from nabiz.vision.roi import roi_masks, roi_polygons
from nabiz.vision.skin import skin_mask

SKIN_KEYS = ("cr_min", "cr_max", "cb_min", "cb_max")


class LandmarkTracker(Protocol):
    """Yüz landmark izleyici arayüzü (``FaceTracker`` buna uyar)."""

    def track(self, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray | None:
        """``(N, 2)`` piksel landmark'ları ya da yüz yoksa ``None``."""
        ...


@dataclass(frozen=True)
class FrameResult:
    """Bir karenin işleme sonucu.

    Attributes:
        face_found: Yüz bulundu mu.
        polygons: ROI adı -> poligon; yüz yoksa ``None``.
        masks: ROI maskeleri (sıra ``roi_names`` ile aynı); yüz yoksa ``None``.
        skin: Aktif deri maskesi; maske kapalıysa ya da yüz yoksa ``None``.
        rgb: ``(n_roi, 3)`` aktif varyantla ortalama RGB (yüz yoksa NaN).
        variants: İki varyant ve deri kapsaması; yüz yoksa ya da istenmediyse ``None``.
        proc_ms: Ölçülen işlem süresi (takip + ROI + aktif deri maskesi + ortalama), ms.
            Varyant hesabı ölçüme dahil değildir.
    """

    face_found: bool
    polygons: dict[str, np.ndarray] | None
    masks: list[np.ndarray] | None
    skin: np.ndarray | None
    rgb: np.ndarray
    variants: MaskVariants | None
    proc_ms: float


class FrameProcessor:
    """Kareleri işleyip ROI başına ortalama RGB üretir."""

    def __init__(
        self,
        tracker: LandmarkTracker,
        roi_indices: dict[str, list[int]],
        skin_thresholds: dict[str, int],
        min_pixels: int,
        skin_on: bool,
    ) -> None:
        """
        Args:
            tracker: Landmark izleyici.
            roi_indices: ROI adı -> landmark indeksleri.
            skin_thresholds: ``cr_min``, ``cr_max``, ``cb_min``, ``cb_max``.
            min_pixels: ``mean_rgb`` geçerli piksel eşiği.
            skin_on: Başlangıçta deri maskesi açık mı.
        """
        self.tracker = tracker
        self.roi_indices = roi_indices
        self.roi_names = list(roi_indices)
        self.skin_thresholds = {k: skin_thresholds[k] for k in SKIN_KEYS}
        self.min_pixels = min_pixels
        self.skin_on = skin_on
        self._nan_row = np.full((len(self.roi_names), 3), np.nan)

    @classmethod
    def from_config(cls, tracker: LandmarkTracker, vision_cfg: dict[str, Any]) -> FrameProcessor:
        """``vision`` yapılandırma bölümünden oluşturur.

        Args:
            tracker: Landmark izleyici.
            vision_cfg: YAML ``vision`` bölümü.

        Returns:
            Hazır işleyici.
        """
        return cls(tracker, vision_cfg["rois"], vision_cfg["skin"], vision_cfg["min_valid_pixels"],
                   bool(vision_cfg["skin"]["enabled"]))

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int,
                with_variants: bool = True) -> FrameResult:
        """Bir kareyi işler.

        Args:
            frame_bgr: BGR kare.
            timestamp_ms: Karenin zaman damgası (ms).
            with_variants: Maskeli/maskesiz varyantlar ve kapsama da hesaplansın mı.

        Returns:
            İşleme sonucu.
        """
        t0 = time.perf_counter()
        landmarks = self.tracker.track(frame_bgr, timestamp_ms)
        if landmarks is None:
            return FrameResult(False, None, None, None, self._nan_row,
                               None, (time.perf_counter() - t0) * 1000.0)
        polygons = roi_polygons(landmarks, self.roi_indices)
        masks = list(roi_masks(frame_bgr.shape[:2], polygons).values())
        skin = skin_mask(frame_bgr, **self.skin_thresholds) if self.skin_on else None
        rgb = mean_rgb(frame_bgr, masks, skin, self.min_pixels)
        proc_ms = (time.perf_counter() - t0) * 1000.0

        variants = None
        if with_variants:  # ölçüm dışı
            full_skin = skin if skin is not None else skin_mask(frame_bgr, **self.skin_thresholds)
            variants = extract_variants(frame_bgr, masks, full_skin, self.min_pixels)
        return FrameResult(True, polygons, masks, skin, rgb, variants, proc_ms)
