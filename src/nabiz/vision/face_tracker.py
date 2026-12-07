"""MediaPipe Tasks ``FaceLandmarker`` ile yüz landmark takibi (VIDEO modu).

``mediapipe`` yalnızca ``FaceTracker`` oluşturulurken import edilir; böylece bu modüldeki saf
fonksiyonlar (ör. ``ema_update``) MediaPipe olmadan test edilebilir.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def ema_update(prev: np.ndarray | None, new: np.ndarray, alpha: float) -> np.ndarray:
    """Üstel hareketli ortalama adımı: ``alpha * new + (1 - alpha) * prev``.

    Args:
        prev: Önceki yumuşatılmış değer; ``None`` ise ``new`` aynen döner.
        new: Yeni ölçüm.
        alpha: Yeni ölçümün ağırlığı, ``(0, 1]``. 1 = yumuşatma yok.

    Returns:
        Yumuşatılmış değer.

    Raises:
        ValueError: ``alpha`` ``(0, 1]`` aralığında değilse.
    """
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"alpha (0, 1] aralığında olmalı, verilen: {alpha}")
    if prev is None or prev.shape != new.shape:
        return new.copy()
    return alpha * new + (1.0 - alpha) * prev


def _missing_model_error(path: Path) -> FileNotFoundError:
    """Model dosyası yoksa indirme talimatı içeren hata nesnesi üretir.

    Args:
        path: Beklenen model yolu.

    Returns:
        Fırlatılmaya hazır hata.
    """
    return FileNotFoundError(
        f"FaceLandmarker modeli bulunamadı: {path}\n"
        f"İndirmek için (proje kökünde, PowerShell):\n"
        f"  New-Item -ItemType Directory -Force models | Out-Null\n"
        f"  Invoke-WebRequest -Uri {MODEL_URL} -OutFile {path}\n"
        f"ya da bash: mkdir -p models && curl -L -o {path.as_posix()} {MODEL_URL}"
    )


class FaceTracker:
    """Video akışında tek yüzün landmark'larını izler ve EMA ile yumuşatır.

    Örnek::

        with FaceTracker(model_path) as tracker:
            pts = tracker.track(frame_bgr, timestamp_ms)  # (478, 2) ya da None
    """

    def __init__(
        self,
        model_path: Path | str,
        ema_alpha: float,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        """
        Args:
            model_path: ``face_landmarker.task`` dosyasının yolu.
            ema_alpha: Landmark EMA katsayısı, ``(0, 1]``.
            min_detection_confidence: Yüz tespit eşiği.
            min_presence_confidence: Yüz varlık eşiği.
            min_tracking_confidence: Takip eşiği.

        Raises:
            FileNotFoundError: Model dosyası yoksa (indirme talimatıyla).
        """
        path = Path(model_path)
        if not path.is_file():
            raise _missing_model_error(path)
        ema_update(None, np.zeros(1), ema_alpha)  # alpha'yı erken doğrula

        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision as mp_vision

        self._mp = mp
        options = mp_vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        self._alpha = ema_alpha
        self._smoothed: np.ndarray | None = None
        self._last_ts = -1

    @classmethod
    def from_config(cls, vision_cfg: dict[str, Any], model_path: Path | str) -> FaceTracker:
        """``vision`` yapılandırma bölümünden izleyici oluşturur.

        Args:
            vision_cfg: YAML'daki ``vision`` bölümü.
            model_path: Çözülmüş (mutlak) model yolu.

        Returns:
            Hazır ``FaceTracker``.
        """
        return cls(
            model_path=model_path,
            ema_alpha=vision_cfg["landmark_ema_alpha"],
            min_detection_confidence=vision_cfg["min_detection_confidence"],
            min_presence_confidence=vision_cfg["min_presence_confidence"],
            min_tracking_confidence=vision_cfg["min_tracking_confidence"],
        )

    def track(self, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray | None:
        """Bir karede landmark'ları bulur ve yumuşatır.

        Args:
            frame_bgr: ``(H, W, 3)`` BGR kare.
            timestamp_ms: Karenin zaman damgası (ms). MediaPipe kesin artan ister; eşit ya da
                geriye giden değer 1 ms ileri itilir.

        Returns:
            ``(N, 2)`` ``float64`` piksel koordinatları (x, y), ya da yüz yoksa ``None``.
            Yüz kaybolunca EMA durumu sıfırlanır.
        """
        ts = max(int(timestamp_ms), self._last_ts + 1)
        self._last_ts = ts
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, ts)
        if not result.face_landmarks:
            self._smoothed = None
            return None
        h, w = frame_bgr.shape[:2]
        pts = np.array([(p.x * w, p.y * h) for p in result.face_landmarks[0]], dtype=np.float64)
        self._smoothed = ema_update(self._smoothed, pts, self._alpha)
        return self._smoothed.copy()

    def reset(self) -> None:
        """EMA durumunu sıfırlar."""
        self._smoothed = None

    def close(self) -> None:
        """MediaPipe kaynaklarını serbest bırakır."""
        self._landmarker.close()

    def __enter__(self) -> FaceTracker:
        """Context manager girişi."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Context manager çıkışı: kaynakları kapatır."""
        self.close()
