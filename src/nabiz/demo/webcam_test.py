"""Webcam testi: kamera görüntüsünü gösterir ve ekrana FPS yazar.

Kullanım:
    python -m nabiz.demo.webcam_test [--config configs/default.yaml]

Çıkış için ``q`` veya ``ESC``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from nabiz.config import DEFAULT_CONFIG, load_yaml
from nabiz.demo.camera import CameraConfig, FpsMeter, open_camera

EXIT_KEYS = {ord("q"), 27}  # q, ESC


def draw_overlay(frame: np.ndarray, fps: float) -> np.ndarray:
    """Karenin sol üstüne FPS ve çözünürlük yazar (yerinde değiştirir).

    Args:
        frame: BGR görüntü.
        fps: Gösterilecek FPS değeri.

    Returns:
        Üzerine yazı eklenmiş aynı kare.
    """
    h, w = frame.shape[:2]
    text = f"FPS: {fps:5.1f}  {w}x{h}"
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    return frame


def run(cam_cfg: CameraConfig, fps_window: int, window_name: str) -> None:
    """Kamera döngüsünü çalıştırır. Pencere kapanana veya q/ESC'ye basılana kadar sürer.

    Args:
        cam_cfg: Kamera ayarları.
        fps_window: FPS kayan ortalamasının kare sayısı.
        window_name: Pencere başlığı.
    """
    cap, _ = open_camera(cam_cfg)
    meter = FpsMeter(fps_window)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Kare okunamadı, çıkılıyor.", file=sys.stderr)
                break
            fps = meter.tick()
            cv2.imshow(window_name, draw_overlay(frame, fps))
            if (cv2.waitKey(1) & 0xFF) in EXIT_KEYS:
                break
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> None:
    """Komut satırı giriş noktası.

    Args:
        argv: Argüman listesi; ``None`` ise ``sys.argv`` kullanılır.
    """
    parser = argparse.ArgumentParser(description="Webcam + FPS testi")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YAML yapılandırma dosyası")
    args = parser.parse_args(argv)
    cfg = load_yaml(args.config)
    run(CameraConfig.from_dict(cfg["camera"]), cfg["demo"]["fps_window"], cfg["demo"]["window_name"])


if __name__ == "__main__":
    main()
