"""Canlı BPM demosu: kayan pencereli nabız, güven skoru, BVP dalgası ve spektrum.

Kullanım:
    python -m nabiz.demo.live_bpm [--config configs/default.yaml]

Tuşlar:
    1 / 2 / 3   GREEN / CHROM / POS (tampon korunur, yeniden ısınma yok)
    c           kamera sürücüsünün ayar penceresi (CAP_PROP_SETTINGS; DirectShow'da modal açılır,
                açıkken görüntü donar). Otomatik pozlamayı elle kilitlemek için.
    q, ESC      çıkış

Ölçülen iki süre ayrı gösterilir ve loglanır:
    kare ms        her karede: yüz takibi + ROI + aktif maske + ortalama RGB
    guncelleme ms  saniyede bir: pencere işleme (yöntem + detrend + filtre + spektrum + takip)

Oturum logu ``live_demo.output_dir/live_YYYYmmdd_HHMMSS.csv``: her güncellemede bir satır, hemen
diske yazılır (çökmede kaybolmaz).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

import cv2
import numpy as np

from nabiz.config import DEFAULT_CONFIG, load_yaml, resolve_path
from nabiz.demo.camera import CameraConfig, FpsMeter, open_camera
from nabiz.demo.drawing import (
    PANEL_BG,
    TEXT,
    TEXT_DIM,
    draw_roi_overlay,
    draw_signal_panel,
    draw_spectrum_panel,
    put_text,
)
from nabiz.live import (
    CONF_HIGH,
    CONF_MEDIUM,
    STATUS_LOW_SIGNAL,
    STATUS_NO_FACE,
    STATUS_OK,
    STATUS_WARMUP,
    LiveEstimate,
    LiveEstimator,
)
from nabiz.vision.face_tracker import FaceTracker
from nabiz.vision.frame_processor import FrameProcessor

EXIT_KEYS = {ord("q"), 27}
METHOD_KEYS = {ord("1"): "green", ord("2"): "chrom", ord("3"): "pos"}
METHOD_LABELS = {"green": "GREEN", "chrom": "CHROM", "pos": "POS"}
# Güven rengi her zaman etiketle birlikte gösterilir (renk tek başına bilgi taşımaz).
CONF_STYLE = {
    CONF_HIGH: ("YUKSEK", (60, 180, 60)),
    CONF_MEDIUM: ("ORTA", (0, 165, 245)),
    "low": ("DUSUK", (70, 70, 230)),
}
STATUS_LABELS = {
    STATUS_WARMUP: "olculuyor...",
    STATUS_NO_FACE: "YUZ YOK",
    STATUS_LOW_SIGNAL: "SINYAL ZAYIF",
}
RAW_PEAK_BGR = (150, 150, 150)
LOG_FIELDS = ["t", "wall_time", "method", "status", "bpm", "bpm_raw_peak", "bpm_selected",
              "snr_db", "confidence", "nan_ratio", "face_ratio", "skin_coverage", "reacquired",
              "harmonic_rejected", "update_ms", "frame_ms_mean"]


class SessionLog:
    """Güncelleme başına bir satır yazan CSV oturum logu."""

    def __init__(self, path: Path) -> None:
        """
        Args:
            path: CSV dosyası (klasörü yoksa oluşturulur).
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._f: TextIO = open(path, "w", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._f, fieldnames=LOG_FIELDS)
        self._w.writeheader()

    def write(self, est: LiveEstimate, t0: float, update_ms: float, frame_ms_mean: float) -> None:
        """Bir güncellemeyi yazar ve diske aktarır.

        Args:
            est: Tahmin.
            t0: Oturum başlangıcı (``perf_counter``); ``t`` buna göre yazılır.
            update_ms: Güncelleme süresi.
            frame_ms_mean: Ortalama kare işleme süresi.
        """
        self._w.writerow({
            "t": f"{est.t - t0:.3f}", "wall_time": datetime.now().isoformat(timespec="milliseconds"),
            "method": est.method, "status": est.status, "bpm": f"{est.bpm:.2f}",
            "bpm_raw_peak": f"{est.bpm_raw_peak:.2f}", "bpm_selected": f"{est.bpm_selected:.2f}",
            "snr_db": f"{est.snr_db:.2f}", "confidence": est.confidence,
            "nan_ratio": f"{est.nan_ratio:.3f}", "face_ratio": f"{est.face_ratio:.3f}",
            "skin_coverage": f"{est.skin_coverage:.3f}", "reacquired": int(est.reacquired),
            "harmonic_rejected": int(est.harmonic_rejected), "update_ms": f"{update_ms:.2f}",
            "frame_ms_mean": f"{frame_ms_mean:.2f}",
        })
        self._f.flush()

    def close(self) -> None:
        """Dosyayı kapatır."""
        self._f.close()


def draw_bpm_panel(est: LiveEstimate | None, method: str, width: int, height: int,
                   timing: list[str], message: str) -> np.ndarray:
    """Büyük BPM, güven etiketi, durum ve süre bilgilerini içeren panel.

    Args:
        est: Son tahmin (``None`` ise henüz yok).
        method: Etkin yöntem.
        width: Panel genişliği.
        height: Panel yüksekliği.
        timing: Alt kısımda gösterilecek süre satırları.
        message: Geçici mesaj (boş olabilir).

    Returns:
        BGR panel.
    """
    panel = np.full((height, width, 3), PANEL_BG, dtype=np.uint8)
    put_text(panel, f"yontem: {METHOD_LABELS[method]}  (1/2/3)", (14, 28), 0.55, TEXT, shadow=False)
    status = est.status if est is not None else STATUS_WARMUP
    bpm = est.bpm if est is not None else np.nan
    if status == STATUS_OK:
        label, color = CONF_STYLE[est.confidence]
        bpm_color = color
    else:
        label, color, bpm_color = STATUS_LABELS[status], TEXT_DIM, TEXT_DIM
    bpm_txt = f"{bpm:.0f}" if np.isfinite(bpm) else "--"
    put_text(panel, bpm_txt, (14, 140), 3.2, bpm_color, 6, shadow=False)
    put_text(panel, "BPM", (width - 80, 140), 0.8, TEXT_DIM, 2, shadow=False)
    cv2.rectangle(panel, (14, 160), (24, 176), color, -1)
    put_text(panel, f"guven: {label}" if status == STATUS_OK else label, (32, 175), 0.6, TEXT,
             shadow=False)
    if est is not None and status == STATUS_OK:
        put_text(panel, f"SNR {est.snr_db:+.1f} dB | ham tepe {est.bpm_raw_peak:.0f}", (14, 202),
                 0.45, TEXT_DIM, shadow=False)
    if est is not None:
        put_text(panel, f"yuz %{100 * est.face_ratio:.0f} | NaN %{100 * est.nan_ratio:.0f}"
                 f" | pencere %{100 * est.window_fill:.0f}", (14, 224), 0.45, TEXT_DIM, shadow=False)
    for i, line in enumerate(timing):
        put_text(panel, line, (14, height - 14 - 20 * (len(timing) - 1 - i)), 0.45, TEXT_DIM,
                 shadow=False)
    if message:
        put_text(panel, message, (14, 250), 0.45, (0, 220, 255), shadow=False)
    return panel


def run(cfg: dict[str, Any]) -> None:
    """Canlı demo döngüsü.

    Args:
        cfg: Tüm yapılandırma.
    """
    vcfg, dcfg = cfg["vision"], cfg["live_demo"]
    bp = cfg["signal"]["bandpass"]
    window = dcfg["window_name"]
    tracker = FaceTracker.from_config(vcfg, resolve_path(vcfg["model_path"]))
    proc = FrameProcessor.from_config(tracker, vcfg)
    estimator = LiveEstimator(cfg, proc.roi_names)
    cap, _ = open_camera(CameraConfig.from_dict(cfg["camera"]))
    meter = FpsMeter(cfg["demo"]["fps_window"])
    frame_ms: deque[float] = deque(maxlen=cfg["demo"]["fps_window"])
    update_ms: deque[float] = deque(maxlen=10)
    log = SessionLog(resolve_path(dcfg["output_dir"]) / f"live_{datetime.now():%Y%m%d_%H%M%S}.csv")
    print(f"[live_bpm] oturum logu: {log.path}")
    est: LiveEstimate | None = None
    t0 = time.perf_counter()
    message, message_until = "", 0.0
    try:
        while True:
            ok, frame = cap.read()
            t_frame = time.perf_counter()  # zaman damgası: kare okunduğu an
            if not ok:
                print("Kare okunamadı, çıkılıyor.", file=sys.stderr)
                break
            res = proc.process(frame, int(t_frame * 1000))
            frame_ms.append(res.proc_ms)
            cov = (float(np.nanmean(res.variants.skin_coverage))
                   if res.variants is not None else np.nan)
            tu = time.perf_counter()
            new = estimator.push(t_frame, res.rgb, res.face_found, cov)
            if new is not None:
                update_ms.append((time.perf_counter() - tu) * 1000.0)
                est = new
                log.write(est, t0, update_ms[-1], float(np.mean(frame_ms)))
            fps = meter.tick(t_frame)

            h, w = frame.shape[:2]
            view = draw_roi_overlay(frame, res.polygons, None, 0.0)
            timing = [
                f"FPS {fps:4.1f}",
                f"kare {np.mean(frame_ms):5.1f} ms (ort)",
                f"guncelleme {update_ms[-1] if update_ms else 0:5.1f} ms"
                f" (ort {np.mean(update_ms) if update_ms else 0:5.1f})",
                "c: kamera ayarlari | q: cikis",
            ]
            msg = message if time.perf_counter() < message_until else ""
            spec_h = dcfg["spectrum_height"]
            bpm_panel = draw_bpm_panel(est, estimator.method, dcfg["panel_width"], h - spec_h,
                                       timing, msg)
            has_spec = est is not None and est.f.size > 0
            spec = draw_spectrum_panel(
                est.f if has_spec else np.empty(0), est.psd if has_spec else np.empty(0),
                dcfg["panel_width"], spec_h, bp["low_hz"], bp["high_hz"],
                [(est.bpm_raw_peak, RAW_PEAK_BGR), (est.bpm, (0, 220, 255))] if has_spec else [],
            )
            right = np.vstack([bpm_panel, spec])
            top = np.hstack([view, right])
            has_wave = est is not None and est.bvp.size > 1
            wave = draw_signal_panel(
                est.bvp_t if has_wave else np.empty(0), est.bvp if has_wave else np.empty(0),
                top.shape[1], dcfg["wave_height"], cfg["live"]["window_sec"],
                f"BVP ({METHOD_LABELS[estimator.method]}, filtreli, son pencere)",
                color=(0, 220, 255),
            )
            cv2.imshow(window, np.vstack([top, wave]))

            key = cv2.waitKey(1) & 0xFF
            if key in EXIT_KEYS:
                break
            if key in METHOD_KEYS:
                estimator.set_method(METHOD_KEYS[key])
                message, message_until = (f"yontem: {METHOD_LABELS[estimator.method]}",
                                          time.perf_counter() + 2.0)
            elif key == ord("c"):
                accepted = bool(cap.set(cv2.CAP_PROP_SETTINGS, 1))
                print(f"[live_bpm] CAP_PROP_SETTINGS -> {'KABUL' if accepted else 'DESTEKLENMIYOR'}")
                message = ("kamera ayar penceresi acildi" if accepted
                           else "kamera ayar penceresi desteklenmiyor")
                message_until = time.perf_counter() + 3.0
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        log.close()
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()
        print(f"[live_bpm] log kaydedildi: {log.path}")


def main(argv: list[str] | None = None) -> None:
    """Komut satırı giriş noktası.

    Args:
        argv: Argüman listesi; ``None`` ise ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description="Canlı BPM demosu")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    run(load_yaml(args.config))


if __name__ == "__main__":
    main()
