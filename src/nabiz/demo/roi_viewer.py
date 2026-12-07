"""Canlı ROI görüntüleyici: yüz takibi, ROI/deri maskesi overlay ve ham alın yeşil sinyali.

Kullanım:
    python -m nabiz.demo.roi_viewer [--config configs/default.yaml]

Tuşlar:
    s       son ``save_seconds`` saniyelik ham sinyali ``.npz`` olarak kaydet
    m       deri maskesini aç/kapa
    q, ESC  çıkış

Kaydedilen ``.npz`` içeriği:
    rgb            (T, n_roi, 3) float64, RGB sırası, geçersiz ROI = NaN (o anki aktif maske)
    rgb_skin       (T, n_roi, 3) ROI ∩ deri maskesi ile (m tuşundan bağımsız, her karede)
    rgb_noskin     (T, n_roi, 3) yalnızca ROI maskesi ile (m tuşundan bağımsız, her karede)
    skin_coverage  (T, n_roi) |ROI ∩ deri| / |ROI|; yüz yoksa NaN. %100 ise iki varyant doğal
                   olarak aynıdır.
    t              (T,) saniye, kare okunduğu an (cap.read() sonrası), ilk örnek = 0
    proc_ms        (T,) kare başına işlem süresi (takip + maske + aktif çıkarım), ms
    skin_enabled   (T,) bool, o karede deri maskesi açık mıydı
    face_found     (T,) bool
    roi_names      (n_roi,) str
    frame_size     (2,) int, (yükseklik, genişlik)
    camera_{ae,awb}_state   auto / ok / uncertain / failed (bkz. nabiz.demo.camera.classify_control)
    camera_{ae,awb}_ok      bool, yalnızca state == "ok" ise True
    camera_{ae,awb}_{requested_auto,set_returned,before,after}   ayrıntılar

``proc_ms`` yalnızca aktif varyantın işlemesini ölçer; iki varyantın hesabı ölçüm dışıdır.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from nabiz.config import DEFAULT_CONFIG, load_yaml, resolve_path
from nabiz.demo.camera import CameraConfig, FpsMeter, open_camera
from nabiz.demo.drawing import draw_roi_overlay, draw_signal_panel, put_status
from nabiz.vision.extract import valid_mask
from nabiz.vision.face_tracker import FaceTracker
from nabiz.vision.frame_processor import FrameProcessor, FrameResult

EXIT_KEYS = {ord("q"), 27}  # q, ESC
SIGNAL_ROI = "forehead"
SIGNAL_CHANNEL = 1  # RGB içinde G


@dataclass
class Sample:
    """Tek karenin kayıt örneği.

    Attributes:
        t: Kare okunduğu an (``perf_counter`` saniyesi).
        rgb: ``(n_roi, 3)`` aktif maskeyle ortalama RGB.
        rgb_skin: ``(n_roi, 3)`` ROI ∩ deri maskesiyle.
        rgb_noskin: ``(n_roi, 3)`` yalnızca ROI maskesiyle.
        skin_coverage: ``(n_roi,)`` deri kapsama oranı.
        proc_ms: İşlem süresi (ms).
        skin_enabled: Deri maskesi açık mıydı.
        face_found: Yüz bulundu mu.
    """

    t: float
    rgb: np.ndarray
    rgb_skin: np.ndarray
    rgb_noskin: np.ndarray
    skin_coverage: np.ndarray
    proc_ms: float
    skin_enabled: bool
    face_found: bool


def make_sample(t: float, res: FrameResult, skin_on: bool, n_roi: int) -> Sample:
    """Kare sonucundan kayıt örneği oluşturur (saf fonksiyon).

    ``rgb_skin`` / ``rgb_noskin`` her zaman ``res.variants``'tan gelir; ``skin_on`` yalnızca
    ``rgb`` (aktif) ve ``skin_enabled`` alanlarını etkiler.

    Args:
        t: Kare zaman damgası.
        res: ``FrameProcessor.process`` sonucu (``with_variants=True``).
        skin_on: Karede deri maskesi açık mıydı.
        n_roi: ROI sayısı.

    Returns:
        Kayıt örneği.
    """
    nan_rgb, nan_cov = np.full((n_roi, 3), np.nan), np.full(n_roi, np.nan)
    v = res.variants
    return Sample(
        t=t, rgb=res.rgb,
        rgb_skin=v.rgb_skin if v is not None else nan_rgb,
        rgb_noskin=v.rgb_noskin if v is not None else nan_rgb,
        skin_coverage=v.skin_coverage if v is not None else nan_cov,
        proc_ms=res.proc_ms, skin_enabled=skin_on, face_found=res.face_found,
    )


class SampleBuffer:
    """Son ``seconds`` saniyelik örnekleri tutan zaman tabanlı tampon."""

    def __init__(self, seconds: float) -> None:
        """
        Args:
            seconds: Tutulacak süre (saniye).
        """
        self.seconds = seconds
        self._items: deque[Sample] = deque()

    def append(self, s: Sample) -> None:
        """Örnek ekler ve süresi dolanları atar.

        Args:
            s: Yeni örnek.
        """
        self._items.append(s)
        while self._items and s.t - self._items[0].t > self.seconds:
            self._items.popleft()

    def __len__(self) -> int:
        """Tampondaki örnek sayısı."""
        return len(self._items)

    def last(self, seconds: float) -> list[Sample]:
        """Son ``seconds`` saniyedeki örnekleri döndürür.

        Args:
            seconds: Geriye dönük süre.

        Returns:
            Zaman sıralı örnekler.
        """
        if not self._items:
            return []
        t_end = self._items[-1].t
        return [s for s in self._items if t_end - s.t <= seconds]

    def to_arrays(self) -> dict[str, np.ndarray]:
        """Tamponu ``.npz`` kaydına uygun dizilere çevirir (``t`` ilk örneğe göre).

        Returns:
            ``rgb``, ``rgb_skin``, ``rgb_noskin``, ``skin_coverage``, ``t``, ``proc_ms``,
            ``skin_enabled``, ``face_found`` dizileri.
        """
        items = list(self._items)
        t0 = items[0].t
        return {
            "rgb": np.stack([s.rgb for s in items]),
            "rgb_skin": np.stack([s.rgb_skin for s in items]),
            "rgb_noskin": np.stack([s.rgb_noskin for s in items]),
            "skin_coverage": np.stack([s.skin_coverage for s in items]),
            "t": np.array([s.t - t0 for s in items]),
            "proc_ms": np.array([s.proc_ms for s in items]),
            "skin_enabled": np.array([s.skin_enabled for s in items]),
            "face_found": np.array([s.face_found for s in items]),
        }


def save_buffer(buffer: SampleBuffer, roi_names: list[str], frame_size: tuple[int, int],
                out_dir: Path, extra: dict[str, Any] | None = None) -> Path | None:
    """Tamponu zaman damgalı bir ``.npz`` dosyasına kaydeder.

    Args:
        buffer: Örnek tamponu.
        roi_names: ROI adları (``rgb`` ikinci eksen sırası).
        frame_size: ``(yükseklik, genişlik)``.
        out_dir: Çıktı klasörü (yoksa oluşturulur).
        extra: Kayda eklenecek ek alanlar (ör. kamera durumu).

    Returns:
        Kaydedilen dosya yolu; tampon boşsa ``None``.
    """
    if len(buffer) < 2:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"raw_{datetime.now():%Y%m%d_%H%M%S}.npz"
    np.savez(path, **buffer.to_arrays(), roi_names=np.array(roi_names),
             frame_size=np.array(frame_size), **(extra or {}))
    return path


def run(cfg: dict[str, Any]) -> None:
    """Görüntüleyici döngüsünü çalıştırır.

    Args:
        cfg: Tüm yapılandırma sözlüğü.
    """
    vcfg, rcfg = cfg["vision"], cfg["roi_viewer"]
    window = rcfg["window_name"]
    out_dir = resolve_path(rcfg["output_dir"])

    tracker = FaceTracker.from_config(vcfg, resolve_path(vcfg["model_path"]))
    proc = FrameProcessor.from_config(tracker, vcfg)
    n_roi = len(proc.roi_names)
    cap, cam_status = open_camera(CameraConfig.from_dict(cfg["camera"]))
    meter = FpsMeter(cfg["demo"]["fps_window"])
    buffer = SampleBuffer(rcfg["save_seconds"])
    proc_hist: deque[float] = deque(maxlen=cfg["demo"]["fps_window"])
    message, message_until = "", 0.0
    try:
        while True:
            ok, frame = cap.read()
            t_frame = time.perf_counter()  # zaman damgası: kare okunduğu an
            if not ok:
                print("Kare okunamadı, çıkılıyor.", file=sys.stderr)
                break

            res = proc.process(frame, int(t_frame * 1000))
            buffer.append(make_sample(t_frame, res, proc.skin_on, n_roi))
            proc_hist.append(res.proc_ms)
            fps = meter.tick(t_frame)

            valid = ([valid_mask(m, res.skin) for m in res.masks]
                     if res.masks is not None else None)
            view = draw_roi_overlay(frame, res.polygons, valid, rcfg["overlay_alpha"])
            cov = res.variants.skin_coverage if res.variants is not None else None
            cov_txt = (" | deri kapsama " + " ".join(f"%{100 * c:.0f}" for c in cov)
                       if cov is not None else "")
            status = [
                f"FPS {fps:5.1f} | islem {res.proc_ms:5.1f} ms (ort {np.mean(proc_hist):5.1f})",
                f"yuz: {'var' if res.face_found else 'YOK'} | deri maskesi: "
                f"{'ACIK' if proc.skin_on else 'KAPALI'} (m) | kaydet (s)" + cov_txt,
            ]
            if time.perf_counter() < message_until:
                status.append(message)
            put_status(view, status)

            recent = buffer.last(rcfg["plot_seconds"])
            k = proc.roi_names.index(SIGNAL_ROI)
            panel = draw_signal_panel(
                np.array([s.t for s in recent]),
                np.array([s.rgb[k, SIGNAL_CHANNEL] for s in recent]),
                view.shape[1], rcfg["plot_height"], rcfg["plot_seconds"],
                f"alin G (ham)  {rcfg['plot_seconds']:.0f} s",
            )
            cv2.imshow(window, np.vstack([view, panel]))

            key = cv2.waitKey(1) & 0xFF
            if key in EXIT_KEYS:
                break
            if key == ord("m"):
                proc.skin_on = not proc.skin_on
            elif key == ord("s"):
                path = save_buffer(buffer, proc.roi_names, frame.shape[:2], out_dir,
                                   cam_status.to_npz_fields())
                message = f"kaydedildi: {path.name}" if path else "kaydedilecek veri yok"
                message_until = time.perf_counter() + 3.0
                print(f"[roi_viewer] {message}" + (f" ({len(buffer)} kare)" if path else ""))
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> None:
    """Komut satırı giriş noktası.

    Args:
        argv: Argüman listesi; ``None`` ise ``sys.argv`` kullanılır.
    """
    parser = argparse.ArgumentParser(description="Canlı ROI görüntüleyici")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YAML yapılandırma dosyası")
    args = parser.parse_args(argv)
    run(load_yaml(args.config))


if __name__ == "__main__":
    main()
