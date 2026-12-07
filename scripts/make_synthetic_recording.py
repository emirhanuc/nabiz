"""roi_viewer ``.npz`` biçiminde sentetik kayıt üretir (analiz hattını kamerasız denemek için).

Kullanım:
    python scripts/make_synthetic_recording.py --bpm 72 [--duration 30] [--illum-amp 0.02]

Dosya ``synthetic=True`` alanı taşır; analiz grafikleri bunu başlıkta "SENTETİK" olarak belirtir.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nabiz.config import DEFAULT_CONFIG, load_yaml, resolve_path
from nabiz.eval.synthetic import synthetic_recording


def make_recording(path: Path, bpm: float, duration: float, fs: float, illum_amp: float,
                   nan_fraction: float, roi_names: list[str], seed: int = 0) -> Path:
    """Sentetik kaydı ``.npz`` olarak yazar.

    ``rgb_skin`` ve ``rgb_noskin`` aynı nabızlı, bağımsız gürültülü iki varyanttır.

    Args:
        path: Çıktı dosyası.
        bpm: Gerçek nabız.
        duration: Süre (saniye).
        fs: Nominal kare hızı.
        illum_amp: Ortak mod aydınlatma titreşimi genliği (1.8 Hz).
        nan_fraction: Rastgele NaN oranı.
        roi_names: ROI adları.
        seed: Tohum.

    Returns:
        Yazılan yol.
    """
    kw = dict(n_roi=len(roi_names), nan_fraction=nan_fraction, illum_amp=illum_amp)
    t, rgb_skin = synthetic_recording(duration, fs, bpm / 60.0, seed=seed, **kw)
    _, rgb_noskin = synthetic_recording(duration, fs, bpm / 60.0, seed=seed + 100, **kw)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(t)
    np.savez(path, rgb=rgb_skin, rgb_skin=rgb_skin, rgb_noskin=rgb_noskin, t=t,
             proc_ms=np.zeros(n), skin_enabled=np.ones(n, bool), face_found=np.ones(n, bool),
             skin_coverage=np.full((n, len(roi_names)), np.nan),  # sentetik: tanımsız
             roi_names=np.array(roi_names), frame_size=np.array([480, 640]),
             synthetic=True, synthetic_bpm=bpm)
    return path


def main(argv: list[str] | None = None) -> None:
    """Komut satırı giriş noktası.

    Args:
        argv: Argüman listesi; ``None`` ise ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description="Sentetik rPPG kaydı üret")
    parser.add_argument("--bpm", type=float, default=72.0)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--illum-amp", type=float, default=0.0)
    parser.add_argument("--nan-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    cfg = load_yaml(args.config)
    out = args.out or resolve_path(cfg["roi_viewer"]["output_dir"]) / f"synthetic_{args.bpm:.0f}bpm.npz"
    path = make_recording(out, args.bpm, args.duration, cfg["signal"]["fs"], args.illum_amp,
                          args.nan_fraction, list(cfg["vision"]["rois"]), args.seed)
    print(f"Kaydedildi: {path}")


if __name__ == "__main__":
    main()
