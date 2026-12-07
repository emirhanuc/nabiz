"""LiveEstimator'ı sentetik akışlarla çalıştırıp takipçinin etkisini çizer (SENTETİK veri).

Kullanım:
    python scripts/simulate_live.py [--method pos] [--config configs/default.yaml]

Senaryolar (her biri bir satır): nabız adımı 70→95, kalıcı ikinci harmonik, kısa aydınlatma
patlaması (GREEN), yüz kaybı. Her grafikte gerçek nabız, takipsiz ham tepe ve takip edilen BPM.
Çıktı: ``live_demo.output_dir/simulation_<yöntem>.png``.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from nabiz.config import DEFAULT_CONFIG, load_yaml, resolve_path
from nabiz.eval.plotting import CATEGORICAL, REFERENCE, TEXT_SECONDARY, apply_style, plt
from nabiz.eval.synthetic import (
    evaluate_profile,
    step_profile,
    synthetic_recording,
    window_profile,
)
from nabiz.live import STATUS_OK, LiveEstimate, LiveEstimator


@dataclass(frozen=True)
class Scenario:
    """Bir sentetik canlı akış senaryosu.

    Attributes:
        title: Başlık.
        duration: Süre (s).
        hr_hz: Nabız profili.
        method: Yöntem (``None`` ise komut satırındaki).
        face_off: Yüzün kaybolduğu ``(t0, t1)`` aralığı.
        rgb_kwargs: ``synthetic_rgb`` parametreleri.
    """

    title: str
    duration: float
    hr_hz: Any
    method: str | None = None
    face_off: tuple[float, float] | None = None
    rgb_kwargs: dict[str, Any] | None = None


def stream(cfg: dict[str, Any], roi_names: list[str], sc: Scenario, method: str,
           fs: float = 30.0) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray],
                                      list[LiveEstimate]]:
    """Senaryoyu kare kare ``LiveEstimator``'a besler.

    Args:
        cfg: Yapılandırma.
        roi_names: ROI adları.
        sc: Senaryo.
        method: Varsayılan yöntem.
        fs: Kare hızı.

    Returns:
        ``(t, gerçek_bpm(t), tahminler)``.
    """
    t, rgb = synthetic_recording(sc.duration, fs, sc.hr_hz, n_roi=len(roi_names),
                                 **(sc.rgb_kwargs or {}))
    est = LiveEstimator(cfg, roi_names, sc.method or method)
    out = []
    for i, ti in enumerate(t):
        face = not (sc.face_off and sc.face_off[0] <= ti < sc.face_off[1])
        e = est.push(ti, rgb[i] if face else np.full_like(rgb[i], np.nan), face)
        if e is not None:
            out.append(e)
    return t, (lambda tt: evaluate_profile(sc.hr_hz, tt) * 60.0), out


def main(argv: list[str] | None = None) -> None:
    """Komut satırı giriş noktası.

    Args:
        argv: Argüman listesi; ``None`` ise ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description="LiveEstimator sentetik simülasyonu")
    parser.add_argument("--method", default="pos", choices=["green", "chrom", "pos"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    cfg = load_yaml(args.config)
    rois = list(cfg["vision"]["rois"])
    scenarios = [
        Scenario("Nabız adımı 70 → 95 BPM (t = 20 s)", 45, step_profile(20, 70 / 60, 95 / 60)),
        Scenario("Kalıcı güçlü ikinci harmonik (t ≥ 12 s)", 40, 1.2,
                 rgb_kwargs={"harmonic_amp": window_profile(12, 1e9, 1.6, 0.3)}),
        Scenario("Kısa aydınlatma patlaması 1.8 Hz (20–22 s), GREEN", 40, 1.2, method="green",
                 rgb_kwargs={"illum_amp": window_profile(20, 22, 0.012)}),
        Scenario("Yüz kaybı (20–24 s)", 45, 1.2, face_off=(20, 24)),
    ]
    apply_style()
    fig, axes = plt.subplots(len(scenarios), 1, figsize=(8, 2.6 * len(scenarios)), sharex=False)
    for ax, sc in zip(axes, scenarios):
        t, true_bpm, ests = stream(cfg, rois, sc, args.method)
        ok = [e for e in ests if e.status == STATUS_OK]
        te = np.array([e.t for e in ok])
        ax.plot(t, true_bpm(t), color=REFERENCE, linestyle="--", linewidth=1, label="gerçek")
        ax.plot(te, [e.bpm_raw_peak for e in ok], "o", color=CATEGORICAL[1], markersize=3.5,
                label="ham tepe (takipsiz)")
        ax.plot(te, [e.bpm for e in ok], "-", color=CATEGORICAL[0], linewidth=2,
                label="takip edilen")
        for e in ests:
            if e.status != STATUS_OK:
                ax.axvspan(e.t - 0.5, e.t + 0.5, color="#eeeeee", linewidth=0)
        ax.set_title(f"{sc.title} | yöntem {(sc.method or args.method).upper()}")
        ax.set_ylabel("BPM")
        ax.set_ylim(40, 160)
    axes[-1].set_xlabel("zaman (s)")
    axes[0].legend(loc="upper left", ncol=3)
    fig.suptitle("SENTETİK VERİ: LiveEstimator takip davranışı (gri bant = ölçüm yok / ısınma)",
                 fontsize=10, color=TEXT_SECONDARY)
    fig.tight_layout()
    out = resolve_path(cfg["live_demo"]["output_dir"]) / f"simulation_{args.method}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"Kaydedildi: {out}")


if __name__ == "__main__":
    main()
