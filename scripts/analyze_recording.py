"""roi_viewer kayıtlarını GREEN / CHROM / POS ile analiz eder ve maske varyantlarını karşılaştırır.

Kullanım:
    python scripts/analyze_recording.py KAYIT.npz [KAYIT2.npz ...] [--ref-bpm 72 [74 ...]]
                                        [--variants skin noskin] [--config ...]

Varyantlar:
    skin     ROI ∩ deri maskesi   (``rgb_skin``; yeni kayıtlar)
    noskin   yalnızca ROI maskesi (``rgb_noskin``; yeni kayıtlar)
    active   kayıt sırasında aktif olan maske (``rgb``; eski kayıtlarda tek seçenek)
Varsayılan: kayıtta bulunan skin + noskin, yoksa active. Böylece maskeli/maskesiz karşılaştırma
aynı kareler üzerinde yapılır; farklı oturumlardan kayıtlar da birden fazla dosya verilerek
kıyaslanabilir.

Çıktılar (``analysis.output_dir``):
    <kayıt>__<varyant>.png     3 x 3 grafik: yöntem çıktısı, filtrelenmiş sinyal, Welch PSD
    <ad>_comparison.png        varyantlar arası |hata| ve SNR karşılaştırması (>= 2 varyantta)
    <ad>_summary.csv           tüm tahminler
"""

from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nabiz.config import DEFAULT_CONFIG, load_yaml, resolve_path
from nabiz.eval.plotting import (
    CATEGORICAL,
    METHOD_COLORS,
    METHOD_LABELS,
    REFERENCE,
    TEXT_SECONDARY,
    apply_style,
    plt,
)
from nabiz.pipeline import HrResult, PreparedSignal, estimate_hr, prepare_signal

VARIANT_FIELDS = {"skin": "rgb_skin", "noskin": "rgb_noskin", "active": "rgb"}
VARIANT_LABELS = {"skin": "deri maskeli", "noskin": "maskesiz", "active": "aktif maske"}


@dataclass(frozen=True)
class Recording:
    """Yüklenmiş bir ``.npz`` kaydı.

    Attributes:
        path: Dosya yolu.
        data: ``.npz`` alanları.
        roi_names: ROI adları.
    """

    path: Path
    data: dict[str, np.ndarray]
    roi_names: list[str]

    @property
    def name(self) -> str:
        """Dosya adı (uzantısız)."""
        return self.path.stem

    def available_variants(self) -> list[str]:
        """Kayıtta bulunan varyantlar (varsayılan sırayla)."""
        both = [v for v in ("skin", "noskin") if VARIANT_FIELDS[v] in self.data]
        return both or ["active"]

    def describe(self) -> str:
        """Grafik başlığı için kısa kayıt özeti."""
        t = self.data["t"]
        fs_real = 1.0 / np.median(np.diff(t))
        parts = [f"{t[-1]:.1f} s", f"gerçek fs ≈ {fs_real:.1f} Hz",
                 f"yüz %{100 * self.data['face_found'].mean():.0f}"]
        if "skin_enabled" in self.data:
            se = self.data["skin_enabled"]
            parts.append("kayıtta maske " + ("AÇIK" if se.all() else "KAPALI" if not se.any()
                                             else "karışık"))
        if "camera_ae_state" in self.data:
            parts.append(f"AE {self.data['camera_ae_state']}, "
                         f"AWB {self.data['camera_awb_state']}")
        elif "camera_ae_ok" in self.data:
            parts.append(f"AE ok={bool(self.data['camera_ae_ok'])}, "
                         f"AWB ok={bool(self.data['camera_awb_ok'])}")
        if "skin_coverage" in self.data:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                med = np.nanmedian(self.data["skin_coverage"], axis=0)
            if np.isfinite(med).any():
                parts.append("deri kapsama " + ", ".join(
                    f"{n} %{100 * m:.0f}" for n, m in zip(self.roi_names, med)))
        if bool(self.data.get("synthetic", False)):
            parts.insert(0, "SENTETİK VERİ")
        return " | ".join(parts)


def load_recording(path: Path) -> Recording:
    """``.npz`` kaydını yükler.

    Args:
        path: Dosya yolu.

    Returns:
        Kayıt.
    """
    with np.load(path) as z:
        data = {k: z[k] for k in z.files}
    return Recording(path=path, data=data, roi_names=[str(n) for n in data["roi_names"]])


def analyze_variant(rec: Recording, variant: str, cfg: dict[str, Any], methods: list[str],
                    ref_bpm: float | None) -> tuple[PreparedSignal, list[HrResult]]:
    """Bir kaydın bir varyantını tüm yöntemlerle analiz eder.

    Args:
        rec: Kayıt.
        variant: ``skin``, ``noskin`` ya da ``active``.
        cfg: Tüm yapılandırma.
        methods: Yöntem adları.
        ref_bpm: Referans nabız (yoksa ``None``).

    Returns:
        Hazırlanmış sinyal ve yöntem başına sonuçlar.
    """
    prep = prepare_signal(rec.data["t"], rec.data[VARIANT_FIELDS[variant]], rec.roi_names,
                          cfg["signal"])
    return prep, [estimate_hr(prep, m, cfg, ref_bpm) for m in methods]


def plot_variant(rec: Recording, variant: str, prep: PreparedSignal, results: list[HrResult],
                 ref_bpm: float | None, cfg: dict[str, Any], path: Path) -> None:
    """Bir varyant için 3 x n_yöntem grafiği çizer.

    Satırlar: yöntem çıktısı (ham), detrend + bant geçiren, Welch PSD.

    Args:
        rec: Kayıt.
        variant: Varyant adı.
        prep: Hazırlanmış sinyal.
        results: Yöntem sonuçları.
        ref_bpm: Referans nabız.
        cfg: Tüm yapılandırma.
        path: PNG yolu.
    """
    apply_style()
    bp = cfg["signal"]["bandpass"]
    n = len(results)
    fig, axes = plt.subplots(3, n, figsize=(4.2 * n, 7.5), squeeze=False)
    for j, r in enumerate(results):
        color = METHOD_COLORS.get(r.method, CATEGORICAL[0])
        label = METHOD_LABELS.get(r.method, r.method)
        ax_raw, ax_f, ax_p = axes[:, j]
        ax_raw.plot(prep.t - prep.t[0], r.raw, color=color, linewidth=1)
        ax_raw.set_title(f"{label}: yöntem çıktısı")
        ax_f.plot(prep.t - prep.t[0], r.filtered, color=color, linewidth=1)
        ax_f.set_title("detrend + bant geçiren")
        ax_f.set_xlabel("zaman (s)")

        bpm_axis = r.f * 60.0
        band = (r.f >= bp["low_hz"]) & (r.f <= bp["high_hz"])
        ax_p.plot(bpm_axis[band], r.psd[band], color=color)
        ax_p.plot([r.bpm], [np.interp(r.bpm, bpm_axis, r.psd)], "o", color=color, markersize=6,
                  markeredgecolor="white", markeredgewidth=1.5)
        title = f"PSD: tahmin {r.bpm:.1f} BPM"
        if ref_bpm is not None:
            ax_p.axvline(ref_bpm, color=REFERENCE, linestyle="--", linewidth=1)
            err = round(r.bpm - ref_bpm, 1) + 0.0  # -0.0 yazılmasın
            title += f", ref {ref_bpm:.0f} (hata {err:+.1f})\nSNR@ref {r.snr_ref_db:.1f} dB"
        else:
            title += f"\nSNR@tahmin {r.snr_db:.1f} dB"
        ax_p.set_title(title)
        ax_p.set_xlabel("frekans (BPM)")
        ax_p.set_yticklabels([])
    axes[0, 0].set_ylabel("genlik (a.u.)")
    axes[1, 0].set_ylabel("genlik (a.u.)")
    axes[2, 0].set_ylabel("güç (a.u.)")
    ref_note = " | kesikli çizgi = referans nabız" if ref_bpm is not None else ""
    fig.suptitle(f"{rec.name} | {VARIANT_LABELS[variant]} | NaN %{100 * prep.nan_ratio:.1f}"
                 f"{ref_note}\n{rec.describe()}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_comparison(df: pd.DataFrame, path: Path, has_ref: bool) -> None:
    """Varyantlar arası karşılaştırma: yöntem başına gruplanmış çubuklar.

    Referans varsa |hata| ve SNR@ref, yoksa yalnızca SNR@tahmin çizilir. Renk varyantı izler
    (sabit sıra); en fazla 3 varyant gösterilir (palet sınırı).

    Args:
        df: Özet tablo (``group``, ``method``, ``abs_error_bpm``, ``snr_ref_db``, ``snr_db``).
        path: PNG yolu.
        has_ref: Referans nabız var mı.
    """
    apply_style()
    groups = list(dict.fromkeys(df["group"]))[: len(CATEGORICAL)]
    methods = list(dict.fromkeys(df["method"]))
    panels = [("abs_error_bpm", "|hata| (BPM)"), ("snr_ref_db", "SNR@ref (dB)")] if has_ref \
        else [("snr_db", "SNR@tahmin (dB)")]
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.6), squeeze=False)
    width = 0.8 / len(groups)
    x = np.arange(len(methods))
    for ax, (col, ylabel) in zip(axes[0], panels):
        for g_i, (g, color) in enumerate(zip(groups, CATEGORICAL)):
            vals = [df[(df.group == g) & (df.method == m)][col].mean() for m in methods]
            pos = x - 0.4 + width * (g_i + 0.5)
            bars = ax.bar(pos, vals, width=width * 0.9, color=color, label=g)
            ax.bar_label(bars, fmt="%.1f", fontsize=7, color=TEXT_SECONDARY, padding=2)
        ax.axhline(0, color=TEXT_SECONDARY, linewidth=0.8)
        ax.set_xticks(x, [METHOD_LABELS.get(m, m) for m in methods])
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
    axes[0, 0].legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=len(groups))
    fig.suptitle("Maske varyantları: yöntem karşılaştırması", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    """Komut satırı giriş noktası.

    Args:
        argv: Argüman listesi; ``None`` ise ``sys.argv``.

    Returns:
        Özet tablo.
    """
    parser = argparse.ArgumentParser(description="rPPG kaydı analizi (GREEN / CHROM / POS)")
    parser.add_argument("recordings", type=Path, nargs="+", help=".npz kayıtları")
    parser.add_argument("--ref-bpm", type=float, nargs="*", default=None,
                        help="referans nabız: tek değer (hepsine) ya da kayıt başına bir değer")
    parser.add_argument("--variants", nargs="*", choices=list(VARIANT_FIELDS), default=None)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    cfg = load_yaml(args.config)
    acfg = cfg["analysis"]
    out_dir = args.out_dir or resolve_path(acfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    refs = args.ref_bpm or []
    if len(refs) not in (0, 1, len(args.recordings)):
        parser.error("--ref-bpm: tek değer ya da kayıt başına bir değer verin")

    rows: list[dict[str, Any]] = []
    for i, path in enumerate(args.recordings):
        rec = load_recording(path)
        ref = refs[i] if len(refs) > 1 else (refs[0] if refs else None)
        variants = args.variants or rec.available_variants()
        for variant in variants:
            if VARIANT_FIELDS[variant] not in rec.data:
                print(f"[atlandı] {rec.name}: '{variant}' varyantı kayıtta yok")
                continue
            try:
                prep, results = analyze_variant(rec, variant, cfg, acfg["methods"], ref)
            except ValueError as e:
                print(f"[atlandı] {rec.name} / {variant}: {e}")
                continue
            png = out_dir / f"{rec.name}__{variant}.png"
            plot_variant(rec, variant, prep, results, ref, cfg, png)
            print(f"Grafik: {png}")
            group = VARIANT_LABELS[variant] if len(args.recordings) == 1 \
                else f"{rec.name} / {VARIANT_LABELS[variant]}"
            for r in results:
                rows.append({
                    "recording": rec.name, "variant": variant, "group": group,
                    "method": r.method, "bpm": r.bpm, "ref_bpm": ref,
                    "error_bpm": (r.bpm - ref) if ref is not None else np.nan,
                    "abs_error_bpm": abs(r.bpm - ref) if ref is not None else np.nan,
                    "snr_db": r.snr_db, "snr_ref_db": r.snr_ref_db, "nan_ratio": prep.nan_ratio,
                })

    df = pd.DataFrame(rows)
    if df.empty:
        print("Analiz edilebilen varyant yok.")
        return df
    stem = args.recordings[0].stem if len(args.recordings) == 1 \
        else f"multi_{datetime.now():%Y%m%d_%H%M%S}"
    df.to_csv(out_dir / f"{stem}_summary.csv", index=False)
    if df["group"].nunique() >= 2:
        if df["group"].nunique() > len(CATEGORICAL):
            print(f"[uyarı] karşılaştırma grafiğinde ilk {len(CATEGORICAL)} varyant gösteriliyor")
        plot_comparison(df, out_dir / f"{stem}_comparison.png", has_ref=bool(refs))
        print(f"Karşılaştırma: {out_dir / f'{stem}_comparison.png'}")
    cols = ["recording", "variant", "method", "bpm", "error_bpm", "snr_db", "snr_ref_db"]
    with pd.option_context("display.float_format", "{:.2f}".format, "display.width", 120):
        print(df[cols].to_string(index=False))
    print(f"Özet: {out_dir / f'{stem}_summary.csv'}")
    return df


if __name__ == "__main__":
    main()
