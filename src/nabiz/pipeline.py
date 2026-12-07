"""Ham kayıttan nabız tahminine ortak işleme hattı (saf fonksiyonlar).

    t, rgb (T, n_roi, 3) → ROI birleştirme → NaN interpolasyonu → sabit fs
      → yöntem (GREEN / CHROM / POS) → Tarvainen detrend → bant geçiren (sıfır faz)
      → Welch PSD → tepe BPM + SNR

Tüm yöntemlere aynı son işleme uygulanır ki karşılaştırma adil olsun.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from nabiz.methods import get_method
from nabiz.signal.detrend import tarvainen_detrend
from nabiz.signal.filters import bandpass_zero_phase, butter_bandpass_sos
from nabiz.signal.preprocess import combine_rois, interpolate_nans, nan_ratio, resample_uniform
from nabiz.signal.spectral import hz_to_bpm, peak_frequency, snr_db, welch_psd


@dataclass(frozen=True)
class PreparedSignal:
    """Yönteme girmeye hazır, sabit örneklemeli RGB sinyali.

    Attributes:
        t: ``(N,)`` düzgün zaman ızgarası (saniye).
        rgb: ``(N, 3)`` RGB.
        fs: Örnekleme frekansı (Hz).
        nan_ratio: Birleştirilmiş sinyalde doldurulan örneklerin oranı.
    """

    t: np.ndarray
    rgb: np.ndarray
    fs: float
    nan_ratio: float


@dataclass(frozen=True)
class HrResult:
    """Bir yöntemin nabız tahmini ve ara sinyalleri.

    Attributes:
        method: Yöntem adı.
        bpm: Tahmin edilen nabız (BPM).
        snr_db: Tahmin edilen tepe çevresinde SNR (dB).
        snr_ref_db: Referans nabız çevresinde SNR (dB); referans yoksa NaN. de Haan & Jeanne
            (2013) SNR'ı referans frekansta tanımlar; makale için asıl metrik budur.
        raw: ``(N,)`` yöntem çıktısı.
        filtered: ``(N,)`` detrend + bant geçiren sonrası sinyal.
        f: Frekanslar (Hz).
        psd: Welch PSD.
    """

    method: str
    bpm: float
    snr_db: float
    snr_ref_db: float
    raw: np.ndarray
    filtered: np.ndarray
    f: np.ndarray
    psd: np.ndarray


def prepare_signal(
    t: np.ndarray, rgb_rois: np.ndarray, roi_names: Sequence[str], signal_cfg: dict[str, Any]
) -> PreparedSignal:
    """ROI'leri birleştirir, NaN'leri doldurur ve sabit fs'e yeniden örnekler.

    Args:
        t: ``(T,)`` kare zaman damgaları (saniye).
        rgb_rois: ``(T, n_roi, 3)`` ham RGB.
        roi_names: ROI adları.
        signal_cfg: Yapılandırmadaki ``signal`` bölümü.

    Returns:
        Hazırlanmış sinyal.

    Raises:
        ValueError: NaN oranı ``max_nan_ratio``'yu aşarsa ya da zaman damgaları bozuksa.
    """
    rgb = combine_rois(rgb_rois, roi_names, signal_cfg["roi_combine"])
    ratio = nan_ratio(rgb)
    filled = interpolate_nans(t, rgb, signal_cfg["max_nan_ratio"])
    fs = float(signal_cfg["fs"])
    t_u, rgb_u = resample_uniform(t, filled, fs)
    return PreparedSignal(t=t_u, rgb=rgb_u, fs=fs, nan_ratio=ratio)


def estimate_hr(
    prep: PreparedSignal, method: str, cfg: dict[str, Any], ref_bpm: float | None = None
) -> HrResult:
    """Hazırlanmış sinyalden bir yöntemle nabız tahmin eder.

    Args:
        prep: ``prepare_signal`` çıktısı.
        method: Yöntem adı (``nabiz.methods.METHOD_NAMES``).
        cfg: Tüm yapılandırma.
        ref_bpm: Varsa referans nabız (``snr_ref_db`` için).

    Returns:
        Tahmin ve ara sinyaller.
    """
    scfg = cfg["signal"]
    bp, wcfg = scfg["bandpass"], scfg["welch"]
    raw = get_method(method, cfg)(prep.rgb, prep.fs)
    sos = butter_bandpass_sos(bp["low_hz"], bp["high_hz"], prep.fs, bp["order"])
    filtered = bandpass_zero_phase(tarvainen_detrend(raw, scfg["detrend_lambda"]), sos)
    f, p = welch_psd(filtered, prep.fs, wcfg["segment_sec"], wcfg["overlap"], wcfg["nfft"])
    f0 = peak_frequency(f, p, bp["low_hz"], bp["high_hz"])
    w = scfg["snr"]["window_hz"]
    snr_est = snr_db(f, p, f0, bp["low_hz"], bp["high_hz"], w)
    snr_ref = (snr_db(f, p, ref_bpm / 60.0, bp["low_hz"], bp["high_hz"], w)
               if ref_bpm is not None else float("nan"))
    return HrResult(method=method, bpm=hz_to_bpm(f0), snr_db=snr_est, snr_ref_db=snr_ref,
                    raw=raw, filtered=filtered, f=f, psd=p)
