"""Spektral analiz: Welch PSD, tepe frekansından BPM ve SNR (saf fonksiyonlar).

Frekans çözünürlüğü notu: ``W`` saniyelik bir pencerenin gerçek frekans çözünürlüğü ``1/W`` Hz'dir
(10 s -> 0.1 Hz = 6 BPM). ``nfft`` ile sıfır dolgu bu çözünürlüğü **artırmaz**; yalnızca aynı
spektrumu daha sık noktada örnekler (enterpole eder), birbirine 1/W'den yakın iki tepe yine
ayrılamaz. Tek bir tepenin konumu ise ``parabolic_peak`` ile bin altı doğrulukta kestirilir.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sps


def welch_psd(
    x: np.ndarray, fs: float, segment_sec: float, overlap: float, nfft: int
) -> tuple[np.ndarray, np.ndarray]:
    """Welch yöntemiyle güç spektral yoğunluğu (Hann pencere).

    Sinyal ``segment_sec``'ten kısaysa tek segment (periodogram) kullanılır.

    Args:
        x: ``(T,)`` sinyal.
        fs: Örnekleme frekansı (Hz).
        segment_sec: Segment uzunluğu (saniye).
        overlap: Segment örtüşme oranı, ``[0, 1)``.
        nfft: FFT uzunluğu. Sıfır dolgu bin aralığını ``fs / nfft``'ye indirir ama gerçek
            çözünürlük ``1 / segment_sec`` olarak kalır (bkz. modül notu).

    Returns:
        ``(f, P)``: frekanslar (Hz) ve PSD.
    """
    x = np.asarray(x, dtype=np.float64)
    nperseg = int(min(len(x), round(segment_sec * fs)))
    noverlap = int(nperseg * overlap)
    return sps.welch(x, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap,
                     nfft=max(nfft, nperseg), detrend="constant")


def parabolic_peak(f: np.ndarray, p: np.ndarray, k: int) -> float:
    """``k`` binindeki tepenin frekansını komşu iki binle parabol uydurarak inceltir.

    Tepe kenardaysa ya da parabol dejenere ise ``f[k]`` döner. Kayma ±0.5 bin ile sınırlıdır.

    Args:
        f: Eşit aralıklı frekanslar (Hz).
        p: Güç değerleri.
        k: Tepe bininin indeksi.

    Returns:
        İnceltilmiş tepe frekansı (Hz).
    """
    if 0 < k < len(p) - 1:
        a, b, c = p[k - 1], p[k], p[k + 1]
        denom = a - 2 * b + c
        if denom != 0:
            delta = 0.5 * (a - c) / denom
            return float(f[k] + np.clip(delta, -0.5, 0.5) * (f[1] - f[0]))
    return float(f[k])


def band_argmax(f: np.ndarray, p: np.ndarray, low_hz: float, high_hz: float) -> int:
    """``[low_hz, high_hz]`` bandındaki en güçlü binin indeksi.

    Args:
        f: Frekanslar (Hz).
        p: Güç değerleri.
        low_hz: Bant alt sınırı.
        high_hz: Bant üst sınırı.

    Returns:
        Bin indeksi (tüm dizi içinde).

    Raises:
        ValueError: Bant içinde hiç bin yoksa.
    """
    band = np.flatnonzero((f >= low_hz) & (f <= high_hz))
    if band.size == 0:
        raise ValueError("Bant içinde frekans bini yok")
    return int(band[np.argmax(p[band])])


def peak_frequency(f: np.ndarray, p: np.ndarray, low_hz: float, high_hz: float) -> float:
    """``[low_hz, high_hz]`` bandındaki en güçlü tepenin frekansı (parabolik inceltmeyle).

    Args:
        f: Frekanslar (Hz), artan.
        p: PSD değerleri.
        low_hz: Bant alt sınırı.
        high_hz: Bant üst sınırı.

    Returns:
        Tepe frekansı (Hz).

    Raises:
        ValueError: Bant içinde hiç bin yoksa.
    """
    return parabolic_peak(f, p, band_argmax(f, p, low_hz, high_hz))


def hz_to_bpm(hz: float) -> float:
    """Hz -> dakikadaki atım."""
    return hz * 60.0


def snr_db(
    f: np.ndarray, p: np.ndarray, f0: float, low_hz: float, high_hz: float, window_hz: float
) -> float:
    """de Haan & Jeanne (2013) tanımıyla nabız sinyalinin SNR'ı (dB).

    Sinyal gücü: ``f0`` ve ilk harmoniği ``2 f0`` çevresindeki ``±window_hz`` bantlarındaki güç.
    Gürültü gücü: ``[low_hz, high_hz]`` içindeki geri kalan güç. ``p`` zaten güç olduğu için
    (Welch PSD) ayrıca kare alınmaz.

    Kaynak: G. de Haan, V. Jeanne, "Robust pulse rate from chrominance-based rPPG",
    IEEE Trans. Biomed. Eng. 60(10), 2013.

    Args:
        f: Frekanslar (Hz).
        p: PSD.
        f0: Nabız (temel) frekansı (Hz); referans ya da tahmin.
        low_hz: Değerlendirme bandının alt sınırı.
        high_hz: Değerlendirme bandının üst sınırı.
        window_hz: Temel ve harmonik çevresindeki yarım pencere genişliği.

    Returns:
        SNR (dB). Gürültü gücü sıfırsa ``inf``, sinyal gücü sıfırsa ``-inf``.
    """
    band = (f >= low_hz) & (f <= high_hz)
    sig = band & ((np.abs(f - f0) <= window_hz) | (np.abs(f - 2 * f0) <= window_hz))
    noise = band & ~sig
    ps, pn = float(p[sig].sum()), float(p[noise].sum())
    if pn == 0:
        return float("inf")
    if ps == 0:
        return float("-inf")
    return 10.0 * np.log10(ps / pn)
