"""Canlı BPM için zamansal takip (saf fonksiyonlar).

İki katman, iki ayrı sorun:

1. ``select_peak``: **yanlış tepeye sıçramayı** önler. Önceki tahminin ``±search`` çevresindeki
   tepe tercih edilir; aralık dışındaki global tepe ancak art arda ``reacquire_updates`` güncelleme
   boyunca yerel tepeden ``reacquire_power_ratio`` kat güçlü kalırsa yeniden kilitlenilir (gerçek
   nabız değişimi). Global tepe mevcut tahminin ~2x ya da ~0.5x'i ise (harmonik / alt harmonik)
   sayılmaz: bu bir nabız değişimi değil, dalga biçimi etkisidir. Maliyet O(K), K = bant içi bin.
2. ``kalman_step``: **titreşimi** yumuşatır. Skaler Kalman, durum = BPM, rastgele yürüyüş modeli;
   ölçüm gürültüsü SNR'dan türetilir (düşük SNR -> ölçüme az güven). Maliyet O(1).

Kalman tek başına yetmez: yanlış seçilmiş bir tepeyi ölçüm sanıp tahmini ona doğru çeker.
Tepe kısıtı tek başına yetmez: güncellemeler arası ±1-2 BPM oynamayı yumuşatmaz.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nabiz.signal.spectral import band_argmax, parabolic_peak


@dataclass(frozen=True)
class PeakChoice:
    """``select_peak`` sonucu.

    Attributes:
        hz: Seçilen tepe frekansı (Hz, parabolik inceltilmiş).
        global_hz: Bant içindeki en güçlü tepe (takipsiz ham tahmin).
        reacquired: Bu güncellemede (yeniden) kilitlenme oldu mu (Kalman sıfırlanmalı).
        pending: Yeniden kilitlenme için biriken ardışık güncelleme sayısı.
        harmonic_rejected: Global tepe harmonik olduğu için mi reddedildi.
    """

    hz: float
    global_hz: float
    reacquired: bool
    pending: int
    harmonic_rejected: bool


def is_harmonic(candidate_hz: float, ref_hz: float, tol: float) -> bool:
    """``candidate``, ``ref``'in ~2 katı ya da ~yarısı mı.

    Args:
        candidate_hz: Aday frekans.
        ref_hz: Mevcut tahmin.
        tol: Göreli tolerans (ör. 0.1 -> oran 2 ± %10 ya da 0.5 ± %10).

    Returns:
        Harmonik ilişkisi varsa ``True``.
    """
    if ref_hz <= 0:
        return False
    ratio = candidate_hz / ref_hz
    return abs(ratio / 2.0 - 1.0) <= tol or abs(ratio / 0.5 - 1.0) <= tol


def local_max_in_range(f: np.ndarray, p: np.ndarray, lo_hz: float, hi_hz: float) -> int | None:
    """``[lo_hz, hi_hz]`` içindeki en güçlü **gerçek** yerel maksimumun indeksi.

    Yalnızca iki komşusundan da küçük olmayan binler aday olur. Aralığın kenarındaki bir bin,
    uzaktaki büyük bir tepenin yamacı olabileceği için tepe sayılmaz. Aksi hâlde takipçi
    arama penceresinin kenarı boyunca o tepeye doğru "yürüyebilir".

    Args:
        f: Frekanslar (Hz).
        p: Güç spektrumu.
        lo_hz: Aralık alt sınırı.
        hi_hz: Aralık üst sınırı.

    Returns:
        Bin indeksi ya da aralıkta yerel maksimum yoksa ``None``.
    """
    idx = np.flatnonzero((f >= lo_hz) & (f <= hi_hz))
    idx = idx[(idx > 0) & (idx < len(p) - 1)]
    if idx.size == 0:
        return None
    peaks = idx[(p[idx] >= p[idx - 1]) & (p[idx] >= p[idx + 1])]
    if peaks.size == 0:
        return None
    return int(peaks[np.argmax(p[peaks])])


def select_peak(
    f: np.ndarray,
    p: np.ndarray,
    low_hz: float,
    high_hz: float,
    prev_hz: float | None,
    pending: int,
    search_hz: float,
    reacquire_updates: int,
    reacquire_power_ratio: float,
    harmonic_tol: float,
) -> PeakChoice:
    """Önceki tahmine göre kısıtlı tepe seçimi.

    Args:
        f: Frekanslar (Hz).
        p: Güç spektrumu.
        low_hz: Bant alt sınırı.
        high_hz: Bant üst sınırı.
        prev_hz: Mevcut (takip edilen) tahmin; ``None`` ise global tepe seçilir.
        pending: Önceki çağrıdan dönen ``PeakChoice.pending``.
        search_hz: Arama yarı genişliği (Hz).
        reacquire_updates: Yeniden kilitlenme için gereken ardışık güncelleme sayısı.
        reacquire_power_ratio: Global tepenin yerel tepeye göre gereken güç oranı.
        harmonic_tol: ``is_harmonic`` toleransı.

    Returns:
        Seçim.
    """
    k_g = band_argmax(f, p, low_hz, high_hz)
    g_hz = parabolic_peak(f, p, k_g)
    if prev_hz is None:
        return PeakChoice(g_hz, g_hz, True, 0, False)
    lo, hi = max(low_hz, prev_hz - search_hz), min(high_hz, prev_hz + search_hz)
    if lo <= f[k_g] <= hi:
        return PeakChoice(g_hz, g_hz, False, 0, False)
    k_l = local_max_in_range(f, p, lo, hi)
    if k_l is None:  # pencerede gerçek tepe yok (yalnızca uzak bir tepenin yamacı): yeniden kilitlen
        return PeakChoice(g_hz, g_hz, True, 0, False)
    l_hz = parabolic_peak(f, p, k_l)
    if is_harmonic(g_hz, prev_hz, harmonic_tol):
        return PeakChoice(l_hz, g_hz, False, 0, True)
    dominant = p[k_g] >= reacquire_power_ratio * p[k_l]
    pending = pending + 1 if dominant else 0
    if pending >= reacquire_updates:
        return PeakChoice(g_hz, g_hz, True, 0, False)
    return PeakChoice(l_hz, g_hz, False, pending, False)


@dataclass(frozen=True)
class KalmanState:
    """Skaler Kalman durumu.

    Attributes:
        x: Tahmin (BPM).
        p: Tahmin varyansı (BPM^2).
    """

    x: float
    p: float


def measurement_noise(snr_db: float, r_base: float, min_snr_linear: float) -> float:
    """SNR'dan ölçüm gürültüsü varyansı: ``R = r_base / max(SNR_lin, min_snr_linear)``.

    Args:
        snr_db: Ölçümün SNR'ı (dB).
        r_base: 0 dB'deki ölçüm varyansı (BPM^2).
        min_snr_linear: SNR alt sınırı (R'nin üst sınırını belirler).

    Returns:
        ``R`` (BPM^2).
    """
    snr_lin = 10.0 ** (snr_db / 10.0) if np.isfinite(snr_db) else (0.0 if snr_db < 0 else np.inf)
    return r_base / max(snr_lin, min_snr_linear)


def kalman_step(state: KalmanState | None, z: float, r: float, dt: float, q: float) -> KalmanState:
    """Rastgele yürüyüş modelli skaler Kalman adımı.

    Tahmin: ``x⁻ = x``, ``p⁻ = p + q·dt``. Güncelleme: ``k = p⁻/(p⁻+r)``,
    ``x = x⁻ + k (z - x⁻)``, ``p = (1-k) p⁻``.

    Args:
        state: Önceki durum; ``None`` ise ölçümle başlatılır.
        z: Ölçüm (BPM).
        r: Ölçüm varyansı (BPM^2).
        dt: Önceki adımdan beri geçen süre (s).
        q: Süreç gürültüsü yoğunluğu (BPM^2/s).

    Returns:
        Yeni durum.
    """
    if state is None:
        return KalmanState(z, r)
    p_pred = state.p + q * dt
    k = p_pred / (p_pred + r)
    return KalmanState(state.x + k * (z - state.x), (1.0 - k) * p_pred)
