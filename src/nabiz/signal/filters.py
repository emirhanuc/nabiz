"""Butterworth bant geçiren filtreler (saf fonksiyonlar).

- Offline: ``bandpass_zero_phase`` (``sosfiltfilt``, ileri-geri, sıfır faz; etkin derece 2x).
- Canlı: ``bandpass_causal_step`` (``sosfilt``, nedensel). Filtre durumu (``zi``) çağırana
  verilir ve geri alınır, böylece fonksiyon saf kalır ve akış parça parça işlenebilir.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sps


def butter_bandpass_sos(low_hz: float, high_hz: float, fs: float, order: int) -> np.ndarray:
    """Butterworth bant geçiren filtre katsayılarını (SOS) tasarlar.

    Args:
        low_hz: Alt kesim frekansı (Hz).
        high_hz: Üst kesim frekansı (Hz).
        fs: Örnekleme frekansı (Hz).
        order: Filtre derecesi (bant geçirende toplam derece ``2 * order``).

    Returns:
        ``(n_sections, 6)`` SOS dizisi.

    Raises:
        ValueError: ``0 < low_hz < high_hz < fs/2`` sağlanmazsa.
    """
    if not 0 < low_hz < high_hz < fs / 2:
        raise ValueError(f"0 < low ({low_hz}) < high ({high_hz}) < fs/2 ({fs / 2}) olmalı")
    return sps.butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")


def bandpass_zero_phase(x: np.ndarray, sos: np.ndarray) -> np.ndarray:
    """Sıfır fazlı (ileri-geri) filtreleme; offline analiz için.

    Args:
        x: ``(T,)`` ya da ``(T, C)`` sinyal (zaman ekseni 0).
        sos: ``butter_bandpass_sos`` çıktısı.

    Returns:
        Filtrelenmiş sinyal, ``x`` ile aynı şekil.
    """
    return sps.sosfiltfilt(sos, np.asarray(x, dtype=np.float64), axis=0)


def causal_initial_state(sos: np.ndarray, x0: float = 0.0) -> np.ndarray:
    """Nedensel filtre için başlangıç durumu; ``x0`` sabit girdisinde geçici rejimi bastırır.

    Args:
        sos: SOS katsayıları.
        x0: Akışın ilk örneği (ya da beklenen DC seviyesi).

    Returns:
        ``(n_sections, 2)`` başlangıç durumu.
    """
    return sps.sosfilt_zi(sos) * x0


def bandpass_causal_step(
    sos: np.ndarray, chunk: np.ndarray, zi: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Bir parçayı nedensel olarak filtreler; canlı akış için.

    Ardışık parçalara art arda uygulandığında, tüm sinyale tek seferde ``sosfilt``
    uygulamakla aynı sonucu verir.

    Args:
        sos: SOS katsayıları.
        chunk: ``(n,)`` yeni örnekler.
        zi: Önceki çağrıdan dönen filtre durumu (ilk çağrıda ``causal_initial_state``).

    Returns:
        ``(y, zf)``: filtrelenmiş parça ve bir sonraki çağrı için durum.
    """
    y, zf = sps.sosfilt(sos, np.asarray(chunk, dtype=np.float64), zi=zi)
    return y, zf
