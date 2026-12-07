"""``nabiz.signal.filters`` ve ``nabiz.signal.spectral`` testleri."""

import numpy as np
import pytest
from scipy import signal as sps

from nabiz.signal.filters import (
    bandpass_causal_step,
    bandpass_zero_phase,
    butter_bandpass_sos,
    causal_initial_state,
)
from nabiz.signal.spectral import hz_to_bpm, peak_frequency, snr_db, welch_psd

FS = 30.0


@pytest.fixture
def sos() -> np.ndarray:
    """0.7-4 Hz, 4. derece Butterworth."""
    return butter_bandpass_sos(0.7, 4.0, FS, 4)


def _sine(hz: float, seconds: float = 30.0) -> np.ndarray:
    t = np.arange(int(seconds * FS)) / FS
    return np.sin(2 * np.pi * hz * t)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2)))


def test_bandpass_passes_and_rejects(sos: np.ndarray) -> None:
    """Geçiş bandı ~1 kazanç, durdurma bandı güçlü bastırma (orta kısım, kenar etkisi hariç)."""
    mid = slice(150, -150)
    assert _rms(bandpass_zero_phase(_sine(1.5), sos)[mid]) / _rms(_sine(1.5)[mid]) == \
        pytest.approx(1.0, abs=0.03)
    assert _rms(bandpass_zero_phase(_sine(0.1), sos)[mid]) < 0.01
    assert _rms(bandpass_zero_phase(_sine(8.0), sos)[mid]) < 0.01


def test_zero_phase_has_no_lag(sos: np.ndarray) -> None:
    """Sıfır fazlı filtre çıktısı girdiyle zaman hizalı olmalı (çapraz korelasyon tepesi 0)."""
    x = _sine(1.2)
    y = bandpass_zero_phase(x, sos)
    lags = np.arange(-15, 16)
    corr = [np.dot(x[100:-100], np.roll(y, k)[100:-100]) for k in lags]
    assert lags[int(np.argmax(corr))] == 0


def test_causal_chunks_equal_whole(sos: np.ndarray) -> None:
    """Parça parça nedensel filtreleme, tek seferde sosfilt ile birebir aynı olmalı."""
    x = np.random.default_rng(0).standard_normal(500) + 100
    zi = causal_initial_state(sos, x[0])
    whole, _ = sps.sosfilt(sos, x, zi=zi)
    parts, state = [], zi
    for chunk in np.array_split(x, 7):
        y, state = bandpass_causal_step(sos, chunk, state)
        parts.append(y)
    np.testing.assert_allclose(np.concatenate(parts), whole, atol=1e-10)


def test_butter_rejects_bad_band() -> None:
    """Geçersiz bant sınırları hata vermeli."""
    for low, high in [(0.0, 4.0), (4.0, 0.7), (0.7, 15.0)]:
        with pytest.raises(ValueError):
            butter_bandpass_sos(low, high, FS, 4)


@pytest.mark.parametrize("hz", [0.8, 1.2, 2.0, 3.5])
def test_peak_frequency_finds_sine_in_noise(hz: float) -> None:
    """Gürültülü sinüste tepe ±1 BPM içinde bulunmalı."""
    x = _sine(hz) + np.random.default_rng(1).normal(0, 1.0, int(30 * FS))
    f, p = welch_psd(x, FS, segment_sec=10, overlap=0.5, nfft=4096)
    assert hz_to_bpm(peak_frequency(f, p, 0.7, 4.0)) == pytest.approx(hz * 60, abs=1.0)


def test_peak_ignores_out_of_band() -> None:
    """Bant dışındaki daha güçlü tepe yok sayılmalı."""
    x = 5 * _sine(0.3) + _sine(1.5)
    f, p = welch_psd(x, FS, 10, 0.5, 4096)
    assert peak_frequency(f, p, 0.7, 4.0) == pytest.approx(1.5, abs=0.02)
    with pytest.raises(ValueError):
        peak_frequency(f, p, 20, 30)


def test_welch_short_signal_single_segment() -> None:
    """Segmentten kısa sinyal tek segmentle işlenmeli."""
    f, p = welch_psd(_sine(1.2, seconds=5), FS, segment_sec=10, overlap=0.5, nfft=1024)
    assert len(f) == 513
    assert f[np.argmax(p)] == pytest.approx(1.2, abs=0.05)


def test_snr_clean_higher_than_noisy() -> None:
    """Temiz sinyalin SNR'ı gürültülüden büyük; harmonik sinyal tarafında sayılmalı."""
    rng = np.random.default_rng(2)
    clean = _sine(1.2) + 0.5 * _sine(2.4) + rng.normal(0, 0.1, 900)
    noisy = _sine(1.2) + rng.normal(0, 2.0, 900)
    snrs = []
    for x in (clean, noisy):
        f, p = welch_psd(x, FS, 10, 0.5, 4096)
        snrs.append(snr_db(f, p, 1.2, 0.7, 4.0, 0.1))
    assert snrs[0] > 10 > snrs[1]
    # Harmonik sinyal sayılmazsa (yanlış f0) SNR düşmeli
    f, p = welch_psd(clean, FS, 10, 0.5, 4096)
    assert snr_db(f, p, 1.2, 0.7, 4.0, 0.1) > snr_db(f, p, 1.7, 0.7, 4.0, 0.1)


def test_snr_edge_cases() -> None:
    """Gürültü sıfırsa +inf, sinyal sıfırsa -inf."""
    f = np.linspace(0, 5, 51)
    p = np.where(np.isclose(f, 1.2), 1.0, 0.0)
    assert snr_db(f, p, 1.2, 0.7, 4.0, 0.05) == float("inf")
    assert snr_db(f, p, 3.0, 0.7, 1.9, 0.05) == float("-inf")
