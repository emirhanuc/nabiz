"""``nabiz.signal.tracking`` ve yoğun/seyrek detrend eşitliği testleri."""

import numpy as np
import pytest

from nabiz.signal.detrend import tarvainen_detrend, tarvainen_detrend_dense
from nabiz.signal.tracking import (
    KalmanState,
    is_harmonic,
    kalman_step,
    local_max_in_range,
    measurement_noise,
    select_peak,
)

F = np.linspace(0, 5, 501)  # 0.01 Hz bin
LOW, HIGH = 0.7, 4.0
KW = dict(search_hz=0.25, reacquire_updates=3, reacquire_power_ratio=2.0, harmonic_tol=0.1)


def _spectrum(*peaks: tuple[float, float], width: float = 0.03) -> np.ndarray:
    """Gauss tepelerinden sentetik spektrum: ``(frekans, güç)`` çiftleri."""
    p = np.full_like(F, 1e-6)
    for hz, power in peaks:
        p += power * np.exp(-0.5 * ((F - hz) / width) ** 2)
    return p


def test_is_harmonic() -> None:
    """2x ve 0.5x (tolerans içinde) harmonik; diğerleri değil."""
    assert is_harmonic(2.4, 1.2, 0.1) and is_harmonic(2.2, 1.2, 0.1)
    assert is_harmonic(0.6, 1.2, 0.1)
    assert not is_harmonic(1.6, 1.2, 0.1) and not is_harmonic(3.6, 1.2, 0.1)
    assert not is_harmonic(1.0, 0.0, 0.1)


def test_first_call_takes_global() -> None:
    """Önceki tahmin yoksa global tepe seçilir ve kilitlenme sayılır."""
    c = select_peak(F, _spectrum((1.2, 1), (2.0, 3)), LOW, HIGH, None, 0, **KW)
    assert c.hz == pytest.approx(2.0, abs=0.01) and c.reacquired


def test_prefers_local_peak_then_reacquires() -> None:
    """Uzak, baskın tepe: önce yerel tutulur, 3. ardışık güncellemede yeniden kilitlenilir."""
    p = _spectrum((1.2, 1), (1.8, 5))
    pending, choices = 0, []
    for _ in range(3):
        c = select_peak(F, p, LOW, HIGH, 1.2, pending, **KW)
        pending = c.pending
        choices.append(c)
    assert [c.reacquired for c in choices] == [False, False, True]
    assert choices[0].hz == pytest.approx(1.2, abs=0.01)
    assert choices[0].global_hz == pytest.approx(1.8, abs=0.01)
    assert choices[2].hz == pytest.approx(1.8, abs=0.01)


def test_weak_far_peak_does_not_count() -> None:
    """Uzak tepe yerel tepeden güçlü ama oran eşiğinin altındaysa sayaç ilerlemez."""
    p = _spectrum((1.2, 1), (1.8, 1.5))
    c = select_peak(F, p, LOW, HIGH, 1.2, 2, **KW)
    assert c.pending == 0 and not c.reacquired and c.hz == pytest.approx(1.2, abs=0.01)


def test_harmonic_never_reacquires() -> None:
    """Global tepe 2x ise (ne kadar güçlü olursa olsun) hiçbir zaman kilitlenilmez."""
    p = _spectrum((1.2, 1), (2.4, 50))
    pending = 0
    for _ in range(10):
        c = select_peak(F, p, LOW, HIGH, 1.2, pending, **KW)
        pending = c.pending
        assert c.hz == pytest.approx(1.2, abs=0.01) and c.harmonic_rejected and not c.reacquired
    # Alt harmonik (0.5x) de aynı
    c = select_peak(F, _spectrum((2.4, 1), (1.2, 50)), LOW, HIGH, 2.4, 0, **KW)
    assert c.hz == pytest.approx(2.4, abs=0.01) and c.harmonic_rejected


def test_slope_is_not_a_peak() -> None:
    """Arama penceresi yalnızca uzak tepenin yamacını içeriyorsa yerel tepe yoktur."""
    p = _spectrum((2.0, 10), width=0.3)
    assert local_max_in_range(F, p, 1.0, 1.4) is None
    c = select_peak(F, p, LOW, HIGH, 1.2, 0, **KW)
    assert c.reacquired and c.hz == pytest.approx(2.0, abs=0.01)


def test_kalman_step() -> None:
    """İlk adım ölçümle başlar; küçük R ölçüme, büyük R öncekine yakın kalır."""
    s = kalman_step(None, 70.0, r=4.0, dt=1.0, q=4.0)
    assert s == KalmanState(70.0, 4.0)
    near_meas = kalman_step(s, 80.0, r=0.01, dt=1.0, q=4.0)
    near_prev = kalman_step(s, 80.0, r=1e4, dt=1.0, q=4.0)
    assert near_meas.x == pytest.approx(80.0, abs=0.1)
    assert near_prev.x == pytest.approx(70.0, abs=0.1)
    assert near_meas.p < s.p + 4.0  # güncelleme belirsizliği azaltır


def test_measurement_noise() -> None:
    """R = r_base / SNR_lin, alt sınırla."""
    assert measurement_noise(0.0, 4.0, 0.1) == pytest.approx(4.0)
    assert measurement_noise(10.0, 4.0, 0.1) == pytest.approx(0.4)
    assert measurement_noise(-30.0, 4.0, 0.1) == pytest.approx(40.0)
    assert measurement_noise(float("-inf"), 4.0, 0.1) == pytest.approx(40.0)


@pytest.mark.parametrize("n", [3, 50, 300])
def test_dense_equals_sparse_detrend(n: int) -> None:
    """Yoğun referans ile seyrek bantlı çözüm aynı sonucu vermeli (tek ve çok kanallı)."""
    rng = np.random.default_rng(n)
    x = np.cumsum(rng.standard_normal((n, 2)), axis=0)
    np.testing.assert_allclose(tarvainen_detrend_dense(x, 100), tarvainen_detrend(x, 100),
                               atol=1e-7)
    np.testing.assert_allclose(tarvainen_detrend_dense(x[:, 0], 10),
                               tarvainen_detrend(x[:, 0], 10), atol=1e-7)
