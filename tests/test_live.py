"""``LiveEstimator`` testleri: sentetik akış kare kare beslenir."""

import copy
from collections.abc import Callable

import numpy as np
import pytest

from nabiz.config import load_yaml
from nabiz.eval.synthetic import (
    Profile,
    ramp_profile,
    step_profile,
    synthetic_recording,
    window_profile,
)
from nabiz.live import (
    CONF_HIGH,
    CONF_LOW,
    STATUS_LOW_SIGNAL,
    STATUS_NO_FACE,
    STATUS_OK,
    STATUS_WARMUP,
    LiveEstimate,
    LiveEstimator,
    confidence_level,
)

ROIS = ["forehead", "left_cheek", "right_cheek"]
FS = 30.0


@pytest.fixture(scope="module")
def cfg() -> dict:
    """Varsayılan yapılandırma."""
    return load_yaml()


def feed(cfg: dict, duration: float, hr: Profile, method: str = "pos",
         face_off: tuple[float, float] | None = None,
         nan_block: tuple[float, float] | None = None,
         on_time: Callable[[LiveEstimator, float], None] | None = None,
         **rgb_kwargs: Profile) -> list[LiveEstimate]:
    """Sentetik akışı kare kare besler ve tüm tahminleri döndürür."""
    t, rgb = synthetic_recording(duration, FS, hr, n_roi=3, **rgb_kwargs)
    est = LiveEstimator(cfg, ROIS, method)
    out = []
    for i, ti in enumerate(t):
        if on_time:
            on_time(est, ti)
        face = not (face_off and face_off[0] <= ti < face_off[1])
        frame = rgb[i]
        if not face or (nan_block and nan_block[0] <= ti < nan_block[1]):
            frame = np.full_like(frame, np.nan)
        e = est.push(ti, frame, face)
        if e is not None:
            out.append(e)
    return out


def ok_after(ests: list[LiveEstimate], t0: float) -> list[LiveEstimate]:
    """``t0``'dan sonraki ``ok`` tahminler."""
    return [e for e in ests if e.t >= t0 and e.status == STATUS_OK]


def test_constant_rate_and_warmup(cfg: dict) -> None:
    """Sabit 72 BPM: ~9 s ısınma, sonra tüm tahminler ±2 BPM ve güven yüksek; saniyede bir güncelleme."""
    ests = feed(cfg, 30, 1.2)
    warm = [e for e in ests if e.status == STATUS_WARMUP]
    assert warm and max(e.t for e in warm) < 9.5
    assert all(e.t < 9.5 for e in warm)
    ok = ok_after(ests, 9.5)
    assert len(ok) >= 19
    assert all(abs(e.bpm - 72) < 2 for e in ok)
    assert all(e.confidence == CONF_HIGH for e in ok)
    assert np.allclose(np.diff([e.t for e in ests]), 1.0, atol=0.1)


def test_step_change_reacquires(cfg: dict) -> None:
    """70 → 95 (arama aralığının dışında): adımdan en geç W + 3 s sonra ±3 BPM içinde."""
    ests = feed(cfg, 45, step_profile(20, 70 / 60, 95 / 60))
    assert all(abs(e.bpm - 70) < 3 for e in ok_after(ests, 9.5) if e.t < 22)
    late = ok_after(ests, 20 + cfg["live"]["window_sec"] + 3)
    assert late and all(abs(e.bpm - 95) < 3 for e in late)
    assert any(e.reacquired for e in ests if e.t > 20)


def test_ramp_tracked_with_half_window_lag(cfg: dict) -> None:
    """Rampa 70 → 90 (15–35 s): tahmin, ~W/2 gecikmeli gerçek değeri ±3 BPM izler, sıçrama yok."""
    hr = ramp_profile(15, 35, 70 / 60, 90 / 60)
    ests = ok_after(feed(cfg, 45, hr), 9.5)
    lag = cfg["live"]["window_sec"] / 2
    for e in ests:
        assert abs(e.bpm - hr(np.array([e.t - lag]))[0] * 60) < 3, e.t
    assert np.max(np.abs(np.diff([e.bpm for e in ests]))) < 4


def test_persistent_second_harmonic(cfg: dict) -> None:
    """Kalıcı güçlü ikinci harmonik (t ≥ 12 s): ham tepe 144'e kayar, takipçi 72'de kalır."""
    ests = feed(cfg, 40, 1.2, harmonic_amp=window_profile(12, 1e9, 1.6, 0.3))
    ok = ok_after(ests, 9.5)
    assert all(abs(e.bpm - 72) < 3 for e in ok)
    late = [e for e in ok if e.t >= 24]
    assert sum(abs(e.bpm_raw_peak - 144) < 3 for e in late) >= len(late) * 0.8  # senaryo gerçekten zor
    assert any(e.harmonic_rejected for e in late)
    assert not any(e.reacquired for e in ok if e.t > 10)


def test_illumination_burst_does_not_jump(cfg: dict) -> None:
    """GREEN + kısa 1.8 Hz patlama: ham tepe 108'e sıçrar, takipçi sıçramaz, güven düşer."""
    ests = feed(cfg, 40, 1.2, method="green", illum_amp=window_profile(20, 22, 0.012))
    ok = ok_after(ests, 9.5)
    assert any(abs(e.bpm_raw_peak - 108) < 3 for e in ok)  # ham tahmin yanılıyor
    assert all(abs(e.bpm - 72) < 3 for e in ok)              # takipçi yanılmıyor
    assert any(e.confidence == CONF_LOW for e in ok if 20 < e.t < 32)


def test_face_loss_and_recovery(cfg: dict) -> None:
    """4 s yüz kaybı: durum no_face (BPM son değerde tutulur), sonra toparlanma."""
    ests = feed(cfg, 45, 1.2, face_off=(20, 24))
    lost = [e for e in ests if 21.2 <= e.t < 24]
    assert lost and all(e.status == STATUS_NO_FACE for e in lost)
    assert all(abs(e.bpm - 72) < 2 for e in lost)
    after = ok_after(ests, 24)
    assert all(abs(e.bpm - 72) < 3 for e in after)
    assert after[0].confidence == CONF_LOW  # kayıp hâlâ pencerede
    assert all(e.confidence == CONF_HIGH for e in after if e.t >= 24 + cfg["live"]["window_sec"] + 1)


def test_nan_block_lowers_confidence(cfg: dict) -> None:
    """2 s NaN bloğu (yüz var): tahmin sürer ama güven yüksekten düşer; aşırı NaN -> low_signal."""
    ests = feed(cfg, 40, 1.2, nan_block=(20, 22))
    during = ok_after(ests, 22.5)
    during = [e for e in during if e.t < 30]
    assert during and all(abs(e.bpm - 72) < 3 for e in during)
    assert all(e.confidence != CONF_HIGH for e in during)
    heavy = feed(cfg, 30, 1.2, nan_block=(14, 22))
    assert any(e.status == STATUS_LOW_SIGNAL for e in heavy)


def test_method_switch_keeps_buffer(cfg: dict) -> None:
    """Yöntem değişince yeniden ısınma olmaz; sonraki tahmin yeni yöntemle ve doğru."""
    switched = {"done": False}

    def switch(est: LiveEstimator, t: float) -> None:
        if t >= 15 and not switched["done"]:
            est.set_method("chrom")
            switched["done"] = True

    ests = feed(cfg, 25, 1.2, on_time=switch)
    after = [e for e in ests if e.t >= 15]
    assert after[0].status == STATUS_OK and after[0].method == "chrom"
    assert all(abs(e.bpm - 72) < 2 for e in after)
    with pytest.raises(KeyError):
        LiveEstimator(cfg, ROIS).set_method("ica")


@pytest.mark.parametrize("mode", ["causal", "zero_phase"])
def test_filter_modes(cfg: dict, mode: str) -> None:
    """Nedensel ve sıfır fazlı modlar doğru nabzı bulmalı; geçersiz mod hata vermeli."""
    c = copy.deepcopy(cfg)
    c["live"]["filter_mode"] = mode
    ok = ok_after(feed(c, 20, 1.5), 9.5)
    assert ok and all(abs(e.bpm - 90) < 2 for e in ok)
    c["live"]["filter_mode"] = "acausal"
    with pytest.raises(ValueError):
        feed(c, 12, 1.5)


def test_deterministic(cfg: dict) -> None:
    """Aynı akış aynı tahminleri vermeli."""
    a = [e.bpm for e in feed(cfg, 15, 1.3)]
    b = [e.bpm for e in feed(cfg, 15, 1.3)]
    np.testing.assert_array_equal(a, b)


def test_non_increasing_timestamp_ignored(cfg: dict) -> None:
    """Geri giden ya da tekrar eden zaman damgası yok sayılmalı."""
    est = LiveEstimator(cfg, ROIS)
    est.push(1.0, np.ones((3, 3)), True)
    assert est.push(1.0, np.ones((3, 3)), True) is None
    assert est.push(0.5, np.ones((3, 3)), True) is None
    assert len(est._buf) == 1


def test_confidence_level(cfg: dict) -> None:
    """Güven seviyeleri: üç koşulun hepsi sağlanmalı."""
    cc = cfg["live"]["confidence"]
    assert confidence_level(5.0, 0.0, 1.0, cc) == "high"
    assert confidence_level(1.0, 0.0, 1.0, cc) == "medium"
    assert confidence_level(5.0, 0.1, 1.0, cc) == "medium"
    assert confidence_level(5.0, 0.0, 0.9, cc) == "medium"
    assert confidence_level(-1.0, 0.0, 1.0, cc) == "low"
    assert confidence_level(5.0, 0.3, 1.0, cc) == "low"
