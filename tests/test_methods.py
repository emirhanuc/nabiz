"""GREEN / CHROM / POS ve uçtan uca işleme hattı testleri (sentetik veri)."""

import numpy as np
import pytest

from nabiz.config import load_yaml
from nabiz.eval.synthetic import synthetic_recording, synthetic_rgb
from nabiz.methods import METHOD_NAMES, get_method
from nabiz.pipeline import PreparedSignal, estimate_hr, prepare_signal

FS = 30.0
ROIS = ["forehead", "left_cheek", "right_cheek"]


@pytest.fixture(scope="module")
def cfg() -> dict:
    """Varsayılan yapılandırma."""
    return load_yaml()


def _prepared(hr_hz: float, **kw: float) -> PreparedSignal:
    t = np.arange(int(30 * FS)) / FS
    return PreparedSignal(t=t, rgb=synthetic_rgb(t, hr_hz, **kw), fs=FS, nan_ratio=0.0)


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_output_shape(method: str, cfg: dict) -> None:
    """Her yöntem (T, 3) -> (T,) döndürmeli ve sonlu olmalı."""
    prep = _prepared(1.2)
    out = get_method(method, cfg)(prep.rgb, FS)
    assert out.shape == (len(prep.t),)
    assert np.all(np.isfinite(out))


@pytest.mark.parametrize("method", METHOD_NAMES)
@pytest.mark.parametrize("hr_hz", [0.9, 1.2, 1.8, 2.5])
def test_methods_find_known_rate(method: str, hr_hz: float, cfg: dict) -> None:
    """Temiz koşulda (yavaş sürüklenme + gürültü) bilinen nabız ±3 BPM içinde bulunmalı."""
    res = estimate_hr(_prepared(hr_hz), method, cfg, ref_bpm=hr_hz * 60)
    assert res.bpm == pytest.approx(hr_hz * 60, abs=3.0)
    assert res.snr_ref_db > 0


def test_chrom_pos_reject_illumination_flicker(cfg: dict) -> None:
    """Nabızdan 4 kat güçlü ortak mod aydınlatma titreşiminde (1.8 Hz) GREEN yanılmalı,
    CHROM ve POS doğru nabzı bulmalı (titreşim tüm kanallarda ortak, krominansta söner)."""
    prep = _prepared(1.2, illum_amp=0.02, pulse_amp=0.005)
    res = {m: estimate_hr(prep, m, cfg, ref_bpm=72.0) for m in METHOD_NAMES}
    assert res["green"].bpm == pytest.approx(108, abs=3)  # titreşimi buluyor
    for m in ("chrom", "pos"):
        assert res[m].bpm == pytest.approx(72, abs=3)
        assert res[m].snr_ref_db > res["green"].snr_ref_db + 10


def test_methods_reject_too_short(cfg: dict) -> None:
    """Pencereden kısa sinyal hata vermeli."""
    rgb = synthetic_rgb(np.arange(10) / FS, 1.2)
    for m in ("chrom", "pos"):
        with pytest.raises(ValueError):
            get_method(m, cfg)(rgb, FS)


def test_get_method_unknown(cfg: dict) -> None:
    """Bilinmeyen yöntem adı hata vermeli."""
    with pytest.raises(KeyError):
        get_method("ica", cfg)


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_pipeline_end_to_end(method: str, cfg: dict) -> None:
    """Titreşimli zaman damgalı, %10 NaN'li, 3 ROI'li sentetik kayıttan doğru nabız."""
    t, rgb = synthetic_recording(30, FS, 1.3, n_roi=3, nan_fraction=0.1, jitter_std_s=0.004)
    prep = prepare_signal(t, rgb, ROIS, cfg["signal"])
    assert prep.rgb.shape[1] == 3 and not np.isnan(prep.rgb).any()
    assert prep.nan_ratio < 0.01  # 3 ROI'nin aynı anda NaN olması nadir
    assert estimate_hr(prep, method, cfg).bpm == pytest.approx(78, abs=3)


def test_pipeline_rejects_mostly_nan(cfg: dict) -> None:
    """Yüz çoğunlukla kayıpsa (tüm ROI'ler NaN) analiz reddedilmeli."""
    t, rgb = synthetic_recording(20, FS, 1.2)
    rgb[: int(0.6 * len(t))] = np.nan
    with pytest.raises(ValueError, match="NaN oranı"):
        prepare_signal(t, rgb, ROIS, cfg["signal"])
