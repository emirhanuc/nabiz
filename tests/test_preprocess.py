"""``nabiz.signal.preprocess`` ve ``nabiz.signal.detrend`` testleri."""

import numpy as np
import pytest

from nabiz.signal.detrend import tarvainen_detrend
from nabiz.signal.preprocess import combine_rois, interpolate_nans, nan_ratio, resample_uniform

ROIS = ["forehead", "left_cheek", "right_cheek"]


def test_combine_rois_mean_ignores_nan() -> None:
    """mean modu NaN ROI'leri yok saymalı; hepsi NaN ise satır NaN."""
    rgb = np.array([
        [[1, 1, 1], [3, 3, 3], [np.nan] * 3],
        [[np.nan] * 3] * 3,
    ], dtype=float)
    out = combine_rois(rgb, ROIS, "mean")
    np.testing.assert_allclose(out[0], [2, 2, 2])
    assert np.all(np.isnan(out[1]))


def test_combine_rois_single_and_errors() -> None:
    """Tek ROI seçimi ve hatalı girdiler."""
    rgb = np.arange(2 * 3 * 3, dtype=float).reshape(2, 3, 3)
    np.testing.assert_array_equal(combine_rois(rgb, ROIS, "left_cheek"), rgb[:, 1])
    with pytest.raises(ValueError):
        combine_rois(rgb, ROIS, "chin")
    with pytest.raises(ValueError):
        combine_rois(rgb[:, :2], ROIS, "mean")


def test_interpolate_nans_linear_and_edges() -> None:
    """İç NaN'ler zamana göre doğrusal, kenarlar en yakın değerle dolmalı."""
    t = np.array([0.0, 1.0, 3.0, 4.0, 5.0])
    x = np.array([np.nan, 1.0, np.nan, 4.0, np.nan])
    out = interpolate_nans(t, x, max_nan_ratio=0.7)
    np.testing.assert_allclose(out, [1.0, 1.0, 3.0, 4.0, 4.0])


def test_interpolate_nans_multichannel_and_ratio() -> None:
    """Çok kanallı girdi ve NaN oranı eşiği."""
    t = np.arange(4.0)
    x = np.array([[0, 0], [np.nan, 10], [2, 20], [3, 30]], dtype=float)
    np.testing.assert_allclose(interpolate_nans(t, x, 0.5)[1], [1, 10])
    assert nan_ratio(x) == 0.25
    with pytest.raises(ValueError, match="NaN oranı"):
        interpolate_nans(t, x, 0.1)
    with pytest.raises(ValueError):
        interpolate_nans(t, np.full(4, np.nan), 1.0)


def test_resample_uniform_preserves_sine() -> None:
    """Titreşimli zaman damgalarından yeniden örneklenen sinüs, gerçek değerlere yakın olmalı."""
    rng = np.random.default_rng(0)
    t = np.sort(np.arange(300) / 30 + rng.normal(0, 0.004, 300))
    t -= t[0]
    x = np.sin(2 * np.pi * 1.2 * t)
    t_u, x_u = resample_uniform(t, x, fs=30.0)
    assert np.allclose(np.diff(t_u), 1 / 30)
    assert t_u[0] == t[0] and t_u[-1] <= t[-1]
    np.testing.assert_allclose(x_u, np.sin(2 * np.pi * 1.2 * t_u), atol=0.03)


def test_resample_uniform_multichannel_and_errors() -> None:
    """Kanal sayısı korunmalı; bozuk girdiler hata vermeli."""
    t = np.linspace(0, 1, 11)
    x = np.column_stack([t, 2 * t, 3 * t])
    t_u, x_u = resample_uniform(t, x, fs=20)
    assert x_u.shape == (21, 3)
    np.testing.assert_allclose(x_u[:, 2], 3 * t_u)
    with pytest.raises(ValueError):
        resample_uniform(t[::-1], x, 20)
    with pytest.raises(ValueError):
        resample_uniform(t, np.where(t > 0.5, np.nan, t), 20)
    with pytest.raises(ValueError):
        resample_uniform(t, x, 0)


def test_tarvainen_removes_trend_keeps_pulse() -> None:
    """Yavaş karesel trend çıkmalı, 1.2 Hz bileşeni korunmalı."""
    fs = 30.0
    t = np.arange(900) / fs
    pulse = np.sin(2 * np.pi * 1.2 * t)
    trend = 5 + 0.3 * t + 0.02 * t**2
    out = tarvainen_detrend(pulse + trend, lam=100)
    inner = slice(60, -60)  # kenar etkisi dışında
    np.testing.assert_allclose(out[inner], pulse[inner], atol=0.05)


def test_tarvainen_multichannel_and_errors() -> None:
    """Kanal başına bağımsız çalışmalı; geçersiz lam hata vermeli."""
    t = np.arange(300) / 30
    x = np.column_stack([t, -2 * t])
    out = tarvainen_detrend(x, 50)
    assert out.shape == x.shape
    np.testing.assert_allclose(out, 0, atol=1e-6)  # doğrusal trend tamamen çıkar
    with pytest.raises(ValueError):
        tarvainen_detrend(x, 0)
    np.testing.assert_allclose(tarvainen_detrend(np.array([1.0, 3.0]), 10), [-1, 1])
