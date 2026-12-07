"""``nabiz.vision.extract`` ve ``ema_update`` için sentetik testler."""

import numpy as np
import pytest

from nabiz.vision.extract import mean_rgb, valid_mask
from nabiz.vision.face_tracker import ema_update


def _mask(shape: tuple[int, int], y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    """Dikdörtgen ``uint8`` maske (0/255) üretir."""
    m = np.zeros(shape, dtype=np.uint8)
    m[y0:y1, x0:x1] = 255
    return m


def test_mean_rgb_order_and_values() -> None:
    """Sonuç RGB sırasında olmalı ve her ROI kendi bölgesinin rengini vermeli."""
    img = np.zeros((20, 40, 3), dtype=np.uint8)
    img[:, :20] = (10, 20, 30)   # BGR -> RGB (30, 20, 10)
    img[:, 20:] = (200, 100, 50)  # BGR -> RGB (50, 100, 200)
    masks = [_mask((20, 40), 0, 20, 0, 20), _mask((20, 40), 0, 20, 20, 40)]
    out = mean_rgb(img, masks, skin=None, min_pixels=1)
    assert out.shape == (2, 3)
    assert out.dtype == np.float64
    np.testing.assert_allclose(out, [[30, 20, 10], [50, 100, 200]])


def test_mean_rgb_known_average() -> None:
    """İki renk eşit piksel sayısıyla karışınca ortalama tam ortası olmalı."""
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    img[:5] = (0, 0, 100)
    img[5:] = (0, 0, 200)
    out = mean_rgb(img, [np.full((10, 10), 255, np.uint8)], skin=None, min_pixels=1)
    np.testing.assert_allclose(out[0], [150, 0, 0])


def test_skin_intersection_excludes_non_skin() -> None:
    """Deri maskesi dışındaki pikseller ortalamaya girmemeli."""
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    img[:, :5] = (0, 0, 100)
    img[:, 5:] = (255, 255, 255)
    roi = np.full((10, 10), 255, np.uint8)
    skin = _mask((10, 10), 0, 10, 0, 5)
    out = mean_rgb(img, [roi], skin=skin, min_pixels=1)
    np.testing.assert_allclose(out[0], [100, 0, 0])
    assert np.count_nonzero(valid_mask(roi, skin)) == 50
    assert valid_mask(roi, None) is roi


def test_below_min_pixels_is_nan() -> None:
    """Geçerli piksel sayısı eşiğin altındaysa yalnızca o ROI NaN olmalı."""
    img = np.full((10, 10, 3), 80, dtype=np.uint8)
    small = _mask((10, 10), 0, 2, 0, 2)    # 4 piksel
    big = _mask((10, 10), 0, 10, 0, 10)    # 100 piksel
    out = mean_rgb(img, [small, big], skin=None, min_pixels=5)
    assert np.all(np.isnan(out[0]))
    np.testing.assert_allclose(out[1], [80, 80, 80])


def test_threshold_boundary_inclusive() -> None:
    """Tam ``min_pixels`` kadar piksel geçerli sayılmalı."""
    img = np.full((10, 10, 3), 50, dtype=np.uint8)
    out = mean_rgb(img, [_mask((10, 10), 0, 1, 0, 5)], skin=None, min_pixels=5)
    assert np.all(np.isfinite(out))


def test_empty_skin_overlap_is_nan() -> None:
    """ROI ile deri maskesi kesişmiyorsa NaN dönmeli."""
    img = np.full((10, 10, 3), 50, dtype=np.uint8)
    out = mean_rgb(img, [_mask((10, 10), 0, 10, 0, 5)], skin=_mask((10, 10), 0, 10, 5, 10),
                   min_pixels=1)
    assert np.all(np.isnan(out))


def test_no_rois() -> None:
    """ROI listesi boşsa (0, 3) dönmeli."""
    out = mean_rgb(np.zeros((4, 4, 3), np.uint8), [], skin=None, min_pixels=1)
    assert out.shape == (0, 3)


def test_ema_update() -> None:
    """EMA: ilk adım aynen, sonra ağırlıklı ortalama; alpha=1 yumuşatmasız."""
    a, b = np.array([0.0, 10.0]), np.array([10.0, 20.0])
    np.testing.assert_array_equal(ema_update(None, a, 0.5), a)
    np.testing.assert_allclose(ema_update(a, b, 0.25), [2.5, 12.5])
    np.testing.assert_array_equal(ema_update(a, b, 1.0), b)


def test_ema_update_shape_change_resets() -> None:
    """Şekil değişirse önceki durum yok sayılmalı."""
    np.testing.assert_array_equal(ema_update(np.zeros(3), np.ones(2), 0.5), np.ones(2))


@pytest.mark.parametrize("alpha", [0.0, -0.1, 1.5])
def test_ema_update_bad_alpha(alpha: float) -> None:
    """Geçersiz alpha hata vermeli."""
    with pytest.raises(ValueError):
        ema_update(None, np.zeros(2), alpha)
