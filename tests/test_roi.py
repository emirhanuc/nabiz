"""``nabiz.vision.roi`` için sentetik testler."""

import numpy as np
import pytest

from nabiz.vision.roi import polygon_mask, roi_masks, roi_polygons


def test_polygon_mask_square_area() -> None:
    """Eksene hizalı kare poligon, kenarlar dahil (n+1)^2 piksel kaplamalı."""
    square = np.array([[10, 20], [29, 20], [29, 39], [10, 39]])
    mask = polygon_mask((100, 80), square)
    assert mask.shape == (100, 80)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)) == {0, 255}
    assert np.count_nonzero(mask) == 20 * 20
    ys, xs = np.nonzero(mask)
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (10, 29, 20, 39)


def test_polygon_mask_clips_outside_image() -> None:
    """Görüntü dışına taşan poligon hata vermemeli, yalnızca içerideki kısım dolmalı."""
    mask = polygon_mask((10, 10), np.array([[-5, -5], [4, -5], [4, 4], [-5, 4]]))
    assert np.count_nonzero(mask) == 25


def test_polygon_mask_degenerate() -> None:
    """Alanı olmayan (tek noktaya çökmüş) poligon en fazla birkaç piksel üretmeli."""
    mask = polygon_mask((50, 50), np.array([[5, 5], [5, 5], [5, 5]]))
    assert np.count_nonzero(mask) <= 1


def test_roi_polygons_selects_and_orders() -> None:
    """Poligon köşeleri verilen indeks sırasıyla seçilmeli ve tamsayıya yuvarlanmalı."""
    landmarks = np.array([[0.0, 0.0], [10.4, 0.0], [10.6, 10.0], [0.0, 10.0], [99.0, 99.0]])
    polys = roi_polygons(landmarks, {"a": [0, 1, 2, 3], "b": [4, 0, 2]})
    assert list(polys) == ["a", "b"]
    assert polys["a"].dtype == np.int32
    np.testing.assert_array_equal(polys["a"], [[0, 0], [10, 0], [11, 10], [0, 10]])
    np.testing.assert_array_equal(polys["b"], [[99, 99], [0, 0], [11, 10]])


def test_roi_polygons_bad_index() -> None:
    """Landmark sayısını aşan indeks hata vermeli."""
    with pytest.raises(IndexError):
        roi_polygons(np.zeros((5, 2)), {"a": [0, 1, 7]})


def test_roi_masks_disjoint() -> None:
    """Ayrık poligonlar ayrık maskeler üretmeli, sıra korunmalı."""
    polys = {
        "left": np.array([[0, 0], [9, 0], [9, 9], [0, 9]]),
        "right": np.array([[20, 0], [29, 0], [29, 9], [20, 9]]),
    }
    masks = roi_masks((10, 30), polys)
    assert list(masks) == ["left", "right"]
    assert np.count_nonzero(masks["left"] & masks["right"]) == 0
    assert np.count_nonzero(masks["left"]) == np.count_nonzero(masks["right"]) == 100
