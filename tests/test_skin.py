"""``nabiz.vision.skin`` için sentetik testler."""

import cv2
import numpy as np
import pytest

from nabiz.config import load_yaml
from nabiz.vision.skin import skin_mask


@pytest.fixture
def thresholds() -> dict[str, int]:
    """Varsayılan config'deki deri eşikleri."""
    skin = load_yaml()["vision"]["skin"]
    return {k: skin[k] for k in ("cr_min", "cr_max", "cb_min", "cb_max")}


def _solid(bgr: tuple[int, int, int], size: int = 8) -> np.ndarray:
    """Tek renkli BGR görüntü üretir."""
    return np.full((size, size, 3), bgr, dtype=np.uint8)


@pytest.mark.parametrize(
    "bgr",
    [
        (130, 160, 220),  # açık ten
        (60, 90, 150),    # koyu ten
        (100, 140, 200),  # orta ten
    ],
)
def test_skin_tones_detected(bgr: tuple[int, int, int], thresholds: dict[str, int]) -> None:
    """Tipik ten renkleri deri olarak işaretlenmeli."""
    mask = skin_mask(_solid(bgr), **thresholds)
    assert mask.dtype == np.uint8
    assert np.all(mask == 255)


@pytest.mark.parametrize(
    "bgr",
    [
        (255, 0, 0),      # mavi
        (0, 255, 0),      # yeşil
        (128, 128, 128),  # gri (Cr = Cb = 128)
        (255, 255, 255),  # beyaz
    ],
)
def test_non_skin_rejected(bgr: tuple[int, int, int], thresholds: dict[str, int]) -> None:
    """Deri dışı renkler reddedilmeli."""
    assert np.all(skin_mask(_solid(bgr), **thresholds) == 0)


def test_thresholds_inclusive_and_y_independent() -> None:
    """Sınır değerleri dahil olmalı ve Y kanalı sonucu etkilememeli."""
    ycrcb = np.zeros((2, 2, 3), dtype=np.uint8)
    ycrcb[..., 1] = 133  # Cr = alt sınır
    ycrcb[..., 2] = 127  # Cb = üst sınır
    ycrcb[0, :, 0] = 40
    ycrcb[1, :, 0] = 220
    bgr = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    # BGR'ye dönüşümde yuvarlama olabileceği için geri dönüşüm değeriyle karşılaştır
    back = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    lo_cr, hi_cb = int(back[..., 1].min()), int(back[..., 2].max())
    mask = skin_mask(bgr, cr_min=lo_cr, cr_max=255, cb_min=0, cb_max=hi_cb)
    assert np.all(mask == 255)


def test_mixed_image(thresholds: dict[str, int]) -> None:
    """Yarı ten / yarı mavi görüntüde maske tam olarak ten yarısını kapsamalı."""
    img = np.zeros((10, 20, 3), dtype=np.uint8)
    img[:, :10] = (130, 160, 220)
    img[:, 10:] = (255, 0, 0)
    mask = skin_mask(img, **thresholds)
    assert np.all(mask[:, :10] == 255)
    assert np.all(mask[:, 10:] == 0)
