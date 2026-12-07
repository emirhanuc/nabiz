"""Paket iskeletinin kurulu ve import edilebilir olduğunu doğrulayan duman testleri."""

import importlib

import pytest

from nabiz.config import load_yaml
from nabiz.demo.camera import CameraConfig, FpsMeter

SUBPACKAGES = ["vision", "signal", "methods", "eval", "demo"]


def test_package_imports() -> None:
    """Ana paket import edilebilmeli ve bir sürüm taşımalı."""
    import nabiz

    assert isinstance(nabiz.__version__, str)


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name: str) -> None:
    """Her alt paket import edilebilmeli."""
    importlib.import_module(f"nabiz.{name}")


def test_default_config_sections() -> None:
    """Varsayılan yapılandırma gerekli bölümleri ve geçerli kamera ayarlarını içermeli."""
    cfg = load_yaml()
    for section in ("camera", "demo", "vision", "roi_viewer"):
        assert section in cfg
    cam = CameraConfig.from_dict(cfg["camera"])
    assert cam.index >= 0
    assert isinstance(cam.auto_exposure, bool) and isinstance(cam.auto_white_balance, bool)
    assert isinstance(cfg["vision"]["skin"]["enabled"], bool)


def test_roi_indices_valid() -> None:
    """ROI indeksleri 468'lik canonical mesh içinde ve her poligon en az 3 köşeli olmalı."""
    rois = load_yaml()["vision"]["rois"]
    assert set(rois) == {"forehead", "left_cheek", "right_cheek"}
    for idx in rois.values():
        assert len(idx) >= 3
        assert all(0 <= i < 468 for i in idx)
        assert len(set(idx)) == len(idx)


def test_fps_meter() -> None:
    """Düzenli 30 Hz zaman damgalarında FPS 30 olmalı."""
    meter = FpsMeter(window=10)
    fps = 0.0
    for i in range(20):
        fps = meter.tick(i / 30.0)
    assert fps == pytest.approx(30.0)
