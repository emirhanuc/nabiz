"""Maske varyantları, deri kapsaması ve kamera durumu sınıflandırması (regresyon testleri).

Arka plan: bir kayıtta ``rgb_skin`` ile ``rgb_noskin`` birebir aynı çıktı. Sebep hata değil,
deri kapsamasının %100 olmasıydı. Bu testler iki şeyi güvenceye alır: skin varyantı ``m``
tuşunun durumundan bağımsız olarak her zaman deri maskesiyle hesaplanır, ve kapsama ölçülür.
"""

import numpy as np
import pytest

from nabiz.demo.camera import CameraStatus, ControlStatus, classify_control
from nabiz.demo.roi_viewer import SampleBuffer, make_sample
from nabiz.vision.extract import extract_variants, select_active, skin_coverage
from nabiz.vision.frame_processor import FrameProcessor

H, W = 40, 60
SKIN_BGR = (130, 160, 220)  # Chai-Ngan eşiklerine giren ten
BLUE_BGR = (255, 0, 0)       # deri dışı
THRESH = {"cr_min": 133, "cr_max": 173, "cb_min": 77, "cb_max": 127}
ROIS = {"a": [0, 1, 2, 3], "b": [4, 5, 6, 7]}


def _frame(partial: bool) -> np.ndarray:
    """Sol yarısı ten; ``partial`` ise ROI 'a'nın sağ çeyreği mavi (deri dışı)."""
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = SKIN_BGR
    if partial:
        img[:, 15:30] = BLUE_BGR
    return img


def _masks() -> list[np.ndarray]:
    """ROI a: x 0-29, ROI b: x 30-59 (tam yükseklik)."""
    a = np.zeros((H, W), np.uint8)
    a[:, :30] = 255
    b = np.zeros((H, W), np.uint8)
    b[:, 30:] = 255
    return [a, b]


def _skin(img: np.ndarray) -> np.ndarray:
    from nabiz.vision.skin import skin_mask

    return skin_mask(img, **THRESH)


def test_skin_coverage_values() -> None:
    """Kapsama: ROI a yarı deri, ROI b tam deri, boş ROI NaN."""
    img = _frame(partial=True)
    cov = skin_coverage(_masks() + [np.zeros((H, W), np.uint8)], _skin(img))
    np.testing.assert_allclose(cov[:2], [0.5, 1.0])
    assert np.isnan(cov[2])


def test_variants_differ_on_partial_coverage() -> None:
    """Kısmi kapsamada iki varyant farklı olmalı (mavi pikseller yalnızca noskin'e girer)."""
    img = _frame(partial=True)
    v = extract_variants(img, _masks(), _skin(img), min_pixels=1)
    np.testing.assert_allclose(v.rgb_skin[0], SKIN_BGR[::-1])
    assert not np.allclose(v.rgb_skin[0], v.rgb_noskin[0])
    np.testing.assert_allclose(v.rgb_noskin[0], (np.array(SKIN_BGR[::-1]) + BLUE_BGR[::-1]) / 2)


def test_variants_equal_on_full_coverage() -> None:
    """Kapsama %100 ise iki varyantın aynı olması beklenen davranıştır."""
    img = _frame(partial=False)
    v = extract_variants(img, _masks(), _skin(img), min_pixels=1)
    np.testing.assert_array_equal(v.rgb_skin, v.rgb_noskin)
    np.testing.assert_allclose(v.skin_coverage, [1.0, 1.0])


def test_select_active() -> None:
    """Aktif varyant seçimi."""
    img = _frame(partial=True)
    v = extract_variants(img, _masks(), _skin(img), min_pixels=1)
    assert select_active(v, True) is v.rgb_skin
    assert select_active(v, False) is v.rgb_noskin


class _FakeTracker:
    """Sabit landmark döndüren sahte izleyici (MediaPipe gerektirmez)."""

    def __init__(self, found: bool = True) -> None:
        self.found = found

    def track(self, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray | None:
        if not self.found:
            return None
        return np.array([[0, 0], [29, 0], [29, H - 1], [0, H - 1],
                         [30, 0], [59, 0], [59, H - 1], [30, H - 1]], float)


@pytest.mark.parametrize("skin_on", [True, False])
def test_frame_processor_variants_independent_of_toggle(skin_on: bool) -> None:
    """REGRESYON: m tuşu kapalıyken de skin varyantı deri maskesiyle hesaplanmalı;
    aktif RGB, seçilen varyantla aynı olmalı."""
    img = _frame(partial=True)
    proc = FrameProcessor(_FakeTracker(), ROIS, THRESH, min_pixels=1, skin_on=skin_on)
    res = proc.process(img, 0)
    assert res.face_found and res.variants is not None
    np.testing.assert_allclose(res.variants.rgb_skin[0], SKIN_BGR[::-1])  # her zaman maskeli
    assert not np.allclose(res.variants.rgb_skin[0], res.variants.rgb_noskin[0])
    np.testing.assert_array_equal(res.rgb, select_active(res.variants, skin_on))
    assert (res.skin is not None) == skin_on
    assert res.proc_ms >= 0


def test_make_sample_and_buffer_fields() -> None:
    """REGRESYON: kayıt örneği varyantları karıştırmamalı; tampon alanları doğru dizilere gitmeli."""
    img = _frame(partial=True)
    proc = FrameProcessor(_FakeTracker(), ROIS, THRESH, min_pixels=1, skin_on=False)
    buf = SampleBuffer(10)
    for i in range(3):
        buf.append(make_sample(float(i), proc.process(img, i), proc.skin_on, 2))
    arr = buf.to_arrays()
    assert not np.allclose(arr["rgb_skin"][:, 0], arr["rgb_noskin"][:, 0])
    np.testing.assert_array_equal(arr["rgb"], arr["rgb_noskin"])  # maske kapalı -> aktif = noskin
    np.testing.assert_allclose(arr["skin_coverage"][:, 0], 0.5)
    assert arr["skin_coverage"].shape == (3, 2) and not arr["skin_enabled"].any()


def test_make_sample_no_face() -> None:
    """Yüz yoksa tüm varyantlar ve kapsama NaN."""
    proc = FrameProcessor(_FakeTracker(found=False), ROIS, THRESH, min_pixels=1, skin_on=True)
    s = make_sample(0.0, proc.process(_frame(True), 0), True, 2)
    assert not s.face_found
    for arr in (s.rgb, s.rgb_skin, s.rgb_noskin, s.skin_coverage):
        assert np.all(np.isnan(arr))


@pytest.mark.parametrize(
    ("auto", "set_ret", "before", "after", "target", "expected"),
    [
        (True, False, 0.75, 0.75, 0.25, "auto"),
        (False, False, 0.75, 0.75, 0.25, "failed"),     # sürücü reddetti
        (False, True, -1.0, -1.0, 0.25, "uncertain"),   # okunamıyor (son kayıttaki AE)
        (False, True, 0.0, 0.0, 0.0, "uncertain"),      # zaten hedefteydi (son kayıttaki AWB)
        (False, True, 0.75, 0.25, 0.25, "ok"),
        (False, True, 0.75, 0.75, 0.25, "failed"),      # kabul etti ama değişmedi
    ],
)
def test_classify_control(auto: bool, set_ret: bool, before: float, after: float, target: float,
                          expected: str) -> None:
    """Kamera kontrol durumunun dört değerli sınıflandırması."""
    assert classify_control(auto, set_ret, before, after, target) == expected


def test_camera_status_npz_fields() -> None:
    """Kamera durumu .npz alanlarına doğru çevrilmeli; ok yalnızca state == ok ise True."""
    st = CameraStatus(ControlStatus(False, True, 0.75, 0.25, "ok"),
                      ControlStatus(False, True, 0.0, 0.0, "uncertain"))
    f = st.to_npz_fields()
    assert f["camera_ae_state"] == "ok" and f["camera_ae_ok"] is True
    assert f["camera_awb_state"] == "uncertain" and f["camera_awb_ok"] is False
    assert f["camera_awb_set_returned"] is True and f["camera_ae_after"] == 0.25
