"""Demolar için ortak kamera yardımcıları: açma, pozlama/beyaz dengesi kontrolü, FPS ölçümü."""

from __future__ import annotations

import sys
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import cv2


@dataclass(frozen=True)
class CameraConfig:
    """Kamera ayarları (``configs/*.yaml`` içindeki ``camera`` bölümü).

    Attributes:
        index: OpenCV kamera indeksi.
        frame_width: İstenen kare genişliği (piksel).
        frame_height: İstenen kare yüksekliği (piksel).
        auto_exposure: ``False`` ise otomatik pozlama kapatılmaya çalışılır.
        auto_white_balance: ``False`` ise otomatik beyaz dengesi kapatılmaya çalışılır.
    """

    index: int
    frame_width: int
    frame_height: int
    auto_exposure: bool
    auto_white_balance: bool

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CameraConfig:
        """``camera`` sözlüğünden yapılandırma oluşturur.

        Args:
            d: YAML'dan okunan ``camera`` bölümü.

        Returns:
            Kamera ayarları.
        """
        return cls(**d)


# OpenCV'nin DirectShow/V4L2 kuralı: 0.25 = manuel pozlama, 0.75 = otomatik.
_AE_MANUAL = 0.25
_AWB_OFF = 0.0
_TOL = 1e-3


_UNREADABLE = -1.0  # DirectShow: özellik okunamıyor / desteklenmiyor


def classify_control(requested_auto: bool, set_returned: bool, before: float, after: float,
                     target: float, tol: float = _TOL) -> str:
    """Bir otomatik kontrolü kapatma denemesinin sonucunu sınıflandırır (saf fonksiyon).

    Sıra önemlidir:

    - ``auto``: otomatik bırakılması istendi, dokunulmadı.
    - ``failed``: sürücü ``set``'i açıkça reddetti.
    - ``uncertain``: doğrulanamıyor: değer okunamıyor (``-1``) ya da ``set``'ten **önce** zaten
      hedefteydi (ayar mı tuttu, sürücü mü sabit değer döndürüyor ayırt edilemez).
    - ``ok``: değer önce farklıydı, sonra hedefe eşit.
    - ``failed``: ``set`` kabul edildi ama değer hedefe gelmedi.

    Args:
        requested_auto: Otomatik bırakılması mı istendi.
        set_returned: ``cap.set`` dönüşü.
        before: Önce okunan değer.
        after: Sonra okunan değer.
        target: Hedef (kapalı) değer.
        tol: Eşitlik toleransı.

    Returns:
        ``"auto"``, ``"ok"``, ``"uncertain"`` ya da ``"failed"``.
    """
    if requested_auto:
        return "auto"
    if not set_returned:
        return "failed"
    if abs(before - _UNREADABLE) < tol or abs(after - _UNREADABLE) < tol:
        return "uncertain"
    if abs(before - target) < tol:
        return "uncertain"
    return "ok" if abs(after - target) < tol else "failed"


@dataclass(frozen=True)
class ControlStatus:
    """Bir otomatik kamera kontrolünü kapatma denemesinin sonucu.

    Attributes:
        requested_auto: Yapılandırmada otomatik bırakılması mı istendi (``True`` ise dokunulmaz).
        set_returned: ``cap.set`` dönüşü; denenmediyse ``False``.
        value_before: Denemeden önce geri okunan değer.
        value_after: Denemeden sonra geri okunan değer.
        state: ``classify_control`` sonucu: ``auto`` / ``ok`` / ``uncertain`` / ``failed``.
    """

    requested_auto: bool
    set_returned: bool
    value_before: float
    value_after: float
    state: str

    @property
    def ok(self) -> bool:
        """Yalnızca kapatma doğrulandıysa ``True`` (``state == "ok"``)."""
        return self.state == "ok"


def _control(cap: cv2.VideoCapture, prop: int, auto: bool, off_value: float,
             label: str) -> ControlStatus:
    """Bir otomatik kontrolü (istenirse) kapatmayı dener, sonucu loglar ve döndürür.

    Args:
        cap: Açık kamera.
        prop: ``cv2.CAP_PROP_*`` sabiti.
        auto: ``True`` ise kontrol otomatik bırakılır (dokunulmaz).
        off_value: Kapalı durumu temsil eden değer.
        label: Log için okunabilir isim.

    Returns:
        Denemenin sonucu.
    """
    before = cap.get(prop)
    if auto:
        print(f"[camera] {label}: otomatik bırakıldı (değer={before})")
        return ControlStatus(True, False, before, before, "auto")
    accepted = bool(cap.set(prop, off_value))
    after = cap.get(prop)
    state = classify_control(False, accepted, before, after, off_value)
    print(f"[camera] {label} kapat: set({off_value}) -> {'KABUL' if accepted else 'REDDEDİLDİ'}"
          f" (önce={before}, sonra={after}) => {state.upper()}")
    return ControlStatus(False, accepted, before, after, state)


@dataclass(frozen=True)
class CameraStatus:
    """Kamera açılışında uygulanan kontrollerin sonucu.

    Attributes:
        auto_exposure: Otomatik pozlama sonucu.
        auto_white_balance: Otomatik beyaz dengesi sonucu.
    """

    auto_exposure: ControlStatus
    auto_white_balance: ControlStatus

    def to_npz_fields(self) -> dict[str, Any]:
        """``.npz`` kaydına eklenecek alanlar.

        Returns:
            ``camera_{ae,awb}_state``, geriye uyumlu ``camera_{ae,awb}_ok``
            (yalnızca ``state == "ok"`` ise ``True``) ve ayrıntı alanları.
        """
        out: dict[str, Any] = {}
        for key, st in (("ae", self.auto_exposure), ("awb", self.auto_white_balance)):
            out[f"camera_{key}_state"] = st.state
            out[f"camera_{key}_ok"] = st.ok
            out[f"camera_{key}_requested_auto"] = st.requested_auto
            out[f"camera_{key}_set_returned"] = st.set_returned
            out[f"camera_{key}_before"] = st.value_before
            out[f"camera_{key}_after"] = st.value_after
        return out


def apply_camera_controls(cap: cv2.VideoCapture, cfg: CameraConfig) -> CameraStatus:
    """Otomatik pozlama ve beyaz dengesini yapılandırmaya göre kapatmayı dener.

    Args:
        cap: Açık kamera.
        cfg: Kamera ayarları.

    Returns:
        Her kontrolün sonucu.
    """
    return CameraStatus(
        auto_exposure=_control(cap, cv2.CAP_PROP_AUTO_EXPOSURE, cfg.auto_exposure, _AE_MANUAL,
                               "auto_exposure"),
        auto_white_balance=_control(cap, cv2.CAP_PROP_AUTO_WB, cfg.auto_white_balance, _AWB_OFF,
                                    "auto_white_balance"),
    )


def open_camera(cfg: CameraConfig) -> tuple[cv2.VideoCapture, CameraStatus]:
    """Kamerayı açar, çözünürlüğü ve otomatik kontrolleri ayarlar.

    Windows'ta DirectShow backend'i daha hızlı açıldığı için tercih edilir.

    Args:
        cfg: Kamera ayarları.

    Returns:
        ``(cap, status)``: açık ``VideoCapture`` ve kontrol sonuçları.

    Raises:
        RuntimeError: Kamera açılamazsa.
    """
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(cfg.index, backend)
    if not cap.isOpened():
        raise RuntimeError(f"Kamera açılamadı (index={cfg.index}).")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.frame_height)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[camera] index={cfg.index}, çözünürlük={w}x{h}, raporlanan FPS={cap.get(cv2.CAP_PROP_FPS):.1f}")
    return cap, apply_camera_controls(cap, cfg)


class FpsMeter:
    """Son ``window`` karenin zaman damgalarından kayan ortalama FPS hesaplar."""

    def __init__(self, window: int) -> None:
        """
        Args:
            window: Ortalamaya giren en fazla zaman damgası sayısı.
        """
        self._stamps: deque[float] = deque(maxlen=window)

    def tick(self, t: float | None = None) -> float:
        """Yeni bir kare kaydeder ve güncel FPS'i döndürür.

        Args:
            t: Zaman damgası (saniye). Verilmezse ``time.perf_counter()`` kullanılır.

        Returns:
            Kayan ortalama FPS. İlk karede 0.
        """
        self._stamps.append(time.perf_counter() if t is None else t)
        if len(self._stamps) < 2:
            return 0.0
        span = self._stamps[-1] - self._stamps[0]
        return (len(self._stamps) - 1) / span if span > 0 else 0.0
