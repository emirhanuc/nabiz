"""Demolar için ortak OpenCV çizim yardımcıları."""

from __future__ import annotations

import cv2
import numpy as np

ROI_COLORS_BGR = [(0, 0, 255), (255, 128, 0), (0, 200, 0)]  # alın, sol yanak, sağ yanak
PANEL_BG = 20
TEXT = (230, 230, 230)
TEXT_DIM = (160, 160, 160)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def put_text(img: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.55,
             color: tuple[int, int, int] = TEXT, thickness: int = 1, shadow: bool = True) -> None:
    """Okunaklı (isteğe bağlı gölgeli) yazı yazar (yerinde).

    Args:
        img: BGR görüntü.
        text: Yazı.
        org: Sol alt köşe.
        scale: Yazı ölçeği.
        color: BGR renk.
        thickness: Çizgi kalınlığı.
        shadow: Siyah gölge çizilsin mi.
    """
    if shadow:
        cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def put_status(frame: np.ndarray, lines: list[str]) -> None:
    """Karenin sol üstüne durum satırları yazar (yerinde).

    Args:
        frame: BGR kare.
        lines: Satırlar.
    """
    for i, text in enumerate(lines):
        put_text(frame, text, (10, 25 + 22 * i), color=(255, 255, 255))


def draw_signal_panel(t: np.ndarray, y: np.ndarray, width: int, height: int, seconds: float,
                      label: str, color: tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
    """Zaman serisini sabit pencerede, min-max ölçekli çizgi grafik olarak çizer.

    NaN değerlerde çizgi kesilir. Sağ kenar en son örnektir.

    Args:
        t: ``(T,)`` zaman damgaları (s).
        y: ``(T,)`` değerler.
        width: Panel genişliği.
        height: Panel yüksekliği.
        seconds: Yatay eksenin kapsadığı süre.
        label: Sol üst etiket.
        color: Çizgi rengi (BGR).

    Returns:
        ``(height, width, 3)`` BGR panel.
    """
    panel = np.full((height, width, 3), PANEL_BG, dtype=np.uint8)
    pad = 10
    t, y = np.asarray(t, float), np.asarray(y, float)
    finite = np.isfinite(y)
    if t.size < 2 or finite.sum() < 2:
        put_text(panel, f"{label}: sinyal yok", (pad, height // 2), 0.5, TEXT_DIM, shadow=False)
        return panel
    lo, hi = float(np.nanmin(y)), float(np.nanmax(y))
    span = hi - lo if hi > lo else 1.0
    xs = (width - 1) - (t[-1] - t) / seconds * (width - 1)
    ys = (height - pad) - (y - lo) / span * (height - 2 * pad - 14)
    run: list[tuple[int, int]] = []
    for x, yy, ok in zip(xs, ys, finite):
        if ok and x >= 0:
            run.append((int(x), int(yy)))
        elif run:
            if len(run) > 1:
                cv2.polylines(panel, [np.array(run, np.int32)], False, color, 1, cv2.LINE_AA)
            run = []
    if len(run) > 1:
        cv2.polylines(panel, [np.array(run, np.int32)], False, color, 1, cv2.LINE_AA)
    put_text(panel, label, (pad, 16), 0.45, TEXT_DIM, shadow=False)
    return panel


def draw_spectrum_panel(f: np.ndarray, p: np.ndarray, width: int, height: int,
                        low_hz: float, high_hz: float,
                        markers: list[tuple[float, tuple[int, int, int]]]) -> np.ndarray:
    """Bant içindeki güç spektrumunu BPM ekseninde çizer; işaretçiler dikey çizgi olarak.

    Args:
        f: Frekanslar (Hz).
        p: Güç.
        width: Panel genişliği.
        height: Panel yüksekliği.
        low_hz: Bant alt sınırı.
        high_hz: Bant üst sınırı.
        markers: ``(bpm, renk)`` listesi.

    Returns:
        BGR panel.
    """
    panel = np.full((height, width, 3), PANEL_BG, dtype=np.uint8)
    pad, top = 8, 20
    put_text(panel, "spektrum (BPM)", (pad, 14), 0.42, TEXT_DIM, shadow=False)
    band = (f >= low_hz) & (f <= high_hz)
    if band.sum() < 2:
        return panel
    fb, pb = f[band] * 60.0, p[band]
    x_of = lambda bpm: pad + (bpm - fb[0]) / (fb[-1] - fb[0]) * (width - 2 * pad)  # noqa: E731
    base = height - 18
    ys = base - pb / (pb.max() or 1.0) * (base - top)
    pts = np.column_stack([x_of(fb), ys]).astype(np.int32)
    cv2.polylines(panel, [pts], False, (200, 200, 200), 1, cv2.LINE_AA)
    for bpm, color in markers:
        if np.isfinite(bpm) and fb[0] <= bpm <= fb[-1]:
            x = int(x_of(bpm))
            cv2.line(panel, (x, top), (x, base), color, 1, cv2.LINE_AA)
    for tick in range(60, int(fb[-1]) + 1, 30):
        if tick >= fb[0]:
            put_text(panel, str(tick), (int(x_of(tick)) - 8, height - 4), 0.35, TEXT_DIM,
                     shadow=False)
    return panel


def draw_roi_overlay(frame: np.ndarray, polygons: dict[str, np.ndarray] | None,
                     valid_masks: list[np.ndarray] | None, alpha: float) -> np.ndarray:
    """Geçerli pikselleri yarı saydam boyar ve ROI sınırlarını çizer.

    Args:
        frame: BGR kare (kopyası üzerinde çizilir).
        polygons: ROI adı -> poligon; yüz yoksa ``None``.
        valid_masks: ROI başına geçerli piksel maskeleri; ``None`` ise yalnızca sınırlar.
        alpha: Boyama saydamlığı.

    Returns:
        Overlay'li yeni kare.
    """
    out = frame.copy()
    if polygons is None:
        return out
    if valid_masks is not None:
        tint = out.copy()
        for m, color in zip(valid_masks, ROI_COLORS_BGR):
            tint[m > 0] = color
        out = cv2.addWeighted(tint, alpha, out, 1.0 - alpha, 0.0)
    for poly, color in zip(polygons.values(), ROI_COLORS_BGR):
        cv2.polylines(out, [poly.reshape(-1, 1, 2)], True, color, 1, cv2.LINE_AA)
    return out
