"""Ham ROI sinyalinin ön işlenmesi: ROI birleştirme, NaN doldurma, sabit fs'e yeniden örnekleme.

Hepsi saf fonksiyonlardır; parametreler ``configs/*.yaml`` içindeki ``signal`` bölümünden gelir.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np


def combine_rois(rgb: np.ndarray, roi_names: Sequence[str], mode: str) -> np.ndarray:
    """``(T, n_roi, 3)`` ROI sinyallerini tek bir ``(T, 3)`` sinyale indirger.

    Args:
        rgb: ``(T, n_roi, 3)`` ortalama RGB; geçersiz ROI'ler NaN.
        roi_names: ROI adları (ikinci eksen sırası).
        mode: ``"mean"`` (ROI'lerin NaN yok sayan ortalaması) ya da tek bir ROI adı.

    Returns:
        ``(T, 3)`` dizi. O karede hiçbir ROI geçerli değilse satır NaN.

    Raises:
        ValueError: ``mode`` tanınmıyorsa ya da şekil uyumsuzsa.
    """
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.ndim != 3 or rgb.shape[1] != len(roi_names) or rgb.shape[2] != 3:
        raise ValueError(f"(T, {len(roi_names)}, 3) bekleniyordu, gelen: {rgb.shape}")
    if mode == "mean":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)  # tümü NaN satırlar
            return np.nanmean(rgb, axis=1)
    if mode in roi_names:
        return rgb[:, list(roi_names).index(mode), :].copy()
    raise ValueError(f"Bilinmeyen roi_combine: {mode!r} (mean ya da {list(roi_names)})")


def nan_ratio(x: np.ndarray) -> float:
    """Herhangi bir kanalı NaN olan örneklerin oranı.

    Args:
        x: ``(T,)`` ya da ``(T, C)`` dizi.

    Returns:
        ``[0, 1]`` aralığında oran.
    """
    x = np.asarray(x)
    bad = np.isnan(x) if x.ndim == 1 else np.isnan(x).any(axis=1)
    return float(bad.mean()) if bad.size else 0.0


def interpolate_nans(t: np.ndarray, x: np.ndarray, max_nan_ratio: float) -> np.ndarray:
    """NaN örnekleri zamana göre doğrusal interpolasyonla doldurur.

    Baş ve sondaki NaN'ler en yakın geçerli değerle doldurulur.

    Args:
        t: ``(T,)`` artan zaman damgaları (saniye).
        x: ``(T,)`` ya da ``(T, C)`` sinyal.
        max_nan_ratio: İzin verilen en yüksek NaN oranı.

    Returns:
        NaN içermeyen, ``x`` ile aynı şekilde dizi.

    Raises:
        ValueError: NaN oranı eşiği aşarsa ya da bir kanalda hiç geçerli örnek yoksa.
    """
    t = np.asarray(t, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    ratio = nan_ratio(x)
    if ratio > max_nan_ratio:
        raise ValueError(f"NaN oranı {ratio:.1%} > izin verilen {max_nan_ratio:.1%}")
    cols = x.reshape(len(x), -1)
    out = np.empty_like(cols)
    for c in range(cols.shape[1]):
        ok = np.isfinite(cols[:, c])
        if not ok.any():
            raise ValueError(f"{c}. kanalda hiç geçerli örnek yok")
        out[:, c] = np.interp(t, t[ok], cols[ok, c])
    return out.reshape(x.shape)


def resample_uniform(t: np.ndarray, x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Düzensiz zaman damgalı sinyali sabit örnekleme frekansına doğrusal interpolasyonla taşır.

    Args:
        t: ``(T,)`` kesin artan zaman damgaları (saniye).
        x: ``(T,)`` ya da ``(T, C)`` NaN içermeyen sinyal.
        fs: Hedef örnekleme frekansı (Hz).

    Returns:
        ``(t_u, x_u)``: ``t[0]``'dan başlayan ``1/fs`` aralıklı zaman ızgarası ve yeniden
        örneklenmiş sinyal (``x`` ile aynı kanal sayısı).

    Raises:
        ValueError: ``t`` kesin artan değilse, ``fs <= 0`` ise ya da girdide NaN varsa.
    """
    t = np.asarray(t, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if fs <= 0:
        raise ValueError("fs pozitif olmalı")
    if t.size < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("t en az 2 örnekli ve kesin artan olmalı")
    if np.isnan(x).any():
        raise ValueError("Yeniden örneklemeden önce NaN'ler doldurulmalı")
    n = int(np.floor((t[-1] - t[0]) * fs + 1e-9)) + 1
    t_u = t[0] + np.arange(n) / fs
    cols = x.reshape(len(x), -1)
    x_u = np.column_stack([np.interp(t_u, t, cols[:, c]) for c in range(cols.shape[1])])
    return t_u, x_u.reshape((n,) + x.shape[1:])
