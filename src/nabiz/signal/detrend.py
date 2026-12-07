"""Smoothness priors detrend (saf fonksiyon).

Kaynak: M. P. Tarvainen, P. O. Ranta-aho, P. A. Karjalainen, "An advanced detrending method with
application to HRV analysis", IEEE Trans. Biomed. Eng. 49(2), 2002.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def tarvainen_detrend(x: np.ndarray, lam: float) -> np.ndarray:
    """Yavaş trendi smoothness priors yöntemiyle çıkarır.

    ``z_stat = (I - (I + lam^2 D2^T D2)^{-1}) z``; ``D2`` ikinci fark matrisi.
    ``I + lam^2 D2^T D2`` beş köşegenli (bant genişliği 2) seyrek bir matristir;
    ``scipy.sparse`` (CSC) + ``spsolve`` ile çözüldüğü için maliyet O(N)'dir
    (yoğun çözüm O(N^3): bkz. ``tarvainen_detrend_dense``). ``lam`` büyüdükçe trend daha düzgün
    olur, yani yalnızca daha yavaş bileşenler çıkarılır (kesim frekansı düşer).

    Args:
        x: ``(T,)`` ya da ``(T, C)`` sinyal.
        lam: Düzgünlük parametresi (> 0).

    Returns:
        Trendi çıkarılmış, ``x`` ile aynı şekilde sinyal.

    Raises:
        ValueError: ``lam <= 0`` ise.
    """
    if lam <= 0:
        raise ValueError("lam pozitif olmalı")
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n < 3:
        return x - x.mean(axis=0)
    d2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n), format="csc")
    a = (sparse.identity(n, format="csc") + lam**2 * (d2.T @ d2)).tocsc()
    trend = spsolve(a, x.reshape(n, -1))
    return x - np.asarray(trend).reshape(x.shape)


def tarvainen_detrend_dense(x: np.ndarray, lam: float) -> np.ndarray:
    """``tarvainen_detrend``'in yoğun matrisli referans sürümü (yalnızca test ve benchmark için).

    ``N x N`` yoğun sistem ``np.linalg.solve`` (LU) ile çözülür: O(N^3) zaman, O(N^2) bellek.
    Seyrek sürüm aynı sonucu bantlı yapıyı kullanarak O(N)'de verir.

    Args:
        x: ``(T,)`` ya da ``(T, C)`` sinyal.
        lam: Düzgünlük parametresi (> 0).

    Returns:
        Trendi çıkarılmış sinyal.

    Raises:
        ValueError: ``lam <= 0`` ise.
    """
    if lam <= 0:
        raise ValueError("lam pozitif olmalı")
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n < 3:
        return x - x.mean(axis=0)
    d2 = np.diff(np.eye(n), 2, axis=0)
    a = np.eye(n) + lam**2 * (d2.T @ d2)
    trend = np.linalg.solve(a, x.reshape(n, -1))
    return x - trend.reshape(x.shape)
