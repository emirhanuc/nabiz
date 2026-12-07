"""Eğitsel FFT uygulaması: iteratif radix-2 Cooley-Tukey ve O(N^2) doğrudan DFT.

İşleme hattı (``spectral.py``) üretimde ``scipy``/``numpy`` FFT'sini kullanır; bu modül
algoritmanın kendisini ve karmaşıklık karşılaştırmasını (``scripts/benchmark_fft.py``) içindir.
"""

from __future__ import annotations

import numpy as np


def bit_reverse_indices(n: int) -> np.ndarray:
    """``0..n-1`` indekslerinin bit-ters sırasını üretir (``n`` 2'nin kuvveti).

    Args:
        n: Uzunluk.

    Returns:
        ``(n,)`` ``int64`` permütasyon; ör. ``n=8`` için ``[0, 4, 2, 6, 1, 5, 3, 7]``.
    """
    bits = n.bit_length() - 1
    idx = np.arange(n)
    rev = np.zeros(n, dtype=np.int64)
    for b in range(bits):
        rev |= ((idx >> b) & 1) << (bits - 1 - b)
    return rev


def fft_radix2(x: np.ndarray) -> np.ndarray:
    """İteratif radix-2 zamanda seyreltme (DIT) FFT.

    1. Girdi bit-ters sıraya dizilir.
    2. ``log2 N`` aşamanın her birinde, ``size`` uzunluklu blokların çift/tek yarıları
       ``W_size^k = exp(-2πik/size)`` döndürme çarpanlarıyla kelebek işlemine girer.
       Bir aşamanın tüm kelebekleri numpy ile vektörize yapılır (aşama döngüsü Python'da).

    Toplam iş O(N log N).

    Args:
        x: ``(N,)`` reel ya da kompleks dizi; ``N`` 2'nin kuvveti.

    Returns:
        ``(N,)`` ``complex128`` DFT, ``np.fft.fft(x)`` ile aynı işaret/ölçek kuralı.

    Raises:
        ValueError: ``x`` tek boyutlu değilse ya da ``N`` 2'nin kuvveti değilse.
    """
    a = np.asarray(x, dtype=np.complex128)
    if a.ndim != 1:
        raise ValueError("Tek boyutlu girdi bekleniyor")
    n = a.size
    if n == 0 or n & (n - 1):
        raise ValueError(f"N 2'nin kuvveti olmalı, gelen: {n}")
    a = a[bit_reverse_indices(n)]
    size = 2
    while size <= n:
        half = size // 2
        twiddle = np.exp(-2j * np.pi * np.arange(half) / size)
        blocks = a.reshape(-1, size)
        even = blocks[:, :half]
        odd = blocks[:, half:] * twiddle
        a = np.concatenate([even + odd, even - odd], axis=1).reshape(n)
        size *= 2
    return a


def dft_naive(x: np.ndarray) -> np.ndarray:
    """Tanımdan doğrudan DFT: ``X[k] = Σ_n x[n] exp(-2πikn/N)``.

    ``N x N`` döndürme matrisi kurulup matris-vektör çarpımı yapılır: O(N^2) zaman ve bellek.

    Args:
        x: ``(N,)`` reel ya da kompleks dizi (herhangi bir ``N``).

    Returns:
        ``(N,)`` ``complex128`` DFT.
    """
    a = np.asarray(x, dtype=np.complex128)
    n = a.size
    k = np.arange(n)
    w = np.exp(-2j * np.pi * np.outer(k, k) / n)
    return w @ a
