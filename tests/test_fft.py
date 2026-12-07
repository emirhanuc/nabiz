"""``nabiz.signal.fft`` testleri: numpy FFT ile karşılaştırma."""

import numpy as np
import pytest

from nabiz.signal.fft import bit_reverse_indices, dft_naive, fft_radix2


def test_bit_reverse_indices_n8() -> None:
    """N=8 için bilinen bit-ters sıra."""
    np.testing.assert_array_equal(bit_reverse_indices(8), [0, 4, 2, 6, 1, 5, 3, 7])


@pytest.mark.parametrize("log2n", range(0, 13))
def test_fft_matches_numpy_complex(log2n: int) -> None:
    """Kompleks rastgele girdide numpy ile aynı sonuç (N = 1 ... 4096)."""
    rng = np.random.default_rng(log2n)
    n = 2**log2n
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    np.testing.assert_allclose(fft_radix2(x), np.fft.fft(x), rtol=1e-9, atol=1e-9 * n)


def test_fft_matches_numpy_real() -> None:
    """Reel girdide numpy ile aynı sonuç ve Hermitian simetri."""
    x = np.random.default_rng(1).standard_normal(256)
    out = fft_radix2(x)
    np.testing.assert_allclose(out, np.fft.fft(x), atol=1e-9)
    np.testing.assert_allclose(out[1:], np.conj(out[1:][::-1]), atol=1e-9)


def test_fft_sine_peak() -> None:
    """k=5 periyotlu kosinüsün enerjisi tam 5. ve N-5. binde toplanmalı."""
    n = 64
    x = np.cos(2 * np.pi * 5 * np.arange(n) / n)
    mag = np.abs(fft_radix2(x))
    assert set(np.flatnonzero(mag > 1e-9)) == {5, n - 5}
    assert mag[5] == pytest.approx(n / 2)


@pytest.mark.parametrize("n", [1, 2, 3, 7, 16, 100])
def test_dft_matches_numpy(n: int) -> None:
    """Doğrudan DFT her N için numpy ile aynı."""
    x = np.random.default_rng(n).standard_normal(n) + 0.5j
    np.testing.assert_allclose(dft_naive(x), np.fft.fft(x), atol=1e-9 * max(n, 1))


def test_fft_equals_dft() -> None:
    """İki uygulama birbirine eşit."""
    x = np.random.default_rng(3).standard_normal(512)
    np.testing.assert_allclose(fft_radix2(x), dft_naive(x), atol=1e-8)


@pytest.mark.parametrize("n", [0, 3, 6, 100])
def test_fft_rejects_non_power_of_two(n: int) -> None:
    """2'nin kuvveti olmayan (ve boş) girdi hata vermeli."""
    with pytest.raises(ValueError):
        fft_radix2(np.ones(n))


def test_fft_rejects_2d() -> None:
    """İki boyutlu girdi hata vermeli."""
    with pytest.raises(ValueError):
        fft_radix2(np.ones((4, 4)))
