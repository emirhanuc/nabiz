"""Süre ölçümü ve karmaşıklık eğimi yardımcıları (benchmark scriptleri için)."""

from __future__ import annotations

import timeit
from collections.abc import Callable
from typing import Any

import numpy as np


def time_call(fn: Callable[[], Any], repeats: int) -> float:
    """Argümansız bir çağrının süresini ölçer: ``repeats`` tekrarın en kısası, çağrı başına saniye.

    Küçük girdilerde zamanlayıcı çözünürlüğü için her tekrar ``autorange`` ile seçilen sayıda
    çağrı içerir.

    Args:
        fn: Ölçülecek çağrı.
        repeats: Tekrar sayısı.

    Returns:
        Çağrı başına saniye.
    """
    timer = timeit.Timer(fn)
    number, _ = timer.autorange()
    return min(timer.repeat(repeat=repeats, number=number)) / number


def empirical_slope(n: np.ndarray, sec: np.ndarray) -> float:
    """log-log uzayında üst yarıdaki noktalara doğru uydurup eğimi döndürür.

    Args:
        n: Girdi boyutları.
        sec: Süreler.

    Returns:
        Eğim (O(N) için ~1, O(N log N) için ~1.1, O(N^2) için ~2, O(N^3) için ~3).
    """
    k = len(n) // 2
    return float(np.polyfit(np.log(n[k:]), np.log(sec[k:]), 1)[0])
