"""rPPG yöntemleri: CHROM, POS, 3D-CNN, hibrit.

Ortak arayüz: ``RppgMethod = (rgb: (T, 3), fs: float) -> bvp: (T,)``.
Yöntem parametreleri ``get_method`` ile yapılandırmadan bağlanır.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np

from nabiz.methods.chrom import chrom
from nabiz.methods.green import green
from nabiz.methods.pos import pos

RppgMethod = Callable[[np.ndarray, float], np.ndarray]

METHOD_NAMES: tuple[str, ...] = ("green", "chrom", "pos")


def get_method(name: str, cfg: dict[str, Any]) -> RppgMethod:
    """Yöntemi yapılandırmadaki parametreleri bağlanmış olarak döndürür.

    Args:
        name: ``"green"``, ``"chrom"`` ya da ``"pos"``.
        cfg: Tüm yapılandırma (``signal`` ve ``methods`` bölümleri kullanılır).

    Returns:
        ``(rgb, fs) -> bvp`` çağrılabilir.

    Raises:
        KeyError: Bilinmeyen yöntem adı.
    """
    mcfg = cfg.get("methods", {})
    bp = cfg["signal"]["bandpass"]
    if name == "green":
        return green
    if name == "chrom":
        return partial(chrom, window_sec=mcfg["chrom"]["window_sec"], low_hz=bp["low_hz"],
                       high_hz=bp["high_hz"], order=bp["order"])
    if name == "pos":
        return partial(pos, window_sec=mcfg["pos"]["window_sec"])
    raise KeyError(f"Bilinmeyen yöntem: {name!r} (seçenekler: {METHOD_NAMES})")


__all__ = ["METHOD_NAMES", "RppgMethod", "chrom", "get_method", "green", "pos"]
