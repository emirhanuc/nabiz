"""Grafikler için ortak stil: sabit sıralı kategorik palet, nötr yazı ve eksen renkleri.

Kategorik renkler sabit sırada atanır ve varlığı izler (yöntem -> renk), sıralamayı değil.
İlk üç slot tüm çiftlerde renk körlüğü testlerini geçer; üçten fazla seri gerekiyorsa
küçük çoklu grafiklere bölünmelidir.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # dosyaya çizim; pencere açılmaz

import matplotlib.pyplot as plt  # noqa: E402

CATEGORICAL = ["#257de0", "#f47230", "#00b894"]  # mavi, turuncu, aqua
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
REFERENCE = "#8c8c8c"  # referans çizgileri (gri, kesikli)

METHOD_COLORS = {"green": CATEGORICAL[0], "chrom": CATEGORICAL[1], "pos": CATEGORICAL[2]}
METHOD_LABELS = {"green": "GREEN", "chrom": "CHROM", "pos": "POS"}


def apply_style() -> None:
    """Matplotlib için projenin ortak stilini ayarlar."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.titlecolor": TEXT_PRIMARY,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 1.5,
        "font.size": 9,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })
