"""O(N^2) DFT, kendi radix-2 FFT'miz ve numpy FFT'nin N'e göre süre karşılaştırması.

Kullanım:
    python scripts/benchmark_fft.py [--config configs/default.yaml]

Çıktılar (``benchmark_fft.output_dir``):
    fft_benchmark.png   log-log süre grafiği, O(N^2) ve O(N log N) referans eğrileriyle
    fft_benchmark.csv   ham ölçümler
Konsola her yöntemin büyük N'lerdeki ampirik eğimi (log süre / log N) yazılır.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from nabiz.config import DEFAULT_CONFIG, load_yaml, resolve_path
from nabiz.eval.benchmark import empirical_slope, time_call
from nabiz.eval.plotting import CATEGORICAL, REFERENCE, TEXT_SECONDARY, apply_style, plt
from nabiz.signal.fft import dft_naive, fft_radix2

IMPLS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "DFT (doğrudan, O(N²))": dft_naive,
    "Radix-2 FFT (bizim)": fft_radix2,
    "numpy.fft.fft": np.fft.fft,
}


def run_benchmark(min_log2: int, dft_max_log2: int, fft_max_log2: int, repeats: int,
                  seed: int = 0) -> pd.DataFrame:
    """Tüm yöntemleri 2'nin kuvveti N'ler için ölçer.

    Args:
        min_log2: En küçük ``log2 N``.
        dft_max_log2: DFT için en büyük ``log2 N``.
        fft_max_log2: FFT'ler için en büyük ``log2 N``.
        repeats: Tekrar sayısı.
        seed: Girdi tohumu.

    Returns:
        ``method, n, seconds`` sütunlu tablo.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(min_log2, fft_max_log2 + 1):
        n = 2**e
        x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        for name, fn in IMPLS.items():
            if fn is dft_naive and e > dft_max_log2:
                continue
            rows.append({"method": name, "n": n,
                         "seconds": time_call(lambda: fn(x), repeats)})  # noqa: B023
        print(f"N = 2^{e} = {n} tamam")
    return pd.DataFrame(rows)


def plot_benchmark(df: pd.DataFrame, path: Path) -> None:
    """Log-log süre grafiğini referans eğrileriyle çizer ve kaydeder.

    Args:
        df: ``run_benchmark`` çıktısı.
        path: PNG yolu.
    """
    apply_style()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (name, _), color in zip(IMPLS.items(), CATEGORICAL):
        d = df[df.method == name]
        ax.loglog(d.n, d.seconds, "-o", color=color, markersize=4, label=name)
    # Referans eğrileri: DFT'nin ve bizim FFT'nin son noktasına sabitlenmiş
    n_all = np.array(sorted(df.n.unique()), dtype=float)
    dft = df[df.method == list(IMPLS)[0]]
    fft = df[df.method == list(IMPLS)[1]]
    n_d, s_d = float(dft.n.iloc[-1]), float(dft.seconds.iloc[-1])
    n_f, s_f = float(fft.n.iloc[-1]), float(fft.seconds.iloc[-1])
    nd = n_all[n_all <= n_d]
    ax.loglog(nd, s_d * (nd / n_d) ** 2, "--", color=REFERENCE, linewidth=1)
    ax.loglog(n_all, s_f * (n_all * np.log2(n_all)) / (n_f * np.log2(n_f)), ":", color=REFERENCE,
              linewidth=1)
    ax.annotate("∝ N²", (nd[len(nd) // 2], s_d * (nd[len(nd) // 2] / n_d) ** 2),
                textcoords="offset points", xytext=(-28, 6), color=TEXT_SECONDARY, fontsize=8)
    mid = n_all[len(n_all) // 2]
    ax.annotate("∝ N log N", (mid, s_f * (mid * np.log2(mid)) / (n_f * np.log2(n_f))),
                textcoords="offset points", xytext=(4, -14), color=TEXT_SECONDARY, fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("N (örnek sayısı)")
    ax.set_ylabel("çağrı başına süre (s)")
    ax.set_title("DFT ve FFT: süre karmaşıklığı (log-log)")
    ax.legend(loc="upper left")
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """Komut satırı giriş noktası.

    Args:
        argv: Argüman listesi; ``None`` ise ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description="DFT / FFT süre benchmark'ı")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    bcfg = load_yaml(args.config)["benchmark_fft"]
    out_dir = resolve_path(bcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    df = run_benchmark(bcfg["min_log2"], bcfg["dft_max_log2"], bcfg["fft_max_log2"],
                       bcfg["repeats"])
    df.to_csv(out_dir / "fft_benchmark.csv", index=False)
    plot_benchmark(df, out_dir / "fft_benchmark.png")
    print("\nAmpirik eğim (büyük N yarısı, log-log):")
    for name in IMPLS:
        d = df[df.method == name]
        print(f"  {name:<24} {empirical_slope(d.n.to_numpy(float), d.seconds.to_numpy()):.2f}")
    print(f"\nKaydedildi: {out_dir / 'fft_benchmark.png'}")


if __name__ == "__main__":
    main()
