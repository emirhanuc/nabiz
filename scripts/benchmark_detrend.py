"""Tarvainen detrend: yoğun (O(N^3)) ve seyrek bantlı (O(N)) çözümün N'e göre süre karşılaştırması.

Kullanım:
    python scripts/benchmark_detrend.py [--config configs/default.yaml]

Çıktılar (``benchmark_detrend.output_dir``):
    detrend_benchmark.png   log-log süre grafiği, O(N^3) ve O(N) referans eğrileriyle
    detrend_benchmark.csv   ham ölçümler
Her N'de iki sürümün sonucu karşılaştırılır (en büyük mutlak fark CSV'ye yazılır).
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
from nabiz.signal.detrend import tarvainen_detrend, tarvainen_detrend_dense

IMPLS: dict[str, Callable[[np.ndarray, float], np.ndarray]] = {
    "yoğun (np.linalg.solve, O(N³))": tarvainen_detrend_dense,
    "seyrek bantlı (spsolve, O(N))": tarvainen_detrend,
}


def run_benchmark(min_log2: int, dense_max_log2: int, sparse_max_log2: int, lam: float,
                  repeats: int, seed: int = 0) -> pd.DataFrame:
    """İki sürümü 2'nin kuvveti N'ler için ölçer.

    Args:
        min_log2: En küçük ``log2 N``.
        dense_max_log2: Yoğun sürüm için en büyük ``log2 N``.
        sparse_max_log2: Seyrek sürüm için en büyük ``log2 N``.
        lam: Düzgünlük parametresi.
        repeats: Tekrar sayısı.
        seed: Girdi tohumu.

    Returns:
        ``method, n, seconds, max_abs_diff`` sütunlu tablo (fark yalnızca ikisinin de
        çalıştığı N'lerde dolu).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(min_log2, sparse_max_log2 + 1):
        n = 2**e
        x = np.cumsum(rng.standard_normal(n)) + np.sin(np.arange(n) / 5.0)
        outs = {}
        for name, fn in IMPLS.items():
            if fn is tarvainen_detrend_dense and e > dense_max_log2:
                continue
            outs[name] = fn(x, lam)
            rows.append({"method": name, "n": n,
                         "seconds": time_call(lambda: fn(x, lam), repeats)})  # noqa: B023
        diff = (float(np.max(np.abs(np.subtract(*outs.values())))) if len(outs) == 2
                else np.nan)
        for r in rows[-len(outs):]:
            r["max_abs_diff"] = diff
        print(f"N = 2^{e} = {n} tamam" + (f" (fark {diff:.2e})" if np.isfinite(diff) else ""))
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
    dense = df[df.method == list(IMPLS)[0]]
    sparse_ = df[df.method == list(IMPLS)[1]]
    nd, sd = dense.n.to_numpy(float), float(dense.seconds.iloc[-1])
    ns, ss = sparse_.n.to_numpy(float), float(sparse_.seconds.iloc[-1])
    ax.loglog(nd, sd * (nd / nd[-1]) ** 3, "--", color=REFERENCE, linewidth=1)
    ax.loglog(ns, ss * (ns / ns[-1]), ":", color=REFERENCE, linewidth=1)
    ax.annotate("∝ N³", (nd[len(nd) // 2], sd * (nd[len(nd) // 2] / nd[-1]) ** 3),
                textcoords="offset points", xytext=(-30, 4), color=TEXT_SECONDARY, fontsize=8)
    ax.annotate("∝ N", (ns[len(ns) // 2], ss * (ns[len(ns) // 2] / ns[-1])),
                textcoords="offset points", xytext=(4, -14), color=TEXT_SECONDARY, fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("N (örnek sayısı)")
    ax.set_ylabel("çağrı başına süre (s)")
    ax.set_title("Tarvainen detrend: yoğun ve seyrek bantlı çözüm (log-log)")
    ax.legend(loc="upper left")
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """Komut satırı giriş noktası.

    Args:
        argv: Argüman listesi; ``None`` ise ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description="Tarvainen detrend: yoğun vs seyrek benchmark")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    bcfg = load_yaml(args.config)["benchmark_detrend"]
    out_dir = resolve_path(bcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    df = run_benchmark(bcfg["min_log2"], bcfg["dense_max_log2"], bcfg["sparse_max_log2"],
                       bcfg["lam"], bcfg["repeats"])
    df.to_csv(out_dir / "detrend_benchmark.csv", index=False)
    plot_benchmark(df, out_dir / "detrend_benchmark.png")
    print("\nAmpirik eğim (büyük N yarısı, log-log):")
    for name in IMPLS:
        d = df[df.method == name]
        print(f"  {name:<34} {empirical_slope(d.n.to_numpy(float), d.seconds.to_numpy()):.2f}")
    print(f"En büyük yoğun/seyrek farkı: {df.max_abs_diff.max():.2e}")
    print(f"\nKaydedildi: {out_dir / 'detrend_benchmark.png'}")


if __name__ == "__main__":
    main()
