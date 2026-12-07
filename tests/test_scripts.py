"""Scriptlerin uçtan uca duman testleri (sentetik kayıt, geçici klasör)."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
ROIS = ["forehead", "left_cheek", "right_cheek"]


def _load(name: str) -> ModuleType:
    """``scripts/<name>.py`` dosyasını modül olarak yükler."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_analyze_synthetic_both_variants(tmp_path: Path) -> None:
    """Sentetik kayıt: iki varyant, üç yöntem; doğru BPM ve tüm çıktı dosyaları."""
    make = _load("make_synthetic_recording")
    analyze = _load("analyze_recording")
    rec = make.make_recording(tmp_path / "syn.npz", bpm=72, duration=30, fs=30, illum_amp=0.0,
                              nan_fraction=0.05, roi_names=ROIS)
    df = analyze.main([str(rec), "--ref-bpm", "72", "--out-dir", str(tmp_path)])
    assert set(df.variant) == {"skin", "noskin"}
    assert set(df.method) == {"green", "chrom", "pos"}
    assert (df.abs_error_bpm < 3).all()
    for f in ("syn__skin.png", "syn__noskin.png", "syn_comparison.png", "syn_summary.csv"):
        assert (tmp_path / f).is_file(), f


def test_analyze_legacy_recording_uses_active(tmp_path: Path) -> None:
    """Yalnızca ``rgb`` içeren (eski) kayıtta ``active`` varyantı kullanılmalı, referanssız."""
    make = _load("make_synthetic_recording")
    analyze = _load("analyze_recording")
    rec = make.make_recording(tmp_path / "full.npz", 66, 20, 30, 0.0, 0.0, ROIS)
    d = dict(np.load(rec))
    for k in ("rgb_skin", "rgb_noskin"):
        d.pop(k)
    legacy = tmp_path / "legacy.npz"
    np.savez(legacy, **d)
    df = analyze.main([str(legacy), "--out-dir", str(tmp_path)])
    assert set(df.variant) == {"active"}
    assert df.bpm.sub(66).abs().max() < 3
    assert not (tmp_path / "legacy_comparison.png").exists()


def test_analyze_bad_ref_count(tmp_path: Path) -> None:
    """Kayıt sayısıyla uyuşmayan --ref-bpm sayısı hata vermeli."""
    analyze = _load("analyze_recording")
    with pytest.raises(SystemExit):
        analyze.main(["a.npz", "b.npz", "c.npz", "--ref-bpm", "70", "71"])


def test_benchmark_small(tmp_path: Path) -> None:
    """Küçük boyutlarda benchmark çalışmalı ve grafik üretmeli."""
    bench = _load("benchmark_fft")
    df = bench.run_benchmark(min_log2=3, dft_max_log2=5, fft_max_log2=6, repeats=1)
    assert set(df.method) == set(bench.IMPLS)
    assert df[df.method == list(bench.IMPLS)[0]].n.max() == 32
    bench.plot_benchmark(df, tmp_path / "b.png")
    assert (tmp_path / "b.png").is_file()


def test_benchmark_detrend_small(tmp_path: Path) -> None:
    """Küçük boyutlarda detrend benchmark'ı çalışmalı, iki sürüm aynı sonucu vermeli."""
    bench = _load("benchmark_detrend")
    df = bench.run_benchmark(min_log2=4, dense_max_log2=6, sparse_max_log2=7, lam=100, repeats=1)
    assert df[df.method == list(bench.IMPLS)[0]].n.max() == 64
    assert df.max_abs_diff.max() < 1e-6
    bench.plot_benchmark(df, tmp_path / "d.png")
    assert (tmp_path / "d.png").is_file()
