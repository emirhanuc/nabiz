"""Gerçek zamanlı nabız kestirimi: kayan pencere + takip + güven skoru (kameradan bağımsız).

``LiveEstimator`` kare kare beslenir (``push``) ve her ``update_sec`` saniyede bir son
``window_sec`` saniyeyi işler::

    tampon (ham RGB) → ROI birleştirme → NaN doldurma → sabit fs → yöntem → Tarvainen detrend
      → bant geçiren (nedensel ya da sıfır faz) → periodogram (sıfır dolgulu)
      → kısıtlı tepe seçimi (tracking.select_peak) → Kalman → güven skoru

Zamanlama duvar saatine değil kare zaman damgalarına bağlıdır; aynı akış her zaman aynı çıktıyı
verir. Tampon ham RGB tuttuğu için yöntem değiştirmek yeniden ısınma gerektirmez.

Gecikme: tahmin son ``window_sec``'i özetler; nabız değişimine ~``window_sec / 2`` gecikmeyle tepki
verir. Kısa pencere hızlı tepki ama kaba frekans çözünürlüğü (``1 / window_sec`` Hz) demektir.
"""

from __future__ import annotations

import warnings
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import signal as sps

from nabiz.methods import METHOD_NAMES, get_method
from nabiz.signal.detrend import tarvainen_detrend
from nabiz.signal.filters import bandpass_zero_phase, butter_bandpass_sos, causal_initial_state
from nabiz.signal.preprocess import combine_rois, interpolate_nans, nan_ratio, resample_uniform
from nabiz.signal.spectral import hz_to_bpm, snr_db, welch_psd
from nabiz.signal.tracking import KalmanState, kalman_step, measurement_noise, select_peak

STATUS_WARMUP = "warmup"
STATUS_NO_FACE = "no_face"
STATUS_LOW_SIGNAL = "low_signal"
STATUS_OK = "ok"

CONF_HIGH, CONF_MEDIUM, CONF_LOW = "high", "medium", "low"


def confidence_level(snr: float, nan_frac: float, face_frac: float,
                     conf_cfg: dict[str, dict[str, float]]) -> str:
    """SNR, NaN oranı ve yüz görülme oranından güven seviyesi (saf fonksiyon).

    Bir seviye için üç koşulun hepsi sağlanmalıdır; önce ``high``, sonra ``medium`` denenir.

    Args:
        snr: Tahmin edilen tepedeki SNR (dB). Referanssızdır: yanlış tepede de yüksek olabilir.
        nan_frac: Penceredeki NaN oranı.
        face_frac: Penceredeki yüz görülme oranı.
        conf_cfg: ``live.confidence`` bölümü (``high`` ve ``medium`` eşikleri).

    Returns:
        ``"high"``, ``"medium"`` ya da ``"low"``.
    """
    for level in (CONF_HIGH, CONF_MEDIUM):
        c = conf_cfg[level]
        if (snr >= c["min_snr_db"] and nan_frac <= c["max_nan_ratio"]
                and face_frac >= c["min_face_ratio"]):
            return level
    return CONF_LOW


@dataclass(frozen=True)
class LiveEstimate:
    """Bir güncellemenin sonucu.

    Attributes:
        t: Güncelleme zamanı (son karenin zaman damgası, s).
        status: ``warmup`` / ``no_face`` / ``low_signal`` / ``ok``.
        method: Kullanılan yöntem.
        bpm: Takip edilen (Kalman) nabız; ``ok`` dışındaki durumlarda son geçerli değer ya da NaN.
        bpm_raw_peak: Bant içindeki global tepe (takipsiz ham tahmin); yoksa NaN.
        bpm_selected: Takipçinin seçtiği tepe (Kalman öncesi); yoksa NaN.
        snr_db: Seçilen tepedeki SNR (dB); yoksa NaN.
        confidence: ``high`` / ``medium`` / ``low``; ``ok`` dışında ``low``.
        nan_ratio: Penceredeki NaN oranı.
        face_ratio: Penceredeki yüz görülme oranı.
        skin_coverage: Penceredeki ortalama deri kapsaması (verilmediyse NaN).
        window_fill: Pencerenin doluluk oranı ``[0, 1]``.
        reacquired: Bu güncellemede yeniden kilitlenme oldu mu.
        harmonic_rejected: Global tepe harmonik diye reddedildi mi.
        f: Spektrum frekansları (Hz); yoksa boş.
        psd: Güç spektrumu; yoksa boş.
        bvp_t: Filtrelenmiş sinyalin zamanları (s); yoksa boş.
        bvp: Filtrelenmiş nabız sinyali; yoksa boş.
    """

    t: float
    status: str
    method: str
    bpm: float
    bpm_raw_peak: float = np.nan
    bpm_selected: float = np.nan
    snr_db: float = np.nan
    confidence: str = CONF_LOW
    nan_ratio: float = np.nan
    face_ratio: float = np.nan
    skin_coverage: float = np.nan
    window_fill: float = 0.0
    reacquired: bool = False
    harmonic_rejected: bool = False
    f: np.ndarray = field(default_factory=lambda: np.empty(0))
    psd: np.ndarray = field(default_factory=lambda: np.empty(0))
    bvp_t: np.ndarray = field(default_factory=lambda: np.empty(0))
    bvp: np.ndarray = field(default_factory=lambda: np.empty(0))


@dataclass
class _Frame:
    """Tampondaki tek kare."""

    t: float
    rgb: np.ndarray
    face: bool
    coverage: float


class LiveEstimator:
    """Kare kare beslenen, kayan pencereli canlı nabız kestiricisi."""

    def __init__(self, cfg: dict[str, Any], roi_names: list[str], method: str | None = None) -> None:
        """
        Args:
            cfg: Tüm yapılandırma (``live``, ``signal``, ``methods`` bölümleri).
            roi_names: ROI adları (``push``'a verilen dizinin ikinci ekseni).
            method: Başlangıç yöntemi; ``None`` ise ``live.method``.
        """
        self.cfg = cfg
        self.lcfg = cfg["live"]
        self.scfg = cfg["signal"]
        self.roi_names = list(roi_names)
        self._buf: deque[_Frame] = deque()
        self._next_update: float | None = None
        self._method = ""
        self._fn: Any = None
        self.set_method(method or self.lcfg["method"])

    @property
    def method(self) -> str:
        """Etkin yöntem adı."""
        return self._method

    def set_method(self, name: str) -> None:
        """Yöntemi değiştirir; takipçi sıfırlanır, tampon korunur (yeniden ısınma yok).

        Args:
            name: ``nabiz.methods.METHOD_NAMES`` içinden.

        Raises:
            KeyError: Bilinmeyen yöntem.
        """
        if name not in METHOD_NAMES:
            raise KeyError(f"Bilinmeyen yöntem: {name!r}")
        self._fn = get_method(name, self.cfg)
        self._method = name
        self.reset_tracker()

    def reset_tracker(self) -> None:
        """Takipçi ve Kalman durumunu sıfırlar."""
        self._kalman: KalmanState | None = None
        self._pending = 0
        self._last_est_t: float | None = None
        self._last_bpm = np.nan

    def push(self, t: float, rgb_rois: np.ndarray, face_found: bool,
             skin_coverage: float = np.nan) -> LiveEstimate | None:
        """Bir kare ekler; güncelleme zamanı geldiyse yeni tahmini döndürür.

        Args:
            t: Kare zaman damgası (s), artan.
            rgb_rois: ``(n_roi, 3)`` ortalama RGB (geçersiz ROI = NaN).
            face_found: Yüz bulundu mu.
            skin_coverage: Bu karedeki ortalama deri kapsaması (isteğe bağlı).

        Returns:
            Yeni tahmin ya da ``None``.
        """
        if self._buf and t <= self._buf[-1].t:
            return None  # zaman damgası geri gitti / tekrarlandı: yok say
        self._buf.append(_Frame(float(t), np.asarray(rgb_rois, dtype=np.float64), bool(face_found),
                                float(skin_coverage)))
        keep = self.lcfg["window_sec"] + 1.0
        while self._buf and t - self._buf[0].t > keep:
            self._buf.popleft()
        if self._next_update is None:
            self._next_update = t + self.lcfg["update_sec"]
            return None
        if t < self._next_update:
            return None
        self._next_update += self.lcfg["update_sec"]
        if self._next_update <= t:  # çok geride kaldıysa (takılma) yakala
            self._next_update = t + self.lcfg["update_sec"]
        return self.estimate(t)

    def estimate(self, t_now: float) -> LiveEstimate:
        """Son pencereden tahmin üretir (``push`` tarafından çağrılır; elle de çağrılabilir).

        Args:
            t_now: Pencerenin bitiş zamanı (s).

        Returns:
            Tahmin.
        """
        w = self.lcfg["window_sec"]
        frames = [fr for fr in self._buf if fr.t >= t_now - w]
        base = dict(t=t_now, method=self._method)
        if len(frames) < 2:
            return LiveEstimate(status=STATUS_WARMUP, bpm=np.nan, **base)
        t = np.array([fr.t for fr in frames])
        rgb = np.stack([fr.rgb for fr in frames])
        face = np.array([fr.face for fr in frames])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            cov = float(np.nanmean([fr.coverage for fr in frames]))
        fill = float(min(1.0, (t[-1] - t[0]) / w))
        combined = combine_rois(rgb, self.roi_names, self.scfg["roi_combine"])
        stats = dict(nan_ratio=nan_ratio(combined), face_ratio=float(face.mean()),
                     skin_coverage=cov, window_fill=fill)

        if fill < self.lcfg["min_fill_ratio"]:
            return LiveEstimate(status=STATUS_WARMUP, bpm=np.nan, **base, **stats)
        recent = t >= t_now - self.lcfg["face_lost_sec"]
        if not face[recent].any():
            return LiveEstimate(status=STATUS_NO_FACE, bpm=self._last_bpm, **base, **stats)
        if stats["nan_ratio"] > self.lcfg["max_nan_ratio"]:
            return LiveEstimate(status=STATUS_LOW_SIGNAL, bpm=self._last_bpm, **base, **stats)

        fs = float(self.scfg["fs"])
        filled = interpolate_nans(t, combined, max_nan_ratio=1.0)
        t_u, rgb_u = resample_uniform(t, filled, fs)
        bvp_t, bvp = self._filter(self._fn(rgb_u, fs), t_u, fs)

        bp = self.scfg["bandpass"]
        # Tek segment periodogram; nfft sıfır dolgusu yalnızca enterpolasyondur (bkz. spectral.py)
        f, p = welch_psd(bvp, fs, segment_sec=len(bvp) / fs, overlap=0.0, nfft=self.lcfg["nfft"])
        tr = self.lcfg["tracker"]
        prev_hz = self._kalman.x / 60.0 if self._kalman is not None else None
        choice = select_peak(f, p, bp["low_hz"], bp["high_hz"], prev_hz, self._pending,
                             tr["search_bpm"] / 60.0, tr["reacquire_updates"],
                             tr["reacquire_power_ratio"], tr["harmonic_tol"])
        self._pending = choice.pending
        snr = snr_db(f, p, choice.hz, bp["low_hz"], bp["high_hz"], self.scfg["snr"]["window_hz"])
        z = hz_to_bpm(choice.hz)
        r = measurement_noise(snr, tr["kalman_r_base"], tr["min_snr_linear"])
        if choice.reacquired or self._kalman is None:
            self._kalman = KalmanState(z, r)
        else:
            dt = t_now - (self._last_est_t if self._last_est_t is not None else t_now)
            self._kalman = kalman_step(self._kalman, z, r, dt, tr["kalman_q"])
        self._last_est_t = t_now
        self._last_bpm = self._kalman.x
        conf = confidence_level(snr, stats["nan_ratio"], stats["face_ratio"],
                                self.lcfg["confidence"])
        return LiveEstimate(
            status=STATUS_OK, bpm=self._kalman.x, bpm_raw_peak=hz_to_bpm(choice.global_hz),
            bpm_selected=z, snr_db=snr, confidence=conf, reacquired=choice.reacquired,
            harmonic_rejected=choice.harmonic_rejected, f=f, psd=p, bvp_t=bvp_t, bvp=bvp,
            **base, **stats,
        )

    def _filter(self, raw: np.ndarray, t_u: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
        """Detrend + bant geçiren; nedensel modda oturma süresi atılır.

        Args:
            raw: Yöntem çıktısı.
            t_u: Düzgün zaman ızgarası.
            fs: Örnekleme frekansı.

        Returns:
            ``(t, bvp)`` filtrelenmiş sinyal ve zamanları.
        """
        bp = self.scfg["bandpass"]
        sos = butter_bandpass_sos(bp["low_hz"], bp["high_hz"], fs, bp["order"])
        x = tarvainen_detrend(raw, self.scfg["detrend_lambda"])
        if self.lcfg["filter_mode"] == "zero_phase":
            return t_u, bandpass_zero_phase(x, sos)
        if self.lcfg["filter_mode"] != "causal":
            raise ValueError(f"Bilinmeyen filter_mode: {self.lcfg['filter_mode']!r}")
        y, _ = sps.sosfilt(sos, x, zi=causal_initial_state(sos, x[0]))
        settle = int(round(self.lcfg["causal_settle_sec"] * fs))
        return t_u[settle:], y[settle:]
