"""Bilinen nabızlı sentetik RGB sinyalleri (test ve doğrulama için, saf fonksiyonlar).

Model (Wang et al. 2017'deki deri yansıma modelinin basitleştirilmiş hâli)::

    C(t) = I(t) · base · (1 + a · v_p · p(t)) + n(t)

- ``I(t)``: tüm kanallarda ortak aydınlatma (yavaş sürüklenme + isteğe bağlı titreşim)
- ``v_p``: standartlaştırılmış deri tonu nabız vektörü (R, G, B) = (0.33, 0.77, 0.53)
- ``p(t)``: temel + %30 ikinci harmonikli nabız dalgası
- ``n(t)``: Gauss sensör gürültüsü
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

PULSE_VECTOR = np.array([0.33, 0.77, 0.53])
SKIN_BASE_RGB = np.array([180.0, 130.0, 110.0])

Profile = float | Callable[[np.ndarray], np.ndarray]
"""Sabit değer ya da zaman damgalarından ``(T,)`` değer üreten fonksiyon."""


def evaluate_profile(profile: Profile, t: np.ndarray) -> np.ndarray:
    """Profili verilen zamanlarda ``(T,)`` diziye çevirir.

    Args:
        profile: Sabit ya da ``t -> değer`` fonksiyonu.
        t: ``(T,)`` zaman damgaları.

    Returns:
        ``(T,)`` değerler.
    """
    v = profile(t) if callable(profile) else profile
    return np.broadcast_to(np.asarray(v, dtype=np.float64), t.shape).copy()


def step_profile(t_step: float, before: float, after: float) -> Callable[[np.ndarray], np.ndarray]:
    """``t_step`` anında ``before``'dan ``after``'a basamak profili.

    Args:
        t_step: Basamak zamanı (s).
        before: Önceki değer.
        after: Sonraki değer.

    Returns:
        Profil fonksiyonu.
    """
    return lambda t: np.where(t < t_step, before, after)


def ramp_profile(t0: float, t1: float, v0: float, v1: float) -> Callable[[np.ndarray], np.ndarray]:
    """``[t0, t1]`` aralığında ``v0``'dan ``v1``'e doğrusal rampa, dışında sabit.

    Args:
        t0: Rampa başlangıcı (s).
        t1: Rampa bitişi (s).
        v0: Başlangıç değeri.
        v1: Bitiş değeri.

    Returns:
        Profil fonksiyonu.
    """
    return lambda t: np.interp(t, [t0, t1], [v0, v1])


def window_profile(t0: float, t1: float, inside: float,
                   outside: float = 0.0) -> Callable[[np.ndarray], np.ndarray]:
    """``[t0, t1)`` içinde ``inside``, dışında ``outside`` (patlama / kesinti).

    Args:
        t0: Başlangıç (s).
        t1: Bitiş (s).
        inside: İçerideki değer.
        outside: Dışarıdaki değer.

    Returns:
        Profil fonksiyonu.
    """
    return lambda t: np.where((t >= t0) & (t < t1), inside, outside)


def synthetic_rgb(
    t: np.ndarray,
    hr_hz: Profile,
    *,
    pulse_amp: float = 0.005,
    harmonic_amp: Profile = 0.3,
    illum_amp: Profile = 0.0,
    illum_hz: float = 1.8,
    drift_amp: float = 0.02,
    noise_std: float = 0.2,
    seed: int = 0,
) -> np.ndarray:
    """Verilen zaman damgalarında sentetik ``(T, 3)`` RGB üretir.

    Zamanla değişen nabızda faz, anlık frekansın zamana göre integralidir (yamuk kuralı),
    böylece frekans değişimlerinde faz sürekli kalır.

    Args:
        t: ``(T,)`` artan zaman damgaları (saniye).
        hr_hz: Nabız frekansı (Hz); sabit ya da profil.
        pulse_amp: Nabzın göreli genliği (deri yansımasına oranla).
        harmonic_amp: İkinci harmoniğin temel bileşene göre genliği; sabit ya da profil.
        illum_amp: Ortak mod aydınlatma titreşiminin göreli genliği; sabit ya da profil.
        illum_hz: Aydınlatma titreşiminin frekansı (Hz).
        drift_amp: Yavaş (0.05 Hz) aydınlatma sürüklenmesinin göreli genliği.
        noise_std: Kanal başına Gauss gürültü standart sapması (0-255 ölçeğinde).
        seed: Rastgelelik tohumu.

    Returns:
        ``(T, 3)`` RGB.
    """
    t = np.asarray(t, dtype=np.float64)
    rng = np.random.default_rng(seed)
    hr = evaluate_profile(hr_hz, t)
    cycles = hr[0] * t[0] + np.concatenate(([0.0], np.cumsum(0.5 * (hr[1:] + hr[:-1]) * np.diff(t))))
    phase = 2 * np.pi * cycles
    pulse = np.sin(phase) + evaluate_profile(harmonic_amp, t) * np.sin(2 * phase + 0.5)
    illum = (1.0 + drift_amp * np.sin(2 * np.pi * 0.05 * t)
             + evaluate_profile(illum_amp, t) * np.sin(2 * np.pi * illum_hz * t))
    rgb = illum[:, None] * SKIN_BASE_RGB * (1.0 + pulse_amp * PULSE_VECTOR * pulse[:, None])
    return rgb + rng.normal(0.0, noise_std, rgb.shape)


def synthetic_recording(
    duration_s: float,
    fs: float,
    hr_hz: Profile,
    *,
    n_roi: int = 3,
    jitter_std_s: float = 0.003,
    nan_fraction: float = 0.0,
    seed: int = 0,
    **rgb_kwargs: Profile,
) -> tuple[np.ndarray, np.ndarray]:
    """Gerçek kayda benzeyen ``(t, rgb)`` üretir: titreşimli zaman damgaları, ROI'ler, NaN'ler.

    Args:
        duration_s: Süre (saniye).
        fs: Nominal kare hızı (Hz).
        hr_hz: Nabız frekansı (Hz); sabit ya da profil.
        n_roi: ROI sayısı (her ROI bağımsız gürültülü aynı sinyal).
        jitter_std_s: Kare zamanlamasındaki Gauss titreşim (saniye).
        nan_fraction: Rastgele NaN yapılacak (ROI, kare) oranı.
        seed: Rastgelelik tohumu.
        **rgb_kwargs: ``synthetic_rgb``'ye aktarılan genlik parametreleri.

    Returns:
        ``(t, rgb)``: ``(T,)`` kesin artan zaman damgaları (0'dan başlar) ve ``(T, n_roi, 3)``.
    """
    rng = np.random.default_rng(seed)
    n = int(duration_s * fs)
    t = np.arange(n) / fs + rng.normal(0.0, jitter_std_s, n)
    t = np.sort(t - t.min())
    t[1:] = np.maximum(t[1:], t[:-1] + 1e-4)  # kesin artan
    rgb = np.stack(
        [synthetic_rgb(t, hr_hz, seed=seed + 1 + r, **rgb_kwargs) for r in range(n_roi)], axis=1
    )
    if nan_fraction > 0:
        rgb[rng.random((n, n_roi)) < nan_fraction] = np.nan
    return t, rgb
