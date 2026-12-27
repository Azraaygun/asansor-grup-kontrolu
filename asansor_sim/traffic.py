"""Zamana göre değişen (dinamik) yolcu trafiği.

Trafik, zaman noktalarında (knot) verilen değerlerin doğrusal ara değeriyle tanımlanır:
    (zaman_s, yolcu/dakika, giriş_oranı, çıkış_oranı)
- giriş (incoming): zemin kattan yukarı (sabah işe geliş, up-peak)
- çıkış (outgoing): üst katlardan zemine (akşam çıkış, down-peak)
- kalan oran: katlar arası (interfloor)
Yolcular her adımda Poisson dağılımıyla gelir (oran zamanla değiştiği için
homojen olmayan Poisson süreci).
"""
from __future__ import annotations

import numpy as np

H = 3600.0  # saat (s)


class TrafficProfile:
    def __init__(self, knots, name: str = "profil"):
        knots = sorted(knots)
        if len(knots) < 2:
            raise ValueError("En az iki zaman noktası gerekli")
        for _, rate, p_in, p_out in knots:
            if rate < 0 or p_in < 0 or p_out < 0 or p_in + p_out > 1 + 1e-9:
                raise ValueError("Oranlar geçersiz")
        self.knots = np.array(knots, dtype=float)
        self.name = name

    @property
    def t_start(self) -> float:
        return float(self.knots[0, 0])

    @property
    def t_end(self) -> float:
        return float(self.knots[-1, 0])

    def params(self, t: float):
        k = self.knots
        if t < self.t_start or t >= self.t_end:   # profil dışında yolcu gelmez
            return 0.0, float(k[0, 2]), float(k[0, 3])
        rate = float(np.interp(t, k[:, 0], k[:, 1]))
        p_in = float(np.interp(t, k[:, 0], k[:, 2]))
        p_out = float(np.interp(t, k[:, 0], k[:, 3]))
        return rate, p_in, p_out

    def sample(self, t: float, dt: float, rng, n_floors: int):
        """[t, t+dt) aralığında gelen yolcuları (başlangıç, hedef) olarak döndürür."""
        rate, p_in, p_out = self.params(t)
        if n_floors == 2:  # katlar arası yolculuk mümkün değil -> giriş/çıkışa böl
            p_in = p_in + (1 - p_in - p_out) / 2
            p_out = 1 - p_in
        n = rng.poisson(rate * dt / 60.0)
        out = []
        for _ in range(n):
            u = rng.random()
            if u < p_in:
                out.append((0, int(rng.integers(1, n_floors))))
            elif u < p_in + p_out:
                out.append((int(rng.integers(1, n_floors)), 0))
            else:  # katlar arası: zemin hariç iki farklı kat
                a, b = rng.choice(np.arange(1, n_floors), size=2, replace=False)
                out.append((int(a), int(b)))
        return out

    # ------------------------------------------------------------ hazır profiller
    KINDS = {
        "up_peak": (0.90, 0.05),     # sabah: çoğu zeminden yukarı
        "down_peak": (0.05, 0.90),   # akşam: çoğu zemine iniyor
        "interfloor": (0.10, 0.10),  # gün ortası: katlar arası
        "mixed": (0.40, 0.40),       # öğle arası: karışık
        "night": (0.35, 0.35),       # gece: seyrek
    }

    @classmethod
    def constant(cls, kind: str, rate_per_min: float, duration_s: float = H):
        p_in, p_out = cls.KINDS[kind]
        return cls([(0.0, rate_per_min, p_in, p_out),
                    (duration_s, rate_per_min, p_in, p_out)],
                   name=f"{kind} ({rate_per_min:g}/dk)")

    @classmethod
    def office_day(cls, scale: float = 1.0):
        """07:30-18:30 arası tipik bir ofis günü (zaman = günün saniyesi).

        Sabah yoğun giriş, öğle çıkış ve dönüş, akşam yoğun çıkış.
        `scale` tüm oranları çarpar (binanın nüfusunu ayarlamak gibi).
        """
        s = scale
        k = [
            (7.5 * H, 2 * s, 0.80, 0.10),
            (8.25 * H, 16 * s, 0.88, 0.05),   # sabah zirvesi (up-peak)
            (8.75 * H, 16 * s, 0.88, 0.05),
            (9.5 * H, 5 * s, 0.50, 0.20),
            (11.75 * H, 5 * s, 0.30, 0.30),
            (12.1 * H, 12 * s, 0.10, 0.70),   # öğle çıkışı
            (12.9 * H, 12 * s, 0.70, 0.10),   # öğle dönüşü
            (13.5 * H, 5 * s, 0.30, 0.30),
            (16.75 * H, 6 * s, 0.10, 0.50),
            (17.25 * H, 16 * s, 0.05, 0.88),  # akşam zirvesi (down-peak)
            (17.75 * H, 16 * s, 0.05, 0.88),
            (18.5 * H, 2 * s, 0.05, 0.85),
        ]
        return cls(k, name="ofis günü (dinamik)")
