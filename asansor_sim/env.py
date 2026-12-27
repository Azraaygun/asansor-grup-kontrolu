"""Pekiştirmeli öğrenme (RL) için Gymnasium ortamı.

Karar anı: yeni bir kat çağrısı geldiğinde.
Aksiyon:   hangi asansör gidecek (0 .. n_cars-1).
Ödül:      iki karar arasında biriken toplam bekleme (kişi·saniye) ve
           isteğe bağlı enerji, eksi işaretli:
               ödül = -(Δbekleme + energy_weight * Δenerji_kJ) * reward_scale
           energy_weight > 0 yapılınca Vodopija'daki gibi iki hedefli
           (bekleme + enerji) problem olur.

Her bölüm (episode) bir trafik profilinin baştan sona simülasyonudur.
Profil listesi verilirse her bölümde rastgele biri seçilir; ajan böylece
değişen trafiğe uyum sağlamayı öğrenir.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import BuildingConfig
from .policies import estimate_arrival_time
from .simulator import DOORS, IDLE, MOVING, Simulator

CAR_FEATURES = 9


class ElevatorDispatchEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: BuildingConfig | None = None, profiles=None,
                 energy_weight: float = 0.0, reward_scale: float = 1e-3):
        super().__init__()
        from .traffic import TrafficProfile
        self.cfg = cfg or BuildingConfig()
        self.profiles = profiles or [TrafficProfile.office_day()]
        self.energy_weight = energy_weight
        self.reward_scale = reward_scale

        F, C = self.cfg.n_floors, self.cfg.n_cars
        # asansör özellikleri + çağrı (kat, yön) + kuyruklar (kat x 2 yön) + saat (sin, cos) + trafik yoğunluğu
        self.obs_dim = C * CAR_FEATURES + 2 + 2 * F + 3
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(self.obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(C)
        self.sim: Simulator | None = None
        self.call = None

    # ----------------------------------------------------------------------
    def _energy(self) -> float:
        return sum(c.energy_kj for c in self.sim.cars)

    def _observe(self) -> np.ndarray:
        sim, cfg = self.sim, self.cfg
        F, cap = cfg.n_floors, cfg.capacity
        floor, direction = self.call
        eta_norm = 2 * F * cfg.floor_time
        feats = []
        for car in sim.cars:
            feats += [
                car.floor / (F - 1),
                float(car.dir),
                float(car.state == IDLE),
                float(car.state == MOVING),
                float(car.state == DOORS),
                car.load / cap,
                len(car.car_calls) / F,
                len(car.assigned) / F,
                min(estimate_arrival_time(sim, car, floor, direction) / eta_norm, 1.0),
            ]
        feats += [floor / (F - 1), float(direction)]
        for f in range(F):
            for d in (1, -1):
                feats.append(min(len(sim.waiting[(f, d)]) / 10.0, 1.0))
        day = 2 * np.pi * (sim.t % 86400) / 86400
        rate, _, _ = sim.traffic.params(sim.t)
        feats += [np.sin(day), np.cos(day), min(rate / 30.0, 1.0)]
        return np.asarray(feats, dtype=np.float32)

    def _run_until_decision(self):
        """Yeni bir atanmamış çağrı çıkana ya da simülasyon bitene kadar ilerler."""
        sim = self.sim
        while True:
            pending = sim.pending_calls()
            if pending:
                self.call = pending[0]
                return False
            if sim.done:
                return True
            sim.advance()
            if not sim.done:
                sim.generate_arrivals()

    # ----------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        idx = options.get("profile_index", int(self.np_random.integers(len(self.profiles))))
        profile = self.profiles[idx]
        sim_seed = options.get("sim_seed", int(self.np_random.integers(2**31 - 1)))
        self.sim = Simulator(self.cfg, profile, seed=sim_seed)
        self.sim.generate_arrivals()
        done = self._run_until_decision()
        if done:  # hiç yolcu gelmediyse (çok düşük trafik) yeniden dene
            return self.reset(seed=None, options=options)
        return self._observe(), {"profile": profile.name}

    def step(self, action):
        sim = self.sim
        w0, e0 = sim.cum_wait, self._energy()
        sim.assign(self.call, int(action))
        terminated = self._run_until_decision()
        dw, de = sim.cum_wait - w0, self._energy() - e0
        reward = -(dw + self.energy_weight * de) * self.reward_scale
        obs = (self._observe() if not terminated
               else np.zeros(self.obs_dim, dtype=np.float32))
        info = {"t": sim.t}
        if terminated:
            info["metrics"] = sim.metrics()
        return obs, float(reward), terminated, False, info
