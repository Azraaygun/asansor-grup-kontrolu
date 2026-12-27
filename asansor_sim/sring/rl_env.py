"""Strateji 3 (H4): S-Ring üzerinde derin pekiştirmeli öğrenme ortamı (Gymnasium).

Karar anı: bir asansör yolcu bekleyen bir düğüme geldi ve önü boş (dur/geç kararı gerekli).
Aksiyon:   0 = geç, 1 = dur (yolcuyu al).
Gözlem:    kaydırılmış asansör ve yolcu vektörleri (perceptron ile aynı bilgi), o düğümdeki yolcunun
           şimdiye kadar kaç kez atlandığı (/4) ve gözlenen trafik özellikleri (3).
Ödül:      iki karar arasında -(w_wait · Σ bekleyen düğüm / Nn + w_stop · duruş sayısı) - ceza · yeni ihlal.
           w_wait / w_stop oranı değiştirilerek birkaç ajan eğitilirse her biri Pareto cephesinde bir nokta olur.
Kalkan:    shield=True iken 4 kez atlanmış yolcu bir daha atlanamaz (kısıt garanti edilir).
Simülasyon kuralları core.py (ve orijinal C++) ile aynıdır.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numba import njit

from .core import MAX_SKIPS, N_OBS_FEATS
from .model import SRingConfig, static_table

# st: [state, next_state, r, it, n_served, n_violations, total_stops]
# acc: [wait_sum (sum of waiting nodes per iteration), stops, violations]


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True)
def _serve(st, skips, max_skips, customers, acc):
    s = st[0]
    if skips[s] > max_skips[s]:
        max_skips[s] = skips[s]
    st[4] += 1
    if skips[s] > MAX_SKIPS:
        st[5] += 1
        acc[2] += 1.0
    skips[s] = 0.0
    customers[s] = 0.0
    st[2] += 1


@njit(cache=True)
def _finish(st, n, acc):
    acc[0] += n - st[2]
    st[1] = st[0]
    st[0] = (st[0] + n - 1) % n
    st[3] += 1


@njit(cache=True)
def _advance(st, elevators, customers, skips, max_skips, acc, prob_table, block, n_iter, feats, cyc_arr, n_floors):
    """Bir karar gerekene kadar (1) ya da simülasyon bitene kadar (0) ilerler."""
    n = prob_table.shape[1]
    nb = prob_table.shape[0]
    ema_a = 2.0 / 51.0
    while st[3] < n_iter:
        it = st[3]
        state = st[0]
        next_state = st[1]
        if it % n == 0 and it > 0:
            feats[0] = (1 - ema_a) * feats[0] + ema_a * cyc_arr[0] * 10.0
            feats[1] = (1 - ema_a) * feats[1] + ema_a * cyc_arr[1] / (n_floors - 1) * 10.0
            feats[2] = (1 - ema_a) * feats[2] + ema_a * cyc_arr[2] / max(n_floors - 2, 1) * 10.0
            cyc_arr[:] = 0.0
        if customers[state] == 0.0:
            b = (it // n) // block
            if b >= nb:
                b = nb - 1
            if np.random.random() < prob_table[b, state]:
                customers[state] = 1.0
                st[2] -= 1
                if state == 0:
                    cyc_arr[0] += 1.0
                elif state >= n_floors - 1:
                    cyc_arr[1] += 1.0
                else:
                    cyc_arr[2] += 1.0
        if elevators[state] == 1.0:
            if elevators[next_state] == 1.0:
                st[6] += 1
                acc[1] += 1.0
                if customers[state] == 1.0:
                    _serve(st, skips, max_skips, customers, acc)
            elif customers[state] == 1.0:
                return 1                       # karar gerekli (yineleme yarıda)
            else:
                elevators[state] = 0.0
                elevators[next_state] = 1.0
        _finish(st, n, acc)
    return 0


@njit(cache=True)
def _act(action, st, elevators, customers, skips, max_skips, acc, n):
    state = st[0]
    if action == 1:
        st[6] += 1
        acc[1] += 1.0
        _serve(st, skips, max_skips, customers, acc)
    else:
        skips[state] += 1.0
        elevators[state] = 0.0
        elevators[st[1]] = 1.0
    _finish(st, n, acc)


class SRingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: SRingConfig, cycles: int = 2000, scenario=None, w_wait: float = 1.0,
                 w_stop: float = 1.0, violation_penalty: float = 5.0, shield: bool = True,
                 observe_traffic: bool = True):
        super().__init__()
        self.cfg, self.cycles, self.scenario = config, cycles, scenario
        self.w_wait, self.w_stop, self.pen = w_wait, w_stop, violation_penalty
        self.shield, self.observe_traffic = shield, observe_traffic
        n = config.n_nodes
        self.n = n
        dim = 2 * n + 1 + (N_OBS_FEATS if observe_traffic else 0)
        self.observation_space = spaces.Box(-1.0, 10.0, shape=(dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)

    def _obs(self):
        n, s = self.n, int(self.st[0])
        idx = (s + np.arange(n)) % n
        parts = [self.elev[idx], self.cust[idx], [min(self.skips[s] / MAX_SKIPS, 2.0)]]
        if self.observe_traffic:
            parts.append(np.clip(self.feats, 0, 10))
        return np.concatenate(parts).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        n, cfg = self.n, self.cfg
        options = options or {}
        rng_seed = int(options.get("sim_seed", self.np_random.integers(1 << 30)))
        if self.scenario is None:
            self.table, self.block = static_table(n, cfg.p), 1 << 30
        else:
            self.table, self.block, _ = self.scenario.table(cfg, self.cycles, seed=rng_seed + 1)
        _seed(rng_seed)          # çekirdekteki simulate(seed=...) ile aynı rastgele sayı dizisi
        self.elev = np.zeros(n)
        self.elev[:cfg.n_elevators] = 1.0
        self.cust, self.skips, self.max_skips = np.zeros(n), np.zeros(n), np.zeros(n)
        self.st = np.array([0, 1, n, 0, 0, 0, 0], dtype=np.int64)
        self.acc = np.zeros(3)
        self.feats, self.cyc_arr = np.zeros(N_OBS_FEATS), np.zeros(N_OBS_FEATS)
        self.n_iter = self.cycles * n
        self.shield_used = 0
        done = self._advance() == 0
        if done:
            return self.reset(seed=None, options=options)
        return self._obs(), {}

    def _advance(self):
        return _advance(self.st, self.elev, self.cust, self.skips, self.max_skips, self.acc, self.table,
                        int(self.block), self.n_iter, self.feats, self.cyc_arr, self.cfg.n_floors)

    def step(self, action):
        a = int(action)
        if self.shield and a == 0 and self.skips[int(self.st[0])] >= MAX_SKIPS:
            a = 1
            self.shield_used += 1
        before = self.acc.copy()
        _act(a, self.st, self.elev, self.cust, self.skips, self.max_skips, self.acc, self.n)
        terminated = self._advance() == 0
        d = self.acc - before
        reward = -(self.w_wait * d[0] / self.n + self.w_stop * d[1]) - self.pen * d[2]
        info = {}
        if terminated:
            info["metrics"] = self.metrics()
        obs = self._obs() if not terminated else np.zeros(self.observation_space.shape, dtype=np.float32)
        return obs, float(reward), terminated, False, info

    def metrics(self) -> dict:
        n, st = self.n, self.st
        it = max(int(st[3]), 1)
        h1 = self.acc[0] / it / n
        h2 = st[6] * n / (self.cfg.n_elevators * it)
        c = float(np.max(np.maximum(self.max_skips, self.skips)))
        return {"f1": h1 ** 1.5, "f2": h2 ** 1.5, "max_skips": c,
                "violation_rate": int(st[5]) / max(int(st[4]), 1), "shield_used": self.shield_used}


def run_policy(env: SRingEnv, choose, episodes: int = 5, seed: int = 0) -> dict:
    """Bir karar fonksiyonunu (gözlem -> 0/1) ortamda çalıştırır, ortalama ölçütleri döndürür."""
    ms = []
    for e in range(episodes):
        obs, _ = env.reset(seed=seed + e, options={"sim_seed": seed + e})
        done = False
        while not done:
            obs, _, done, _, info = env.step(choose(obs))
        ms.append(info["metrics"])
    return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
