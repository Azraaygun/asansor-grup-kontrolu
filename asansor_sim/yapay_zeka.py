"""Ayrıntılı simülatörde yapay zekâ (sinir ağı): sayıyı bilen ve bilmeyen iki sürüm.

Sayıyı BİLMEYEN: hangi düğmelere basıldığını, asansörlerin yerini ve kabin yükünü görür.
Sayıyı BİLEN   : bunlara ek olarak katlarda kaç kişinin beklediğini ve kaç kişinin geldiğini görür
                 (katlarda kamera varmış gibi).
İkisinin ağı, eğitimi ve amacı aynıdır; tek fark gözlemdir. Her asansör aynı küçük ağla puanlanır,
en yüksek puanlı asansör gider. Ağ, ETA kuralından başlar ve üzerine düzeltme öğrenir.
Eğitim: yapay_zeka_egit.py (nöroevrim). Kullanım yalnızca numpy ister.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .policies import Policy, estimate_arrival_time
from .simulator import DOORS, IDLE, MOVING

N_FEAT = 24
HIDDEN = 12
N_WEIGHTS = HIDDEN * (N_FEAT + 2)
MODEL_DIR = Path(__file__).resolve().parent / "modeller"
WINDOW = 300.0            # son 5 dakikadaki trafik


def _recent(sim, aware):
    """Son 5 dakikada (lobi yukarı, aşağı, diğer yukarı) gelen kişi (bilen) ya da basılan düğme (bilmeyen)."""
    cache = getattr(sim, "_recent_cache", None)
    if cache is not None and cache[0] == sim.t and cache[1] == aware:
        return cache[2]
    out = [0, 0, 0]
    t0 = sim.t - WINDOW
    if aware:
        for p in reversed(sim.passengers):
            if p.t_arrive < t0:
                break
            out[1 if p.dest < p.origin else 0 if p.origin == 0 else 2] += 1
    else:
        for t, f, d in reversed(sim.call_log):
            if t < t0:
                break
            out[1 if d < 0 else 0 if f == 0 else 2] += 1
    sim._recent_cache = (sim.t, aware, out)
    return out


def features(sim, call, aware: bool) -> np.ndarray:
    """(asansör sayısı, N_FEAT) gözlem matrisi."""
    floor, d = call
    cfg, F = sim.cfg, sim.cfg.n_floors
    X = np.zeros((len(sim.cars), N_FEAT), dtype=np.float64)
    eta = np.array([estimate_arrival_time(sim, c, floor, d) for c in sim.cars])
    order = np.sort(eta)
    n_idle = sum(c.state == IDLE for c in sim.cars)
    rec = _recent(sim, aware)
    glob = [floor / (F - 1), d, floor == 0, (sim.t - sim.call_time.get(call, sim.t)) / 60,
            min(len(sim.waiting[call]), 20) / 10 if aware else 0.0,
            len(sim.hall_calls) / 10, sim.n_waiting() / 20 if aware else 0.0,
            rec[0] / 40, rec[1] / 40, rec[2] / 40, n_idle / len(sim.cars)]
    for i, c in enumerate(sim.cars):
        other = order[0] if eta[i] != order[0] else (order[1] if len(order) > 1 else eta[i])
        X[i, :13] = [eta[i] / 60, (eta[i] - other) / 60, c.load / cfg.capacity, len(c.car_calls) / 10,
                     len(c.assigned) / 10, c.state == IDLE, c.state == MOVING, c.state == DOORS,
                     c.dir == d, (floor - c.floor) * c.dir > 0, abs(floor - c.floor) / F,
                     sum(len(sim.waiting[a]) for a in c.assigned) / 10 if aware else 0.0,
                     c.load >= cfg.capacity]
        X[i, 13:] = glob
    return X


def scores(w, X):
    """Asansör puanları: -(ETA) - dolu kabin cezası + ağın öğrendiği düzeltme."""
    W = w[:HIDDEN * N_FEAT].reshape(HIDDEN, N_FEAT)
    b, v = w[HIDDEN * N_FEAT:HIDDEN * (N_FEAT + 1)], w[HIDDEN * (N_FEAT + 1):]
    return np.tanh(X @ W.T + b) @ v - X[:, 0] - X[:, 12]


class AIPolicy(Policy):
    review_s = 10.0

    def __init__(self, aware: bool, weights=None):
        self.aware = aware
        self.name = "Yapay zekâ, sayıyı bilen" if aware else "Yapay zekâ, sayıyı bilmeyen"
        self.w = weights if weights is not None else np.load(self.path(aware))

    @staticmethod
    def path(aware) -> Path:
        return MODEL_DIR / ("sayiyi_bilen.npy" if aware else "sayiyi_bilmeyen.npy")

    def choose(self, sim, call) -> int:
        return int(np.argmax(scores(self.w, features(sim, call, self.aware))))
