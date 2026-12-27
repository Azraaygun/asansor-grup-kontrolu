"""Çok amaçlı optimizasyon (H1, H4): pymoo NSGA-II, rastgele arama, hypervolume, IGD+.

Ayarlar Vodopija vd. (2022) Tablo 3'ten alınmıştır. Kısıt, kısıtlı baskınlık ilkesiyle
(constrained domination principle) ele alınır: g = c - 4 <= 0.
Hypervolume makaledeki gibi "kümülatif" hesaplanır: koşu boyunca değerlendirilen tüm
uygun (feasible) çözümlerin baskın olmayan kümesi, referans noktası (1.1, 1.1).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .core import MAX_SKIPS
from .model import DEFAULT_CYCLES, PERCEPTRON_SPEC, PolicySpec, SRingConfig, evaluate_population

REF_POINT = np.array([1.1, 1.1])

# Vodopija vd. (2022), Tablo 3 — NSGA-II ayarları (kat sayısına göre grup)
NSGA2_SETTINGS = {
    5: dict(pop_size=120, n_gen=84, pc=0.78, pm=0.46),
    20: dict(pop_size=240, n_gen=167, pc=0.79, pm=0.16),
    50: dict(pop_size=180, n_gen=556, pc=0.91, pm=0.17),
}
# Makaledeki sonuçlar (Tablo 5 ve 6), ortalama ± std, 31 koşu — yeniden üretim kontrolü için
PAPER_HV = {
    "C1": {"RS": (1.19, 0.00), "NSGA-II": (1.19, 0.00)},
    "C2": {"RS": (1.10, 0.00), "NSGA-II": (1.10, 0.00)},
    "C3": {"RS": (1.03, 0.00), "NSGA-II": (1.05, 0.00)},
    "C4": {"RS": (1.09, 0.01), "NSGA-II": (1.16, 0.00)},
    "C5": {"RS": (0.75, 0.02), "NSGA-II": (0.95, 0.00)},
    "C6": {"RS": (0.62, 0.02), "NSGA-II": (0.79, 0.00)},
    "C7": {"RS": (0.79, 0.05), "NSGA-II": (1.03, 0.01)},
    "C8": {"RS": (0.50, 0.00), "NSGA-II": (0.69, 0.02)},
    "C9": {"RS": (0.47, 0.01), "NSGA-II": (0.63, 0.01)},
}
PAPER_IGD = {
    "C1": {"RS": 0.0011, "NSGA-II": 0.0007}, "C2": {"RS": 0.0055, "NSGA-II": 0.0022},
    "C3": {"RS": 0.0120, "NSGA-II": 0.0025}, "C4": {"RS": 0.0482, "NSGA-II": 0.0059},
    "C5": {"RS": 0.1297, "NSGA-II": 0.0090}, "C6": {"RS": 0.1356, "NSGA-II": 0.0094},
    "C7": {"RS": 0.1778, "NSGA-II": 0.0118}, "C8": {"RS": 0.1442, "NSGA-II": 0.0221},
    "C9": {"RS": 0.1190, "NSGA-II": 0.0118},
}


def nsga2_settings(n_floors: int) -> dict:
    key = min(NSGA2_SETTINGS, key=lambda k: abs(k - n_floors))
    return NSGA2_SETTINGS[key]


# ------------------------------------------------------------------ göstergeler
def nondominated(F: np.ndarray) -> np.ndarray:
    """Baskın olmayan noktalar (en aza indirme)."""
    if len(F) == 0:
        return F.reshape(0, 2)
    F = np.unique(np.asarray(F, dtype=float), axis=0)
    order = np.lexsort((F[:, 1], F[:, 0]))
    F = F[order]
    keep, best2 = [], np.inf
    for f in F:
        if f[1] < best2:
            keep.append(f)
            best2 = f[1]
    return np.array(keep)


def hypervolume_2d(F: np.ndarray, ref: np.ndarray = REF_POINT) -> float:
    """İki amaçlı hypervolume (kesin hesap)."""
    P = nondominated(np.asarray(F, dtype=float))
    P = P[(P[:, 0] < ref[0]) & (P[:, 1] < ref[1])] if len(P) else P
    hv, prev2 = 0.0, ref[1]
    for f1, f2 in P:                    # f1 artan, f2 azalan sırada
        hv += (ref[0] - f1) * (prev2 - f2)
        prev2 = f2
    return float(hv)


def igd_plus(F: np.ndarray, reference_front: np.ndarray) -> float:
    """IGD+ (Ishibuchi vd. 2015): referans cephedeki her noktadan çözüm kümesine değiştirilmiş uzaklık."""
    A = np.asarray(F, dtype=float)
    R = np.asarray(reference_front, dtype=float)
    if len(A) == 0:
        return float("inf")
    d = np.maximum(A[None, :, :] - R[:, None, :], 0.0)
    return float(np.sqrt((d ** 2).sum(axis=2)).min(axis=1).mean())


# ------------------------------------------------------------------ koşu sonucu
@dataclass
class RunResult:
    algorithm: str
    config: str
    seed: int
    front_F: np.ndarray                     # kümülatif baskın olmayan uygun çözümler (f1, f2)
    front_X: np.ndarray                     # bu çözümlerin ağırlıkları
    hv: float
    n_evals: int
    n_feasible: int
    seconds: float
    history: list = field(default_factory=list)   # (değerlendirme sayısı, kümülatif HV)


class OptimizationCancelled(Exception):
    """İlerleme fonksiyonu optimizasyonu durdurmak için bu hatayı fırlatabilir."""


class _Archive:
    """Koşu boyunca değerlendirilen tüm uygun çözümleri tutar (kümülatif HV için)."""

    def __init__(self, on_progress=None):
        self.on_progress = on_progress
        self.F, self.X, self.n_evals, self.n_feasible = [], [], 0, 0
        self.front_F = np.zeros((0, 2))
        self.front_X = None
        self.history = []

    def add(self, X, out):
        self.n_evals += len(X)
        ok = out[:, 2] <= MAX_SKIPS
        self.n_feasible += int(ok.sum())
        if ok.any():
            F = np.vstack([self.front_F, out[ok, :2]])
            Xall = X[ok] if self.front_X is None else np.vstack([self.front_X, X[ok]])
            # baskın olmayanları ve ağırlıklarını koru
            idx = _nd_indices(F)
            self.front_F, self.front_X = F[idx], Xall[idx]
        self.history.append((self.n_evals, hypervolume_2d(self.front_F)))
        if self.on_progress is not None:
            self.on_progress(self)             # arayüz için ilerleme bildirimi


def _nd_indices(F):
    order = np.lexsort((F[:, 1], F[:, 0]))
    keep, best2 = [], np.inf
    for i in order:
        if F[i, 1] < best2:
            keep.append(i)
            best2 = F[i, 1]
    return np.array(keep, dtype=int)


def _evaluator(config, cycles, spec, traffic, rng):
    def f(X):
        seeds = rng.integers(0, 2**31 - 1, size=len(X))
        return evaluate_population(config, X, seeds, cycles=cycles, spec=spec, traffic=traffic)
    return f


# ------------------------------------------------------------------ algoritmalar
def run_nsga2(config: SRingConfig, seed: int = 0, cycles: int = DEFAULT_CYCLES,
              spec: PolicySpec = PERCEPTRON_SPEC, traffic=None, settings: dict | None = None,
              budget: int | None = None, verbose: bool = False, on_progress=None) -> RunResult:
    """pymoo NSGA-II, kısıtlı baskınlık, SBX + polinom mutasyon (makaledeki ayarlar)."""
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.optimize import minimize

    s = dict(settings or nsga2_settings(config.n_floors))
    if budget is not None:
        s["n_gen"] = max(1, math.ceil(budget / s["pop_size"]))
    rng = np.random.default_rng(seed)
    evaluate = _evaluator(config, cycles, spec, traffic, rng)
    archive = _Archive(on_progress)
    n_var = spec.n_weights(config.n_nodes)

    class EGCProblem(Problem):
        def __init__(self):
            super().__init__(n_var=n_var, n_obj=2, n_ieq_constr=1, xl=-1.0, xu=1.0)

        def _evaluate(self, X, out, *args, **kwargs):
            o = evaluate(X)
            archive.add(X, o)
            out["F"] = o[:, :2]
            out["G"] = (o[:, 2] - MAX_SKIPS).reshape(-1, 1)

    algo = NSGA2(pop_size=s["pop_size"],
                 crossover=SBX(prob=s["pc"], eta=5),        # mco varsayılanı: cdist = 5
                 mutation=PM(prob=1.0, prob_var=s["pm"], eta=10),   # mco varsayılanı: mdist = 10
                 eliminate_duplicates=False)
    t0 = time.time()
    minimize(EGCProblem(), algo, ("n_gen", s["n_gen"]), seed=seed, verbose=verbose)
    return RunResult("NSGA-II", config.name, seed, archive.front_F,
                     archive.front_X if archive.front_X is not None else np.zeros((0, n_var)),
                     hypervolume_2d(archive.front_F), archive.n_evals, archive.n_feasible,
                     time.time() - t0, archive.history)


def run_random_search(config: SRingConfig, seed: int = 0, cycles: int = DEFAULT_CYCLES,
                      spec: PolicySpec = PERCEPTRON_SPEC, traffic=None,
                      budget: int | None = None, batch: int = 200, on_progress=None) -> RunResult:
    """Rastgele arama (makaledeki taban yöntem): aynı bütçe, [-1, 1] aralığında düzgün örnekleme."""
    budget = budget or config.eval_budget
    rng = np.random.default_rng(seed)
    evaluate = _evaluator(config, cycles, spec, traffic, rng)
    archive = _Archive(on_progress)
    n_var = spec.n_weights(config.n_nodes)
    t0 = time.time()
    done = 0
    while done < budget:
        k = min(batch, budget - done)
        X = rng.uniform(-1, 1, (k, n_var))
        archive.add(X, evaluate(X))
        done += k
    return RunResult("RS", config.name, seed, archive.front_F,
                     archive.front_X if archive.front_X is not None else np.zeros((0, n_var)),
                     hypervolume_2d(archive.front_F), archive.n_evals, archive.n_feasible,
                     time.time() - t0, archive.history)


ALGORITHMS = {"NSGA-II": run_nsga2, "RS": run_random_search}
