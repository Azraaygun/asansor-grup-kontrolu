"""S-Ring için kullanıcı dostu arayüz: konfigürasyonlar, simülasyon çağrısı, politika boyutları."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import core
from .core import FEAT_NONE, FEAT_OBSERVED, FEAT_ORACLE, LIBRARY, MLP, PERCEPTRON

ALPHA = BETA = 1.5
DEFAULT_CYCLES = 100_000          # makalede tüm konfigürasyonlar için 100.000 çevrim


@dataclass(frozen=True)
class SRingConfig:
    name: str
    n_floors: int
    n_elevators: int
    p: float

    @property
    def n_nodes(self) -> int:
        return 2 * self.n_floors - 2

    @property
    def eval_budget(self) -> int:
        """Makaledeki değerlendirme bütçesi: fe = 2000 * n_floors."""
        return 2000 * self.n_floors


# Vodopija vd. (2022), Tablo 2
CONFIGS = {
    "C1": SRingConfig("C1", 5, 1, 0.01),
    "C2": SRingConfig("C2", 5, 2, 0.05),
    "C3": SRingConfig("C3", 5, 3, 0.10),
    "C4": SRingConfig("C4", 20, 4, 0.01),
    "C5": SRingConfig("C5", 20, 6, 0.05),
    "C6": SRingConfig("C6", 20, 8, 0.10),
    "C7": SRingConfig("C7", 50, 10, 0.01),
    "C8": SRingConfig("C8", 50, 15, 0.05),
    "C9": SRingConfig("C9", 50, 20, 0.10),
}


def node_floor_dir(n_floors: int):
    """Her düğümün (kat, yön) karşılığı. yön: +1 yukarı, -1 aşağı."""
    n = 2 * n_floors - 2
    out = []
    for k in range(n):
        if k < n_floors - 1:
            out.append((k, 1))
        else:
            out.append((2 * n_floors - 2 - k, -1))
    return out


@dataclass
class PolicySpec:
    """Politika türü ve ağırlık düzeni."""
    kind: int = PERCEPTRON
    n_hidden: int = 0
    feat_mode: int = FEAT_NONE
    n_types: int = 4

    def n_feats(self) -> int:
        if self.feat_mode == FEAT_OBSERVED:
            return core.N_OBS_FEATS
        if self.feat_mode == FEAT_ORACLE:
            return self.n_types
        return 0

    def n_weights(self, n_nodes: int) -> int:
        if self.kind == PERCEPTRON:
            return 2 * n_nodes
        if self.kind == MLP:
            d = 2 * n_nodes + self.n_feats()
            return self.n_hidden * d + 2 * self.n_hidden + 1
        if self.kind == LIBRARY:
            return 0                     # ağırlıklar kütüphane tablosunda
        raise ValueError("bilinmeyen politika türü")


PERCEPTRON_SPEC = PolicySpec()


@dataclass
class SimResult:
    f1: float
    f2: float
    max_skips: float
    violation_rate: float
    h1: float                      # normalizasyonsuz bekleyen düğüm oranı
    h2: float                      # normalizasyonsuz durma oranı
    wait_series: np.ndarray = field(repr=False)
    stop_series: np.ndarray = field(repr=False)
    arrivals: np.ndarray = field(repr=False)     # (pencere, düğüm) yolcu geliş sayıları
    rec_win: int = 0

    @property
    def feasible(self) -> bool:
        return self.max_skips <= core.MAX_SKIPS


def static_table(n_nodes: int, p: float) -> np.ndarray:
    return np.full((1, n_nodes), float(p))


def simulate(config: SRingConfig, weights, cycles: int = DEFAULT_CYCLES, seed: int = 0,
             spec: PolicySpec = PERCEPTRON_SPEC, traffic=None, type_seq=None,
             lib_weights=None, rec_win: int | None = None, rng_mode: int = 0) -> SimResult:
    """Tek bir S-Ring simülasyonu.

    traffic: None ise sabit p (makaledeki gibi). Değilse `traffic.table(...)` sonucu
             (prob_table, block, true_types) üçlüsü (bkz. traffic.py).
    type_seq: politika kütüphanesi / oracle özellikleri için blok başına trafik tipi
              (None ise traffic'in gerçek tipleri kullanılır).
    """
    n = config.n_nodes
    if traffic is None:
        table, block, true_types = static_table(n, config.p), 1 << 30, np.zeros(1, dtype=np.int64)
    else:
        table, block, true_types = traffic
        if table.shape[1] != n:
            raise ValueError("trafik tablosu bu bina için değil")
    ts = np.asarray(true_types if type_seq is None else type_seq, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    if spec.kind != LIBRARY and w.size != spec.n_weights(n):
        raise ValueError(f"ağırlık sayısı {w.size}, beklenen {spec.n_weights(n)}")
    lib = (np.zeros((1, 2 * n)) if lib_weights is None
           else np.asarray(lib_weights, dtype=np.float64))
    rw = rec_win or max(cycles // 200, 1)
    out, wait, stops, arr = core._simulate(
        w, spec.kind, spec.n_hidden, spec.feat_mode, lib, ts, config.n_elevators,
        np.ascontiguousarray(table, dtype=np.float64), int(block), int(cycles),
        ALPHA, BETA, int(seed), int(rng_mode), int(rw), spec.n_types)
    return SimResult(out[0], out[1], out[2], out[3], out[4], out[5], wait, stops, arr, rw)


def evaluate_population(config: SRingConfig, W: np.ndarray, seeds: np.ndarray,
                        cycles: int = DEFAULT_CYCLES, spec: PolicySpec = PERCEPTRON_SPEC,
                        traffic=None, type_seq=None, lib_weights=None) -> np.ndarray:
    """Bir popülasyonu paralel değerlendirir. Dönen sütunlar: f1, f2, c, ihlal oranı, h1, h2."""
    n = config.n_nodes
    if traffic is None:
        table, block, true_types = static_table(n, config.p), 1 << 30, np.zeros(1, dtype=np.int64)
    else:
        table, block, true_types = traffic
    ts = np.asarray(true_types if type_seq is None else type_seq, dtype=np.int64)
    lib = (np.zeros((1, 2 * n)) if lib_weights is None
           else np.asarray(lib_weights, dtype=np.float64))
    W = np.ascontiguousarray(np.atleast_2d(W), dtype=np.float64)
    return core._evaluate_batch(W, spec.kind, spec.n_hidden, spec.feat_mode, lib, ts,
                                config.n_elevators, np.ascontiguousarray(table, dtype=np.float64),
                                int(block), int(cycles), ALPHA, BETA,
                                np.asarray(seeds, dtype=np.int64), spec.n_types)
