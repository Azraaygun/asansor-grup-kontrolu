"""S-Ring'i adım adım çalıştıran canlı simülasyon (görsel arayüz için).

Kurallar core.py (ve orijinal C++) ile birebir aynıdır; ek olarak:
- her asansörün kimliği izlenir (görselde A1, A2 ... olarak çizmek için),
- her "dur / geç" kararı olay olarak kaydedilir,
- simülasyon istenen sayıda yinelemeyle parça parça ilerletilir.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .core import LIBRARY, MAX_SKIPS, PERCEPTRON, _decide
from .model import SRingConfig, node_floor_dir, static_table

EV_SKIP, EV_STOP, EV_FORCED = 0, 1, 2      # geç, dur (politika), dur (önü dolu, zorunlu)
EV_CAP = 64


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True, nogil=True)
def _run(n_run, st, acc, elevators, car_ids, customers, skips, max_skips, wait_age,
         prob_table, block, n_iter_total, kind, weights, lib_weights, type_seq, ev, ev_count):
    """n_run yineleme ilerler. st: [state, next_state, r, it, served, violations, stops]
    acc: [Σ bekleyen düğüm]. ev: (EV_CAP, 5) halka tamponu [it, düğüm, asansör, olay, atlama]."""
    n = prob_table.shape[1]
    nb = prob_table.shape[0]
    feats = np.zeros(1)
    for _ in range(n_run):
        it = st[3]
        if it >= n_iter_total:
            return
        state = st[0]
        nxt = st[1]
        b = (it // n) // block
        if b >= nb:
            b = nb - 1
        typ = type_seq[b] if type_seq.shape[0] > 0 else 0
        if customers[state] == 0.0:
            if np.random.random() < prob_table[b, state]:
                customers[state] = 1.0
                wait_age[state] = it
                st[2] -= 1
        if elevators[state] == 1.0:
            event = -1
            if elevators[nxt] == 1.0:
                st[6] += 1
                if customers[state] == 1.0:
                    event = EV_FORCED
            elif customers[state] == 1.0:
                if _decide(kind, weights, 0, lib_weights, typ, elevators, customers, state, n, feats, 0) > 0.0:
                    st[6] += 1
                    event = EV_STOP
                else:
                    skips[state] += 1.0
                    k = ev_count[0] % ev.shape[0]
                    ev[k, 0] = it
                    ev[k, 1] = state
                    ev[k, 2] = car_ids[state]
                    ev[k, 3] = EV_SKIP
                    ev[k, 4] = skips[state]
                    ev_count[0] += 1
                    elevators[state] = 0.0
                    elevators[nxt] = 1.0
                    car_ids[nxt] = car_ids[state]
                    car_ids[state] = -1
            else:
                elevators[state] = 0.0
                elevators[nxt] = 1.0
                car_ids[nxt] = car_ids[state]
                car_ids[state] = -1
            if event >= 0:                      # yolcu alındı
                k = ev_count[0] % ev.shape[0]
                ev[k, 0] = it
                ev[k, 1] = state
                ev[k, 2] = car_ids[state]
                ev[k, 3] = event
                ev[k, 4] = skips[state]
                ev_count[0] += 1
                if skips[state] > max_skips[state]:
                    max_skips[state] = skips[state]
                st[4] += 1
                if skips[state] > MAX_SKIPS:
                    st[5] += 1
                skips[state] = 0.0
                customers[state] = 0.0
                st[2] += 1
        acc[0] += n - st[2]
        st[1] = state
        st[0] = (state + n - 1) % n
        st[3] += 1


class LiveSRing:
    def __init__(self, config: SRingConfig, cycles: int, traffic=None, weights=None, kind: int = PERCEPTRON,
                 lib_weights=None, type_seq=None, seed: int = 0):
        self.cfg, self.cycles, self.kind = config, cycles, kind
        n = config.n_nodes
        self.n = n
        if traffic is None:
            self.table, self.block, self.types = static_table(n, config.p), 1 << 30, np.zeros(1, dtype=np.int64)
        else:
            self.table, self.block, self.types = traffic
        self.type_seq = np.asarray(self.types if type_seq is None else type_seq, dtype=np.int64)
        self.weights = np.zeros(2 * n) if weights is None else np.asarray(weights, dtype=np.float64)
        self.lib = np.zeros((1, 2 * n)) if lib_weights is None else np.asarray(lib_weights, dtype=np.float64)
        self.nodes = node_floor_dir(config.n_floors)
        self.elev = np.zeros(n)
        self.elev[:config.n_elevators] = 1.0
        self.car_ids = np.full(n, -1, dtype=np.int64)
        self.car_ids[:config.n_elevators] = np.arange(config.n_elevators)
        self.cust, self.skips, self.max_skips = np.zeros(n), np.zeros(n), np.zeros(n)
        self.wait_age = np.zeros(n, dtype=np.int64)
        self.st = np.array([0, 1, n, 0, 0, 0, 0], dtype=np.int64)
        self.acc = np.zeros(1)
        self.ev = np.zeros((EV_CAP, 5), dtype=np.int64)
        self.ev_count = np.zeros(1, dtype=np.int64)
        self.n_iter_total = cycles * n
        _seed(seed)

    # ----------------------------------------------------------------
    @property
    def iteration(self) -> int:
        return int(self.st[3])

    @property
    def cycle(self) -> float:
        return self.st[3] / self.n

    @property
    def done(self) -> bool:
        return self.st[3] >= self.n_iter_total

    def step(self, n_iter: int):
        _run(int(n_iter), self.st, self.acc, self.elev, self.car_ids, self.cust, self.skips, self.max_skips,
             self.wait_age, self.table, int(self.block), self.n_iter_total, self.kind, self.weights, self.lib,
             self.type_seq, self.ev, self.ev_count)

    def current_type(self) -> int:
        b = min((self.iteration // self.n) // self.block, len(self.types) - 1)
        return int(self.types[b])

    def believed_type(self) -> int:
        b = min((self.iteration // self.n) // self.block, len(self.type_seq) - 1)
        return int(self.type_seq[b])

    def metrics(self) -> dict:
        it = max(self.iteration, 1)
        h1 = self.acc[0] / it / self.n
        h2 = self.st[6] * self.n / (self.cfg.n_elevators * it)
        return {"f1": float(h1 ** 1.5), "f2": float(h2 ** 1.5), "h1": float(h1), "h2": float(h2),
                "max_skips": float(max(self.max_skips.max(), self.skips.max())),
                "served": int(self.st[4]), "violations": int(self.st[5]),
                "violation_pct": 100.0 * int(self.st[5]) / max(int(self.st[4]), 1),
                "waiting": int(self.n - self.st[2]), "stops": int(self.st[6])}

    def events_since(self, last: int):
        total = int(self.ev_count[0])
        start = max(last, total - EV_CAP)
        out = []
        for k in range(start, total):
            it, node, car, kind, sk = (int(v) for v in self.ev[k % EV_CAP])
            out.append([it, node, car, kind, sk])
        return out, total
