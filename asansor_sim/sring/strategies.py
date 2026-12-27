"""Değişen trafiğe uyum stratejileri (H4) ve ortak değerlendirme.

1. Politika kütüphanesi + geçiş: her trafik tipi için sabit trafikte ayrı Pareto cephesi bulunur;
   çalışırken trafik tipi (gerçek, hatalı ya da gecikmeli tanınmış) hangi perceptronun
   kullanılacağını seçer. Tek bir tercih değeri q ∈ [0, 1] her cepheden aynı göreli noktayı
   seçer; q taranarak kütüphanenin kendi cephesi elde edilir.
2. Trafiğe duyarlı tek politika: girdisinde gözlenen trafik özellikleri olan MLP,
   dinamik senaryonun tamamı üzerinde NSGA-II ile optimize edilir (nöroevrim).
3. Derin pekiştirmeli öğrenme: bkz. rl_env.py.
Karşılaştırma tabanı: sabit trafik için optimize edilmiş tek politika.
"""
from __future__ import annotations

import time

import numpy as np

from .core import FEAT_OBSERVED, LIBRARY, MAX_SKIPS, MLP
from .model import PERCEPTRON_SPEC, PolicySpec, SRingConfig, evaluate_population
from .optimize import hypervolume_2d, nondominated, run_nsga2
from .traffic import TYPES, sabit


# ------------------------------------------------------------------ tanıma hatası modelleri
def corrupt_types(type_seq: np.ndarray, error_rate: float, rng, n_types: int = len(TYPES)) -> np.ndarray:
    """Her blokta `error_rate` olasılıkla yanlış tip (tanıma hatası)."""
    t = np.asarray(type_seq).copy()
    wrong = rng.random(len(t)) < error_rate
    shift = rng.integers(1, n_types, size=len(t))
    t[wrong] = (t[wrong] + shift[wrong]) % n_types
    return t


def delay_types(type_seq: np.ndarray, delay_blocks: int) -> np.ndarray:
    """Tanıyıcı trafiği `delay_blocks` blok gecikmeyle fark eder."""
    t = np.asarray(type_seq).copy()
    if delay_blocks > 0:
        t[delay_blocks:] = type_seq[:-delay_blocks]
        t[:delay_blocks] = type_seq[0]
    return t


# ------------------------------------------------------------------ ortak test değerlendirmesi
def evaluate_candidates(config: SRingConfig, X, spec: PolicySpec, traffic_tables, cycles: int,
                        type_seqs=None, lib_tables=None):
    """Aday politikaları ortak test senaryolarında değerlendirir.

    traffic_tables: test tohumlarına karşılık gelen (tablo, blok, tipler) listesi.
    Dönen: (ortalama f1, ortalama f2, en kötü c, ortalama ihlal oranı) dizileri.
    Kütüphane stratejisinde X yerine lib_tables (aday başına 4 x 2n tablo) verilir.
    """
    n_cand = len(lib_tables) if spec.kind == LIBRARY else len(X)
    acc = np.zeros((n_cand, len(traffic_tables), 4))
    for j, tbl in enumerate(traffic_tables):
        ts = None if type_seqs is None else type_seqs[j]
        seeds = np.full(n_cand, 7919 * (j + 1), dtype=np.int64)      # ortak rastgele sayılar
        if spec.kind == LIBRARY:
            for i, lib in enumerate(lib_tables):
                o = evaluate_population(config, np.zeros((1, 0)), seeds[:1], cycles=cycles, spec=spec,
                                        traffic=tbl, type_seq=ts, lib_weights=lib)
                acc[i, j] = o[0, :4]
        else:
            o = evaluate_population(config, np.asarray(X), seeds, cycles=cycles, spec=spec,
                                    traffic=tbl, type_seq=ts)
            acc[:, j] = o[:, :4]
    return acc[:, :, 0].mean(1), acc[:, :, 1].mean(1), acc[:, :, 2].max(1), acc[:, :, 3].mean(1)


def front_quality(f1, f2, c, viol):
    """Uygun (her test tohumunda c <= 4) adayların cephesi, HV ve ortalama ihlal oranı."""
    ok = c <= MAX_SKIPS
    F = np.column_stack([f1, f2])[ok]
    return {"hv": hypervolume_2d(F) if len(F) else 0.0, "front": nondominated(F) if len(F) else F,
            "feasible_%": 100.0 * ok.mean(), "violation_%": 100.0 * float(np.mean(viol))}


# ------------------------------------------------------------------ strateji 1: kütüphane
def optimize_library(config: SRingConfig, cycles: int, budget: int | None = None, seed: int = 0,
                     on_progress=None):
    """Her trafik tipi için sabit trafikte NSGA-II. Dönen: {tip: RunResult}, süre (s).
    on_progress(tip, arşiv) her değerlendirme grubundan sonra çağrılır."""
    t0 = time.time()
    out = {}
    for k, kind in enumerate(TYPES):
        tbl = sabit(kind).table(config, cycles, seed=seed)
        cb = None if on_progress is None else (lambda arc, kind=kind: on_progress(kind, arc))
        out[kind] = run_nsga2(config, seed=seed + k, cycles=cycles, traffic=tbl, budget=budget, on_progress=cb)
    return out, time.time() - t0


def library_tables(fronts: dict, qs) -> list:
    """Her q için (4 x 2n) perceptron tablosu: her tipin cephesinden aynı göreli nokta."""
    tables = []
    for q in qs:
        rows = []
        for kind in TYPES:
            r = fronts[kind]
            o = np.argsort(r.front_F[:, 0])
            X = r.front_X[o]
            rows.append(X[int(round(q * (len(X) - 1)))])
        tables.append(np.stack(rows))
    return tables


# ------------------------------------------------------------------ strateji 2: trafiğe duyarlı MLP
def optimize_traffic_aware(config: SRingConfig, scenario, cycles: int, n_hidden: int = 4,
                           budget: int | None = None, seed: int = 0, feat_mode: int = FEAT_OBSERVED):
    spec = PolicySpec(kind=MLP, n_hidden=n_hidden, feat_mode=feat_mode)
    t0 = time.time()
    tbl = scenario.table(config, cycles, seed=seed)
    r = run_nsga2(config, seed=seed, cycles=cycles, spec=spec, traffic=tbl, budget=budget)
    return r, spec, time.time() - t0


def optimize_static(config: SRingConfig, cycles: int, budget: int | None = None, seed: int = 0):
    t0 = time.time()
    r = run_nsga2(config, seed=seed, cycles=cycles, budget=budget)
    return r, PERCEPTRON_SPEC, time.time() - t0
