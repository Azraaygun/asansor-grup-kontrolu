"""Yapay zekâ eğitimi (nöroevrim, CMA-ES): sayıyı bilen ve bilmeyen ajan aynı koşullarda eğitilir.

  python yapay_zeka_egit.py                 # iki ajan x 3 bağımsız eğitim
  python yapay_zeka_egit.py --nesil 100 --tekrar 1   # hızlı deneme

Amaç: ortalama bekleme (her bölümde ETA'nın beklemesine oranı). Her bölümde trafik rastgeledir.
Eğitim, doğrulama ve test (veri_topla.py, seed 1-31) yolcuları birbirinden ayrıdır.
Her ajanın 3 eğitiminden doğrulamada en iyisi kaydedilir; hepsinin değeri json dosyasına yazılır.
"""
import argparse
import json
import time

import cma
import numpy as np

from asansor_sim import BuildingConfig, TrafficProfile
from asansor_sim import hizli as H
from asansor_sim.yapay_zeka import MODEL_DIR, N_WEIGHTS, AIPolicy

CFG = BuildingConfig()


def random_traffic(rng):
    a, b = (rng.dirichlet([0.7, 0.7, 0.4])[:2] for _ in range(2))
    r = rng.uniform(1, 17, 2)
    return TrafficProfile([(0, r[0], *a), (1500, r[1], *b)])


def episodes(seeds):
    Ps, ns = [], []
    for s in seeds:
        P, n = H.passengers(CFG, random_traffic(np.random.default_rng(s)), s)
        if len(P):
            Ps.append(P)
            ns.append(n)
    return np.vstack(Ps), np.r_[0, np.cumsum([len(p) for p in Ps])], np.array(ns)


def ev(W, E, aware):
    return H.evaluate(np.atleast_2d(W), *E, *H.params(CFG), aware, AIPolicy.review_s)


def train(aware, gens, seed, val, val0, pool):
    es = cma.CMAEvolutionStrategy(np.zeros(N_WEIGHTS), 0.15, {"popsize": 32, "seed": seed + 1, "verbose": -9})
    best, bw, curve = 1.0, np.zeros(N_WEIGHTS), []
    for g in range(gens):
        E, base = pool[(g + 37 * seed) % len(pool)]
        W = np.array(es.ask())
        es.tell(list(W), list((ev(W, E, aware) / base).mean(1) + 1e-4 * (W ** 2).mean(1)))
        if (g + 1) % 20 == 0:
            v = float((ev(es.mean, val, aware) / val0).mean())
            curve.append([g + 1, v])
            if v < best:
                best, bw = v, es.mean.copy()
    return best, bw, curve


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nesil", type=int, default=600)
    ap.add_argument("--tekrar", type=int, default=3)
    a = ap.parse_args()
    MODEL_DIR.mkdir(exist_ok=True)
    zero = np.zeros(N_WEIGHTS)                    # sıfır ağırlık = kararını güncelleyen ETA
    pool = []
    for i in range(60):
        E = episodes(range(1_000_000 + 32 * i, 1_000_000 + 32 * (i + 1)))
        pool.append((E, ev(zero, E, False)[0]))
    val = episodes(range(900_000, 900_300))
    val0 = ev(zero, val, False)[0]
    for aware in (False, True):
        t0, res = time.time(), []
        name = "bilen" if aware else "bilmeyen"
        for s in range(a.tekrar):
            r = train(aware, a.nesil, s, val, val0, pool)
            res.append(r)
            print(f"[{name}] eğitim {s + 1}/{a.tekrar}: bekleme ETA'nın {100 * r[0]:.1f}%'i  ({time.time() - t0:.0f} s)", flush=True)
        b = min(res, key=lambda r: r[0])
        np.save(AIPolicy.path(aware), b[1])
        (MODEL_DIR / f"egitim_{name}.json").write_text(json.dumps(
            {"nesil": a.nesil, "dogrulama_orani": [r[0] for r in res], "egri": [r[2] for r in res]}), encoding="utf-8")


if __name__ == "__main__":
    main()
