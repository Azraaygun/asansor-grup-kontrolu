"""S-Ring modeli — Vodopija vd. (2022) C++ kodunun (egccmop/src/s_ring.cpp) birebir Python/numba aktarımı.

Model (Markon vd.):
- n katlı bina, Nn = 2n - 2 düğüm (node). Düğüm k < n-1: kat k, YUKARI yön;
  düğüm k >= n-1: kat 2n-2-k, AŞAĞI yön. Asansörler halka üzerinde k -> k+1 yönünde ilerler.
- Her düğümde yalnızca iki bit tutulur: yolcu var/yok, asansör var/yok.
- Her adımda boş bir düğüme p olasılıkla yeni yolcu gelir.
- Asansör yolcu olan bir düğüme gelince politika "dur" (yolcuyu al) ya da "geç" der.
  Önündeki düğümde başka asansör varsa geçemez, durmak zorundadır.

Amaçlar (ikisi de en aza indirilir) ve kısıt, makaledeki gibi:
  f1 = (yolcu bekleyen düğüm oranı)^1.5
  f2 = (asansör durma oranı)^1.5
  c  = bir yolcunun en fazla atlanma sayısı, c <= 4 olmalı

Orijinal koda göre eklenenler (orijinal davranış değişmeden):
- Düğüm ve zamana bağlı yolcu geliş olasılığı p_i(t) (dinamik trafik, H2)
- Perceptron dışında politika türleri: MLP (trafiğe duyarlı tek politika) ve
  politika kütüphanesi (trafik tipine göre perceptron seçimi) (H4)
- Zaman pencereli kayıt: bekleme, duruş ve düğüm başına yolcu gelişi (H2 toparlanma süresi, H3 veri seti)
- Kısıt ihlal oranı: 4'ten fazla atlanan yolcuların oranı
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

# politika türleri
PERCEPTRON, MLP, LIBRARY = 0, 1, 2
# MLP girdisine eklenen trafik bilgisi
FEAT_NONE, FEAT_OBSERVED, FEAT_ORACLE = 0, 1, 2
N_OBS_FEATS = 3          # gözlenen: lobi-yukarı, aşağı düğümler, diğer yukarı düğümler (yolcu geliş hızı)
MAX_SKIPS = 4            # makaledeki atlama sınırı (M = 4)
LCG_MAX = 2147483647.0   # test modu için RAND_MAX


@njit(cache=True)
def _lcg_next(state):
    # Test için deterministik üreteç (C++ tarafında aynısı kullanılır)
    return (state * 1103515245 + 12345) % 2147483648


@njit(cache=True)
def _decide(kind, weights, n_hidden, lib_weights, typ, elevators, customers, state, n, feats, n_feats):
    """Politika kararı: > 0 ise dur (yolcuyu al)."""
    if kind == PERCEPTRON or kind == LIBRARY:
        x = 0.0
        y = 0.0
        if kind == PERCEPTRON:
            for i in range(n):
                j = (state + i) % n
                x += weights[i] * elevators[j]
                y += weights[i + n] * customers[j]
        else:
            for i in range(n):
                j = (state + i) % n
                x += lib_weights[typ, i] * elevators[j]
                y += lib_weights[typ, i + n] * customers[j]
        return x + y
    # MLP: girdi = [kaydırılmış asansörler (n), kaydırılmış yolcular (n), trafik özellikleri]
    d = 2 * n + n_feats
    off_b1 = n_hidden * d
    off_w2 = off_b1 + n_hidden
    off_b2 = off_w2 + n_hidden
    out = weights[off_b2]
    for h in range(n_hidden):
        s = weights[off_b1 + h]
        row = h * d
        for i in range(n):
            j = (state + i) % n
            s += weights[row + i] * elevators[j] + weights[row + n + i] * customers[j]
        for k in range(n_feats):
            s += weights[row + 2 * n + k] * feats[k]
        out += weights[off_w2 + h] * np.tanh(s)
    return out


@njit(cache=True, nogil=True)
def _simulate(weights, kind, n_hidden, feat_mode, lib_weights, type_seq,
              n_elev, prob_table, block, n_cycles, alpha, beta,
              seed, rng_mode, rec_win, n_types):
    n = prob_table.shape[1]                 # düğüm sayısı Nn
    n_floors = (n + 2) // 2
    n_iter = n_cycles * n
    state = 0
    next_state = 1
    total_stops = 0
    r = n                                   # yolcusuz düğüm sayısı
    x = 0                                   # sum r (bekleme ölçüsü)

    skips = np.zeros(n)
    max_skips = np.zeros(n)
    elevators = np.zeros(n)
    customers = np.zeros(n)
    for i in range(n_elev):
        elevators[i] = 1.0

    # kayıt
    n_win = (n_cycles + rec_win - 1) // rec_win
    rec_wait = np.zeros(n_win)
    rec_stops = np.zeros(n_win)
    rec_arr = np.zeros((n_win, n))
    n_served = 0
    n_violations = 0

    # trafik özellikleri (MLP)
    n_feats = 0
    if feat_mode == FEAT_OBSERVED:
        n_feats = N_OBS_FEATS
    elif feat_mode == FEAT_ORACLE:
        n_feats = n_types
    feats = np.zeros(max(n_feats, 1))
    cyc_arr = np.zeros(N_OBS_FEATS)
    ema_a = 2.0 / (50.0 + 1.0)              # ~50 çevrimlik üstel ortalama
    n_up_other = max(n_floors - 2, 1)
    n_down = n_floors - 1

    if rng_mode == 0:
        np.random.seed(seed)
    lcg = seed

    n_blocks = prob_table.shape[0]
    for it in range(n_iter):
        cyc = it // n
        b = cyc // block
        if b >= n_blocks:
            b = n_blocks - 1
        typ = type_seq[b] if type_seq.shape[0] > 0 else 0

        # her çevrim başında trafik özelliklerini güncelle
        if it % n == 0:
            if feat_mode == FEAT_OBSERVED and it > 0:
                feats[0] = (1 - ema_a) * feats[0] + ema_a * cyc_arr[0] * 10.0
                feats[1] = (1 - ema_a) * feats[1] + ema_a * cyc_arr[1] / n_down * 10.0
                feats[2] = (1 - ema_a) * feats[2] + ema_a * cyc_arr[2] / n_up_other * 10.0
                cyc_arr[:] = 0.0
            elif feat_mode == FEAT_ORACLE:
                for k in range(n_types):
                    feats[k] = 1.0 if k == typ else 0.0

        # yeni yolcu
        if customers[state] == 0.0:
            p = prob_table[b, state]
            if rng_mode == 0:
                arrive = np.random.random() < p
            else:
                lcg = _lcg_next(lcg)
                arrive = lcg < p * LCG_MAX
            if arrive:
                customers[state] = 1.0
                r -= 1
                rec_arr[cyc // rec_win, state] += 1.0
                if state == 0:
                    cyc_arr[0] += 1.0
                elif state >= n_floors - 1:
                    cyc_arr[1] += 1.0
                else:
                    cyc_arr[2] += 1.0

        if elevators[state] == 1.0:
            served = False
            if elevators[next_state] == 1.0:
                total_stops += 1
                rec_stops[cyc // rec_win] += 1.0
                if customers[state] == 1.0:
                    served = True
            else:
                if customers[state] == 1.0:
                    if _decide(kind, weights, n_hidden, lib_weights, typ, elevators, customers,
                               state, n, feats, n_feats) > 0.0:
                        total_stops += 1
                        rec_stops[cyc // rec_win] += 1.0
                        served = True
                    else:
                        skips[state] += 1.0
                        elevators[state] = 0.0
                        elevators[next_state] = 1.0
                else:
                    elevators[state] = 0.0
                    elevators[next_state] = 1.0
            if served:
                if skips[state] > max_skips[state]:
                    max_skips[state] = skips[state]
                n_served += 1
                if skips[state] > MAX_SKIPS:
                    n_violations += 1
                skips[state] = 0.0
                customers[state] = 0.0
                r += 1

        x += r
        rec_wait[cyc // rec_win] += n - r
        next_state = state
        state = (state + n - 1) % n

    s = 0.0
    for i in range(n):
        if skips[i] > max_skips[i]:
            max_skips[i] = skips[i]
        if max_skips[i] > s:
            s = max_skips[i]
        if customers[i] == 1.0 and skips[i] > MAX_SKIPS:   # hâlâ bekleyen ve sınırı aşmış
            n_violations += 1

    h1 = (n - x / n_iter) / n
    h2 = total_stops * n / (n_elev * n_iter)
    out = np.empty(6)
    out[0] = h1 ** alpha
    out[1] = h2 ** beta
    out[2] = s
    out[3] = n_violations / max(n_served, 1)
    out[4] = h1
    out[5] = h2
    # pencere ortalamaları: bekleyen düğüm oranı ve çevrim başına duruş oranı
    for w in range(n_win):
        cycles_in = min(rec_win, n_cycles - w * rec_win)
        rec_wait[w] = rec_wait[w] / (cycles_in * n * n)
        rec_stops[w] = rec_stops[w] / (cycles_in * n_elev)
    return out, rec_wait, rec_stops, rec_arr


@njit(cache=True, parallel=True, nogil=True)
def _evaluate_batch(W, kind, n_hidden, feat_mode, lib_weights, type_seq,
                    n_elev, prob_table, block, n_cycles, alpha, beta, seeds, n_types):
    """Popülasyonu paralel değerlendirir (tüm işlemci çekirdeklerini kullanır)."""
    out = np.empty((W.shape[0], 6))
    for k in prange(W.shape[0]):
        o, _, _, _ = _simulate(W[k], kind, n_hidden, feat_mode, lib_weights, type_seq,
                               n_elev, prob_table, block, n_cycles, alpha, beta,
                               seeds[k], 0, n_cycles, n_types)
        out[k] = o
    return out
