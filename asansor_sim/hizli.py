"""simulator.py'nin numba ile derlenmiş hızlı kopyası (yalnızca yapay zekâ eğitimi için).

Kurallar birebir aynıdır; tests/test_simulator.py iki sürümün aynı yolcularda aynı bekleme
sürelerini verdiğini kontrol eder.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from .yapay_zeka import HIDDEN, N_FEAT, WINDOW

IDLE, MOVING, DOORS = 0, 1, 2


def passengers(cfg, traffic, seed):
    """Simulator ile aynı yolcuları üretir: (adım, kalkış, varış), toplam adım."""
    rng = np.random.default_rng(seed)
    t, k, out = float(traffic.t_start), 0, []
    while t < traffic.t_end - 1e-9:
        for o, d in traffic.sample(t, cfg.dt, rng, cfg.n_floors):
            out.append((k, o, d))
        t += cfg.dt
        k += 1
    return np.array(out, dtype=np.int64).reshape(-1, 3), k


@njit(cache=True)
def _beyond(T, f, d):
    if d > 0:
        for x in range(f + 1, len(T)):
            if T[x]:
                return True
    elif d < 0:
        for x in range(f - 1, -1, -1):
            if x < len(T) and T[x]:
                return True
    return False


@njit(cache=True)
def _targets(T, riders, asg, c):
    n = 0
    for f in range(len(T)):
        T[f] = riders[c, f] > 0 or asg[c, f, 0] or asg[c, f, 1]
        n += T[f]
    return n


@njit(cache=True)
def _nearest(T, f, skip):
    b, bd = -1, 10**9
    for x in range(len(T)):
        if T[x] and x != skip and abs(x - f) < bd:
            b, bd = x, abs(x - f)
    return b


@njit(cache=True)
def _eta(T, st, fl, di, prog, dwell, floor, d_call, ft, stop_time):
    """T bu fonksiyonda değiştirilir (kopya verin)."""
    F = len(T)
    if st == IDLE or di == 0:
        return (dwell if st == DOORS else 0.0) + abs(floor - fl) * ft
    if st == MOVING:
        pos, t = fl + di, ft - prog
    else:
        pos, t = fl, dwell
        T[fl] = False
    d = di
    for _ in range(4 * F):
        bey = (floor - pos) * d > 0 or _beyond(T, pos, d)
        if pos == floor and (d == d_call or not bey):
            return t
        if 0 <= pos < F and T[pos]:
            t += stop_time
            T[pos] = False
            bey = (floor - pos) * d > 0 or _beyond(T, pos, d)
        if not bey:
            d = -d
            continue
        pos += d
        t += ft
    return t


@njit(cache=True, nogil=True)
def simulate(P, n_steps, F, C, cap, ft, topen, tclose, tboard, dt, e0, e1, e2, w, aware, review):
    """Dönen: yolcu başına bekleme (binmeyenler için sona kadar), enerji (kJ)."""
    nP = len(P)
    fl, di, st = np.zeros(C, np.int64), np.zeros(C, np.int64), np.zeros(C, np.int64)
    prog, dwell, load = np.zeros(C), np.zeros(C), np.zeros(C, np.int64)
    for i in range(C):
        fl[i] = int(np.round(i * (F - 1) / C))
    riders = np.zeros((C, F), np.int64)
    asg = np.zeros((C, F, 2), np.bool_)
    hall = np.full((F, 2), -2)                   # -2 yok, -1 atanacak, >= 0 asansör
    seq, press = np.zeros((F, 2), np.int64), np.zeros((F, 2))
    head, tail, qn = np.full((F, 2), -1), np.full((F, 2), -1), np.zeros((F, 2), np.int64)
    nxt = np.full(nP, -1)
    tb = np.full(nP, -1.0)
    pressed = np.zeros(nP, np.bool_)
    T = np.zeros(F, np.bool_)
    X, eta = np.zeros((C, N_FEAT)), np.zeros(C)
    rec, old = np.zeros((2, 3)), 0
    ip, counter, energy, next_review = 0, 0, 0.0, 0.0
    stop_time = topen + tclose + 2 * tboard
    for k in range(n_steps):
        t = k * dt
        # ---- yolcular
        while ip < nP and P[ip, 0] == k:
            o, de = P[ip, 1], P[ip, 2]
            dd = 1 if de > o else -1
            j = 0 if dd > 0 else 1
            g = 1 if dd < 0 else (0 if o == 0 else 2)
            rec[1, g] += 1
            boarded = False
            for c in range(C):
                if st[c] == DOORS and fl[c] == o and di[c] == dd and load[c] < cap:
                    tb[ip] = t
                    load[c] += 1
                    riders[c, de] += 1
                    dwell[c] += tboard
                    boarded = True
                    break
            if not boarded:
                if tail[o, j] < 0:
                    head[o, j] = ip
                else:
                    nxt[tail[o, j]] = ip
                tail[o, j] = ip
                qn[o, j] += 1
                if hall[o, j] == -2:
                    hall[o, j] = -1
                    counter += 1
                    seq[o, j] = counter
                    press[o, j] = t
                    pressed[ip] = True
                    rec[0, g] += 1
            ip += 1
        while old < ip and P[old, 0] * dt < t - WINDOW:
            g = 1 if P[old, 2] < P[old, 1] else (0 if P[old, 1] == 0 else 2)
            rec[1, g] -= 1
            if pressed[old]:
                rec[0, g] -= 1
            old += 1
        # ---- kararlar
        if review > 0 and t >= next_review:
            next_review = t + review
            for f in range(F):
                for j in range(2):
                    if hall[f, j] >= 0:
                        asg[hall[f, j], f, j] = False
                        hall[f, j] = -1
        while True:
            bf, bj, bs = -1, -1, 1 << 60
            ncall, nwait = 0, 0
            for f in range(F):
                for j in range(2):
                    nwait += qn[f, j]
                    if hall[f, j] != -2:
                        ncall += 1
                        if hall[f, j] == -1 and seq[f, j] < bs:
                            bf, bj, bs = f, j, seq[f, j]
            if bf < 0:
                break
            dc = 1 if bj == 0 else -1
            nidle = 0
            for c in range(C):
                _targets(T, riders, asg, c)
                eta[c] = _eta(T, st[c], fl[c], di[c], prog[c], dwell[c], bf, dc, ft, stop_time)
                nidle += st[c] == IDLE
            m1, m2 = np.inf, np.inf
            for c in range(C):
                if eta[c] < m1:
                    m1, m2 = eta[c], m1
                elif eta[c] < m2:
                    m2 = eta[c]
            best, bestv = 0, -np.inf
            for c in range(C):
                x = X[c]
                other = m1 if eta[c] != m1 else (m2 if C > 1 else eta[c])
                nc, na, ppl = 0, 0, 0
                for f in range(F):
                    nc += riders[c, f] > 0
                    for j in range(2):
                        if asg[c, f, j]:
                            na += 1
                            ppl += qn[f, j]
                x[0] = eta[c] / 60
                x[1] = (eta[c] - other) / 60
                x[2] = load[c] / cap
                x[3] = nc / 10
                x[4] = na / 10
                x[5] = st[c] == IDLE
                x[6] = st[c] == MOVING
                x[7] = st[c] == DOORS
                x[8] = di[c] == dc
                x[9] = (bf - fl[c]) * di[c] > 0
                x[10] = abs(bf - fl[c]) / F
                x[11] = ppl / 10 if aware else 0.0
                x[12] = load[c] >= cap
                x[13] = bf / (F - 1)
                x[14] = dc
                x[15] = bf == 0
                x[16] = (t - press[bf, bj]) / 60
                x[17] = min(qn[bf, bj], 20) / 10 if aware else 0.0
                x[18] = ncall / 10
                x[19] = nwait / 20 if aware else 0.0
                r = rec[1] if aware else rec[0]
                x[20], x[21], x[22] = r[0] / 40, r[1] / 40, r[2] / 40
                x[23] = nidle / C
                v = -x[0] - x[12]
                for h in range(HIDDEN):
                    s = w[HIDDEN * N_FEAT + h]
                    for i in range(N_FEAT):
                        s += w[h * N_FEAT + i] * x[i]
                    v += np.tanh(s) * w[HIDDEN * (N_FEAT + 1) + h]
                if v > bestv:
                    best, bestv = c, v
            hall[bf, bj] = best
            asg[best, bf, bj] = True
        # ---- asansörler
        for c in range(C):
            do_stop, moved = False, True
            f = fl[c]
            if st[c] == DOORS:
                dwell[c] -= dt
                if dwell[c] <= 1e-9:
                    _targets(T, riders, asg, c)
                    near = _nearest(T, f, f)
                    if near < 0:
                        if asg[c, f, 0] or asg[c, f, 1]:
                            do_stop, moved = True, False
                        else:
                            st[c], di[c] = IDLE, 0
                    else:
                        if di[c] == 0 or not _beyond(T, f, di[c]):
                            di[c] = 1 if near > f else -1
                        st[c], prog[c] = MOVING, 0.0
            elif st[c] == MOVING:
                prog[c] += dt
                if prog[c] >= ft - 1e-9:
                    prog[c] = 0.0
                    fl[c] += di[c]
                    f = fl[c]
                    energy += e0 + e1 * abs(load[c] - 0.5 * cap) / cap
                    j = 0 if di[c] > 0 else 1
                    if _targets(T, riders, asg, c) == 0:
                        st[c], di[c] = IDLE, 0
                    elif riders[c, f] > 0 or asg[c, f, j]:
                        do_stop = True
                    elif not _beyond(T, f, di[c]):
                        if asg[c, f, 1 - j]:
                            do_stop = True
                        else:
                            di[c] = -di[c]
            else:
                if _targets(T, riders, asg, c) > 0:
                    if asg[c, f, 0] or asg[c, f, 1]:
                        do_stop, moved = True, False
                    else:
                        di[c] = 1 if _nearest(T, f, -1) > f else -1
                        st[c], prog[c] = MOVING, 0.0
            if do_stop:
                st[c] = DOORS
                if moved:
                    energy += e2
                n_out = riders[c, f]
                load[c] -= n_out
                riders[c, f] = 0
                _targets(T, riders, asg, c)
                d = di[c]
                if d != 0:
                    j = 0 if d > 0 else 1
                    if not asg[c, f, j] and asg[c, f, 1 - j] and not _beyond(T, f, d):
                        d = -d
                else:
                    d = 1 if asg[c, f, 0] else (-1 if asg[c, f, 1] else 0)
                di[c] = d
                nb = 0
                if d != 0:
                    j = 0 if d > 0 else 1
                    while head[f, j] >= 0 and load[c] < cap:
                        p = head[f, j]
                        head[f, j] = nxt[p]
                        if nxt[p] < 0:
                            tail[f, j] = -1
                        qn[f, j] -= 1
                        tb[p] = t + topen
                        load[c] += 1
                        riders[c, P[p, 2]] += 1
                        nb += 1
                    if head[f, j] < 0:
                        if hall[f, j] >= 0:
                            asg[hall[f, j], f, j] = False
                        hall[f, j] = -2
                    elif asg[c, f, j]:
                        asg[c, f, j] = False
                        hall[f, j] = -1
                dwell[c] = topen + tclose + tboard * (n_out + nb)
    wait = np.empty(nP)
    for p in range(nP):
        wait[p] = (tb[p] if tb[p] >= 0 else n_steps * dt) - P[p, 0] * dt
    return wait, energy


@njit(parallel=True, cache=True)
def evaluate(W, P, start, n_steps, F, C, cap, ft, to, tc, tbd, dt, e0, e1, e2, aware, review):
    """Her ağırlık vektörü x her bölüm için ortalama bekleme."""
    nw, ne = len(W), len(n_steps)
    out = np.empty(nw * ne)
    for i in prange(nw * ne):
        e = i % ne
        wt, _ = simulate(P[start[e]:start[e + 1]], n_steps[e], F, C, cap, ft, to, tc, tbd, dt, e0, e1, e2,
                         W[i // ne], aware, review)
        out[i] = wt.mean()
    return out.reshape(nw, ne)


def params(cfg):
    return (cfg.n_floors, cfg.n_cars, cfg.capacity, cfg.floor_time, cfg.door_open_time, cfg.door_close_time,
            cfg.board_time, cfg.dt, cfg.e_floor_base, cfg.e_floor_load, cfg.e_stop)
