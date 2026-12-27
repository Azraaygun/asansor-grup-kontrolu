"""S-Ring görsel arayüzünün sunucu tarafı: canlı simülasyon + arka planda optimizasyon."""
from __future__ import annotations

import threading
import time

import numpy as np

from .core import LIBRARY, PERCEPTRON
from .live import LiveSRing
from .model import CONFIGS
from .optimize import PAPER_HV, OptimizationCancelled, run_nsga2
from .strategies import library_tables, optimize_library
from .traffic import TYPES, gun

CYCLES = 20_000          # canlı simülasyon uzunluğu (çevrim) — gün senaryosunun tamamı
OPT_CYCLES = 10_000      # arayüzden başlatılan optimizasyonda simülasyon uzunluğu
SCENARIOS = {
    "Sabit p (makale)": None,
    "Gün – ani geçiş": gun("ani"),
    "Gün – kademeli geçiş": gun("kademeli"),
    "Gün – kademeli + gürültü": gun("kademeli", noise=0.3),
}
POLICIES = ["Hep dur (en yakın kabin)", "Rastgele perceptron", "NSGA-II cephesinden", "Politika kütüphanesi"]
SPEEDS = [0.5, 2, 10, 50, 250, 1000]          # çevrim / saniye


class SRingController:
    def __init__(self):
        self.lock = threading.Lock()
        self.config_name = "C3"
        self.scenario_name = "Gün – kademeli geçiş"
        self.policy_name = POLICIES[0]
        self.speed = 10.0
        self.running = False
        self.version = 0
        self.fronts = {}           # (konfig, senaryo) -> {"F", "X", "hv", "history", "seconds"}
        self.selected = {}         # (konfig, senaryo) -> cephe indeksi
        self.libraries = {}        # konfig -> {tip: RunResult}
        self.lib_q = 0.5
        self.job = None            # arka plan optimizasyonu
        self.message = ""
        self._reset_locked()
        threading.Thread(target=self._loop, daemon=True).start()

    # ------------------------------------------------------------------ yardımcılar
    @property
    def cfg(self):
        return CONFIGS[self.config_name]

    def _key(self):
        return (self.config_name, self.scenario_name)

    def _table(self, cycles, seed=1):
        sc = SCENARIOS[self.scenario_name]
        return None if sc is None else sc.table(self.cfg, cycles, seed=seed)

    def _policy(self):
        """Seçili politikanın (tür, ağırlık, kütüphane) üçlüsü; yoksa açıklayıcı mesaj."""
        n = self.cfg.n_nodes
        always = np.zeros(2 * n)
        always[n] = 1.0
        name = self.policy_name
        if name == POLICIES[1]:
            return PERCEPTRON, np.random.default_rng(7).uniform(-1, 1, 2 * n), None, ""
        if name == POLICIES[2]:
            fr = self.fronts.get(self._key())
            if fr is None or len(fr["X"]) == 0:
                return PERCEPTRON, always, None, "Önce bu bina ve senaryo için NSGA-II ile cephe bulun."
            i = min(self.selected.get(self._key(), len(fr["X"]) // 2), len(fr["X"]) - 1)
            return PERCEPTRON, fr["X"][i], None, ""
        if name == POLICIES[3]:
            lib = self.libraries.get(self.config_name)
            if lib is None:
                return PERCEPTRON, always, None, "Önce bu bina için politika kütüphanesini oluşturun."
            return LIBRARY, np.zeros(0), library_tables(lib, [self.lib_q])[0], ""
        return PERCEPTRON, always, None, ""

    def _reset_locked(self):
        kind, w, lib, msg = self._policy()
        self.message = msg
        self.sim = LiveSRing(self.cfg, CYCLES, traffic=self._table(CYCLES), weights=w, kind=kind,
                             lib_weights=lib, seed=11)
        self.history = []
        self._h_it, self._h_wait, self._h_stops = 0, 0.0, 0
        self._budget = 0.0
        self.hist_every = max(CYCLES // 400, 1)
        self.version += 1

    # ------------------------------------------------------------------ simülasyon döngüsü
    def _loop(self):
        last = time.perf_counter()
        while True:
            time.sleep(0.01)
            now = time.perf_counter()
            dt, last = now - last, now
            with self.lock:
                sim = self.sim
                if not self.running or sim.done:
                    if sim.done:
                        self.running = False
                    continue
                n = sim.n
                self._budget = min(self._budget + dt * self.speed * n, 200 * n * 50)
                todo = int(self._budget)
                while todo > 0 and not sim.done:
                    # geçmiş kaydı için pencere sınırında dur
                    next_mark = (self._h_it // (self.hist_every * n) + 1) * self.hist_every * n
                    chunk = min(todo, next_mark - sim.iteration)
                    sim.step(chunk)
                    todo -= chunk
                    self._budget -= chunk
                    if sim.iteration >= next_mark or sim.done:
                        self._record()

    def _record(self):
        sim = self.sim
        d_it = sim.iteration - self._h_it
        if d_it <= 0:
            return
        h1 = (sim.acc[0] - self._h_wait) / d_it / sim.n
        h2 = (sim.st[6] - self._h_stops) * sim.n / (self.cfg.n_elevators * d_it)
        self.history.append([round(sim.cycle, 1), round(float(h1), 4), round(float(h2), 4)])
        self._h_it, self._h_wait, self._h_stops = sim.iteration, float(sim.acc[0]), int(sim.st[6])

    # ------------------------------------------------------------------ optimizasyon (arka plan)
    def _start_job(self, kind):
        if self.job and self.job["running"]:
            return
        key, cfg = self._key(), self.cfg
        job = {"kind": kind, "key": key, "config": self.config_name, "running": True, "cancel": False,
               "progress": 0.0, "evals": 0, "budget": cfg.eval_budget * (4 if kind == "library" else 1),
               "hv": 0.0, "F": [], "msg": "", "started": time.time()}
        self.job = job
        table = self._table(OPT_CYCLES, seed=3)

        def nsga_cb(arc):
            if job["cancel"]:
                raise OptimizationCancelled()
            with self.lock:
                job["evals"] = arc.n_evals
                job["progress"] = min(arc.n_evals / job["budget"], 1.0)
                job["hv"] = arc.history[-1][1] if arc.history else 0.0
                job["F"] = arc.front_F.round(5).tolist()

        def lib_cb(tkind, arc):
            if job["cancel"]:
                raise OptimizationCancelled()
            with self.lock:
                i = TYPES.index(tkind)
                job["evals"] = i * cfg.eval_budget + arc.n_evals
                job["progress"] = min(job["evals"] / job["budget"], 1.0)
                job["msg"] = f"{tkind} trafiği için cephe aranıyor ({i + 1}/4)"
                job["F"] = arc.front_F.round(5).tolist()

        def work():
            try:
                if kind == "nsga2":
                    r = run_nsga2(cfg, seed=0, cycles=OPT_CYCLES, traffic=table, on_progress=nsga_cb)
                    o = np.argsort(r.front_F[:, 0])
                    with self.lock:
                        self.fronts[key] = {"F": r.front_F[o], "X": r.front_X[o], "hv": r.hv,
                                            "seconds": r.seconds}
                        self.selected[key] = len(o) // 2
                        job["msg"] = f"Bitti: {len(o)} çözüm, HV = {r.hv:.3f} ({r.seconds:.0f} s)"
                        if self._key() == key and self.policy_name == POLICIES[2]:
                            self._reset_locked()
                else:
                    lib, secs = optimize_library(cfg, OPT_CYCLES, seed=0, on_progress=lib_cb)
                    with self.lock:
                        self.libraries[job["config"]] = lib
                        job["msg"] = f"Bitti: 4 trafik tipi için cephe hazır ({secs:.0f} s)"
                        if self.config_name == job["config"] and self.policy_name == POLICIES[3]:
                            self._reset_locked()
            except OptimizationCancelled:
                with self.lock:
                    job["msg"] = "İptal edildi"
            except Exception as e:            # arayüzde göster
                with self.lock:
                    job["msg"] = f"Hata: {e}"
            finally:
                with self.lock:
                    job["running"] = False
                    job["progress"] = 1.0 if not job["cancel"] else job["progress"]

        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------------ API
    def control(self, data: dict):
        with self.lock:
            changed = False
            if data.get("config") in CONFIGS and data["config"] != self.config_name:
                self.config_name = data["config"]
                changed = True
            if data.get("scenario") in SCENARIOS and data["scenario"] != self.scenario_name:
                self.scenario_name = data["scenario"]
                changed = True
            if data.get("policy") in POLICIES:
                self.policy_name = data["policy"]
                changed = True
            if "select" in data:
                fr = self.fronts.get(self._key())
                if fr is not None:
                    self.selected[self._key()] = int(np.clip(int(data["select"]), 0, len(fr["X"]) - 1))
                    self.policy_name = POLICIES[2]
                    changed = True
            if "lib_q" in data:
                self.lib_q = float(np.clip(float(data["lib_q"]), 0.0, 1.0))
                changed = self.policy_name == POLICIES[3] or changed
            if "speed" in data:
                self.speed = float(np.clip(float(data["speed"]), 0.1, 5000))
            if changed:
                self._reset_locked()
            act = data.get("action")
            if act == "toggle":
                if self.sim.done:
                    self._reset_locked()
                self.running = not self.running
            elif act == "reset":
                self._reset_locked()
                self.running = False
            elif act in ("nsga2", "library"):
                self._start_job(act)
            elif act == "cancel" and self.job:
                self.job["cancel"] = True

    def info(self) -> dict:
        with self.lock:
            cfg = self.cfg
            sc = SCENARIOS[self.scenario_name]
            segs = [[0, CYCLES, "sabit"]] if sc is None else [list(b) for b in sc.boundaries(CYCLES)]
            return {
                "version": self.version, "config": self.config_name, "scenario": self.scenario_name,
                "floors": cfg.n_floors, "cars": cfg.n_elevators, "p": cfg.p, "nodes": cfg.n_nodes,
                "cycles": CYCLES, "segments": segs, "types": list(TYPES),
                "configs": {k: [c.n_floors, c.n_elevators, c.p] for k, c in CONFIGS.items()},
                "scenarios": list(SCENARIOS), "policies": POLICIES, "speeds": SPEEDS,
                "budget": cfg.eval_budget, "opt_cycles": OPT_CYCLES,
            }

    def state(self, ev_from: int = 0, h_from: int = 0) -> dict:
        with self.lock:
            sim, cfg = self.sim, self.cfg
            nodes = sim.nodes
            cars = [[int(sim.car_ids[k]), k, nodes[k][0], nodes[k][1]]
                    for k in range(sim.n) if sim.car_ids[k] >= 0]
            cust = [[k, nodes[k][0], nodes[k][1], int(sim.skips[k]),
                     round((sim.iteration - int(sim.wait_age[k])) / sim.n, 1)]
                    for k in range(sim.n) if sim.cust[k] == 1.0]
            evs, ev_total = sim.events_since(ev_from)
            events = [[round(it / sim.n, 1), car, nodes[node][0], nodes[node][1], kind, sk]
                      for it, node, car, kind, sk in evs]
            fr = self.fronts.get(self._key())
            job = None
            if self.job:
                j = self.job
                job = {k: j[k] for k in ("kind", "running", "progress", "evals", "budget", "hv", "msg")}
                job["config"], job["scenario"] = j["key"]
                job["F"] = j["F"] if j["running"] else []
                job["elapsed"] = round(time.time() - j["started"], 1)
            status = "Bitti" if sim.done else ("Çalışıyor" if self.running else "Durdu")
            ph = PAPER_HV.get(self.config_name, {}).get("NSGA-II") if SCENARIOS[self.scenario_name] is None else None
            return {
                "version": self.version, "status": status, "running": self.running, "speed": self.speed,
                "config": self.config_name, "scenario": self.scenario_name, "policy": self.policy_name,
                "message": self.message, "cycle": round(sim.cycle, 1), "progress": sim.cycle / CYCLES,
                "type": TYPES[sim.current_type()] if SCENARIOS[self.scenario_name] is not None else "sabit",
                "cars": cars, "customers": cust, "metrics": sim.metrics(),
                "events": events, "ev_total": ev_total,
                "history": self.history[h_from:], "h_from": h_from,
                "front": None if fr is None else {"F": fr["F"].round(5).tolist(), "hv": fr["hv"],
                                                  "selected": self.selected.get(self._key(), 0)},
                "paper_hv": None if ph is None else ph[0],
                "library_ready": self.config_name in self.libraries, "lib_q": self.lib_q,
                "job": job,
            }
