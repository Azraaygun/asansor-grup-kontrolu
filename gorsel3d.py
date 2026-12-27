"""3D görsel arayüz: simülasyonu tarayıcıda, Gazebo tarzı bir sahnede izle.

Çalıştırma:   python gorsel3d.py
              python gorsel3d.py --katlar 20 --asansor 6
              python gorsel3d.py --sring          # doğrudan S-Ring sekmesi (raporun çekirdeği)

Python tarafında simülasyon gerçek zamanlı (ya da hızlandırılmış) çalışır,
tarayıcı her ~80 ms'de durumu alıp 3D sahneyi çizer. Ek kütüphane gerekmez;
Three.js dosyaları paketin içinde (internet olmadan da çalışır).
Kapatmak için terminalde Ctrl+C.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import subprocess
import sys
import threading
import time
from collections import deque
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from asansor_sim import (BuildingConfig, ETALobbyParkPolicy, ETAPolicy, ETAReviewPolicy, NearestCarPolicy, RandomPolicy,
                         Simulator, TrafficProfile)
from asansor_sim.simulator import MOVING
from asansor_sim.yapay_zeka import AIPolicy
from asansor_sim.sring.ui_controller import SRingController

WEB_DIR = Path(__file__).resolve().parent / "asansor_sim" / "web"

POLICIES = {
    "Rastgele": lambda: RandomPolicy(seed=0),
    "En yakın asansör": NearestCarPolicy,
    "ETA": ETAPolicy,
    "ETA + lobiye park": ETALobbyParkPolicy,
    "ETA, kararı güncelleyen": ETAReviewPolicy,
}
for _aware, _name in ((False, "Yapay zekâ, sayıyı bilmeyen"), (True, "Yapay zekâ, sayıyı bilen")):
    if AIPolicy.path(_aware).is_file():
        POLICIES[_name] = lambda aw=_aware: AIPolicy(aw)
SCENARIOS = {
    "Ofis günü (dinamik)": TrafficProfile.office_day,
    "Sabah (up-peak)": lambda: TrafficProfile.constant("up_peak", 12),
    "Akşam (down-peak)": lambda: TrafficProfile.constant("down_peak", 12),
    "Öğle (karışık)": lambda: TrafficProfile.constant("mixed", 12),
    "Gün ortası": lambda: TrafficProfile.constant("interfloor", 8),
    "Gece": lambda: TrafficProfile.constant("night", 1),
}
SPEEDS = [1, 5, 20, 60, 200, 600]


class LoggedPolicy:
    """Politikayı sarar ve verdiği her kararı (saat, kat, yön, asansör) kaydeder."""

    def __init__(self, policy, log: deque):
        self.policy, self.log = policy, log
        self.name = getattr(policy, "name", "politika")
        self.park_floor = getattr(policy, "park_floor", None)
        self.review_s = getattr(policy, "review_s", None)
        self.last = {}                 # çağrı -> son yazılan asansör (aynı karar tekrar yazılmasın)

    def choose(self, sim, call):
        car = int(self.policy.choose(sim, call))
        key = (call, sim.call_time.get(call))
        if self.last.get(call) != (key, car):
            self.last[call] = (key, car)
            self.log.append([clock(sim.t), call[0], call[1], car])
        return car


def clock(t: float) -> str:
    t = int(t) % 86400
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


class SimController:
    """Simülasyonu arka planda çalıştırır; tüm erişim kilit (lock) ile korunur."""

    def __init__(self, cfg: BuildingConfig, seed: int = 1):
        self.cfg, self.seed = cfg, seed
        self.lock = threading.Lock()
        self.policy_name = "ETA"
        self.scenario_name = "Ofis günü (dinamik)"
        self.speed = 20
        self.running = False
        self.version = 0
        self._reset_locked()
        threading.Thread(target=self._loop, daemon=True).start()

    # ------------------------------------------------------------------ kurulum
    def _reset_locked(self):
        self.sim = Simulator(self.cfg, SCENARIOS[self.scenario_name](), seed=self.seed)
        self.decisions = deque(maxlen=8)
        self.policy = LoggedPolicy(POLICIES[self.policy_name](), self.decisions)
        self.history = []                     # [saat, ortalama bekleyen kişi]
        self._h_t, self._h_cum = self.sim.t, 0.0
        self._budget = 0.0
        self.version += 1                     # tarayıcı sahneyi/grafikleri sıfırlasın

    def _loop(self):
        last = time.perf_counter()
        while True:
            time.sleep(0.01)
            now = time.perf_counter()
            real_dt, last = now - last, now
            with self.lock:
                sim = self.sim
                if not self.running or sim.done:
                    if sim.done:
                        self.running = False
                    continue
                self._budget = min(self._budget + real_dt * self.speed, 600.0)
                while self._budget >= self.cfg.dt and not sim.done:
                    sim.step(self.policy)
                    self._budget -= self.cfg.dt
                    if sim.t - self._h_t >= 30:
                        avg = (sim.cum_wait - self._h_cum) / (sim.t - self._h_t)
                        self.history.append([round(sim.t / 3600, 4), round(avg, 2)])
                        self._h_t, self._h_cum = sim.t, sim.cum_wait

    # ------------------------------------------------------------------ API
    def control(self, data: dict):
        with self.lock:
            if "policy" in data and data["policy"] in POLICIES:
                self.policy_name = data["policy"]
                self._reset_locked()
            if "scenario" in data and data["scenario"] in SCENARIOS:
                self.scenario_name = data["scenario"]
                self._reset_locked()
            if "speed" in data:
                self.speed = max(0.1, min(float(data["speed"]), 2000.0))
            action = data.get("action")
            if action == "toggle":
                if self.sim.done:
                    self._reset_locked()
                self.running = not self.running
            elif action == "reset":
                self._reset_locked()
                self.running = False

    def info(self) -> dict:
        with self.lock:
            prof, cfg = self.sim.traffic, self.cfg
            n = 240
            ts = [prof.t_start + (prof.t_end - prof.t_start) * i / (n - 1) for i in range(n)]
            return {
                "version": self.version,
                "floors": cfg.n_floors, "cars": cfg.n_cars, "capacity": cfg.capacity,
                "policies": list(POLICIES), "scenarios": list(SCENARIOS), "speeds": SPEEDS,
                "policy": self.policy_name, "scenario": self.scenario_name,
                "t_start": prof.t_start / 3600, "t_end": self.sim.t_end / 3600,
                "traffic": [[round(t / 3600, 4), round(prof.params(min(t, prof.t_end - 1e-6))[0], 2)]
                            for t in ts],
            }

    def state(self, hist_from: int = 0) -> dict:
        with self.lock:
            sim, cfg = self.sim, self.cfg
            cars = []
            for c in sim.cars:
                pos = c.floor + (c.dir * c.progress / cfg.floor_time if c.state == MOVING else 0.0)
                cars.append({
                    "pos": round(pos, 4), "state": c.state, "dir": c.dir, "load": c.load,
                    "door": round(c.door_open_fraction(cfg.door_open_time, cfg.door_close_time), 3),
                    "calls": sorted(c.car_calls),
                })
            waiting = [[len(sim.waiting[(f, 1)]), len(sim.waiting[(f, -1)])]
                       for f in range(cfg.n_floors)]
            hall = [[f, d, -1 if car is None else car] for (f, d), car in sim.hall_calls.items()]
            m = sim.metrics()
            delivered = sum(p.t_alight is not None for p in sim.passengers)
            status = "Bitti" if sim.done else ("Çalışıyor" if self.running else "Durdu")
            return {
                "version": self.version, "t": sim.t, "clock": clock(sim.t), "status": status,
                "running": self.running, "speed": self.speed,
                "policy": self.policy_name, "scenario": self.scenario_name,
                "progress": (sim.t - sim.traffic.t_start) / max(sim.t_end - sim.traffic.t_start, 1),
                "cars": cars, "waiting": waiting, "hall": hall,
                "decisions": list(self.decisions)[::-1],
                "metrics": {
                    "avg_wait": round(m.get("avg_wait_s", 0.0), 1),
                    "max_wait": round(m.get("max_wait_s", 0.0), 0),
                    "long_wait_pct": round(m.get("long_wait_pct", 0.0), 1),
                    "arrived": m.get("n_passengers", 0),
                    "delivered": delivered,
                    "waiting_now": sim.n_waiting(),
                    "riding": sum(c.load for c in sim.cars),
                    "energy_kwh": round(sum(c.energy_kj for c in sim.cars) / 3600, 2),
                    "stops": sum(c.stops for c in sim.cars),
                    "rate": round(sim.traffic.params(sim.t)[0], 1),
                },
                "hist_from": hist_from,
                "history": self.history[hist_from:] if hist_from <= len(self.history) else self.history,
            }


RESULTS = Path(__file__).resolve().parent / "results"
VERI = RESULTS / "veri"


class Collector:
    """Veri toplama betiğini (veri_topla.py) arayüzden başlatır, ilerlemesini izler."""

    def __init__(self):
        self.proc = None
        self.stopped = False

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def control(self, data: dict):
        act = data.get("action")
        if act == "start" and not self.running():
            n = max(2, min(int(data.get("tekrar", 31)), 200))
            VERI.mkdir(parents=True, exist_ok=True)
            (VERI / "ilerleme.json").unlink(missing_ok=True)
            self.stopped = False
            log = open(VERI / "log.txt", "w", encoding="utf-8")
            self.proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve().parent / "veri_topla.py"),
                                          "--tekrar", str(n)], stdout=log, stderr=subprocess.STDOUT,
                                         cwd=Path(__file__).resolve().parent)
        elif act == "stop" and self.running():
            self.stopped = True
            (VERI / "dur").touch()          # betik bunu görünce temiz şekilde durur

    def state(self) -> dict:
        def load(name):
            try:
                return json.loads((VERI / name).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
        code = None if self.proc is None else self.proc.poll()
        err = ""
        if code not in (None, 0) and not self.stopped:
            err = (VERI / "log.txt").read_text(encoding="utf-8")[-600:]
        md = {}
        for name, title in (("h1", "H1: makalenin yeniden üretimi (C1–C3)"), ("h1_c4_c6", "H1: C4–C6 (tek koşu)"),
                            ("h2", "H2: dinamik trafik"), ("h3_h4", "H3 + H4: tanıma ve uyum stratejileri")):
            f = RESULTS / name / "ozet.md"
            if f.is_file():
                md[title] = f.read_text(encoding="utf-8")
        for f in sorted((RESULTS / "rl").glob("ozet_*.md")):
            md[f"DQN: {f.stem[5:]}"] = f.read_text(encoding="utf-8")
        return {"running": self.running(), "error": err, "progress": load("ilerleme.json"),
                "data": load("ozet.json"), "sring": md, "folder": str(VERI)}


def make_handler(ctrl: SimController, sring: SRingController, coll: Collector):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):   # terminali kirletmesin
            pass

        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj):
            self._send(200, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/api/state":
                h = int(parse_qs(url.query).get("h", ["0"])[0])
                return self._json(ctrl.state(h))
            if url.path == "/api/info":
                return self._json(ctrl.info())
            if url.path == "/api/sonuclar":
                return self._json(coll.state())
            if url.path == "/veriler.xlsx" and (VERI / "veriler.xlsx").is_file():
                return self._send(200, (VERI / "veriler.xlsx").read_bytes(),
                                  "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            if url.path == "/api/sring/state":
                q = parse_qs(url.query)
                return self._json(sring.state(int(q.get("ev", ["0"])[0]), int(q.get("h", ["0"])[0])))
            if url.path == "/api/sring/info":
                return self._json(sring.info())
            rel = "index.html" if url.path in ("/", "") else url.path.lstrip("/")
            path = (WEB_DIR / rel).resolve()
            if WEB_DIR not in path.parents and path != WEB_DIR or not path.is_file():
                return self._send(404, b"bulunamadi", "text/plain")
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if path.suffix == ".js":
                ctype = "text/javascript"
            self._send(200, path.read_bytes(), ctype + ("; charset=utf-8" if ctype.startswith("text") else ""))

        def do_POST(self):
            path = urlparse(self.path).path
            targets = {"/api/control": ctrl, "/api/sring/control": sring, "/api/sonuclar": coll}
            if path not in targets:
                return self._send(404, b"", "text/plain")
            n = int(self.headers.get("Content-Length", 0))
            try:
                data = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._send(400, b"gecersiz json", "text/plain")
            targets[path].control(data)
            self._json({"ok": True})

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Asansör simülasyonu 3D arayüz")
    ap.add_argument("--katlar", type=int, default=12)
    ap.add_argument("--asansor", type=int, default=4)
    ap.add_argument("--kapasite", type=int, default=13)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--tarayici-acma", action="store_true", help="tarayıcıyı otomatik açma")
    ap.add_argument("--sring", action="store_true", help="doğrudan S-Ring sayfasını aç")
    a = ap.parse_args()

    if a.asansor > 8:
        ap.error("En fazla 8 asansör destekleniyor (renk ayrımı için)")
    cfg = BuildingConfig(n_floors=a.katlar, n_cars=a.asansor, capacity=a.kapasite)
    ctrl = SimController(cfg, seed=a.seed)
    sring = SRingController()
    coll = Collector()

    server, port = None, a.port
    for port in range(a.port, a.port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(ctrl, sring, coll))
            break
        except OSError:
            continue
    if server is None:
        raise SystemExit("Boş port bulunamadı")
    url = f"http://127.0.0.1:{port}/"
    print(f"3D simülasyon açık: {url}")
    print(f"Sonuçlar / veri toplama: {url}sonuclar.html")
    print(f"S-Ring (raporun çekirdeği): {url}sring.html")
    print("Kapatmak için Ctrl+C")
    if not a.tarayici_acma:
        threading.Timer(0.6, lambda: webbrowser.open(url + ("sring.html" if a.sring else ""))).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nKapatıldı.")


if __name__ == "__main__":
    main()
