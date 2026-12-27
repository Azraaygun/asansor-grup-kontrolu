"""Asansör grubu simülatörü (zaman adımlı, gerçek saniye).

S-Ring'den farkları:
- Yolcuların bir başlangıç ve hedef katı var, katlarda kuyruk oluşuyor.
- Kabin kapasitesi, kapı süreleri ve kişi başı biniş süresi var.
- Asansörler iki yönde gidip gelebiliyor, iş yoksa boşta bekliyor.
- Kat çağrısına (hall call) "hangi asansör gidecek" kararını bir politika veriyor.
- Bekleme ve yolculuk süresi saniye cinsinden, enerji mesafe ve yüke göre ölçülüyor.
- Tüm rastgelelik seed ile kontrol ediliyor (deneyler tekrarlanabilir).

Asansör hareketi "toplayıcı kontrol" (directional collective) kuralına uyar:
gittiği yönde hedef kaldıkça devam eder, kalmayınca yön değiştirir.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .config import BuildingConfig

UP, DOWN, NONE = 1, -1, 0
IDLE, MOVING, DOORS = "IDLE", "MOVING", "DOORS"


@dataclass
class Passenger:
    pid: int
    origin: int
    dest: int
    t_arrive: float
    t_board: Optional[float] = None
    t_alight: Optional[float] = None
    car: Optional[int] = None

    @property
    def direction(self) -> int:
        return UP if self.dest > self.origin else DOWN


@dataclass
class Car:
    cid: int
    floor: int
    dir: int = NONE
    state: str = IDLE
    progress: float = 0.0          # bir sonraki kata doğru geçen süre (s)
    dwell: float = 0.0             # kapı açıkken kalan süre (s)
    dwell_total: float = 0.0       # bu duraktaki toplam kapı süresi (animasyon için)
    riders: list = field(default_factory=list)
    car_calls: set = field(default_factory=set)   # kabin içi hedef katlar
    assigned: set = field(default_factory=set)    # atanmış kat çağrıları {(kat, yön)}
    floors_travelled: int = 0
    stops: int = 0
    energy_kj: float = 0.0

    @property
    def load(self) -> int:
        return len(self.riders)

    def target_floors(self) -> set:
        return set(self.car_calls) | {f for f, _ in self.assigned}

    def door_open_fraction(self, door_open_time: float, door_close_time: float) -> float:
        """Kapının ne kadar açık olduğu (0 = kapalı, 1 = tam açık), animasyon için."""
        if self.state != DOORS:
            return 0.0
        elapsed = self.dwell_total - self.dwell
        opening = min(elapsed / door_open_time, 1.0) if door_open_time > 0 else 1.0
        closing = min(self.dwell / door_close_time, 1.0) if door_close_time > 0 else 1.0
        return max(0.0, min(opening, closing))

    def has_target_beyond(self, floor: int, direction: int, extra=()) -> bool:
        if direction == NONE:
            return False
        floors = self.target_floors() | set(extra)
        return any((f - floor) * direction > 0 for f in floors)


class Simulator:
    def __init__(self, cfg: BuildingConfig, traffic, seed: int = 0,
                 t_end: Optional[float] = None, record_timeline: bool = False):
        self.cfg = cfg
        self.traffic = traffic
        self.rng = np.random.default_rng(seed)
        self.t = float(traffic.t_start)
        self.t_end = float(t_end if t_end is not None else traffic.t_end)

        # Asansörleri binaya eşit aralıklarla yerleştir
        F = cfg.n_floors
        self.cars = [Car(cid=i, floor=int(round(i * (F - 1) / max(cfg.n_cars, 1))))
                     for i in range(cfg.n_cars)]

        self.waiting = {(f, d): deque() for f in range(F) for d in (UP, DOWN)}
        self.hall_calls: dict = {}       # (kat, yön) -> asansör id ya da None (atanmayı bekliyor)
        self.passengers: list = []
        self.cum_wait = 0.0              # toplam bekleme (kişi·saniye), RL ödülü için
        self.record_timeline = record_timeline
        self.timeline: list = []
        self._next_pid = 0
        self.call_log: list = []        # düğmeye basılan anlar (t, kat, yön); kişi sayısı içermez
        self.call_time: dict = {}       # bekleyen çağrının ilk basıldığı an
        self._next_review = self.t
        self.park_floor = None           # boşta kalan asansörün döneceği kat (None = olduğu yerde bekler)

    # ------------------------------------------------------------------ durum
    @property
    def done(self) -> bool:
        return self.t >= self.t_end - 1e-9

    def n_waiting(self) -> int:
        return sum(len(q) for q in self.waiting.values())

    def pending_calls(self) -> list:
        return [c for c, car in self.hall_calls.items() if car is None]

    # ---------------------------------------------------------------- yolcular
    def generate_arrivals(self) -> None:
        for origin, dest in self.traffic.sample(self.t, self.cfg.dt, self.rng, self.cfg.n_floors):
            p = Passenger(self._next_pid, origin, dest, self.t)
            self._next_pid += 1
            self.passengers.append(p)
            call = (origin, p.direction)

            # Kapısı açık, aynı yöne giden ve yeri olan bir asansör varsa hemen biner
            car = self._open_car_at(origin, p.direction)
            if car is not None:
                self._board(car, p, self.t)
                car.dwell += self.cfg.board_time
                car.dwell_total += self.cfg.board_time
                continue

            self.waiting[call].append(p)
            if call not in self.hall_calls:
                self.hall_calls[call] = None   # yeni çağrı -> politika atayacak
                self.call_log.append((self.t, *call))
                self.call_time[call] = self.t

    def _open_car_at(self, floor: int, direction: int) -> Optional[Car]:
        for car in self.cars:
            if (car.state == DOORS and car.floor == floor and car.dir == direction
                    and car.load < self.cfg.capacity):
                return car
        return None

    # ------------------------------------------------------------------ atama
    def assign(self, call: tuple, car_id: int) -> None:
        if self.hall_calls.get(call, "yok") is not None:
            raise ValueError(f"{call} atanmayı bekleyen bir çağrı değil")
        if not 0 <= car_id < len(self.cars):
            raise ValueError(f"Geçersiz asansör: {car_id}")
        self.hall_calls[call] = car_id
        self.cars[car_id].assigned.add(call)

    def release_for_review(self, period) -> None:
        """Her `period` saniyede bir atanmış çağrıları yeniden karara açar (None = karar değişmez)."""
        if not period or self.t < self._next_review:
            return
        self._next_review = self.t + period
        for call, car in list(self.hall_calls.items()):
            if car is not None:
                self.cars[car].assigned.discard(call)
                self.hall_calls[call] = None

    def dispatch_pending(self, policy) -> None:
        for call in self.pending_calls():
            self.assign(call, int(policy.choose(self, call)))

    # ------------------------------------------------------------------ zaman
    def advance(self) -> None:
        """Tüm asansörleri bir zaman adımı ilerletir."""
        dt = self.cfg.dt
        self.cum_wait += self.n_waiting() * dt
        for car in self.cars:
            self._update_car(car)
        self.t += dt
        if self.record_timeline:
            self.timeline.append((self.t, [(c.floor, c.state, c.load) for c in self.cars]))

    def step(self, policy) -> None:
        self.park_floor = getattr(policy, "park_floor", None)
        self.generate_arrivals()
        self.release_for_review(getattr(policy, "review_s", None))
        self.dispatch_pending(policy)
        self.advance()

    def run(self, policy) -> dict:
        while not self.done:
            self.step(policy)
        return self.metrics()

    # -------------------------------------------------------- asansör mantığı
    def _update_car(self, car: Car) -> None:
        cfg = self.cfg
        if car.state == DOORS:
            car.dwell -= cfg.dt
            if car.dwell <= 1e-9:
                self._depart(car)

        elif car.state == MOVING:
            car.progress += cfg.dt
            if car.progress >= cfg.floor_time - 1e-9:
                car.progress = 0.0
                car.floor += car.dir
                car.floors_travelled += 1
                imbalance = abs(car.load - 0.5 * cfg.capacity) / cfg.capacity
                car.energy_kj += cfg.e_floor_base + cfg.e_floor_load * imbalance
                if not 0 <= car.floor < cfg.n_floors:
                    raise RuntimeError(f"Asansör {car.cid} bina dışına çıktı: kat {car.floor}")
                if not car.target_floors():
                    self._idle_or_park(car)
                elif self._should_stop(car):
                    self._stop(car)
                elif not car.has_target_beyond(car.floor, car.dir):
                    # hedefi iptal olduysa (başka asansör aldıysa) yön değiştir
                    car.dir = -car.dir

        elif car.state == IDLE:
            targets = car.target_floors()
            if not targets:
                self._idle_or_park(car)
                return
            if any(f == car.floor for f, _ in car.assigned):
                self._stop(car, moved=False)
            else:
                nearest = min(targets, key=lambda f: (abs(f - car.floor), f))
                car.dir = UP if nearest > car.floor else DOWN
                car.state, car.progress = MOVING, 0.0

    def _idle_or_park(self, car: Car) -> None:
        """İşi kalmayan asansör: park katı tanımlıysa oraya gider, değilse bekler."""
        if self.park_floor is None or car.floor == self.park_floor:
            car.state, car.dir = IDLE, NONE
        else:
            car.dir = UP if self.park_floor > car.floor else DOWN
            car.state = MOVING

    def _should_stop(self, car: Car) -> bool:
        f, d = car.floor, car.dir
        if f in car.car_calls or (f, d) in car.assigned:
            return True
        # ters yönlü çağrı: ileride başka hedef yoksa burada dönüp alır
        if (f, -d) in car.assigned and not car.has_target_beyond(f, d):
            return True
        return False

    def _stop(self, car: Car, moved: bool = True) -> None:
        cfg = self.cfg
        f = car.floor
        car.state = DOORS
        if moved:
            car.stops += 1
            car.energy_kj += cfg.e_stop
        t_open = self.t + cfg.door_open_time

        # 1) inenler
        alighting = [p for p in car.riders if p.dest == f]
        for p in alighting:
            p.t_alight = t_open
            car.riders.remove(p)
        car.car_calls.discard(f)

        # 2) bu durakta hangi yöne hizmet verilecek?
        d = car.dir
        if d != NONE and (f, d) in car.assigned:
            serve = d
        elif d != NONE and (f, -d) in car.assigned and not car.has_target_beyond(f, d):
            serve = -d
        elif d == NONE:
            own = [dd for (ff, dd) in car.assigned if ff == f]
            serve = own[0] if own else NONE
        else:
            serve = d
        car.dir = serve

        # 3) binenler
        n_board = 0
        if serve != NONE:
            q = self.waiting[(f, serve)]
            while q and car.load < cfg.capacity:
                self._board(car, q.popleft(), t_open)
                n_board += 1
            call = (f, serve)
            if not q:
                # kuyruk bitti: çağrı kimdeyse iptal (başka asansöre atanmış olsa bile)
                owner = self.hall_calls.pop(call, None)
                if owner is not None:
                    self.cars[owner].assigned.discard(call)
            elif call in car.assigned:
                car.assigned.discard(call)
                self.hall_calls[call] = None   # yer kalmadı -> yeniden ata

        car.dwell = (cfg.door_open_time + cfg.door_close_time
                     + cfg.board_time * (len(alighting) + n_board))
        car.dwell_total = car.dwell

    def _board(self, car: Car, p: Passenger, t: float) -> None:
        p.t_board, p.car = t, car.cid
        car.riders.append(p)
        car.car_calls.add(p.dest)

    def _depart(self, car: Car) -> None:
        f = car.floor
        targets = car.target_floors() - {f}
        if not targets:
            if any(ff == f for ff, _ in car.assigned):
                self._stop(car, moved=False)      # aynı katta yeni çağrı geldi
            else:
                car.state, car.dir = IDLE, NONE
            return
        if car.dir == NONE or not car.has_target_beyond(f, car.dir):
            nearest = min(targets, key=lambda x: (abs(x - f), x))
            car.dir = UP if nearest > f else DOWN
        car.state, car.progress = MOVING, 0.0

    # ---------------------------------------------------------------- ölçümler
    def wait_of(self, p: Passenger) -> float:
        """Binmemiş yolcu için simülasyon sonuna kadar geçen süre (sansürlü)."""
        return (p.t_board if p.t_board is not None else self.t) - p.t_arrive

    def metrics(self) -> dict:
        ps = self.passengers
        if not ps:
            return {"n_passengers": 0}
        waits = np.array([self.wait_of(p) for p in ps])
        done = [p for p in ps if p.t_alight is not None]
        journey = np.array([p.t_alight - p.t_arrive for p in done])
        ride = np.array([p.t_alight - p.t_board for p in done])
        return {
            "n_passengers": len(ps),
            "n_served": sum(p.t_board is not None for p in ps),
            "n_unserved_end": sum(p.t_board is None for p in ps),
            "avg_wait_s": float(waits.mean()),
            "p95_wait_s": float(np.percentile(waits, 95)),
            "max_wait_s": float(waits.max()),
            "avg_sq_wait_s2": float((waits ** 2).mean()),
            "long_wait_pct": float((waits > 60).mean() * 100),
            "avg_journey_s": float(journey.mean()) if done else float("nan"),
            "avg_ride_s": float(ride.mean()) if done else float("nan"),
            "total_stops": sum(c.stops for c in self.cars),
            "total_floors": sum(c.floors_travelled for c in self.cars),
            "energy_kwh": sum(c.energy_kj for c in self.cars) / 3600.0,
        }

    def waits_by_time(self, bin_s: float = 900.0):
        """Varış zamanına göre gruplanmış ortalama bekleme (grafik için)."""
        t0 = self.traffic.t_start
        n_bins = int(np.ceil((self.t_end - t0) / bin_s))
        sums, counts = np.zeros(n_bins), np.zeros(n_bins)
        for p in self.passengers:
            b = min(int((p.t_arrive - t0) // bin_s), n_bins - 1)
            sums[b] += self.wait_of(p)
            counts[b] += 1
        centers = t0 + (np.arange(n_bins) + 0.5) * bin_s
        with np.errstate(invalid="ignore", divide="ignore"):
            return centers, sums / counts, counts
