"""Kat çağrısına hangi asansörün gideceğini seçen politikalar (dispatcher).

Her politika `choose(sim, call) -> asansör_id` fonksiyonunu uygular.
call = (kat, yön). Yeni bir politika (ör. eğitilmiş RL ajanı) eklemek için
aynı fonksiyonu yazmak yeterli.
"""
from __future__ import annotations

import numpy as np

from .simulator import DOORS, IDLE, MOVING, NONE


class Policy:
    name = "politika"

    def choose(self, sim, call) -> int:
        raise NotImplementedError


class RandomPolicy(Policy):
    """Rastgele asansör: alt sınır (sanity check)."""
    name = "Rastgele"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def choose(self, sim, call) -> int:
        return int(self.rng.integers(len(sim.cars)))


class NearestCarPolicy(Policy):
    """En yakın asansör (Figure of Suitability) — literatürdeki klasik baseline.

    Çağrıya doğru aynı yönde gelen asansör en yüksek puanı alır,
    çağrıdan uzaklaşan asansör en düşük puanı alır. Dolu asansör seçilmez.
    """
    name = "En yakın asansör"

    def choose(self, sim, call) -> int:
        floor, direction = call
        N = sim.cfg.n_floors - 1
        best, best_key = 0, None
        for car in sim.cars:
            dist = abs(car.floor - floor)
            if car.load >= sim.cfg.capacity:
                fs = 0
            elif car.state == IDLE or car.dir == NONE:
                fs = N + 1 - dist
            else:
                toward = (floor - car.floor) * car.dir > 0 or (
                    floor == car.floor and car.state == DOORS)
                if toward and car.dir == direction:
                    fs = N + 2 - dist
                elif toward:
                    fs = N + 1 - dist
                else:
                    fs = 1
            key = (fs, -len(car.target_floors()), -car.cid)
            if best_key is None or key > best_key:
                best, best_key = car.cid, key
        return best


def estimate_arrival_time(sim, car, floor: int, direction: int) -> float:
    """Asansörün (kat, yön) çağrısına ulaşma süresi tahmini (saniye).

    Asansörün mevcut rotasını toplayıcı kontrol kuralına göre kat kat yürür,
    yoldaki duruşların süresini de ekler.
    """
    cfg = sim.cfg
    stop_time = cfg.door_open_time + cfg.door_close_time + 2 * cfg.board_time
    targets = car.target_floors()

    if car.state == IDLE or car.dir == NONE:
        t0 = car.dwell if car.state == DOORS else 0.0
        return t0 + abs(floor - car.floor) * cfg.floor_time

    if car.state == MOVING:
        pos, t = car.floor + car.dir, cfg.floor_time - car.progress
    else:  # DOORS
        pos, t = car.floor, car.dwell
        targets = targets - {car.floor}
    d = car.dir

    for _ in range(4 * cfg.n_floors):
        beyond = any((x - pos) * d > 0 for x in targets | {floor})
        if pos == floor and (d == direction or not beyond):
            return t
        if pos in targets:
            t += stop_time
            targets = targets - {pos}
            beyond = any((x - pos) * d > 0 for x in targets | {floor})
        if not beyond:
            d = -d
            continue
        pos += d
        t += cfg.floor_time
    return t


class ETAPolicy(Policy):
    """Tahmini varış süresi (ETA) en kısa olan asansör.

    Endüstride yaygın yaklaşımın sade hâli. Dolu ya da dolmak üzere olan
    asansöre ceza eklenir.
    """
    name = "ETA"

    def __init__(self, full_penalty: float = 60.0, load_penalty: float = 10.0):
        self.full_penalty = full_penalty
        self.load_penalty = load_penalty

    def choose(self, sim, call) -> int:
        floor, direction = call
        cap = sim.cfg.capacity
        best, best_cost = 0, np.inf
        for car in sim.cars:
            cost = estimate_arrival_time(sim, car, floor, direction)
            cost += self.load_penalty * car.load / cap
            if car.load >= cap:
                cost += self.full_penalty
            if cost < best_cost:
                best, best_cost = car.cid, cost
        return best


class ETALobbyParkPolicy(ETAPolicy):
    """ETA + park kuralı: işi biten asansör lobiye döner (rapor Ek-B'nin son satırı)."""
    name = "ETA + lobiye park"
    park_floor = 0


class ETAReviewPolicy(ETAPolicy):
    """ETA, ama bekleyen çağrıların asansörünü 10 saniyede bir yeniden seçer."""
    name = "ETA, kararı güncelleyen"
    review_s = 10.0
