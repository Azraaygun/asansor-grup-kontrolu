"""Simülatörün doğru çalıştığını kontrol eden testler.  Çalıştırma: python -m pytest -q"""
import numpy as np
import pytest

from asansor_sim import (BuildingConfig, ETAPolicy, NearestCarPolicy, RandomPolicy,
                         Simulator, TrafficProfile)
from asansor_sim.env import ElevatorDispatchEnv


class ScriptedTraffic:
    """Belirli zamanlarda belirli yolcuları üreten deterministik trafik."""
    def __init__(self, events, t_end):
        self.events = events          # [(t, origin, dest)]
        self.t_start, self.t_end = 0.0, t_end

    def sample(self, t, dt, rng, n_floors):
        return [(o, d) for (te, o, d) in self.events if t <= te < t + dt]

    def params(self, t):
        return (0.0, 0.0, 0.0)


def run_and_drain(cfg, traffic, policy, seed=0, extra=600):
    """Trafik bittikten sonra herkes inene kadar devam et."""
    sim = Simulator(cfg, traffic, seed=seed, t_end=traffic.t_end + extra, record_timeline=True)
    sim.run(policy)
    return sim


def test_single_passenger_exact_times():
    cfg = BuildingConfig(n_floors=6, n_cars=1)
    sim = run_and_drain(cfg, ScriptedTraffic([(0.0, 5, 0)], 1.0), NearestCarPolicy())
    p = sim.passengers[0]
    # bekleme: 5 kat x 2 s + 2 s kapı açılma = 12 s
    assert p.t_board - p.t_arrive == pytest.approx(12.0)
    # iniş: 10 s'de durdu + 2 açılma + 1 biniş + 3 kapanma = 16 s, 5 kat = 10 s, 2 s açılma -> 28 s
    assert p.t_alight == pytest.approx(28.0)


@pytest.mark.parametrize("policy", [RandomPolicy(3), NearestCarPolicy(), ETAPolicy()])
@pytest.mark.parametrize("kind", ["up_peak", "down_peak", "interfloor", "mixed"])
def test_everyone_delivered_and_invariants(policy, kind):
    cfg = BuildingConfig(n_floors=10, n_cars=3, capacity=8)
    traffic = TrafficProfile.constant(kind, rate_per_min=12, duration_s=1800)
    sim = run_and_drain(cfg, traffic, policy, seed=7)
    for p in sim.passengers:
        assert p.t_board is not None and p.t_alight is not None, "teslim edilmeyen yolcu"
        assert p.t_arrive <= p.t_board < p.t_alight
        assert p.origin != p.dest
    for _, cars in sim.timeline:
        for floor, _, load in cars:
            assert 0 <= floor < cfg.n_floors
            assert load <= cfg.capacity
    assert sim.n_waiting() == 0
    assert all(not c.riders for c in sim.cars)


def test_reproducible_with_seed():
    cfg = BuildingConfig()
    m1 = Simulator(cfg, TrafficProfile.office_day(), seed=42).run(ETAPolicy())
    m2 = Simulator(cfg, TrafficProfile.office_day(), seed=42).run(ETAPolicy())
    m3 = Simulator(cfg, TrafficProfile.office_day(), seed=43).run(ETAPolicy())
    assert m1 == m2
    assert m1 != m3


def test_traffic_profile_shape():
    prof = TrafficProfile.office_day()
    rate_morning, p_in, _ = prof.params(8.5 * 3600)
    rate_noon, _, _ = prof.params(10.5 * 3600)
    rate_evening, _, p_out = prof.params(17.5 * 3600)
    assert rate_morning > rate_noon and rate_evening > rate_noon
    assert p_in > 0.8 and p_out > 0.8


def test_env_matches_simulator():
    """RL ortamına ETA kararları verilince, simülatörün kendi ETA çalışmasıyla aynı sonuç çıkmalı."""
    cfg = BuildingConfig(n_floors=10, n_cars=3)
    prof = TrafficProfile.constant("mixed", 10, duration_s=1200)
    ref = Simulator(cfg, prof, seed=5).run(ETAPolicy())

    env = ElevatorDispatchEnv(cfg, [prof])
    env.reset(options={"sim_seed": 5, "profile_index": 0})
    pol, done, total_r = ETAPolicy(), False, 0.0
    while not done:
        _, r, done, _, info = env.step(pol.choose(env.sim, env.call))
        total_r += r
    assert info["metrics"] == ref
    assert total_r == pytest.approx(-env.sim.cum_wait * env.reward_scale)


def test_env_api():
    from gymnasium.utils.env_checker import check_env
    env = ElevatorDispatchEnv(BuildingConfig(n_floors=8, n_cars=2),
                              [TrafficProfile.constant("up_peak", 8, 600)])
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)


def test_lobiye_park():
    """Park kuralında işi biten asansörler lobiye döner; kuralsız ETA'da olduğu yerde kalır."""
    from asansor_sim import ETALobbyParkPolicy
    cfg = BuildingConfig(n_floors=10, n_cars=3)
    ev = ScriptedTraffic([(0.0, 0, 9)], 5.0)
    assert all(c.floor == 0 for c in run_and_drain(cfg, ev, ETALobbyParkPolicy()).cars)
    assert any(c.floor == 9 for c in run_and_drain(cfg, ev, ETAPolicy()).cars)
    sim = run_and_drain(cfg, TrafficProfile.constant("mixed", 12, 1800), ETALobbyParkPolicy(), seed=3)
    assert all(p.t_alight is not None for p in sim.passengers)


def test_hizli_kopya_birebir():
    """Eğitimde kullanılan derlenmiş simülatör, her yolcu için orijinalle aynı beklemeyi vermeli."""
    from asansor_sim import hizli as H
    from asansor_sim.yapay_zeka import N_WEIGHTS, AIPolicy
    cfg = BuildingConfig(n_floors=10, n_cars=3, capacity=6)
    for i, kind in enumerate(["up_peak", "mixed", "down_peak", "interfloor"]):
        w = np.random.default_rng(i).normal(0, 0.4, N_WEIGHTS)
        prof, aware = TrafficProfile.constant(kind, 12, 1200), i % 2 == 0
        sim = Simulator(cfg, prof, seed=i)
        m = sim.run(AIPolicy(aware, w))
        P, n = H.passengers(cfg, prof, i)
        wait, energy = H.simulate(P, n, *H.params(cfg), w, aware, AIPolicy.review_s)
        assert np.allclose([sim.wait_of(p) for p in sim.passengers], wait)
        assert energy / 3600 == pytest.approx(m["energy_kwh"])


def test_sayiyi_bilmeyen_gercekten_bilmiyor():
    """Kuyruktaki kişi sayısı değişince yalnızca sayıyı bilen ajanın gözlemi değişmeli."""
    from asansor_sim.simulator import Passenger
    from asansor_sim.yapay_zeka import features
    sim = Simulator(BuildingConfig(), TrafficProfile.constant("mixed", 12), seed=2)
    while not sim.pending_calls():
        sim.generate_arrivals()
        if not sim.pending_calls():
            sim.advance()
    call = sim.pending_calls()[0]
    a0, b0 = features(sim, call, False), features(sim, call, True)
    for k in range(5):
        p = Passenger(900 + k, call[0], call[0] + call[1], sim.t)
        sim.waiting[call].append(p)
        sim.passengers.append(p)
    sim._recent_cache = None
    a1 = features(sim, call, False)
    sim._recent_cache = None
    b1 = features(sim, call, True)
    assert np.array_equal(a0, a1) and not np.array_equal(b0, b1)
