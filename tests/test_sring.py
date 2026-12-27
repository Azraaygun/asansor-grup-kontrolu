"""S-Ring çekirdeği, dinamik trafik, optimizasyon göstergeleri ve RL ortamı testleri."""
import os
import shutil
import subprocess

import numpy as np
import pytest

from asansor_sim.sring import (CONFIGS, FEAT_OBSERVED, LIBRARY, MLP, PolicySpec, SRingConfig,
                               evaluate_population, simulate)
from asansor_sim.sring.optimize import hypervolume_2d, igd_plus, nondominated
from asansor_sim.sring.traffic import (TYPES, DynamicTraffic, Segment, gecis, gun, recovery_time, sabit,
                                       type_probs)

REF_CPP = os.path.join(os.path.dirname(__file__), "referans", "s_ring_referans.cpp")


@pytest.fixture(scope="module")
def cpp_binary(tmp_path_factory):
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("C++ derleyicisi yok")
    out = str(tmp_path_factory.mktemp("cpp") / "s_ring_ref")
    subprocess.run([cxx, "-O2", "-std=c++11", "-o", out, REF_CPP], check=True)
    return out


def test_birebir_orijinal_cpp(cpp_binary):
    """Python/numba aktarımı, orijinal C++ koduyla aynı rastgele sayılarda birebir aynı sonucu vermeli."""
    rng = np.random.default_rng(0)
    for floors, ne, p, seed in [(5, 3, 0.1, 1), (5, 1, 0.01, 7), (8, 2, 0.3, 3), (20, 6, 0.05, 11), (3, 1, 0.2, 5)]:
        n = 2 * floors - 2
        w = rng.uniform(-1, 1, 2 * n)
        out = subprocess.run([cpp_binary, str(ne), repr(p), "2000", str(seed), str(len(w))]
                             + [repr(float(x)) for x in w], capture_output=True, text=True, check=True).stdout
        c = [float(v) for v in out.split()]
        r = simulate(SRingConfig("t", floors, ne, p), w, cycles=2000, seed=seed, rng_mode=1)
        assert r.f1 == pytest.approx(c[0], abs=1e-12)
        assert r.f2 == pytest.approx(c[1], abs=1e-12)
        assert r.max_skips == c[2]


def test_hep_dur_politikasi_atlamaz():
    cfg = CONFIGS["C3"]
    w = np.zeros(2 * cfg.n_nodes)
    w[cfg.n_nodes] = 1.0
    r = simulate(cfg, w, cycles=5000, seed=1)
    assert r.max_skips == 0 and r.violation_rate == 0 and r.feasible


def test_tekrarlanabilirlik_ve_paralel_ayni():
    cfg = CONFIGS["C2"]
    W = np.random.default_rng(1).uniform(-1, 1, (6, 2 * cfg.n_nodes))
    seeds = np.arange(6)
    a = evaluate_population(cfg, W, seeds, cycles=3000)
    b = evaluate_population(cfg, W, seeds, cycles=3000)
    assert np.array_equal(a, b)
    for k in range(6):
        r = simulate(cfg, W[k], cycles=3000, seed=int(seeds[k]))
        assert a[k, 0] == pytest.approx(r.f1) and a[k, 2] == r.max_skips


def test_dinamik_tablo_sabit_p_ile_ayni():
    """Eşit dağılımlı tek tip trafik tablosu, aynı p'li sabit simülasyonla birebir aynı olmalı."""
    cfg = CONFIGS["C3"]
    tr = sabit("gece")
    tbl = tr.table(cfg, 4000, seed=0)
    p_gece = type_probs("gece", cfg)[0]
    w = np.random.default_rng(2).uniform(-1, 1, 2 * cfg.n_nodes)
    a = simulate(cfg, w, cycles=4000, seed=9, traffic=tbl)
    b = simulate(SRingConfig("x", cfg.n_floors, cfg.n_elevators, p_gece), w, cycles=4000, seed=9)
    assert (a.f1, a.f2, a.max_skips) == (b.f1, b.f2, b.max_skips)


def test_trafik_tipleri_ve_gecisler():
    small = CONFIGS["C3"]                  # 5 kat: hiçbir düğüm sınıra takılmaz, toplam korunur
    for t in ("sabah", "öğle", "akşam"):
        assert type_probs(t, small).sum() == pytest.approx(small.p * small.n_nodes)
    cfg = CONFIGS["C5"]
    # 20 katta sabah trafiğinin %70'i tek düğüme düşer ve olasılık sınırına (0.95) takılır:
    # S-Ring'de bir düğüm en fazla bir bekleyen tuttuğu için büyük binada yukarı tepe tam temsil edilemez
    assert type_probs("sabah", cfg)[0] == pytest.approx(0.95)
    assert type_probs("sabah", cfg)[0] > type_probs("akşam", cfg)[0]
    tr = gun("ani")
    tbl, block, types = tr.table(cfg, 10_000, seed=0)
    assert tbl.shape == (1000, cfg.n_nodes) and block == 10
    assert [TYPES[t] for t in np.unique(types)] == sorted(TYPES, key=TYPES.index)
    assert [s[1:] for s in tr.switches(10_000)] == [("gece", "sabah"), ("sabah", "öğle"),
                                                    ("öğle", "akşam"), ("akşam", "gece")]
    k = gun("kademeli").mixture(0.105)       # geçişin içinde: iki tipin karışımı
    assert k.sum() == pytest.approx(1.0) and np.count_nonzero(k) == 2


def test_toparlanma_suresi_sentetik():
    class R:
        rec_win = 10
        wait_series = np.r_[np.full(50, 0.1), np.linspace(0.6, 0.3, 10), np.full(40, 0.3)]
    t = recovery_time(R(), 500, 1000, smooth=1, hold=3)
    assert 50 <= t <= 100


def test_hv_ve_igd_pymoo_ile_ayni():
    from pymoo.indicators.hv import HV
    from pymoo.indicators.igd_plus import IGDPlus
    rng = np.random.default_rng(0)
    F = rng.uniform(0, 1, (40, 2))
    assert hypervolume_2d(F) == pytest.approx(HV(ref_point=np.array([1.1, 1.1]))(F))
    R = nondominated(rng.uniform(0, 0.5, (30, 2)))
    assert igd_plus(F, R) == pytest.approx(IGDPlus(R)(F))


def test_kutuphane_ayni_politikalar_perceptronla_ayni():
    cfg = CONFIGS["C3"]
    w = np.random.default_rng(4).uniform(-1, 1, 2 * cfg.n_nodes)
    tbl = gun("ani").table(cfg, 3000, seed=1)
    a = simulate(cfg, w, cycles=3000, seed=2, traffic=tbl)
    b = simulate(cfg, np.zeros(0), cycles=3000, seed=2, traffic=tbl,
                 spec=PolicySpec(kind=LIBRARY), lib_weights=np.tile(w, (4, 1)))
    assert (a.f1, a.f2, a.max_skips) == (b.f1, b.f2, b.max_skips)


def test_mlp_agirlik_sayisi_ve_calisma():
    cfg = CONFIGS["C3"]
    spec = PolicySpec(kind=MLP, n_hidden=4, feat_mode=FEAT_OBSERVED)
    nw = spec.n_weights(cfg.n_nodes)
    assert nw == 4 * (2 * cfg.n_nodes + 3) + 2 * 4 + 1
    r = simulate(cfg, np.random.default_rng(0).uniform(-1, 1, nw), cycles=2000, seed=0, spec=spec,
                 traffic=gun().table(cfg, 2000))
    assert 0 <= r.f1 <= 1 and 0 <= r.f2 <= 1


def test_rl_ortami_cekirdekle_birebir():
    from asansor_sim.sring.rl_env import SRingEnv
    cfg = CONFIGS["C3"]
    n = cfg.n_nodes
    env = SRingEnv(cfg, cycles=1500, shield=False, observe_traffic=False)
    w = np.random.default_rng(5).uniform(-1, 1, 2 * n)
    obs, _ = env.reset(options={"sim_seed": 77})
    done = False
    while not done:
        obs, _, done, _, info = env.step(int(obs[:n] @ w[:n] + obs[n:2 * n] @ w[n:] > 0))
    r = simulate(cfg, w, cycles=1500, seed=77)
    assert info["metrics"]["f1"] == pytest.approx(r.f1)
    assert info["metrics"]["f2"] == pytest.approx(r.f2)
    assert info["metrics"]["max_skips"] == r.max_skips


def test_rl_kalkan_kisiti_garanti_eder():
    from asansor_sim.sring.rl_env import SRingEnv, run_policy
    env = SRingEnv(CONFIGS["C3"], cycles=1500, shield=True)
    m = run_policy(env, lambda o: 0, episodes=2)       # her zaman "geç" diyen en kötü ajan
    assert m["max_skips"] <= 4 and m["violation_rate"] == 0 and m["shield_used"] > 0


def test_canli_adimlayici_cekirdekle_birebir():
    """Görsel arayüzün kullandığı adım adım simülasyon, çekirdekle aynı sonucu vermeli; asansör kimlikleri korunmalı."""
    from asansor_sim.sring.live import LiveSRing
    cfg = CONFIGS["C5"]
    w = np.random.default_rng(8).uniform(-1, 1, 2 * cfg.n_nodes)
    tbl = gun("kademeli").table(cfg, 2000, seed=3)
    live = LiveSRing(cfg, 2000, traffic=tbl, weights=w, seed=31)
    while not live.done:
        live.step(777)                       # düzensiz parçalarla ilerlet
    m = live.metrics()
    r = simulate(cfg, w, cycles=2000, seed=31, traffic=tbl)
    assert m["f1"] == pytest.approx(r.f1) and m["f2"] == pytest.approx(r.f2) and m["max_skips"] == r.max_skips
    assert sorted(live.car_ids[live.car_ids >= 0]) == list(range(cfg.n_elevators))
    assert int(live.ev_count[0]) > 0


def test_arayuz_denetleyicisi_optimizasyon_ve_secim():
    import time as _t
    from asansor_sim.sring.ui_controller import POLICIES, SRingController
    c = SRingController()
    c.control({"config": "C1", "scenario": "Sabit p (makale)"})
    c.control({"action": "nsga2"})
    for _ in range(600):
        _t.sleep(0.1)
        if not c.job["running"]:
            break
    s = c.state()
    assert s["front"] is not None and len(s["front"]["F"]) > 0
    c.control({"select": 0})
    assert c.state()["policy"] == POLICIES[2]
