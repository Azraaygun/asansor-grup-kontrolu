"""Strateji 3 (H4) — S-Ring üzerinde DQN eğitimi (stable-baselines3).

Ödüldeki durma ağırlığı (w_stop) değiştirilerek birkaç ajan eğitilir; her ajan bekleme–durma
ödünleşiminde bir noktadır. Ajanlar ayrı test tohumlarında değerlendirilir ve hypervolume hesaplanır.
Kalkan (shield) açıkken 4 kez atlanmış yolcu bir daha atlanamaz; kapatıp farkı görmek için --kalkansiz.

Örnek:  python sring_rl_egit.py --config C3 --steps 200000
        python sring_rl_egit.py --config C3 --steps 50000 --wstops 0.1 0.5 2   # hızlı deneme
Çıktılar: results/rl/ (özet + eğitilmiş modeller)
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from asansor_sim.sring import CONFIGS, MAX_SKIPS
from asansor_sim.sring.optimize import hypervolume_2d, nondominated
from asansor_sim.sring.rl_env import SRingEnv, run_policy
from asansor_sim.sring.traffic import gun


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="C3", choices=list(CONFIGS))
    ap.add_argument("--steps", type=int, default=200_000, help="ajan başına eğitim adımı (karar sayısı)")
    ap.add_argument("--cycles", type=int, default=2000, help="bölüm uzunluğu (çevrim)")
    ap.add_argument("--wstops", type=float, nargs="+", default=[0.05, 0.2, 0.5, 1.0, 2.0])
    ap.add_argument("--kalkansiz", action="store_true", help="atlama kalkanını kapat")
    ap.add_argument("--sabit", action="store_true", help="dinamik gün senaryosu yerine sabit p")
    ap.add_argument("--test", type=int, default=10, help="test bölümü sayısı")
    ap.add_argument("--out", default="results/rl")
    a = ap.parse_args()
    from stable_baselines3 import DQN

    os.makedirs(a.out, exist_ok=True)
    cfg = CONFIGS[a.config]
    scenario = None if a.sabit else gun("kademeli", noise=0.3)
    shield = not a.kalkansiz
    rows = []
    for ws in a.wstops:
        env = SRingEnv(cfg, cycles=a.cycles, scenario=scenario, w_stop=ws, shield=shield)
        model = DQN("MlpPolicy", env, learning_rate=5e-4, buffer_size=100_000, learning_starts=2000,
                    batch_size=128, gamma=0.95, train_freq=4, target_update_interval=2000,
                    exploration_fraction=0.3, exploration_final_eps=0.02,
                    policy_kwargs=dict(net_arch=[64, 64]), seed=0, verbose=0)
        t0 = time.time()
        model.learn(total_timesteps=a.steps)
        dt = time.time() - t0
        model.save(os.path.join(a.out, f"dqn_{cfg.name}_wstop{ws}"))
        test_env = SRingEnv(cfg, cycles=a.cycles * 5, scenario=scenario, w_stop=ws, shield=shield)
        m = run_policy(test_env, lambda o: int(model.predict(o, deterministic=True)[0]),
                       episodes=a.test, seed=10_000)
        rows.append((ws, m, dt))
        print(f"w_stop={ws:<5} f1={m['f1']:.4f} f2={m['f2']:.4f} c={m['max_skips']:.1f} "
              f"ihlal=%{100 * m['violation_rate']:.3f} kalkan={m['shield_used']:.0f}  ({dt:.0f} s)", flush=True)

    F = np.array([[m["f1"], m["f2"]] for _, m, _ in rows if m["max_skips"] <= MAX_SKIPS])
    hv = hypervolume_2d(F) if len(F) else 0.0
    L = [f"# Strateji 3 — DQN ({cfg.name}, {'sabit p' if a.sabit else 'gün senaryosu, kademeli + gürültü'}, "
         f"kalkan {'açık' if shield else 'kapalı'})", "",
         f"{a.steps:,} eğitim adımı / ajan, {a.test} test bölümü ({a.cycles * 5:,} çevrim).", "",
         "| w_stop | f1 | f2 | En fazla atlama | 4'ten fazla atlanan (%) | Kalkan müdahalesi | Eğitim (s) |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
    for ws, m, dt in rows:
        L.append(f"| {ws} | {m['f1']:.4f} | {m['f2']:.4f} | {m['max_skips']:.1f} | "
                 f"{100 * m['violation_rate']:.3f} | {m['shield_used']:.0f} | {dt:.0f} |")
    L += ["", f"Kısıtı sağlayan ajanların hypervolume'u: **{hv:.4f}** "
              f"({len(F)} / {len(rows)} ajan, cephe: {len(nondominated(F)) if len(F) else 0} nokta)"]
    with open(os.path.join(a.out, f"ozet_{cfg.name}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
