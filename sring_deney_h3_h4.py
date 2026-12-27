"""H3 + H4 — Trafik tanıma/tahmin ve değişen trafiğe uyum stratejilerinin karşılaştırması.

H3: Trafik tipini tanıyan (YSA, rastgele orman) ve kısa vadede tahmin eden (son değer, ARIMA,
    rastgele orman, YSA, LSTM) modeller; doğruluk, makro F1 ve MAE. Tanıma doğruluğunun kontrol
    performansına etkisi: politika kütüphanesi gerçek tip, tanıyıcı çıktısı, yapay hata ve gecikme ile çalıştırılır.
H4: Aynı gün senaryosunda (kademeli geçiş + gürültü), yeni test tohumlarıyla:
    - Taban: sabit trafik için optimize edilmiş tek politika (perceptron)
    - Strateji 1: politika kütüphanesi + geçiş
    - Strateji 2: trafiğe duyarlı tek politika (MLP, gözlenen trafik girdisiyle)
    - Strateji 3 (derin RL) için ortam: asansor_sim/sring/rl_env.py, eğitim: sring_rl_egit.py
    Ölçütler: hypervolume, kısıt ihlali, hesaplama süresi.

Örnek:  python sring_deney_h3_h4.py --config C3
        python sring_deney_h3_h4.py --config C5 --budget 20000 --cycles 20000
Çıktılar: results/h3_h4/
"""
from __future__ import annotations

import argparse
import os
import time
import warnings

import numpy as np

from asansor_sim.sring import CONFIGS, LIBRARY, PolicySpec
from asansor_sim.sring.recognition import collect, forecasting_experiment, group_rates, lag_features, \
    recognition_experiment
from asansor_sim.sring.strategies import (corrupt_types, delay_types, evaluate_candidates, front_quality,
                                          library_tables, optimize_library, optimize_static,
                                          optimize_traffic_aware)
from asansor_sim.sring.traffic import TYPES, gun

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="C3", choices=list(CONFIGS))
    ap.add_argument("--cycles", type=int, default=20_000, help="test ve optimizasyon simülasyon uzunluğu")
    ap.add_argument("--budget", type=int, default=None, help="her NSGA-II için bütçe (varsayılan: makale, 2000·kat)")
    ap.add_argument("--test-seeds", type=int, default=10)
    ap.add_argument("--hidden", type=int, default=4, help="MLP gizli nöron sayısı")
    ap.add_argument("--out", default="results/h3_h4")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = CONFIGS[a.config]
    n = cfg.n_nodes
    L = [f"# H3 + H4 ({cfg.name}: {cfg.n_floors} kat, {cfg.n_elevators} asansör, p = {cfg.p})", ""]

    # ---------------------------------------------------------------- H3
    print("[H3] veri üretimi ve tanıma/tahmin modelleri ...", flush=True)
    always = np.zeros(2 * n)
    always[n] = 1.0
    train = collect(cfg, always, 16, a.cycles, seed=11)
    test = collect(cfg, always, 6, a.cycles, seed=22)
    rec, _ = recognition_experiment(train, test)
    fc = forecasting_experiment(train, test, horizon=5)
    L += ["## H3 — Trafik tanıma (4 sınıf: " + ", ".join(TYPES) + ")", "",
          "| Model | Doğruluk | Makro F1 |", "| --- | --- | --- |"]
    L += [f"| {k} | {v['doğruluk']:.3f} | {v['makro F1']:.3f} |" for k, v in rec.items()]
    L += ["", "## H3 — 5 pencere sonrası toplam geliş hızı tahmini (MAE, küçük = iyi)", "",
          "| Model | MAE |", "| --- | --- |"]
    L += [f"| {k} | {'— (PyTorch kurulu değil)' if not np.isfinite(v) else f'{v:.4f}'} |" for k, v in fc.items()]

    # ---------------------------------------------------------------- H4 optimizasyonları
    scenario = gun("kademeli", noise=0.3)
    print("[H4] taban: sabit trafikte optimize edilen politika ...", flush=True)
    static, sspec, t_static = optimize_static(cfg, a.cycles, a.budget, seed=1)
    print("[H4] strateji 1: trafik tipi başına NSGA-II (politika kütüphanesi) ...", flush=True)
    lib_fronts, t_lib = optimize_library(cfg, a.cycles, a.budget, seed=2)
    print("[H4] strateji 2: trafiğe duyarlı MLP (nöroevrim) ...", flush=True)
    mlp, mspec, t_mlp = optimize_traffic_aware(cfg, scenario, a.cycles, n_hidden=a.hidden, budget=a.budget, seed=3)

    # ---------------------------------------------------------------- ortak test
    print("[H4] yeni tohumlarla ortak test ...", flush=True)
    tables = [scenario.table(cfg, a.cycles, seed=50_000 + s) for s in range(a.test_seeds)]
    true_types = [t[2] for t in tables]
    rng = np.random.default_rng(5)
    block = tables[0][1]
    # tanıyıcının ürettiği tip dizisi: rastgele orman, nedensel (t-1'e kadar gözlemle)
    from sklearn.ensemble import RandomForestClassifier
    Xtr = np.vstack([lag_features(G, 10) for G, _, _ in train])
    ytr = np.concatenate([y for _, y, _ in train])
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=0, n_jobs=-1).fit(Xtr, ytr)
    from asansor_sim.sring import simulate
    recog = []
    for s, (tbl, blk, types) in enumerate(tables):
        r = simulate(cfg, always, cycles=a.cycles, seed=90_000 + s, traffic=(tbl, blk, types), rec_win=blk)
        recog.append(rf.predict(lag_features(group_rates(r.arrivals, cfg, blk), 10)).astype(np.int64))
    recog_acc = float(np.mean(np.concatenate([p == t for p, t in zip(recog, true_types)])))

    rows = []
    f1, f2, c, v = evaluate_candidates(cfg, static.front_X, sspec, tables, a.cycles)
    rows.append(("Taban: sabit trafik için optimize (perceptron)", front_quality(f1, f2, c, v), t_static))
    qs = np.linspace(0, 1, 21)
    libs = library_tables(lib_fronts, qs)
    lspec = PolicySpec(kind=LIBRARY)
    variants = {
        "Strateji 1: kütüphane, gerçek tip (oracle)": true_types,
        f"Strateji 1: kütüphane, rastgele orman tanıyıcı (doğruluk %{100 * recog_acc:.0f})": recog,
        "Strateji 1: kütüphane, %10 tanıma hatası": [corrupt_types(t, 0.10, rng) for t in true_types],
        "Strateji 1: kütüphane, %30 tanıma hatası": [corrupt_types(t, 0.30, rng) for t in true_types],
        "Strateji 1: kütüphane, geçişi %5 gün geç fark ediyor": [delay_types(t, int(0.05 * len(t))) for t in true_types],
    }
    for name, seqs in variants.items():
        f1, f2, c, v = evaluate_candidates(cfg, None, lspec, tables, a.cycles, type_seqs=seqs, lib_tables=libs)
        rows.append((name, front_quality(f1, f2, c, v), t_lib))
    f1, f2, c, v = evaluate_candidates(cfg, mlp.front_X, mspec, tables, a.cycles)
    rows.append((f"Strateji 2: trafiğe duyarlı MLP ({a.hidden} gizli nöron)", front_quality(f1, f2, c, v), t_mlp))

    L += ["", f"## H4 — Uyum stratejileri, gün senaryosu (kademeli + gürültü), {a.test_seeds} yeni test tohumu", "",
          "Hypervolume, test tohumlarının hepsinde kısıtı (en fazla 4 atlama) sağlayan adaylardan hesaplanır.", "",
          "| Yöntem | HV (büyük = iyi) | Kısıtı sağlayan aday (%) | 4'ten fazla atlanan yolcu (%) | Optimizasyon süresi (s) |",
          "| --- | --- | --- | --- | --- |"]
    for name, q, t in rows:
        L.append(f"| {name} | {q['hv']:.4f} | {q['feasible_%']:.0f} | {q['violation_%']:.3f} | {t:.0f} |")
    L += ["", "Notlar:",
          "- Strateji 3 (derin pekiştirmeli öğrenme) ortamı hazır; eğitim uzun sürdüğü için ayrı betikle çalıştırılır.",
          f"- Bütçe: {'makaledeki (2000·kat)' if a.budget is None else a.budget} değerlendirme / optimizasyon; "
          f"simülasyon {a.cycles:,} çevrim."]
    with open(os.path.join(a.out, "ozet.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 4.6))
        colors = ["#7a7a7a", "#257de0", "#00b894", "#f2a600", "#e24d8b", "#6a4ce2", "#f47230"]
        for (name, q, _), col in zip(rows, colors):
            F = q["front"]
            if len(F):
                F = F[np.argsort(F[:, 0])]
                ax.step(F[:, 0], F[:, 1], where="post", color=col, lw=1.8, label=f"{name.split(':')[0]}: "
                        f"{name.split(': ', 1)[-1][:34]} (HV {q['hv']:.3f})")
        ax.set_xlabel("f1: bekleyen yolcu oranı")
        ax.set_ylabel("f2: durma oranı")
        ax.set_title(f"{cfg.name}: gün senaryosunda test cepheleri", loc="left", fontsize=10)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(color="#e6e6e6")
        ax.legend(frameon=False, fontsize=7, loc="upper right")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "strateji_cepheleri.png"), dpi=150)
        plt.close(fig)
    except Exception as e:
        print("grafik çizilemedi:", e)


if __name__ == "__main__":
    main()
