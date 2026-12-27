"""H2 — Dinamik trafik senaryoları ve sabit trafik için optimize edilmiş politikanın davranışı.

Adımlar:
 1. Seçilen bina için sabit p altında NSGA-II ile Pareto cephesi bulunur (raporun karşılaştırma tabanı:
    "sabit trafik için optimize edilmiş tek politika").
 2. Cepheden üç politika seçilir: bekleme odaklı (en küçük f1), denge (diz noktası), durma odaklı (en küçük f2).
    Ek taban: "hep dur" (bekleyen yolcuyu asla atlamayan, en yakın kabin mantığı).
 3. Politikalar sabit trafikte ve gün senaryolarında (ani, kademeli, kademeli + gürültü) 31 tohumla denenir.
 4. Ani geçişlerde toparlanma süresi ölçülür.

Örnek:  python sring_deney_h2.py --config C3
        python sring_deney_h2.py --config C5 --cycles 20000 --budget 8000
Çıktılar: results/h2/
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np

from asansor_sim.sring import CONFIGS, MAX_SKIPS, simulate
from asansor_sim.sring.optimize import run_nsga2
from asansor_sim.sring.traffic import TYPES, gecis, gun, recovery_time, segment_metrics


def pick_policies(front_F, front_X):
    o = np.argsort(front_F[:, 0])
    F, X = front_F[o], front_X[o]
    # diz noktası: normalize edilmiş cephede (0,0)'a en yakın nokta
    Fn = (F - F.min(0)) / np.maximum(F.max(0) - F.min(0), 1e-12)
    knee = int(np.argmin(np.hypot(Fn[:, 0], Fn[:, 1])))
    return {"bekleme odaklı": X[0], "denge (diz)": X[knee], "durma odaklı": X[-1]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="C3", choices=list(CONFIGS))
    ap.add_argument("--cycles", type=int, default=20_000, help="senaryo başına simülasyon çevrimi")
    ap.add_argument("--opt-cycles", type=int, default=10_000, help="optimizasyon sırasında çevrim")
    ap.add_argument("--budget", type=int, default=None, help="NSGA-II değerlendirme bütçesi (varsayılan makale)")
    ap.add_argument("--seeds", type=int, default=31)
    ap.add_argument("--out", default="results/h2")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = CONFIGS[a.config]
    n = cfg.n_nodes

    print(f"[1/4] {cfg.name}: sabit trafikte NSGA-II ...", flush=True)
    res = run_nsga2(cfg, seed=0, cycles=a.opt_cycles, budget=a.budget)
    print(f"      cephe: {len(res.front_F)} nokta, HV = {res.hv:.3f}")
    policies = pick_policies(res.front_F, res.front_X)
    always = np.zeros(2 * n)
    always[n] = 1.0                      # kendi düğümündeki yolcu ağırlığı > 0  -> her zaman durur
    policies["hep dur (taban)"] = always

    scenarios = {
        "sabit p": None,
        "gün, ani": gun("ani"),
        "gün, kademeli": gun("kademeli"),
        "gün, kademeli + gürültü": gun("kademeli", noise=0.3),
    }
    print(f"[2/4] {len(policies)} politika x {len(scenarios)} senaryo x {a.seeds} tohum ...", flush=True)
    rows, seg_rows, example = [], [], {}
    for sname, sc in scenarios.items():
        for pname, w in policies.items():
            vals = []
            for s in range(a.seeds):
                tbl = None if sc is None else sc.table(cfg, a.cycles, seed=1000 + s)
                r = simulate(cfg, w, cycles=a.cycles, seed=s, traffic=tbl)
                vals.append((r.f1, r.f2, r.max_skips, r.violation_rate))
                if sc is not None:
                    for m in segment_metrics(r, sc, a.cycles):
                        seg_rows.append({"senaryo": sname, "politika": pname, "tohum": s, **m})
                    if s == 0 and sname == "gün, kademeli":
                        example[pname] = r
            v = np.array(vals)
            rows.append({"senaryo": sname, "politika": pname,
                         "f1_ort": v[:, 0].mean(), "f1_std": v[:, 0].std(),
                         "f2_ort": v[:, 1].mean(), "f2_std": v[:, 1].std(),
                         "kisit_saglanan_%": 100 * np.mean(v[:, 2] <= MAX_SKIPS),
                         "ihlal_orani_%": 100 * v[:, 3].mean()})

    print("[3/4] ani geçişlerde toparlanma süresi ...", flush=True)
    rec_rows = []
    pairs = [("gece", "sabah"), ("sabah", "öğle"), ("öğle", "akşam"), ("akşam", "gece"), ("sabah", "akşam")]
    for x, y in pairs:
        sc = gecis(x, y, "ani")
        sw = sc.switches(a.cycles)[0][0]
        for pname, w in policies.items():
            rt = []
            for s in range(a.seeds):
                r = simulate(cfg, w, cycles=a.cycles, seed=s, traffic=sc.table(cfg, a.cycles, seed=2000 + s),
                             rec_win=max(a.cycles // 400, 1))
                rt.append(recovery_time(r, sw, a.cycles))
            rt = np.array(rt)
            rec_rows.append({"gecis": f"{x} → {y}", "politika": pname,
                             "toparlanma_medyan_cevrim": float(np.nanmedian(rt)) if np.isfinite(rt).any() else float("nan"),
                             "toparlanamayan_%": 100 * float(np.mean(~np.isfinite(rt)))})

    print("[4/4] çıktılar yazılıyor ...", flush=True)
    for name, data in (("ozet.csv", rows), ("bolumler.csv", seg_rows), ("toparlanma.csv", rec_rows)):
        with open(os.path.join(a.out, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)

    L = [f"# H2 — Dinamik trafik ({cfg.name}: {cfg.n_floors} kat, {cfg.n_elevators} asansör, p = {cfg.p})", "",
         f"Politikalar sabit p altında NSGA-II ile bulundu (HV = {res.hv:.3f}). Her hücre {a.seeds} tohumun ortalaması.", "",
         "| Senaryo | Politika | f1 | f2 | Kısıtı sağlayan koşu (%) | 4'ten fazla atlanan yolcu (%) |",
         "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        L.append(f"| {r['senaryo']} | {r['politika']} | {r['f1_ort']:.4f} | {r['f2_ort']:.4f} | "
                 f"{r['kisit_saglanan_%']:.0f} | {r['ihlal_orani_%']:.3f} |")
    L += ["", "## Ani geçişte toparlanma süresi (medyan, çevrim)", "",
          "| Geçiş | " + " | ".join(policies) + " |", "| --- |" + " --- |" * len(policies)]
    for x, y in pairs:
        cells = [next(r for r in rec_rows if r["gecis"] == f"{x} → {y}" and r["politika"] == p) for p in policies]
        L.append(f"| {x} → {y} | " + " | ".join(
            "—" if not np.isfinite(c["toparlanma_medyan_cevrim"]) else f"{c['toparlanma_medyan_cevrim']:.0f}"
            for c in cells) + " |")
    with open(os.path.join(a.out, "ozet.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sc = scenarios["gün, kademeli"]
        fig, ax = plt.subplots(figsize=(9, 3.8))
        shade = {"sabah": "#eef4fb", "öğle": "#f6f6f6", "akşam": "#fdf0e9", "gece": "#ececf3"}
        for start, end, kind in sc.boundaries(a.cycles):
            ax.axvspan(start, end, color=shade[kind], lw=0)
            ax.text((start + end) / 2, 1.02, kind, transform=ax.get_xaxis_transform(), ha="center",
                    fontsize=9, color="#555")
        colors = ["#257de0", "#f47230", "#00b894", "#7a7a7a"]
        for (pname, r), c in zip(example.items(), colors):
            x = (np.arange(len(r.wait_series)) + 0.5) * r.rec_win
            k = 5
            y = np.convolve(r.wait_series, np.ones(k) / k, mode="same")
            ax.plot(x, y, color=c, lw=1.8, label=pname)
        ax.set_xlabel("Çevrim")
        ax.set_ylabel("Bekleyen düğüm oranı")
        ax.set_xlim(0, a.cycles)
        ax.set_ylim(bottom=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.2))
        ax.set_title(f"{cfg.name}: gün boyunca bekleme (kademeli geçiş, tohum 0)", loc="left", fontsize=10, pad=18)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "gun_bekleme.png"), dpi=150)
        plt.close(fig)
    except Exception as e:
        print("grafik çizilemedi:", e)


if __name__ == "__main__":
    main()
