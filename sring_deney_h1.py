"""H1 — Vodopija vd. (2022) sonuçlarının yeniden üretimi.

Örnekler:
  python sring_deney_h1.py                                  # C1-C3, 31 koşu, 100.000 çevrim (makale ayarı)
  python sring_deney_h1.py --configs C1 C2 C3 C4 C5 C6 --runs 31
  python sring_deney_h1.py --configs C3 --runs 5 --cycles 10000   # hızlı deneme

Çıktılar (results/h1/):
  kosular.csv            her koşunun HV, IGD+, süresi
  ozet.md                makaledeki Tablo 5/6 ile karşılaştırma + istatistik testleri
  cepheler.npz           her koşunun baskın olmayan çözümleri (f1, f2) ve ağırlıkları
  cephe_<C>.png          örnek Pareto cepheleri
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np

from asansor_sim.sring import CONFIGS
from asansor_sim.sring.optimize import (ALGORITHMS, PAPER_HV, PAPER_IGD, igd_plus, nondominated)
from asansor_sim.sring.stats import compare


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=["C1", "C2", "C3"])
    ap.add_argument("--algos", nargs="+", default=["NSGA-II", "RS"], choices=list(ALGORITHMS))
    ap.add_argument("--runs", type=int, default=31)
    ap.add_argument("--cycles", type=int, default=100_000)
    ap.add_argument("--out", default="results/h1")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    rows, fronts = [], {}
    t_all = time.time()
    for cname in a.configs:
        cfg = CONFIGS[cname]
        for algo in a.algos:
            for run in range(a.runs):
                r = ALGORITHMS[algo](cfg, seed=run, cycles=a.cycles)
                fronts[(cname, algo, run)] = r
                rows.append({"config": cname, "algo": algo, "run": run, "hv": r.hv,
                             "n_evals": r.n_evals, "n_feasible": r.n_feasible,
                             "front_size": len(r.front_F), "seconds": round(r.seconds, 1)})
                print(f"{cname} {algo:7s} koşu {run + 1:2d}/{a.runs}  HV={r.hv:.4f}  "
                      f"({r.seconds:.0f} s, toplam {(time.time() - t_all) / 60:.1f} dk)", flush=True)

    # IGD+: referans cephe = o konfigürasyondaki tüm koşuların birleşik baskın olmayan kümesi
    for cname in a.configs:
        allF = np.vstack([r.front_F for (c, _, _), r in fronts.items() if c == cname and len(r.front_F)])
        ref = nondominated(allF)
        for row in rows:
            if row["config"] == cname:
                r = fronts[(cname, row["algo"], row["run"])]
                row["igd_plus"] = igd_plus(r.front_F, ref)

    with open(os.path.join(a.out, "kosular.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(os.path.join(a.out, "cepheler.npz"), **{
        f"{c}_{al}_{ru}_F": r.front_F for (c, al, ru), r in fronts.items()}, **{
        f"{c}_{al}_{ru}_X": r.front_X for (c, al, ru), r in fronts.items()})

    lines = ["# H1 — Yeniden üretim özeti", "",
             f"{a.runs} koşu, {a.cycles:,} çevrim, makaledeki NSGA-II ayarları ve bütçe (fe = 2000·kat).",
             "Makale değerleri: Vodopija vd. (2022) Tablo 5 (HV) ve Tablo 6 (IGD+), 31 koşu, 100.000 çevrim.", "",
             "| Konf. | Algoritma | HV (bizim) | HV (makale) | IGD+ (bizim) | IGD+ (makale) | Süre/koşu (s) |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for cname in a.configs:
        for algo in a.algos:
            sel = [r for r in rows if r["config"] == cname and r["algo"] == algo]
            hv = np.array([r["hv"] for r in sel])
            ig = np.array([r["igd_plus"] for r in sel])
            sec = np.mean([r["seconds"] for r in sel])
            ph = PAPER_HV.get(cname, {}).get(algo)
            pi = PAPER_IGD.get(cname, {}).get(algo)
            lines.append(f"| {cname} | {algo} | {hv.mean():.3f} ± {hv.std():.3f} | "
                         f"{'—' if ph is None else f'{ph[0]:.2f} ± {ph[1]:.2f}'} | "
                         f"{ig.mean():.4f} ± {ig.std():.4f} | {'—' if pi is None else f'{pi:.4f}'} | {sec:.0f} |")
    lines += ["", "IGD+ referans cephesi bizim tüm koşularımızın birleşiminden hesaplandığı için",
              "makaledeki IGD+ ile mutlak değer olarak değil, sıralama olarak karşılaştırılmalıdır.", "",
              "## İstatistik (Wilcoxon işaretli sıra + Benjamini-Hochberg, α = 0.05)", ""]
    if a.runs >= 5 and len(a.algos) >= 2:
        for cname in a.configs:
            res = {al: [r["hv"] for r in rows if r["config"] == cname and r["algo"] == al] for al in a.algos}
            st = compare(res)
            if st["friedman"]:
                lines.append(f"- {cname} Friedman: χ² = {st['friedman']['chi2']:.2f}, p = {st['friedman']['p']:.4f}")
            for pr in st["pairs"]:
                lines.append(f"- {cname} HV {pr['a']} vs {pr['b']}: medyan fark {pr['median_diff']:+.4f}, "
                             f"düzeltilmiş p = {pr['p_adj']:.4f} → {'anlamlı' if pr['significant'] else 'anlamlı değil'}")
    else:
        lines.append("Test için en az 5 koşu ve 2 algoritma gerekir.")
    with open(os.path.join(a.out, "ozet.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        colors = {"NSGA-II": "#257de0", "RS": "#f47230"}
        for cname in a.configs:
            fig, ax = plt.subplots(figsize=(5.5, 4.2))
            for algo in a.algos:
                r = fronts[(cname, algo, 0)]
                if len(r.front_F):
                    F = r.front_F[np.argsort(r.front_F[:, 0])]
                    ax.step(F[:, 0], F[:, 1], where="post", color=colors.get(algo, "#00b894"), lw=2,
                            label=f"{algo} (HV {r.hv:.3f})")
                    ax.plot(F[:, 0], F[:, 1], "o", ms=3.5, color=colors.get(algo, "#00b894"))
            ax.set_xlabel("f1: bekleyen yolcu oranı")
            ax.set_ylabel("f2: durma oranı")
            ax.set_title(f"{cname}: {CONFIGS[cname].n_floors} kat, {CONFIGS[cname].n_elevators} asansör, "
                         f"p = {CONFIGS[cname].p} (koşu 1)", loc="left", fontsize=10)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.grid(color="#e6e6e6")
            ax.legend(frameon=False)
            fig.tight_layout()
            fig.savefig(os.path.join(a.out, f"cephe_{cname}.png"), dpi=150)
            plt.close(fig)
    except Exception as e:  # grafik isteğe bağlı
        print("grafik çizilemedi:", e)


if __name__ == "__main__":
    main()
