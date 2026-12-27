"""Politikaları farklı trafik senaryolarında karşılaştırır.

Çalıştırma:  python run_experiments.py
Çıktılar:    results/sonuclar.csv, results/ozet.md, results/gun_boyu_bekleme.png
"""
from __future__ import annotations

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from asansor_sim import (BuildingConfig, ETAPolicy, NearestCarPolicy, RandomPolicy,
                         Simulator, TrafficProfile)

SEEDS = [1, 2, 3, 4, 5]
OUT = "results"
COLORS = ["#257de0", "#f47230", "#00b894"]   # sabit sıra: politika 1, 2, 3


def policies():
    return [RandomPolicy(seed=0), NearestCarPolicy(), ETAPolicy()]


def scenarios():
    return [
        ("Sabah (up-peak)", TrafficProfile.constant("up_peak", 12)),
        ("Akşam (down-peak)", TrafficProfile.constant("down_peak", 12)),
        ("Gün ortası (katlar arası)", TrafficProfile.constant("interfloor", 8)),
        ("Ofis günü (dinamik)", TrafficProfile.office_day()),
    ]


KEYS = ["avg_wait_s", "p95_wait_s", "long_wait_pct", "avg_journey_s", "energy_kwh", "total_stops"]


def run_all(cfg):
    rows = []
    for sc_name, prof in scenarios():
        for pol in policies():
            for seed in SEEDS:
                m = Simulator(cfg, prof, seed=seed).run(pol)
                rows.append({"senaryo": sc_name, "politika": pol.name, "seed": seed, **m})
        print(f"bitti: {sc_name}")
    return rows


def write_outputs(cfg, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "sonuclar.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = [f"# Sonuç özeti\n",
             f"Bina: {cfg.n_floors} kat, {cfg.n_cars} asansör, kapasite {cfg.capacity} kişi. "
             f"Her hücre {len(SEEDS)} farklı seed'in ortalaması ± standart sapması.\n"]
    for sc_name, _ in scenarios():
        lines.append(f"\n## {sc_name}\n")
        lines.append("| Politika | Ort. bekleme (s) | %95 bekleme (s) | >60 s bekleyen (%) | Ort. yolculuk (s) | Enerji (kWh) | Duruş |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for pol in policies():
            sel = [r for r in rows if r["senaryo"] == sc_name and r["politika"] == pol.name]
            cells = []
            for k in KEYS:
                v = np.array([r[k] for r in sel], dtype=float)
                cells.append(f"{v.mean():.0f}" if k == "total_stops" else f"{v.mean():.1f} ± {v.std():.1f}")
            lines.append(f"| {pol.name} | " + " | ".join(cells) + " |")
    with open(os.path.join(OUT, "ozet.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot_day(cfg):
    prof = TrafficProfile.office_day()
    bin_s = 900
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 2.2], "hspace": 0.12})
    text, grid = "#333333", "#e6e6e6"

    # üst panel: trafik yoğunluğu
    ts = np.linspace(prof.t_start, prof.t_end - 1, 600)
    ax0.plot(ts / 3600, [prof.params(t)[0] for t in ts], color="#6b6b6b", lw=2)
    ax0.set_ylabel("Yolcu / dakika", color=text)
    ax0.set_title("Trafik gün içinde değişiyor", loc="left", fontsize=11, color=text)

    # alt panel: politikalara göre bekleme (5 seed ortalaması)
    for i, pol_factory in enumerate([lambda: RandomPolicy(0), NearestCarPolicy, ETAPolicy]):
        curves = []
        for seed in SEEDS:
            sim = Simulator(cfg, prof, seed=seed)
            pol = pol_factory()
            sim.run(pol)
            centers, avg, _ = sim.waits_by_time(bin_s)
            curves.append(avg)
        y = np.nanmean(np.vstack(curves), axis=0)
        x = centers / 3600
        ax1.plot(x, y, color=COLORS[i], lw=2, label=pol.name)
        if i == 0:
            peak_i = int(np.nanargmax(y))
            peak_x, peak_y = x[peak_i], y[peak_i]
    y_cap = 60
    ax1.set_ylim(0, y_cap)
    if peak_y > y_cap:
        ax1.annotate(f"Rastgele: sabah zirvesinde ~{peak_y:.0f} s (ölçek dışı)",
                     (peak_x, y_cap), xytext=(75, -22), textcoords="offset points",
                     fontsize=9, color=text, va="top",
                     arrowprops=dict(arrowstyle="-", color="#9c9c9c", lw=1))
    ax1.set_ylabel("Ortalama bekleme (s)", color=text)
    ax1.set_xlabel("Saat", color=text)
    ax1.set_title("Ortalama bekleme süresi, 15 dakikalık dilimler (5 seed ortalaması)",
                  loc="left", fontsize=11, color=text)
    ax1.legend(frameon=False, loc="upper right", ncol=3)
    ax1.set_xticks(range(8, 19))
    ax1.set_xticklabels([f"{h:02d}:00" for h in range(8, 19)])

    for ax in (ax0, ax1):
        ax.grid(axis="y", color=grid, lw=1)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#bdbdbd")
        ax.tick_params(colors=text, labelsize=9)
    ax0.set_ylim(bottom=0)
    ax1.set_xlim(prof.t_start / 3600, prof.t_end / 3600)
    fig.suptitle(f"Ofis günü simülasyonu — {cfg.n_floors} kat, {cfg.n_cars} asansör",
                 x=0.125, ha="left", fontsize=13, color=text, fontweight="bold")
    path = os.path.join(OUT, "gun_boyu_bekleme.png")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    print("grafik:", path)


if __name__ == "__main__":
    cfg = BuildingConfig()
    rows = run_all(cfg)
    write_outputs(cfg, rows)
    plot_day(cfg)
