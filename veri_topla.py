"""Veri toplama: ayrıntılı simülatörde tüm politikaları tüm trafik senaryolarında tekrar tekrar çalıştırır.

  python veri_topla.py               # rapordaki gibi 31 tekrar
  python veri_topla.py --tekrar 5    # hızlı deneme
  python veri_topla.py --sring       # ayrıca S-Ring deneyleri (H1, H2, H3+H4; uzun sürer)

Aynı işlem arayüzdeki "Sonuçlar" sekmesinden düğmeyle de başlatılabilir.

Çıktılar (results/veri/):
  veriler.xlsx     hepsi tek Excel dosyasında (Özet, Koşular, İstatistik, Kat-saat, Yolcular)
  kosular.csv      her satır bir simülasyon koşusu (senaryo, politika, tekrar, tüm ölçümler)
  yolcular.csv     her satır bir yolcu (yalnızca 1. tekrar): geldiği kat, gittiği kat, bekleme, yolculuk
  ozet.json        arayüzün okuduğu özet
Her tekrarda bütün politikalar AYNI yolcularla karşılaşır (aynı seed), bu yüzden eşleştirilmiş test yapılabilir.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from asansor_sim import (BuildingConfig, ETALobbyParkPolicy, ETAPolicy, ETAReviewPolicy, NearestCarPolicy, RandomPolicy,
                         Simulator, TrafficProfile)
from asansor_sim.yapay_zeka import AIPolicy

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "veri"
POLICIES = {"Rastgele": lambda s: RandomPolicy(seed=s), "En yakın asansör": lambda s: NearestCarPolicy(),
            "ETA": lambda s: ETAPolicy(), "ETA + lobiye park": lambda s: ETALobbyParkPolicy(),
            "ETA, kararı güncelleyen": lambda s: ETAReviewPolicy()}
AI = ["Yapay zekâ, sayıyı bilmeyen", "Yapay zekâ, sayıyı bilen"]
for _aware, _name in enumerate(AI):              # eğitilmiş model varsa eklenir (yapay_zeka_egit.py)
    if AIPolicy.path(bool(_aware)).is_file():
        POLICIES[_name] = lambda s, aw=bool(_aware): AIPolicy(aw)
SCENARIOS = {
    "Sabah": lambda: TrafficProfile.constant("up_peak", 12),
    "Öğle": lambda: TrafficProfile.constant("mixed", 12),
    "Akşam": lambda: TrafficProfile.constant("down_peak", 12),
    "Gece": lambda: TrafficProfile.constant("night", 1, duration_s=4 * 3600),
    "Ofis günü": TrafficProfile.office_day,
}
DAY = "Ofis günü"
METRICS = {"avg_wait_s": "Ortalama bekleme (s)", "p95_wait_s": "%95 bekleme (s)", "max_wait_s": "En uzun bekleme (s)",
           "long_wait_pct": "60 s'den uzun bekleyen (%)", "avg_journey_s": "Ortalama toplam süre (s)",
           "energy_kwh": "Enerji (kWh, yaklaşık)", "total_stops": "Duruş sayısı"}


def one_run(cfg, sc, pol, seed):
    sim = Simulator(cfg, SCENARIOS[sc](), seed=seed)
    m = sim.run(POLICIES[pol](seed))
    row = {"senaryo": sc, "politika": pol, "tekrar": seed, **m}
    heat = None
    if sc == DAY:                         # kat x saat: gelen yolcu ve toplam bekleme
        h0 = int(sim.traffic.t_start // 3600)
        nh = int(np.ceil(sim.t_end / 3600)) - h0
        heat = np.zeros((2, cfg.n_floors, nh))
        for p in sim.passengers:
            h = int(p.t_arrive // 3600) - h0
            heat[0, p.origin, h] += 1
            heat[1, p.origin, h] += sim.wait_of(p)
        heat = (h0, heat)
    pax = []
    if seed == 1:
        for p in sim.passengers:
            pax.append({"senaryo": sc, "politika": pol, "yolcu": p.pid, "gelis_s": round(p.t_arrive, 1),
                        "bindigi_kat": p.origin, "indigi_kat": p.dest,
                        "asansor": "" if p.car is None else f"A{p.car + 1}",
                        "bekleme_s": "" if p.t_board is None else round(p.t_board - p.t_arrive, 1),
                        "yolculuk_s": "" if p.t_alight is None else round(p.t_alight - p.t_board, 1)})
    return row, heat, pax


def write_atomic(path, text):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def statistics(rows):
    from asansor_sim.sring.stats import compare
    out = []
    for sc in SCENARIOS:
        for key in ("avg_wait_s", "energy_kwh"):
            res = {p: [r[key] for r in rows if r["senaryo"] == sc and r["politika"] == p] for p in POLICIES}
            st = compare(res)
            for pr in st["pairs"]:
                out.append({"senaryo": sc, "olcum": METRICS[key], "A": pr["a"], "B": pr["b"],
                            "medyan_fark_A_eksi_B": pr["median_diff"], "p_duzeltilmis": pr["p_adj"],
                            "anlamli": "evet" if pr["significant"] else "hayır",
                            "friedman_p": st["friedman"]["p"]})
    return out


def write_xlsx(path, sheets):
    from openpyxl import Workbook
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter
    wb = Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        ws = wb.create_sheet(name)
        heads = list(rows[0])
        ws.append(heads)
        for r in rows:
            ws.append([r[h] for h in heads])
        for i, h in enumerate(heads, 1):
            ws.cell(1, i).font = Font(bold=True)
            ws.column_dimensions[get_column_letter(i)].width = max(12, min(len(str(h)) + 3, 30))
            if isinstance(rows[0][h], float):
                fmt = "0.0000" if h.startswith(("p_", "friedman")) else "0.00"
                for row in range(2, len(rows) + 2):
                    ws.cell(row, i).number_format = fmt
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
    wb.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tekrar", type=int, default=31)
    ap.add_argument("--katlar", type=int, default=12)
    ap.add_argument("--asansor", type=int, default=4)
    ap.add_argument("--kapasite", type=int, default=13)
    ap.add_argument("--sring", action="store_true", help="ardından S-Ring deneylerini de çalıştır")
    a = ap.parse_args()
    if a.tekrar < 2:
        ap.error("en az 2 tekrar gerekli")
    OUT.mkdir(parents=True, exist_ok=True)
    stop = OUT / "dur"
    stop.unlink(missing_ok=True)
    cfg = BuildingConfig(n_floors=a.katlar, n_cars=a.asansor, capacity=a.kapasite)
    jobs = [(sc, p, s) for s in range(1, a.tekrar + 1) for sc in SCENARIOS for p in POLICIES]
    rows, pax, heat, h0, t0 = [], [], {p: 0 for p in POLICIES}, 0, time.time()

    def progress(done, msg):
        el = time.time() - t0
        write_atomic(OUT / "ilerleme.json", json.dumps(
            {"done": done, "total": len(jobs), "elapsed": el,
             "eta": el / done * (len(jobs) - done) if done else None, "msg": msg}, ensure_ascii=False))

    progress(0, "başladı")
    print(f"{len(jobs)} simülasyon: {len(SCENARIOS)} senaryo x {len(POLICIES)} politika x {a.tekrar} tekrar", flush=True)
    with ProcessPoolExecutor() as ex:
        futs = [ex.submit(one_run, cfg, *j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            r, h, px = f.result()
            rows.append(r)
            pax += px
            if h is not None:
                h0 = h[0]
                heat[r["politika"]] = heat[r["politika"]] + h[1]
            if k % 5 == 0 or k == len(jobs):
                progress(k, "simülasyonlar çalışıyor")
            if k % 40 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)}  ({time.time() - t0:.0f} s)", flush=True)
            if stop.exists():
                stop.unlink()
                ex.shutdown(wait=False, cancel_futures=True)
                progress(k, "durduruldu; önceki sonuçlar korundu")
                print("Durduruldu; önceki sonuçlar değişmedi.")
                return
    progress(len(jobs), "istatistik ve Excel yazılıyor")
    si, pi = list(SCENARIOS), list(POLICIES)
    rows.sort(key=lambda r: (si.index(r["senaryo"]), pi.index(r["politika"]), r["tekrar"]))
    pax.sort(key=lambda r: (si.index(r["senaryo"]), pi.index(r["politika"]), r["yolcu"]))
    summary = []
    for sc in si:
        for p in pi:
            sel = [r for r in rows if r["senaryo"] == sc and r["politika"] == p]
            d = {"senaryo": sc, "politika": p}
            for key in METRICS:
                v = np.array([r[key] for r in sel], dtype=float)
                d[key] = float(np.nanmean(v))
                d[key + "_std"] = float(np.nanstd(v, ddof=1))
            summary.append(d)
    stats = statistics(rows)
    hours = [h0 + i for i in range(next(iter(heat.values())).shape[2])]
    heat_rows, heat_json = [], {}
    for p in pi:
        n, w = heat[p]
        with np.errstate(invalid="ignore", divide="ignore"):
            avg = np.where(n > 0, w / n, np.nan)
        heat_json[p] = [[None if np.isnan(x) else round(float(x), 2) for x in r] for r in avg]
        for f in range(cfg.n_floors):
            for i, h in enumerate(hours):
                heat_rows.append({"politika": p, "kat": f, "saat": h, "yolcu_tekrar_basina": float(n[f, i] / a.tekrar),
                                  "ort_bekleme_s": None if np.isnan(avg[f, i]) else float(avg[f, i])})
    arrivals = (heat[pi[0]][0] / a.tekrar).round(1).tolist()
    write_csv(OUT / "kosular.csv", rows)
    write_csv(OUT / "yolcular.csv", pax)
    nice = []
    for d in summary:
        r = {"senaryo": d["senaryo"], "politika": d["politika"]}
        for key, lab in METRICS.items():
            r[lab] = d[key]
            r[lab + " ± std"] = d[key + "_std"]
        nice.append(r)
    try:
        write_xlsx(OUT / "veriler.xlsx", {"Özet": nice, "Koşular": rows, "İstatistik": stats,
                                          "Kat-saat": heat_rows, "Yolcular": pax})
    except ImportError:
        print("openpyxl kurulu değil, Excel dosyası atlandı (pip install openpyxl)")
    write_atomic(OUT / "ozet.json", json.dumps(
        {"tekrar": a.tekrar, "bina": [cfg.n_floors, cfg.n_cars, cfg.capacity], "metrics": METRICS,
         "scenarios": si, "policies": pi, "summary": summary, "stats": stats, "hours": hours,
         "heat": heat_json, "arrivals": arrivals, "tarih": time.strftime("%d.%m.%Y %H:%M"),
         "n_kosu": len(rows), "n_yolcu": int(sum(r["n_passengers"] for r in rows))}, ensure_ascii=False))
    progress(len(jobs), "bitti")
    print(f"\n{'Senaryo':<11}{'Politika':<20}{'Bekleme (s)':>16}{'Enerji (kWh)':>16}")
    for d in summary:
        print(f"{d['senaryo']:<11}{d['politika']:<20}{d['avg_wait_s']:>9.1f} ± {d['avg_wait_s_std']:<4.1f}"
              f"{d['energy_kwh']:>9.1f} ± {d['energy_kwh_std']:<4.1f}")
    print(f"\nBitti ({time.time() - t0:.0f} s). Dosyalar: {OUT}")
    if a.sring:
        for cmd in (["sring_deney_h1.py", "--configs", "C1", "C2", "C3", "--runs", "31", "--cycles", "10000"],
                    ["sring_deney_h2.py", "--config", "C3"], ["sring_deney_h3_h4.py", "--config", "C3"]):
            print("\n>>> " + " ".join(cmd), flush=True)
            subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
