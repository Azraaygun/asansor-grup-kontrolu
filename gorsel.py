"""Canlı görsel arayüz: asansörleri ve bekleyen yolcuları izle.

Çalıştırma:  python gorsel.py

- Sol: bina. Her sütun bir asansör; kutunun içindeki sayı içerideki yolcu.
  Gri = boşta, mavi = hareket ediyor, yeşil = kapı açık.
  Soldaki ▲/▼ sayıları o katta yukarı/aşağı gitmek için bekleyen kişi sayısı.
- Sağ: anlık ölçümler ve bekleyen kişi sayısının zamanla değişimi.
- Alt: politika ve senaryo seçimi, hız ayarı, Başlat/Durdur ve Sıfırla.
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, RadioButtons, Slider

from asansor_sim import (BuildingConfig, ETAPolicy, NearestCarPolicy, RandomPolicy,
                         Simulator, TrafficProfile)
from asansor_sim.simulator import DOORS, IDLE, MOVING

POLICIES = {
    "Rastgele": lambda: RandomPolicy(seed=0),
    "En yakın asansör": NearestCarPolicy,
    "ETA": ETAPolicy,
}
SCENARIOS = {
    "Ofis günü (dinamik)": TrafficProfile.office_day,
    "Sabah (up-peak)": lambda: TrafficProfile.constant("up_peak", 12),
    "Akşam (down-peak)": lambda: TrafficProfile.constant("down_peak", 12),
    "Gün ortası": lambda: TrafficProfile.constant("interfloor", 8),
}
STATE_COLOR = {IDLE: "#b0b0b0", MOVING: "#257de0", DOORS: "#00b894"}
TEXT = "#333333"


def clock(t: float) -> str:
    t = int(t) % 86400
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


class App:
    def __init__(self, cfg: BuildingConfig, seed: int = 1):
        self.cfg, self.seed = cfg, seed
        self.policy_name = "ETA"
        self.scenario_name = "Ofis günü (dinamik)"
        self.running = False

        self.fig = plt.figure(figsize=(13, 8))
        self.fig.canvas.manager.set_window_title("Asansör Grup Kontrolü Simülasyonu")
        self.ax_b = self.fig.add_axes([0.04, 0.05, 0.46, 0.90])
        self.ax_info = self.fig.add_axes([0.56, 0.66, 0.42, 0.29])
        self.ax_plot = self.fig.add_axes([0.60, 0.37, 0.37, 0.20])

        ax_speed = self.fig.add_axes([0.66, 0.29, 0.28, 0.03])
        self.speed = Slider(ax_speed, "Hız", 1, 300, valinit=30, valstep=1,
                            valfmt="%d sn/kare")
        self.speed.label.set_color(TEXT)

        ax_pol = self.fig.add_axes([0.56, 0.04, 0.15, 0.19])
        ax_pol.set_title("Politika", fontsize=10, color=TEXT, loc="left")
        self.radio_pol = RadioButtons(ax_pol, list(POLICIES), active=list(POLICIES).index(self.policy_name))
        self.radio_pol.on_clicked(self.on_policy)

        ax_sc = self.fig.add_axes([0.72, 0.04, 0.16, 0.19])
        ax_sc.set_title("Senaryo", fontsize=10, color=TEXT, loc="left")
        self.radio_sc = RadioButtons(ax_sc, list(SCENARIOS), active=0)
        self.radio_sc.on_clicked(self.on_scenario)

        self.btn_run = Button(self.fig.add_axes([0.89, 0.14, 0.09, 0.07]), "Başlat")
        self.btn_run.on_clicked(self.toggle)
        self.btn_reset = Button(self.fig.add_axes([0.89, 0.05, 0.09, 0.07]), "Sıfırla")
        self.btn_reset.on_clicked(lambda _: self.reset())

        self.reset()
        self.anim = FuncAnimation(self.fig, self.update, interval=50, cache_frame_data=False)

    # ---------------------------------------------------------------- kurulum
    def reset(self):
        self.sim = Simulator(self.cfg, SCENARIOS[self.scenario_name](), seed=self.seed)
        self.policy = POLICIES[self.policy_name]()
        self.hist_t, self.hist_wait = [], []
        self._last_t, self._last_cum = self.sim.t, 0.0
        self._draw_building()
        self._draw_plot()
        self.refresh()

    def _draw_building(self):
        ax, F, C = self.ax_b, self.cfg.n_floors, self.cfg.n_cars
        ax.clear()
        ax.set_xlim(-2.4, C + 0.1)
        ax.set_ylim(-0.6, F - 0.4)
        ax.axis("off")
        for f in range(F):
            ax.axhline(f - 0.5, color="#e6e6e6", lw=1, zorder=0)
            ax.text(-2.35, f, "Zemin" if f == 0 else f"Kat {f}", va="center",
                    fontsize=9, color=TEXT)
        for c in range(C):
            ax.add_patch(Rectangle((c + 0.1, -0.5), 0.8, F, facecolor="#f5f5f5",
                                   edgecolor="#d0d0d0", zorder=0))
            ax.text(c + 0.5, F - 0.45, f"A{c + 1}", ha="center", va="bottom",
                    fontsize=10, color=TEXT, fontweight="bold")
        self.car_patches, self.car_texts = [], []
        for c in range(C):
            p = Rectangle((c + 0.18, -0.4), 0.64, 0.8, facecolor=STATE_COLOR[IDLE],
                          edgecolor="white", lw=2, zorder=2)
            ax.add_patch(p)
            self.car_patches.append(p)
            self.car_texts.append(ax.text(c + 0.5, 0, "", ha="center", va="center",
                                          fontsize=10, color="white", fontweight="bold", zorder=3))
        self.wait_texts = [ax.text(-1.1, f, "", va="center", fontsize=9, color=TEXT)
                           for f in range(F)]
        legend = [Rectangle((0, 0), 1, 1, color=STATE_COLOR[s]) for s in (IDLE, MOVING, DOORS)]
        ax.legend(legend, ["Boşta", "Hareket", "Kapı açık"], loc="lower center",
                  bbox_to_anchor=(0.6, -0.06), ncol=3, frameon=False, fontsize=9)

    def _draw_plot(self):
        ax = self.ax_plot
        ax.clear()
        (self.line,) = ax.plot([], [], color="#257de0", lw=2)
        ax.set_title("Bekleyen kişi sayısı (30 sn ortalaması)", loc="left", fontsize=10, color=TEXT)
        t0, t1 = self.sim.traffic.t_start, self.sim.t_end
        step = 3600 if t1 - t0 > 4 * 3600 else 600
        ticks = [t for t in range(int(t0 // step * step), int(t1) + 1, step) if t0 <= t <= t1]
        ax.set_xticks([t / 3600 for t in ticks])
        ax.set_xticklabels([clock(t)[:5] for t in ticks])
        ax.set_xlim(t0 / 3600, t1 / 3600)
        ax.set_ylim(0, 5)
        ax.set_xlabel("Saat", fontsize=9, color=TEXT)
        ax.grid(axis="y", color="#e6e6e6")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=8, colors=TEXT)

    # ------------------------------------------------------------- olaylar
    def on_policy(self, label):
        self.policy_name = label
        self.reset()

    def on_scenario(self, label):
        self.scenario_name = label
        self.reset()

    def toggle(self, _event=None):
        if self.sim.done:
            self.reset()
        self.running = not self.running
        self.btn_run.label.set_text("Durdur" if self.running else "Başlat")

    # ---------------------------------------------------------- güncelleme
    def update(self, _frame=None):
        if self.running:
            steps = max(1, int(self.speed.val / self.cfg.dt))
            for _ in range(steps):
                if self.sim.done:
                    self.running = False
                    self.btn_run.label.set_text("Başlat")
                    break
                self.sim.step(self.policy)
        self.refresh()
        return []

    def refresh(self):
        sim, cfg = self.sim, self.cfg
        for car, patch, txt in zip(sim.cars, self.car_patches, self.car_texts):
            y = car.floor + (car.dir * car.progress / cfg.floor_time if car.state == MOVING else 0)
            patch.set_y(y - 0.4)
            patch.set_facecolor(STATE_COLOR[car.state])
            txt.set_position((car.cid + 0.5, y))
            txt.set_text(str(car.load) if car.load else "")
        for f, txt in enumerate(self.wait_texts):
            up, down = len(sim.waiting[(f, 1)]), len(sim.waiting[(f, -1)])
            parts = ([f"▲{up}"] if up else []) + ([f"▼{down}"] if down else [])
            txt.set_text("  ".join(parts))
            txt.set_color("#d03b3b" if up + down >= 5 else TEXT)

        # zaman serisi: her 30 simülasyon saniyesinde, o aralıktaki ortalama bekleyen sayısı
        if sim.t - self._last_t >= 30:
            avg_waiting = (sim.cum_wait - self._last_cum) / (sim.t - self._last_t)
            self._last_t, self._last_cum = sim.t, sim.cum_wait
            self.hist_t.append(sim.t / 3600)
            self.hist_wait.append(avg_waiting)
            self.line.set_data(self.hist_t, self.hist_wait)
            self.ax_plot.set_ylim(0, max(5, max(self.hist_wait) * 1.2))

        m = sim.metrics()
        rate = sim.traffic.params(sim.t)[0]
        ax = self.ax_info
        ax.clear()
        ax.axis("off")
        durum = "Bitti" if sim.done else ("Çalışıyor" if self.running else "Durdu")
        lines = [
            (f"Saat {clock(sim.t)}", 16, "bold"),
            (f"{self.policy_name}  ·  {self.scenario_name}  ·  {durum}", 10, "normal"),
            ("", 6, "normal"),
            (f"Trafik yoğunluğu: {rate:.1f} yolcu/dk", 11, "normal"),
            (f"Gelen yolcu: {m.get('n_passengers', 0)}   ·   Şu an bekleyen: {sim.n_waiting()}", 11, "normal"),
            (f"Ortalama bekleme: {m.get('avg_wait_s', 0):.1f} s   ·   En uzun: {m.get('max_wait_s', 0):.0f} s", 11, "normal"),
            (f"60 s'den uzun bekleyen: %{m.get('long_wait_pct', 0):.1f}", 11, "normal"),
            (f"Enerji: {sum(c.energy_kj for c in sim.cars) / 3600:.2f} kWh   ·   Duruş: {sum(c.stops for c in sim.cars)}", 11, "normal"),
        ]
        y = 1.0
        for text, size, weight in lines:
            ax.text(0, y, text, fontsize=size, fontweight=weight, color=TEXT, va="top",
                    transform=ax.transAxes)
            y -= size / 110 + 0.03


def main():
    ap = argparse.ArgumentParser(description="Asansör simülasyonu görsel arayüzü")
    ap.add_argument("--katlar", type=int, default=12, help="kat sayısı")
    ap.add_argument("--asansor", type=int, default=4, help="asansör sayısı")
    ap.add_argument("--kapasite", type=int, default=13, help="kabin kapasitesi")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    cfg = BuildingConfig(n_floors=a.katlar, n_cars=a.asansor, capacity=a.kapasite)
    app = App(cfg, seed=a.seed)
    plt.show()
    return app


if __name__ == "__main__":
    main()
