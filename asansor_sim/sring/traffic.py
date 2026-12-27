"""S-Ring için dinamik trafik (H2): düğüm ve zamana bağlı yolcu geliş olasılığı p_i(t).

Dört trafik tipi (raporun 4.1 bölümü):
  sabah  (yukarı tepe)  : gelişlerin çoğu giriş katında, yukarı yönde
  öğle   (karışık)      : giriş katından yukarı ve üst katlardan aşağı, iki yönlü
  akşam  (aşağı tepe)   : gelişlerin çoğu üst katlarda, aşağı yönde
  gece   (düşük)        : tüm düğümlerde düşük, eşit yoğunluk

Toplam yoğunluk `p * düğüm sayısı` (makaledeki sabit p ile aynı toplam) ve tipin payına göre
düğümlere dağıtılır. Geçişler ani (adım) ya da kademeli (doğrusal karışım) olabilir.
İsteğe bağlı çarpımsal log-normal gürültü gerçek trafikteki düzensizliği temsil eder.

Not: S-Ring'de bir düğüm yalnızca "yolcu var/yok" tutar; tek düğüme düşen olasılık ne kadar
yüksek olursa olsun orada en fazla bir bekleyen kayıt olur (modelin bilinen sınırlılığı).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import SRingConfig, node_floor_dir

TYPES = ("sabah", "öğle", "akşam", "gece")
TYPE_INDEX = {t: i for i, t in enumerate(TYPES)}

# tip -> (giriş katı yukarı payı, diğer yukarı düğümler payı, aşağı düğümler payı, toplam yoğunluk çarpanı)
SHARES = {
    "sabah": (0.70, 0.15, 0.15, 1.0),
    "öğle": (0.35, 0.25, 0.40, 1.0),
    "akşam": (0.05, 0.15, 0.80, 1.0),
    "gece": (None, None, None, 0.25),       # eşit dağılım, düşük yoğunluk
}
P_MAX = 0.95


def type_probs(kind: str, config: SRingConfig, p: float | None = None) -> np.ndarray:
    """Bir trafik tipinin düğüm başına geliş olasılıkları."""
    p = config.p if p is None else p
    n = config.n_nodes
    nodes = node_floor_dir(config.n_floors)
    lobby, up_s, down_s, level = SHARES[kind]
    total = p * n * level
    if lobby is None:
        return np.full(n, min(total / n, P_MAX))
    up_other = [k for k, (f, d) in enumerate(nodes) if d > 0 and f > 0]
    down = [k for k, (f, d) in enumerate(nodes) if d < 0]
    probs = np.zeros(n)
    probs[0] = total * lobby
    if up_other:
        probs[up_other] = total * up_s / len(up_other)
    else:                                   # 2 katlı binada diğer yukarı düğüm yok
        probs[0] += total * up_s
    probs[down] = total * down_s / len(down)
    return np.clip(probs, 0.0, P_MAX)


@dataclass
class Segment:
    kind: str
    share: float              # toplam sürenin payı


class DynamicTraffic:
    """Trafik tiplerinin zaman içindeki dizisi.

    transition: "ani" (adım değişimi) ya da "kademeli" (ramp payı kadar doğrusal geçiş)
    noise: çarpımsal log-normal gürültünün standart sapması (0 = gürültü yok)
    """

    def __init__(self, segments, transition: str = "ani", ramp: float = 0.04,
                 noise: float = 0.0, name: str = "senaryo", level: float = 1.0):
        if transition not in ("ani", "kademeli"):
            raise ValueError("transition 'ani' ya da 'kademeli' olmalı")
        for s in segments:
            if s.kind not in TYPE_INDEX:
                raise ValueError(f"bilinmeyen trafik tipi: {s.kind}")
        tot = sum(s.share for s in segments)
        self.segments = [Segment(s.kind, s.share / tot) for s in segments]
        self.transition, self.ramp, self.noise, self.name, self.level = transition, ramp, noise, name, level

    # --------------------------------------------------------------- zaman çizelgesi
    def boundaries(self, cycles: int):
        """Her bölümün [başlangıç, bitiş) çevrim aralığı."""
        out, t = [], 0.0
        for s in self.segments:
            out.append((int(round(t * cycles)), int(round((t + s.share) * cycles)), s.kind))
            t += s.share
        return out

    def switches(self, cycles: int):
        """Trafik tipinin değiştiği çevrimler: [(çevrim, önceki, sonraki), ...]"""
        b = self.boundaries(cycles)
        return [(b[i][0], b[i - 1][2], b[i][2]) for i in range(1, len(b)) if b[i - 1][2] != b[i][2]]

    def mixture(self, t: float) -> np.ndarray:
        """t ∈ [0, 1] anındaki tip karışım ağırlıkları (4 elemanlı)."""
        w = np.zeros(len(TYPES))
        starts = np.cumsum([0.0] + [s.share for s in self.segments])
        i = int(np.clip(np.searchsorted(starts, t, side="right") - 1, 0, len(self.segments) - 1))
        w[TYPE_INDEX[self.segments[i].kind]] = 1.0
        if self.transition == "kademeli" and i > 0:
            into = t - starts[i]
            if into < self.ramp:
                a = into / self.ramp
                w *= a
                w[TYPE_INDEX[self.segments[i - 1].kind]] += 1 - a
        return w

    def table(self, config: SRingConfig, cycles: int, seed: int = 0, n_blocks: int = 1000):
        """(olasılık tablosu [blok x düğüm], blok uzunluğu (çevrim), blok başına gerçek tip)."""
        n_blocks = max(1, min(n_blocks, cycles))
        block = int(np.ceil(cycles / n_blocks))
        n_blocks = int(np.ceil(cycles / block))
        base = np.stack([type_probs(k, config, config.p * self.level) for k in TYPES])  # (4, düğüm)
        tbl = np.empty((n_blocks, config.n_nodes))
        types = np.empty(n_blocks, dtype=np.int64)
        rng = np.random.default_rng(seed)
        for b in range(n_blocks):
            t = (b * block + block / 2) / cycles
            w = self.mixture(t)
            tbl[b] = w @ base
            types[b] = int(np.argmax(w))
            if self.noise > 0:
                tbl[b] *= np.exp(self.noise * rng.standard_normal(config.n_nodes) - self.noise ** 2 / 2)
        return np.clip(tbl, 0.0, P_MAX), block, types


# ------------------------------------------------------------------ hazır senaryolar
def gun(transition: str = "ani", noise: float = 0.0) -> DynamicTraffic:
    """Bir gün: gece -> sabah -> öğle -> akşam -> gece."""
    return DynamicTraffic([Segment("gece", 0.10), Segment("sabah", 0.25), Segment("öğle", 0.30),
                           Segment("akşam", 0.25), Segment("gece", 0.10)],
                          transition=transition, noise=noise, name=f"gün ({transition})")


def gecis(a: str, b: str, transition: str = "ani", noise: float = 0.0) -> DynamicTraffic:
    """Toparlanma süresi ölçümü için tek geçiş: ilk yarı a, ikinci yarı b."""
    return DynamicTraffic([Segment(a, 0.5), Segment(b, 0.5)], transition=transition,
                          noise=noise, name=f"{a} → {b} ({transition})")


def sabit(kind: str, noise: float = 0.0) -> DynamicTraffic:
    return DynamicTraffic([Segment(kind, 1.0)], noise=noise, name=f"sabit {kind}")


# ------------------------------------------------------------------ ölçümler
def _moving_average(x, k):
    if k <= 1:
        return np.asarray(x, dtype=float)
    c = np.cumsum(np.insert(np.asarray(x, dtype=float), 0, 0.0))
    out = np.empty(len(x))
    for i in range(len(x)):
        lo = max(0, i - k + 1)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def recovery_time(result, switch_cycle: int, segment_end: int, tol_rel: float = 0.15,
                  tol_abs: float = 0.01, smooth: int = 5, hold: int = 5) -> float:
    """Trafik değişiminden sonraki toparlanma süresi (çevrim).

    Yeni bölümün ikinci yarısındaki ortalama bekleme oranı "kararlı durum" kabul edilir.
    Hareketli ortalama bu değerin ±max(tol_abs, tol_rel·kararlı) bandına girip `hold`
    pencere boyunca kaldığı ilk an toparlanma anıdır. Bölüm içinde toparlanmazsa NaN.
    """
    w = result.rec_win
    s0, s1 = switch_cycle // w, max(segment_end // w, switch_cycle // w + 1)
    series = np.asarray(result.wait_series[s0:s1], dtype=float)
    if len(series) < 4:
        return float("nan")
    steady = series[len(series) // 2:].mean()
    band = max(tol_abs, tol_rel * steady)
    sm = _moving_average(series, smooth)
    inside = np.abs(sm - steady) <= band
    for i in range(len(series) - hold + 1):
        if inside[i:i + hold].all():
            return float(i * w)
    return float("nan")


def segment_metrics(result, traffic: DynamicTraffic, cycles: int):
    """Her trafik bölümü için ortalama bekleyen düğüm oranı (h1) ve durma oranı (h2)."""
    w = result.rec_win
    out = []
    for start, end, kind in traffic.boundaries(cycles):
        a, b = start // w, max(end // w, start // w + 1)
        out.append({"tip": kind, "başlangıç": start, "bitiş": end,
                    "h1": float(np.mean(result.wait_series[a:b])),
                    "h2": float(np.mean(result.stop_series[a:b]))})
    return out
