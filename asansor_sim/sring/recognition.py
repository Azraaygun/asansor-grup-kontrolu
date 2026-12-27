"""Trafik tanıma ve kısa vadeli tahmin (H3).

Veri: S-Ring simülasyonundan pencere (blok) başına düğüm gruplarına göre yolcu geliş hızları
(giriş katı yukarı, diğer yukarı, aşağı) ve o penceredeki gerçek trafik tipi.
Özellikler nedenseldir: t penceresinin tahmini yalnızca t-1 ve öncesine bakar.

Tanıma (sınıflandırma): YSA (MLP), rastgele orman  -> doğruluk, makro F1
Tahmin (h pencere sonrası toplam geliş hızı): son değer, ARIMA, rastgele orman, YSA, LSTM
(LSTM için PyTorch gerekir; kurulu değilse atlanır)  -> ortalama mutlak hata (MAE)
"""
from __future__ import annotations

import numpy as np

from .model import SRingConfig, node_floor_dir, simulate
from .traffic import TYPES, DynamicTraffic, Segment, gun

GROUPS = ("giriş katı ▲", "diğer ▲", "▼")


def group_rates(arrivals: np.ndarray, config: SRingConfig, window_cycles: int) -> np.ndarray:
    """(pencere, düğüm) geliş sayıları -> (pencere, 3) düğüm başına çevrim başına geliş hızı."""
    nodes = node_floor_dir(config.n_floors)
    up_other = [k for k, (f, d) in enumerate(nodes) if d > 0 and f > 0]
    down = [k for k, (f, d) in enumerate(nodes) if d < 0]
    G = np.zeros((arrivals.shape[0], 3))
    G[:, 0] = arrivals[:, 0]
    if up_other:
        G[:, 1] = arrivals[:, up_other].sum(1) / len(up_other)
    G[:, 2] = arrivals[:, down].sum(1) / len(down)
    return G / window_cycles


def random_day(rng, transition: str, noise: float) -> DynamicTraffic:
    """Sırası rastgele bir trafik dizisi (sınıflandırıcı günün saatini ezberlemesin)."""
    kinds = list(rng.permutation(TYPES)) + list(rng.choice(TYPES, size=2))
    shares = rng.uniform(0.08, 0.25, size=len(kinds))
    return DynamicTraffic([Segment(k, s) for k, s in zip(kinds, shares)], transition=transition,
                          noise=noise, name="rastgele gün")


def collect(config: SRingConfig, weights, n_series: int, cycles: int, seed: int = 0, n_blocks: int = 1000):
    """Simülasyonla veri üretir. Dönen: [(G (pencere x 3), tip (pencere), blok), ...]"""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_series):
        transition = str(rng.choice(["ani", "kademeli"]))
        noise = float(rng.choice([0.0, 0.2, 0.4]))
        # yarısı gerçekçi gün sırası, yarısı rastgele sıra
        tr = gun(transition, noise=noise) if i % 2 == 0 else random_day(rng, transition, noise)
        tbl, block, types = tr.table(config, cycles, seed=int(rng.integers(1 << 30)), n_blocks=n_blocks)
        r = simulate(config, weights, cycles=cycles, seed=int(rng.integers(1 << 30)), traffic=(tbl, block, types),
                     rec_win=block)
        G = group_rates(r.arrivals, config, block)
        out.append((G, types[:len(G)], block))
    return out


def lag_features(G: np.ndarray, lags: int) -> np.ndarray:
    """t penceresi için [t-lags, t-1] pencerelerinin değerleri + bunların ortalaması (nedensel)."""
    T, k = G.shape
    pad = np.vstack([np.repeat(G[:1], lags, axis=0), G])
    feats = [pad[lags - j - 1: lags - j - 1 + T] for j in range(lags)]   # t-1, t-2, ...
    X = np.concatenate(feats + [np.mean(feats, axis=0)], axis=1)
    return X


# ------------------------------------------------------------------ tanıma
def recognition_experiment(train, test, lags: int = 10, seed: int = 0):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    Xtr = np.vstack([lag_features(G, lags) for G, _, _ in train])
    ytr = np.concatenate([y for _, y, _ in train])
    models = {
        "YSA (MLP)": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=600, random_state=seed)),
        "Rastgele orman": RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=seed, n_jobs=-1),
    }
    results, preds = {}, {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        yp_all, yt_all = [], []
        preds[name] = []
        for G, y, _ in test:
            yp = m.predict(lag_features(G, lags))
            preds[name].append(yp)
            yp_all.append(yp)
            yt_all.append(y)
        yp_all, yt_all = np.concatenate(yp_all), np.concatenate(yt_all)
        results[name] = {"doğruluk": float(accuracy_score(yt_all, yp_all)),
                         "makro F1": float(f1_score(yt_all, yp_all, average="macro"))}
    return results, preds


# ------------------------------------------------------------------ tahmin
def _target(G):
    return G.sum(axis=1)      # toplam geliş hızı (üç grubun toplamı)


def forecasting_experiment(train, test, horizon: int = 5, lags: int = 10, seed: int = 0):
    """t-1'e kadar bilinenle t+horizon-1 penceresinin toplam geliş hızını tahmin et."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def xy(series_list):
        X, Y = [], []
        for G, _, _ in series_list:
            F = lag_features(G, lags)
            y = _target(G)
            T = len(y)
            idx = np.arange(0, T - horizon + 1)
            X.append(F[idx])
            Y.append(y[idx + horizon - 1])
        return np.vstack(X), np.concatenate(Y)

    Xtr, Ytr = xy(train)
    Xte, Yte = xy(test)
    res = {}
    # son değer (t-1) — saf taban
    res["Son değer"] = float(mean_absolute_error(Yte, Xte[:, :3].sum(1)))
    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=seed, n_jobs=-1).fit(Xtr, Ytr)
    res["Rastgele orman"] = float(mean_absolute_error(Yte, rf.predict(Xte)))
    mlp = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=800, random_state=seed)).fit(Xtr, Ytr)
    res["YSA (MLP)"] = float(mean_absolute_error(Yte, mlp.predict(Xte)))
    res["ARIMA"] = _arima_mae(train, test, horizon)
    res["LSTM"] = _lstm_mae(train, test, horizon, lags, seed)
    return res


def _arima_mae(train, test, horizon):
    """ARIMA(2,0,1): parametreler eğitim serisinde kestirilir, test serilerine sabit parametreyle uygulanır."""
    try:
        from statsmodels.tsa.arima.model import ARIMA
    except ImportError:
        return float("nan")
    y_train = np.concatenate([_target(G) for G, _, _ in train[:4]])
    fit = ARIMA(y_train, order=(2, 0, 1)).fit()
    errs = []
    for G, _, _ in test:
        y = _target(G)
        r = fit.apply(y)
        # her t için t-1'e kadar bilgiyle horizon adım ilerisi
        for t in range(1, len(y) - horizon + 1, 10):
            fc = r.get_prediction(start=t, end=t + horizon - 1, dynamic=0).predicted_mean
            errs.append(abs(fc[-1] - y[t + horizon - 1]))
    return float(np.mean(errs))


def _lstm_mae(train, test, horizon, lags, seed):
    try:
        import torch
        from torch import nn
    except ImportError:
        return float("nan")            # PyTorch kurulu değil
    torch.manual_seed(seed)

    def windows(series_list):
        X, Y = [], []
        for G, _, _ in series_list:
            y = _target(G)
            for t in range(lags, len(y) - horizon + 1):
                X.append(G[t - lags:t])
                Y.append(y[t + horizon - 1])
        return torch.tensor(np.array(X), dtype=torch.float32), torch.tensor(np.array(Y), dtype=torch.float32)

    Xtr, Ytr = windows(train)
    Xte, Yte = windows(test)
    mu, sd = Xtr.mean((0, 1)), Xtr.std((0, 1)) + 1e-6
    ym, ys = Ytr.mean(), Ytr.std() + 1e-6

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(3, 32, batch_first=True)
            self.head = nn.Linear(32, 1)

        def forward(self, x):
            h, _ = self.lstm(x)
            return self.head(h[:, -1]).squeeze(-1)

    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    Xn, Yn = (Xtr - mu) / sd, (Ytr - ym) / ys
    for _ in range(15):
        perm = torch.randperm(len(Xn))
        for i in range(0, len(Xn), 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            loss = nn.functional.mse_loss(net(Xn[b]), Yn[b])
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = net((Xte - mu) / sd) * ys + ym
    return float((pred - Yte).abs().mean())
