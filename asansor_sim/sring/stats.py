"""İstatistiksel karşılaştırma (makaledeki yöntem): Friedman testi, ardından
eşleştirilmiş Wilcoxon işaretli sıra testleri ve Benjamini-Hochberg düzeltmesi (alfa = 0.05)."""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy import stats


def benjamini_hochberg(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(adj, 1.0)
    return out


def compare(results: dict, alpha: float = 0.05) -> dict:
    """results: {algoritma: [koşu başına değer]} (aynı uzunlukta, eşleştirilmiş).

    Dönen sözlük: Friedman (>= 3 algoritma) ve çiftli Wilcoxon sonuçları.
    """
    names = list(results)
    data = [np.asarray(results[k], dtype=float) for k in names]
    out = {"friedman": None, "pairs": []}
    if len(names) >= 3:
        chi2, p = stats.friedmanchisquare(*data)
        out["friedman"] = {"chi2": float(chi2), "p": float(p), "significant": bool(p < alpha)}
    raw = []
    for (i, a), (j, b) in combinations(enumerate(names), 2):
        diff = data[i] - data[j]
        if np.allclose(diff, 0):
            p = 1.0
        else:
            p = float(stats.wilcoxon(data[i], data[j], zero_method="zsplit").pvalue)
        raw.append((a, b, p, float(np.median(diff))))
    adj = benjamini_hochberg([r[2] for r in raw])
    for (a, b, p, med), pa in zip(raw, adj):
        out["pairs"].append({"a": a, "b": b, "p": p, "p_adj": float(pa),
                             "median_diff": med, "significant": bool(pa < alpha)})
    return out
