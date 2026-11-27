"""Statistics that respect the benchmark's clustering (M1, D-11).

Each benchmark item appears in 4 languages. The 4 versions share entities and SQL, so their outcomes are correlated:
treating 384 TEST questions as 384 independent draws overstates the sample size. Here the unit of resampling is the
item (cluster), and per-question outcomes are only summed within an item.

    accuracy CI     : cluster bootstrap — resample items with replacement, accuracy = sum(correct) / sum(n)
    paired test     : sign-flip permutation on per-item differences d_i = sum over languages (a_q - b_q).
                      Under H0 (systems exchangeable within each item) each d_i is equally likely to be +d_i or -d_i.
    design effect   : var(clustered mean) / var(naive mean); effective n = n / design effect
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

B, PERMS, SEED = 2000, 100_000, 0


def _by_item(correct: dict[str, int], item_of: dict[str, str]):
    s, n = defaultdict(int), defaultdict(int)
    for q, c in correct.items():
        s[item_of[q]] += c
        n[item_of[q]] += 1
    items = sorted(s)
    return np.array([s[i] for i in items], float), np.array([n[i] for i in items], float)


def naive_ci(correct: dict[str, int], b: int = B, seed: int = SEED) -> tuple[float, float]:
    x = np.array(list(correct.values()), float)
    idx = np.random.default_rng(seed).integers(0, len(x), (b, len(x)))
    m = x[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def cluster_ci(correct: dict[str, int], item_of: dict[str, str], b: int = B, seed: int = SEED) -> tuple[float, float]:
    s, n = _by_item(correct, item_of)
    idx = np.random.default_rng(seed).integers(0, len(s), (b, len(s)))
    m = s[idx].sum(1) / n[idx].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def design_effect(correct: dict[str, int], item_of: dict[str, str]) -> float:
    """Ratio of the cluster-robust variance of the mean to the i.i.d. variance (1 = no clustering)."""
    x = np.array(list(correct.values()), float)
    p, N = x.mean(), len(x)
    v_naive = p * (1 - p) / N
    s, n = _by_item(correct, item_of)
    k = len(s)
    v_cluster = k / (k - 1) * np.sum((s - p * n) ** 2) / N ** 2
    return float(v_cluster / v_naive) if v_naive else 1.0


def paired_cluster_test(a: dict[str, int], b: dict[str, int], item_of: dict[str, str],
                        perms: int = PERMS, seed: int = SEED) -> dict:
    qs = sorted(set(a) & set(b))
    d = defaultdict(int)
    for q in qs:
        d[item_of[q]] += a[q] - b[q]
    d = np.array(list(d.values()), float)
    obs = d.sum()
    signs = np.random.default_rng(seed).choice((-1.0, 1.0), (perms, len(d)))
    null = signs @ d
    p = (np.sum(np.abs(null) >= abs(obs) - 1e-9) + 1) / (perms + 1)
    diff = np.array([a[q] - b[q] for q in qs], float)
    # cluster-bootstrap CI of the accuracy difference
    items = defaultdict(list)
    for q in qs:
        items[item_of[q]].append(a[q] - b[q])
    sd = np.array([sum(v) for v in items.values()], float)
    sn = np.array([len(v) for v in items.values()], float)
    idx = np.random.default_rng(seed).integers(0, len(sd), (B, len(sd)))
    boot = sd[idx].sum(1) / sn[idx].sum(1)
    return {"n_questions": len(qs), "n_items": len(d), "wins": int((diff > 0).sum()), "losses": int((diff < 0).sum()),
            "diff_pp": round(100 * diff.mean(), 2),
            "diff_ci_pp": [round(100 * float(np.percentile(boot, 2.5)), 2), round(100 * float(np.percentile(boot, 97.5)), 2)],
            "p_cluster_permutation": float(p)}
