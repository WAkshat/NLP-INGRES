"""Re-analyse the existing pipeline results with item-clustered statistics (M1, D-11).

For every reported comparison: naive McNemar (as published) vs cluster permutation test; naive vs cluster-bootstrap CIs.
Also: v3 accuracy on the v2 seen/unseen subsets (v3 had all v1 TRAIN in its retrieval pool, so this measures the
difficulty mix of the two subsets, not structural novelty).

    .venv-dslm/Scripts/python scripts/dslm/m1_reanalysis.py
"""
import json
import sys
from pathlib import Path

from decimal import ROUND_HALF_UP, Decimal

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.dslm.stats import cluster_ci, design_effect, naive_ci, paired_cluster_test  # noqa: E402

P2 = ROOT / "experiments/pipeline_v2"
OUT = ROOT / "experiments/dslm/m1_reanalysis.json"
gold = [json.loads(l) for s in ("train", "dev", "test", "hard_test")
        for l in open(ROOT / f"data/benchmark/{s}.jsonl", encoding="utf-8")]
item_of = {r["id"]: r["item_id"] for r in gold}
split_of = {r["id"]: r["split"] for r in gold}


def load(name, path=P2):
    out = {}
    for l in open(path / f"{name}.jsonl", encoding="utf-8"):
        r = json.loads(l)
        out.setdefault(split_of[r["id"]], {})[r["id"]] = int(r["correct"])
    return out




def pct(k, n):
    """Percentage rounded half-up from exact counts (matches the published 312/384 = 81.3%)."""
    return float((Decimal(100 * k) / Decimal(n)).quantize(Decimal("0.1"), ROUND_HALF_UP))


runs = {n: load(n) for n in ("baseline_v1_rerun", "full", "v2", "v3", "v31", "v3_loio")}
runs["october_original"] = load("full", ROOT / "experiments/pipeline")
COMPARE = [("v3", "baseline_v1_rerun"), ("full", "baseline_v1_rerun"), ("v2", "full"), ("v3", "v2"), ("v31", "v3"),
           ("v3", "v3_loio"), ("baseline_v1_rerun", "october_original")]

acc, paired = {}, []
for name, by in runs.items():
    for split, c in by.items():
        if split == "train":
            continue
        lo, hi = naive_ci(c)
        clo, chi = cluster_ci(c, item_of)
        acc[f"{name}/{split}"] = {"n": len(c), "items": len({item_of[q] for q in c}),
                                  "acc": pct(sum(c.values()), len(c)),
                                  "ci_naive": [round(100 * lo, 1), round(100 * hi, 1)],
                                  "ci_cluster": [round(100 * clo, 1), round(100 * chi, 1)],
                                  "design_effect": round(design_effect(c, item_of), 2)}
for a, b in COMPARE:
    for split in ("dev", "test", "hard_test"):
        if split in runs[a] and split in runs[b]:
            r = paired_cluster_test(runs[a][split], runs[b][split], item_of)
            qs = set(runs[a][split]) & set(runs[b][split])
            r["p_naive_mcnemar"] = float(binomtest(r["wins"], r["wins"] + r["losses"]).pvalue) if r["wins"] + r["losses"] else 1.0
            paired.append({"a": a, "b": b, "split": split, **r})

# v3 on the v2 subsets
v2 = {s: {json.loads(l)["id"] for l in open(ROOT / f"data/benchmark/v2/{s}.jsonl", encoding="utf-8")}
      for s in ("test_seen", "test_unseen", "hard_test_seen", "hard_test_unseen")}
v3all = {q: c for by in runs["v3"].values() for q, c in by.items()}
on_v2 = {}
for s, ids in v2.items():
    c = {q: v3all[q] for q in ids if q in v3all}
    clo, chi = cluster_ci(c, item_of)
    on_v2[s] = {"n": len(c), "note": "v1 dev/test/hard questions only (v3 was not run on TRAIN)", "acc": pct(sum(c.values()), len(c)), "ci_cluster": [round(100 * clo, 1), round(100 * chi, 1)]}
# per-difficulty, to separate difficulty mix from novelty
diff_of = {r["id"]: r["difficulty"] for r in gold}
by_diff = {}
for s in ("test_seen", "test_unseen"):
    for d in sorted({diff_of[q] for q in v2[s]}):
        c = [v3all[q] for q in v2[s] if diff_of[q] == d and q in v3all]
        by_diff[f"{s}/{d}"] = {"n": len(c), "acc": pct(sum(c), len(c))}

res = {"accuracy": acc, "paired": paired, "v3_on_v2_subsets": on_v2, "v3_on_v2_by_difficulty": by_diff,
       "settings": {"bootstrap": 2000, "permutations": 100000, "seed": 0, "cluster": "item_id (4 languages)"}}
OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
for p in paired:
    print(f"{p['split']:9s} {p['a']:>17s} vs {p['b']:<17s} {p['wins']:3d}/{p['losses']:<3d} diff {p['diff_pp']:+6.2f} "
          f"CI {p['diff_ci_pp']}  p_naive {p['p_naive_mcnemar']:.2g}  p_cluster {p['p_cluster_permutation']:.2g}")
for k, v in acc.items():
    if k.split("/")[0] in ("v3", "baseline_v1_rerun"):
        print(k, v)
print(json.dumps(on_v2, indent=0)); print(json.dumps(by_diff, indent=0))
