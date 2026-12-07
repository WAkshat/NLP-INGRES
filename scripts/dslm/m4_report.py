"""M4 report: fine-tuned Qwen3-4B (QLoRA r=16, k=0 prompt) vs the base model (k=0 and k=3), per seed and pooled.

    .venv-dslm/Scripts/python scripts/dslm/m4_report.py     -> experiments/dslm/m4_report.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.dslm.stats import cluster_ci, paired_cluster_test  # noqa: E402

RUNS = ROOT / "experiments/dslm/runs"
SPLITS = ["test_seen", "test_unseen", "hard_test_seen", "hard_test_unseen"]
LANGS = ["english", "hindi", "hinglish", "tamil"]


def load(name):
    p = RUNS / f"{name}.jsonl"
    return {json.loads(l)["id"]: json.loads(l) for l in open(p, encoding="utf-8")} if p.exists() else {}


def pct(xs):
    return round(100 * sum(xs) / len(xs), 1) if xs else None


base0, base3 = load("m3_qwen3_4b_4bit_k0"), load("m3_qwen3_4b_4bit_k3")
seeds = {s: load(f"m4_qwen3_4b_r16_s{s}_best_test") for s in (0, 1, 2)}
seeds = {s: r for s, r in seeds.items() if r and (RUNS / f"m4_qwen3_4b_r16_s{s}_best_test.summary.json").exists()}
item_of = {i: r["item_id"] for d in (base0, base3, *seeds.values()) for i, r in d.items()}
rep = {"seeds_done": sorted(seeds), "per_seed": {}, "paired": [], "by_language": {}, "seed_spread": {}}

for s, ft in seeds.items():
    rep["per_seed"][s] = {}
    for sp in SPLITS:
        rows = [r for r in ft.values() if r["split"] == sp]
        if rows:
            lo, hi = cluster_ci({r["id"]: int(r["correct"]) for r in rows}, item_of)
            rep["per_seed"][s][sp] = {"n": len(rows), "ex": pct([r["correct"] for r in rows]),
                                      "ci": [round(100 * lo, 1), round(100 * hi, 1)],
                                      "valid": pct([r["valid"] for r in rows])}
    for sp in ("test_seen", "test_unseen", "hard_test_seen", "hard_test_unseen"):
        for bname, base in (("base_k0", base0), ("base_k3", base3)):
            a = {i: int(r["correct"]) for i, r in ft.items() if r["split"] == sp}
            b = {i: int(base[i]["correct"]) for i in a if i in base}
            if b:
                rep["paired"].append({"seed": s, "vs": bname, "split": sp,
                                      **paired_cluster_test({i: a[i] for i in b}, b, item_of)})
for sp in ("test_seen", "test_unseen"):
    exs = [rep["per_seed"][s][sp]["ex"] for s in seeds if sp in rep["per_seed"][s]]
    if exs:
        m = sum(exs) / len(exs)
        sd = (sum((x - m) ** 2 for x in exs) / (len(exs) - 1)) ** 0.5 if len(exs) > 1 else None
        rep["seed_spread"][sp] = {"seeds": len(exs), "mean": round(m, 1), "sd": round(sd, 1) if sd is not None else None,
                                  "min": min(exs), "max": max(exs)}
for name, d in [("base_k0", base0), ("base_k3", base3)] + [(f"ft_s{s}", ft) for s, ft in seeds.items()]:
    rows = [r for r in d.values() if r["split"] in ("test_seen", "test_unseen")]
    rep["by_language"][name] = {l: pct([r["correct"] for r in rows if r["language"] == l]) for l in LANGS}

(ROOT / "experiments/dslm/m4_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
for s, v in rep["per_seed"].items():
    print("seed", s, {sp: (x["ex"], x["ci"], x["valid"]) for sp, x in v.items()})
for p in rep["paired"]:
    print(f"s{p['seed']} {p['split']:16s} FT vs {p['vs']}: {p['wins']}/{p['losses']} {p['diff_pp']:+.1f} {p['diff_ci_pp']} p={p['p_cluster_permutation']:.2g}")
print("spread", rep["seed_spread"])
print("lang", rep["by_language"])
