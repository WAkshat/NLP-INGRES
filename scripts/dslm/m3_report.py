"""M3 report: baseline tables and paired tests from experiments/dslm/runs/m3_*.

    .venv-dslm/Scripts/python scripts/dslm/m3_report.py      -> experiments/dslm/m3_report.json (+ printed tables)
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.dslm.stats import cluster_ci, paired_cluster_test  # noqa: E402

RUNS = ROOT / "experiments/dslm/runs"
MODELS = {"qwen25c15_4bit": "Qwen2.5-Coder-1.5B (4-bit)", "qwen3_4b_4bit": "Qwen3-4B (4-bit)",
          "ollama_qwen3_8b": "qwen3:8b (Ollama Q4_K_M)"}
SPLITS = ["dev", "test_seen", "test_unseen", "hard_test_seen", "hard_test_unseen"]
LANGS = ["english", "hindi", "hinglish", "tamil"]


def load(name):
    p = RUNS / f"m3_{name}.jsonl"
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else None


def pct(rows, key):
    return round(100 * sum(bool(r[key]) for r in rows) / len(rows), 1) if rows else None


def ex_ci(rows):
    lo, hi = cluster_ci({r["id"]: int(r["correct"]) for r in rows}, {r["id"]: r["item_id"] for r in rows})
    return [round(100 * lo, 1), round(100 * hi, 1)]


rep = {"runs": {}, "paired": [], "probes": {}}
for key in MODELS:
    for k in (0, 3):
        rows = load(f"{key}_k{k}")
        if not rows or not (RUNS / f"m3_{key}_k{k}.summary.json").exists():   # unfinished run
            continue
        summ = json.loads((RUNS / f"m3_{key}_k{k}.summary.json").read_text(encoding="utf-8"))
        r = {"splits": {}, "lang_test": {}, "fail_test": {}, "speed": summ["speed"], "memory": summ["memory"]}
        for s in SPLITS:
            sub = [x for x in rows if x["split"] == s]
            if sub:
                r["splits"][s] = {"n": len(sub), "ex": pct(sub, "correct"), "ci": ex_ci(sub),
                                  "valid": pct(sub, "valid"), "fail": round(100 - pct(sub, "valid"), 1)}
        test = [x for x in rows if x["split"] in ("test_seen", "test_unseen")]
        for l in LANGS:
            sub = [x for x in test if x["language"] == l]
            r["lang_test"][l] = {"n": len(sub), "ex": pct(sub, "correct"), "valid": pct(sub, "valid")}
        r["fail_test"] = dict(Counter(x["failure"] or ("wrong_result" if not x["correct"] else "correct") for x in test))
        rep["runs"][f"{key}_k{k}"] = r

item_of = {}
for key in MODELS:
    for k in (0, 3):
        for x in load(f"{key}_k{k}") or []:
            item_of[x["id"]] = x["item_id"]


def cmp(a, b, split):
    ra, rb = load(a), load(b)
    if not ra or not rb:
        return
    ca = {x["id"]: int(x["correct"]) for x in ra if x["split"] == split}
    cb = {x["id"]: int(x["correct"]) for x in rb if x["split"] == split}
    if set(ca) & set(cb):
        rep["paired"].append({"a": a, "b": b, "split": split, **paired_cluster_test(ca, cb, item_of)})


for key in MODELS:                                     # H1: few-shot vs zero-shot, per model
    for s in ("test_seen", "test_unseen"):
        cmp(f"{key}_k3", f"{key}_k0", s)
for s in ("test_seen", "test_unseen"):                 # model comparison at k = 3
    cmp("qwen3_4b_4bit_k3", "qwen25c15_4bit_k3", s)
    cmp("ollama_qwen3_8b_k3", "qwen3_4b_4bit_k3", s)

for name in ("probe_indus11b_bf16_qonly", "probe_qwen25c15_4bit_qonly"):
    rows = load(name)
    if rows:
        rep["probes"][name] = {"n": len(rows), "sql_found": sum(x["pred_sql"] is not None for x in rows),
                               "parses": sum(bool(x["parse_ok"]) for x in rows), "executes": sum(bool(x["exec_ok"]) for x in rows),
                               "correct": sum(bool(x["correct"]) for x in rows),
                               "hit_max_tokens": sum(bool(x.get("hit_max_tokens")) for x in rows)}

(ROOT / "experiments/dslm/m3_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
for n, r in rep["runs"].items():
    print(n, {s: (v["ex"], v["ci"], v["valid"]) for s, v in r["splits"].items()})
    print("   lang", {l: v["ex"] for l, v in r["lang_test"].items()}, "| fail", r["fail_test"])
    print("   speed", {k: r["speed"][k] for k in ("latency_p50_s", "output_tokens_per_s", "hit_max_tokens")}, "| mem", r["memory"])
for p in rep["paired"]:
    print(f"{p['split']:12s} {p['a']:>22s} vs {p['b']:<22s} {p['wins']}/{p['losses']} diff {p['diff_pp']:+.1f} CI {p['diff_ci_pp']} p {p['p_cluster_permutation']:.2g}")
print(json.dumps(rep["probes"], indent=1))
