"""M5: post-generation pipeline (value snapping) on saved predictions; no regeneration (src/dslm/postgen.py).

Inputs: saved predictions of the base model (M3: k = 0, k = 3), the qwen3:8b reference (k = 3) and the fine-tuned
seeds (M4), plus cached place links (m5_places.py). Outputs: experiments/dslm/runs/m5_snap_<run>.jsonl and
experiments/dslm/m5_pipeline.json (EX raw vs snapped, paired tests, error categories, seed spread).

    .venv-dslm/Scripts/python scripts/dslm/m5_pipeline.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.dslm.harness import load_split  # noqa: E402
from src.dslm.postgen import error_category, snap_row  # noqa: E402
from src.dslm.stats import cluster_ci, paired_cluster_test  # noqa: E402
from src.pipeline.values import ValueSnapper  # noqa: E402
from src.utils.safe_sql import connect_ro  # noqa: E402

RUNS = ROOT / "experiments/dslm/runs"
SPLITS = ["test_seen", "test_unseen", "hard_test_seen", "hard_test_unseen"]
SOURCES = {"base_k0": "m3_qwen3_4b_4bit_k0", "base_k3": "m3_qwen3_4b_4bit_k3", "qwen3_8b_k3": "m3_ollama_qwen3_8b_k3",
           "ft_s0": "m4_qwen3_4b_r16_s0_best_test", "ft_s1": "m4_qwen3_4b_r16_s1_best_test", "ft_s2": "m4_qwen3_4b_r16_s2_best_test"}
con = connect_ro(ROOT / "data/processed/ingres.db")
snapper = ValueSnapper(con)
gold = {r["id"]: r for s in SPLITS for r in load_split(s)}
places = json.loads((ROOT / "experiments/dslm/m5_places.json").read_text(encoding="utf-8"))
item_of = {i: g["item_id"] for i, g in gold.items()}


def pct(xs):
    return round(100 * sum(xs) / len(xs), 1) if xs else None


raw, snapped = {}, {}
for name, run in SOURCES.items():
    p = RUNS / f"{run}.jsonl"
    if not p.exists() or not (RUNS / f"{run}.summary.json").exists():
        continue
    rows = [json.loads(l) for l in open(p, encoding="utf-8")]
    rows = [r for r in rows if r["split"] in SPLITS]
    raw[name] = {r["id"]: r for r in rows}
    snapped[name] = {r["id"]: snap_row(r, gold[r["id"]], places[r["id"]], snapper, con) for r in rows}
    with open(RUNS / f"m5_snap_{run}.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in snapped[name].values())

rep = {"runs": {}, "paired": [], "errors": {}, "ft_seed_spread": {}}
for name in raw:
    rep["runs"][name] = {}
    for sp in SPLITS:
        a = [r for r in raw[name].values() if r["split"] == sp]
        if not a:
            continue
        b = [snapped[name][r["id"]] for r in a]
        lo, hi = cluster_ci({r["id"]: int(r["correct"]) for r in b}, item_of)
        rep["runs"][name][sp] = {"n": len(a), "ex_raw": pct([r["correct"] for r in a]), "ex_snapped": pct([r["correct"] for r in b]),
                                 "ci_snapped": [round(100 * lo, 1), round(100 * hi, 1)],
                                 "queries_changed": sum(bool(r["snap_changes"]) for r in b),
                                 "valid_raw": pct([r["valid"] for r in a]), "valid_snapped": pct([r["valid"] for r in b])}
        ca = {r["id"]: int(r["correct"]) for r in a}
        cb = {r["id"]: int(r["correct"]) for r in b}
        rep["paired"].append({"comparison": f"{name}: snapped vs raw", "split": sp, **paired_cluster_test(cb, ca, item_of)})
    for kind, src in (("raw", raw), ("snapped", snapped)):
        wrong = [r for r in src[name].values() if r["split"] in ("test_seen", "test_unseen") and r["valid"] and not r["correct"]]
        rep["errors"].setdefault(name, {})[kind] = {"valid_but_wrong": len(wrong),
                                                    **Counter(error_category(r["pred_sql"], gold[r["id"]]["sql"]) for r in wrong)}
for s in [n for n in snapped if n.startswith("ft_")]:
    for sp in ("test_seen", "test_unseen", "hard_test_seen", "hard_test_unseen"):
        for base in ("base_k3", "qwen3_8b_k3"):
            if base not in snapped:
                continue
            a = {i: int(r["correct"]) for i, r in snapped[s].items() if r["split"] == sp}
            b = {i: int(snapped[base][i]["correct"]) for i in a if i in snapped[base]}
            if b:
                rep["paired"].append({"comparison": f"{s}+snap vs {base}+snap", "split": sp,
                                      **paired_cluster_test({i: a[i] for i in b}, b, item_of)})
for sp in ("test_seen", "test_unseen"):
    for kind in ("ex_raw", "ex_snapped"):
        xs = [rep["runs"][s][sp][kind] for s in rep["runs"] if s.startswith("ft_") and sp in rep["runs"][s]]
        if xs:
            m = sum(xs) / len(xs)
            sd = (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else None
            rep["ft_seed_spread"].setdefault(sp, {})[kind] = {"seeds": len(xs), "mean": round(m, 1),
                                                               "sd": round(sd, 1) if sd is not None else None, "values": xs}
(ROOT / "experiments/dslm/m5_pipeline.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
for n, v in rep["runs"].items():
    print(n, {sp: (x["ex_raw"], "->", x["ex_snapped"], f"chg {x['queries_changed']}") for sp, x in v.items()})
for p in rep["paired"]:
    print(f"{p['comparison']:32s} {p['split']:16s} {p['wins']}/{p['losses']} {p['diff_pp']:+.1f} {p['diff_ci_pp']} p={p['p_cluster_permutation']:.2g}")
print("errors", json.dumps(rep["errors"]))
print("spread", json.dumps(rep["ft_seed_spread"]))
