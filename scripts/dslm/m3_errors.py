"""M3 error analysis of wrong (but executable) answers on test_seen + test_unseen.

Checks applied in order to each valid-but-wrong prediction (first match wins):
  year       the set of 'YYYY-YYYY' labels differs from the gold query's
  place      a quoted gold literal other than years/categories is missing from the prediction (exact spelling)
  other      none of the above (wrong logic, column, aggregation, filter value...)

    .venv-dslm/Scripts/python scripts/dslm/m3_errors.py
"""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
gold = {}
for s in ("test_seen", "test_unseen"):
    for l in open(ROOT / f"data/benchmark/v2/{s}.jsonl", encoding="utf-8"):
        r = json.loads(l)
        gold[r["id"]] = r
YEAR = re.compile(r"'(\d{4}-\d{4})'")
CATS = {"Safe", "Semi-Critical", "Critical", "Over-Exploited", "Saline", "Hilly Area", "BLOCK", "TALUK", "TEHSIL", "MANDAL", "FIRKA"}
LIT = re.compile(r"'([^']+)'")


def category(pred, g):
    if set(YEAR.findall(pred)) != set(YEAR.findall(g["sql"])):
        return "year"
    places = {x for x in LIT.findall(g["sql"]) if not YEAR.fullmatch(f"'{x}'") and x not in CATS}
    if any(f"'{p}'" not in pred for p in places):
        return "place"
    return "other"


out = {}
for name in ("qwen25c15_4bit_k3", "qwen3_4b_4bit_k3", "ollama_qwen3_8b_k3"):
    rows = [json.loads(l) for l in open(ROOT / f"experiments/dslm/runs/m3_{name}.jsonl", encoding="utf-8")]
    wrong = [r for r in rows if r["id"] in gold and r["valid"] and not r["correct"]]
    c = Counter(category(r["pred_sql"], gold[r["id"]]) for r in wrong)
    out[name] = {"valid_but_wrong": len(wrong), **dict(c.most_common())}
    print(name, out[name])
(ROOT / "experiments/dslm/m3_errors.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
