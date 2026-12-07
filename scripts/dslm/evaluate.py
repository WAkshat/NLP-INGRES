"""Evaluate any model on INGRES-Bench v2 with the shared harness (src/dslm/harness.py).

    .venv-dslm/Scripts/python scripts/dslm/evaluate.py --backend oracle --splits dev                  # self-test: 100%
    .venv-dslm/Scripts/python scripts/dslm/evaluate.py --backend hf --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
        --quant 4bit --shots 3 --splits dev --name qwen25c15_4bit_k3_dev
    .venv-dslm/Scripts/python scripts/dslm/evaluate.py --backend ollama --model qwen3:8b --shots 3 --splits dev

Writes experiments/dslm/runs/<name>.jsonl (one row per question, resumable) and <name>.summary.json, and appends the
summary to experiments/dslm/runs_index.jsonl.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.dslm import harness as H  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--backend", required=True, choices=["hf", "ollama", "oracle", "null"])
ap.add_argument("--model")
ap.add_argument("--quant", default="bf16", choices=["fp32", "fp16", "bf16", "8bit", "4bit"])
ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
ap.add_argument("--adapter")
ap.add_argument("--shots", type=int, default=0)
ap.add_argument("--prompt", default="standard", choices=["standard", "qonly"])
ap.add_argument("--splits", nargs="+", default=["dev"])
ap.add_argument("--batch", type=int, default=1, help="HF only: prompts per generate call (throughput mode, D-39)")
ap.add_argument("--bucket", action="store_true", help="HF: batch prompts of similar length (D-53)")
ap.add_argument("--prefix-cache", action="store_true", help="HF: compute the shared prompt prefix once (D-52)")
ap.add_argument("--limit", type=int, help="first N questions per split (smoke tests only)")
ap.add_argument("--name")
ap.add_argument("--no-save", action="store_true")
a = ap.parse_args()

if a.backend == "hf":
    backend = H.HFBackend(a.model, a.quant, a.device, a.adapter)
elif a.backend == "ollama":
    backend = H.OllamaBackend(a.model)
elif a.backend == "oracle":
    backend = H.OracleBackend()
else:
    backend = H.NullBackend()

name = a.name or f"{a.backend}_{(a.model or '').replace('/', '_').replace(':', '_')}_{a.quant}_k{a.shots}"
H.RUNS.mkdir(parents=True, exist_ok=True)
out = None if a.no_save else H.RUNS / f"{name}.jsonl"
config = {"name": name, "quant": a.quant if a.backend == "hf" else None, "device": a.device if a.backend == "hf" else None,
          "adapter": a.adapter, "splits": a.splits, "limit": a.limit, "prompt": a.prompt, "batch": a.batch}
res = H.evaluate(backend, a.splits, a.shots, a.limit, out, config, a.prompt, a.batch, a.bucket, a.prefix_cache)
if not a.no_save:
    (H.RUNS / f"{name}.summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    with open(H.RUNS.parent / "runs_index.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"name": name, "config": res["config"], "by_split": {s: {k: v[k] for k in ("n", "ex", "ex_ci_cluster", "validity", "failure_rate")} for s, v in res["by_split"].items()},
                            "speed": res["speed"], "memory": res["memory"]}) + "\n")
print(json.dumps({k: res[k] for k in ("config", "by_split", "speed", "memory")}, indent=1))
