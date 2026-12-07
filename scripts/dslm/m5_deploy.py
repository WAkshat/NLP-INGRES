"""M5 deployment benchmark: the fine-tuned model (seed 0, DEV-chosen epoch) at other precisions / devices.

Predetermined subsets (fixed before running, D-58): the 45-question DEV subset of bench_inference.py (one question per
DEV item, languages rotating) for GPU; its first 12 questions (3 per language) for CPU. These are deployment
measurements: no headline accuracy claim is made from them.
Sequential single-request generation (batch 1, no cache) only, so latency is true single-request latency (D-39).
Reused, not re-run: 4-bit GPU latency/memory (bench_inference.json, same subset, same method) and 4-bit predictions
(M4 seed 0 DEV run; batch 4). Run after M4 with nothing else on the GPU; the CPU run starts after the GPU run ends.

    .venv-dslm/Scripts/python scripts/dslm/m5_deploy.py [--only gpu8|cpu]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.dslm import harness as H  # noqa: E402
from src.utils.safe_sql import connect_ro  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--only", choices=["gpu8", "cpu"])
a = ap.parse_args()
sel = json.loads((ROOT / "experiments/dslm/m4_qwen3_4b_r16_s0_selection.json").read_text())
ADAPTER = str(ROOT / f"experiments/dslm/checkpoints/qwen3_4b_r16_s0/epoch{sel['best_epoch']}")
dev = H.load_split("dev")
gpu_subset = [r for i, r in enumerate(dev) if i % 4 == (i // 4) % 4]      # same 45 as bench_inference.py
cpu_subset = gpu_subset[:12]
con = connect_ro(ROOT / "data/processed/ingres.db")
pb = H.PromptBuilder(con, 0, H.load_split("train"))
four_bit = {json.loads(l)["id"]: json.loads(l) for l in
            open(ROOT / f"experiments/dslm/runs/m4_qwen3_4b_r16_s0_e{sel['best_epoch']}_dev.jsonl", encoding="utf-8")}
OUT = ROOT / "experiments/dslm/m5_deploy.json"
res = json.loads(OUT.read_text()) if OUT.exists() else {}


def run(name, quant, device, subset):
    import psutil
    b = H.HFBackend("Qwen/Qwen3-4B", quant, device, ADAPTER)
    b.generate(pb.messages(H.load_split("train")[0]["question"]))           # warm-up on a TRAIN question
    lat, rows = [], []
    t0 = time.perf_counter()
    for g in subset:
        gen = b.generate(pb.messages(g["question"]))
        sql = H.get_sql(gen.text)
        s = H.score(con, sql, g)
        lat.append(gen.latency_s)
        rows.append({"id": g["id"], "language": g["language"], "pred_sql": sql, "latency_s": round(gen.latency_s, 3),
                     "output_tokens": gen.output_tokens, "correct": s["correct"], "valid": s["valid"],
                     "same_sql_as_4bit": sql == four_bit[g["id"]]["pred_sql"]})
    wall = time.perf_counter() - t0
    ls = sorted(lat)
    toks = sum(r["output_tokens"] for r in rows)
    out = {"quant": quant, "device": device, "questions": len(rows), "torch_threads": b.torch.get_num_threads(),
           "single_request_p50_s": round(ls[len(ls) // 2], 2), "single_request_p95_s": round(ls[int(0.95 * (len(ls) - 1))], 2),
           "mean_s": round(sum(lat) / len(lat), 2), "output_tokens_per_s": round(toks / sum(lat), 1), "wall_s": round(wall, 1),
           "ex_subset": round(100 * sum(r["correct"] for r in rows) / len(rows), 1),
           "ex_subset_4bit_same_questions": round(100 * sum(four_bit[r["id"]]["correct"] for r in rows) / len(rows), 1),
           "same_sql_as_4bit": sum(r["same_sql_as_4bit"] for r in rows),
           "valid": round(100 * sum(r["valid"] for r in rows) / len(rows), 1),
           "generation_s_per_correct": round(sum(lat) / max(1, sum(r["correct"] for r in rows)), 2),
           "peak_ram_mib": round(getattr(psutil.Process().memory_info(), "peak_wset", 0) / 2 ** 20), **b.memory(), "rows": rows}
    res[name] = out
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(name, json.dumps({k: v for k, v in out.items() if k != "rows"}), flush=True)
    del b
    if device == "cuda":
        import torch
        torch.cuda.empty_cache()


if a.only in (None, "gpu8"):
    run("gpu_8bit", "8bit", "cuda", gpu_subset)
if a.only in (None, "cpu"):
    run("cpu_bf16", "bf16", "cpu", cpu_subset)
bench = json.loads((ROOT / "experiments/dslm/bench_inference.json").read_text())
res["gpu_4bit_reused"] = {k: bench["results"][0][k] for k in ("s_per_question", "single_request_p50_s", "single_request_p95_s",
                                                               "output_tokens_per_s", "peak_vram_alloc_mib")}
res["gpu_4bit_reused"]["source"] = "bench_inference.json (sequential reference, same 45 questions)"
OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
