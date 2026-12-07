"""Inference throughput benchmark for the fine-tuned model (D-52..D-54). Not an accuracy experiment.

Workload: Qwen3-4B 4-bit NF4 + LoRA adapter (default: seed 0, its DEV-chosen epoch), k = 0 prompt, greedy, 512 max
new tokens. Fixed DEV subset: 45 questions, one per DEV item, languages rotating (English, Hindi, Hinglish, Tamil).
Reference = sequential, unpadded, no cache (batch 1). Every other configuration must reproduce its SQL.

    .venv-dslm/Scripts/python scripts/dslm/bench_inference.py
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.dslm import harness as H  # noqa: E402
from src.dslm.train import common_prefix_len  # noqa: E402
from src.utils.safe_sql import connect_ro  # noqa: E402

sel = json.loads((ROOT / "experiments/dslm/m4_qwen3_4b_r16_s0_selection.json").read_text())
ADAPTER = ROOT / f"experiments/dslm/checkpoints/qwen3_4b_r16_s0/epoch{sel['best_epoch']}"
dev = H.load_split("dev")
subset = [r for i, r in enumerate(dev) if i % 4 == (i // 4) % 4]
con = connect_ro(ROOT / "data/processed/ingres.db")
pb = H.PromptBuilder(con, 0, H.load_split("train"))
msgs = [pb.messages(r["question"]) for r in subset]


def gpu_used():
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.split()[0])


b = H.HFBackend("Qwen/Qwen3-4B", "4bit", "cuda", str(ADAPTER))
torch = b.torch
rendered = b.render(msgs[0])
checks = {"thinking_disabled": rendered.rstrip("\n").endswith("<think>\n\n</think>"),
          "device_map": str(getattr(b.model, "hf_device_map", None) or getattr(b.model.base_model.model, "hf_device_map", None)),
          "use_cache": bool(b.model.generation_config.use_cache), "attn_implementation": b.model.config._attn_implementation,
          "gpu_used_before_mib": gpu_used()}
ids = [b.prompt_ids(m) for m in msgs]
P = common_prefix_len(ids)
for m in msgs[:2]:
    b.generate(m)                                                     # warm-up


def run(name, batch, cache=False, bucket=False):
    b.set_prefix(ids[0][:P] if cache else None)
    order = sorted(range(len(msgs)), key=lambda i: len(ids[i])) if bucket else list(range(len(msgs)))
    torch.cuda.reset_peak_memory_stats()
    out, lat, t0 = {}, [], time.perf_counter()
    for k in range(0, len(order), batch):
        chunk = order[k:k + batch]
        if batch == 1 and not cache:
            g = [b.generate(msgs[chunk[0]])]
        else:
            new, dt = b._gen_rows([ids[i] for i in chunk])
            g = [H.Gen(b.tok.decode(n, skip_special_tokens=True), dt / len(chunk), len(ids[i]), len(n)) for i, n in zip(chunk, new)]
        for i, x in zip(chunk, g):
            out[i] = x
            lat.append(x.latency_s)
    wall = time.perf_counter() - t0
    toks = sum(x.output_tokens for x in out.values())
    sql = {i: H.get_sql(x.text) for i, x in out.items()}
    correct = sum(H.score(con, sql[i], subset[i])["correct"] for i in sql)
    lat.sort()
    return {"name": name, "batch": batch, "prefix_cache": cache, "bucket": bucket, "questions": len(out),
            "wall_s": round(wall, 1), "questions_per_s": round(len(out) / wall, 3), "output_tokens_per_s": round(toks / wall, 1),
            "s_per_question": round(wall / len(out), 2),
            "single_request_p50_s": round(lat[len(lat) // 2], 2) if batch == 1 else None,
            "single_request_p95_s": round(lat[int(0.95 * (len(lat) - 1))], 2) if batch == 1 else None,
            "peak_vram_alloc_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20), "gpu_used_total_mib": gpu_used(),
            "correct": correct, "sql": sql}


results = [run("sequential (reference)", 1)]
ref = results[0]["sql"]
for name, bs, cache, bucket in [("left-pad", 2, False, False), ("left-pad", 4, False, False), ("left-pad", 8, False, False),
                                ("prefix-cache", 1, True, False), ("prefix-cache", 4, True, False), ("prefix-cache", 8, True, False),
                                ("prefix-cache", 12, True, False), ("prefix-cache", 16, True, False),
                                ("prefix-cache+bucket", 8, True, True), ("prefix-cache+bucket", 16, True, True)]:
    if results[-1]["gpu_used_total_mib"] > 7700 and bs > results[-1]["batch"]:
        results.append({"name": name, "batch": bs, "skipped": "previous configuration already near the 8 GB limit"})
        continue
    r = run(f"{name} b{bs}", bs, cache, bucket)
    r["identical_sql_vs_reference"] = sum(r["sql"][i] == ref[i] for i in ref)
    results.append(r)
    print(json.dumps({k: v for k, v in r.items() if k != "sql"}), flush=True)

out = {"adapter": str(ADAPTER.relative_to(ROOT)), "subset_questions": len(subset), "shared_prefix_tokens": P,
       "prompt_tokens_min_max": [min(map(len, ids)), max(map(len, ids))], "checks": checks,
       "results": [{k: v for k, v in r.items() if k != "sql"} for r in results]}
(ROOT / "experiments/dslm/bench_inference.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
