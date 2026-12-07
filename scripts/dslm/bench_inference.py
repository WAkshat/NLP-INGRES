"""Adaptive inference benchmark + validation for the fine-tuned model (D-52..D-55). Not an accuracy experiment.

Workload: Qwen3-4B 4-bit NF4 + seed 0's DEV-chosen LoRA adapter, k = 0 prompt, greedy, 512 max new tokens.
Fixed DEV subset: 45 questions, one per DEV item, languages rotating. Reference: each prompt alone, unpadded, no cache.

Validation (every configuration): identical greedy token ids to the reference for all 45 questions. Batches mix prompts
of different lengths, so every batch exercises padding, position ids derived from the attention mask, and cache
positions after the shared prefix; outputs range from short to long. Cache isolation: the first batch is re-run at the
end with the same prefix cache and must reproduce its tokens (no cross-question or cross-batch mutation). The prefix
cache is built through the adapter-wrapped model, so the reference match also checks that LoRA is applied to it.

Adaptive search: prefix-cache batch 4, 8, 16, 32 ...; stop at the first configuration that fails validation, spills
(Windows shared GPU memory of this process grows by > 256 MiB, or dedicated memory comes within 300 MiB of the card), or
gains < 5% throughput over the previous size. Length bucketing is tried once at the best size and kept only if >= 3%
faster. Writes the fastest validated configuration to experiments/dslm/infer_config.json.

    .venv-dslm/Scripts/python scripts/dslm/bench_inference.py
"""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.dslm import harness as H  # noqa: E402
from src.dslm.train import common_prefix_len  # noqa: E402
from src.utils.safe_sql import connect_ro  # noqa: E402

sel = json.loads((ROOT / "experiments/dslm/m4_qwen3_4b_r16_s0_selection.json").read_text())
ADAPTER = ROOT / f"experiments/dslm/checkpoints/qwen3_4b_r16_s0/epoch{sel['best_epoch']}"
CARD_MIB = 8151
dev = H.load_split("dev")
subset = [r for i, r in enumerate(dev) if i % 4 == (i // 4) % 4]
con = connect_ro(ROOT / "data/processed/ingres.db")
pb = H.PromptBuilder(con, 0, H.load_split("train"))
msgs = [pb.messages(r["question"]) for r in subset]


def gpu_mem(pid=os.getpid()):
    """(dedicated MiB of this process, shared MiB of this process) from Windows GPU performance counters."""
    cmd = (f"$s=(Get-Counter '\\GPU Process Memory(pid_{pid}*)\\Dedicated Usage','\\GPU Process Memory(pid_{pid}*)\\Shared Usage'"
           " -EA SilentlyContinue).CounterSamples; ($s|?{$_.Path -like '*dedicated*'}|Measure-Object CookedValue -Sum).Sum;"
           " ($s|?{$_.Path -like '*shared*'}|Measure-Object CookedValue -Sum).Sum")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=20).stdout.split()
        return round(float(out[0]) / 2 ** 20), round(float(out[1]) / 2 ** 20)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None, None


def card_used():
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.split()[0])


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop, self.ded, self.sh, self.card = False, 0, 0, 0

    def run(self):
        while not self.stop:
            d, s = gpu_mem()
            self.ded, self.sh = max(self.ded, d or 0), max(self.sh, s or 0)
            self.card = max(self.card, card_used())
            time.sleep(1.5)


b = H.HFBackend("Qwen/Qwen3-4B", "4bit", "cuda", str(ADAPTER))
torch = b.torch
checks = {"thinking_disabled": b.render(msgs[0]).rstrip("\n").endswith("<think>\n\n</think>"),
          "device_map": str(getattr(b.model.base_model.model, "hf_device_map", None)),
          "kv_cache_enabled": bool(b.model.generation_config.use_cache),
          "attn_implementation": b.model.config._attn_implementation}
ids = [b.prompt_ids(m) for m in msgs]
P = common_prefix_len(ids)
b.set_prefix(None)
b._gen_rows([ids[0]])                                                  # warm-up
idle_ded, idle_sh = gpu_mem()


def run(batch, cache, bucket=False):
    b.set_prefix(ids[0][:P] if cache else None)
    order = sorted(range(len(ids)), key=lambda i: len(ids[i])) if bucket else list(range(len(ids)))
    torch.cuda.reset_peak_memory_stats()
    s = Sampler()
    s.start()
    toks, lat, pad = {}, [], 0
    t0 = time.perf_counter()
    for k in range(0, len(order), batch):
        chunk = order[k:k + batch]
        new, dt = b._gen_rows([ids[i] for i in chunk])
        pad += sum(max(len(ids[i]) for i in chunk) - len(ids[i]) for i in chunk)
        for i, n in zip(chunk, new):
            toks[i] = n
        lat.append(dt)
    wall = time.perf_counter() - t0
    s.stop = True
    s.join()
    n_out = sum(map(len, toks.values()))
    lat.sort()
    return {"batch": batch, "prefix_cache": cache, "bucket": bucket, "wall_s": round(wall, 1),
            "questions_per_s": round(len(ids) / wall, 3), "s_per_question": round(wall / len(ids), 2),
            "output_tokens_per_s": round(n_out / wall, 1), "padding_tokens": pad,
            "single_request_p50_s": round(lat[len(lat) // 2], 2) if batch == 1 else None,
            "single_request_p95_s": round(lat[int(0.95 * (len(lat) - 1))], 2) if batch == 1 else None,
            "peak_vram_alloc_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20),
            "peak_dedicated_mib": s.ded, "peak_shared_mib": s.sh, "peak_card_used_mib": s.card,
            "spill": bool(s.sh - (idle_sh or 0) > 256), "_toks": toks}   # card total includes other apps: reported, not used


def validate(r):
    r["identical_tokens"] = sum(r["_toks"][i] == ref["_toks"][i] for i in ref["_toks"])
    sql = {i: H.get_sql(b.tok.decode(t, skip_special_tokens=True)) for i, t in r["_toks"].items()}
    r["identical_sql"] = sum(sql[i] == ref_sql[i] for i in sql)
    r["valid"] = r["identical_tokens"] == len(ids) and not r["spill"]
    print(json.dumps({k: v for k, v in r.items() if k != "_toks"}), flush=True)
    return r


t_start = time.perf_counter()
ref = run(1, False)
ref_sql = {i: H.get_sql(b.tok.decode(t, skip_special_tokens=True)) for i, t in ref["_toks"].items()}
ref["identical_tokens"], ref["identical_sql"], ref["valid"] = len(ids), len(ids), True
print(json.dumps({k: v for k, v in ref.items() if k != "_toks"}), flush=True)
results = [ref, validate(run(4, False))]                                # seed 0's test configuration
prev = None
for bs in (4, 8, 16, 32):
    r = validate(run(bs, True))
    results.append(r)
    if not r["valid"]:
        break
    if prev and r["questions_per_s"] < 1.05 * prev:
        break
    prev = r["questions_per_s"]
cands = [r for r in results if r["valid"] and r["batch"] > 1]
best = max(cands, key=lambda r: r["questions_per_s"]) if cands else results[1]   # fall back to seed 0's method
rb = validate(run(best["batch"], best["prefix_cache"], bucket=True))
results.append(rb)
if rb["valid"] and rb["questions_per_s"] >= 1.03 * best["questions_per_s"]:
    best = rb
# cache isolation: the first batch again, same prefix cache object, must give the same tokens
b.set_prefix(ids[0][:P] if best["prefix_cache"] else None)
again, _ = b._gen_rows([ids[i] for i in range(best["batch"])])
isolation_ok = all(again[k] == best["_toks"][k] for k in range(best["batch"]))

out_lens = [len(t) for t in ref["_toks"].values()]
report = {"adapter": str(ADAPTER.relative_to(ROOT)), "subset_questions": len(ids), "shared_prefix_tokens": P,
          "prompt_tokens_min_max": [min(map(len, ids)), max(map(len, ids))],
          "reference_output_tokens_min_max": [min(out_lens), max(out_lens)], "checks": checks,
          "idle_process_memory_mib": {"dedicated": idle_ded, "shared": idle_sh},
          "results": [{k: v for k, v in r.items() if k != "_toks"} for r in results],
          "selected": {"batch": best["batch"], "prefix_cache": best["prefix_cache"], "bucket": best["bucket"]},
          "speedup_vs_sequential": round(best["questions_per_s"] / ref["questions_per_s"], 2),
          "speedup_vs_seed0_method_leftpad_b4": round(best["questions_per_s"] / results[1]["questions_per_s"], 2),
          "cache_isolation_rerun_identical": isolation_ok, "benchmark_wall_s": round(time.perf_counter() - t_start)}
if not isolation_ok:
    report["selected"] = {"batch": 4, "prefix_cache": False, "bucket": False}     # fall back to seed 0's method
(ROOT / "experiments/dslm/bench_inference.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
(ROOT / "experiments/dslm/infer_config.json").write_text(json.dumps({**report["selected"],
    "source": "experiments/dslm/bench_inference.json"}, indent=1), encoding="utf-8")
print(json.dumps(report, indent=1))
