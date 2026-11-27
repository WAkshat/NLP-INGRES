"""M0 environment smoke test: can this machine do 4-bit QLoRA on the GPU?

Checks, in order: CUDA build sees the GPU -> Qwen2.5-Coder-1.5B-Instruct loads in 4-bit NF4 -> LoRA (r=16) attaches ->
N optimiser steps on TRAIN questions run and the loss falls -> generation works -> SQLGlot parses every TRAIN gold SQL.
Writes versions, hardware and measurements to experiments/dslm/m0_smoke.json. Not an experiment: no accuracy claims.

    .venv-dslm/Scripts/python scripts/dslm/m0_smoke.py
"""
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import sqlglot
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[2]
MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
STEPS, SEED = 20, 0
OUT = ROOT / "experiments/dslm/m0_smoke.json"


def main():
    torch.manual_seed(SEED)
    train = [json.loads(l) for l in open(ROOT / "data/benchmark/train.jsonl", encoding="utf-8")]
    rep = {"python": sys.version.split()[0], "os": platform.platform(),
           "packages": {p: version(p) for p in ("torch", "transformers", "peft", "trl", "bitsandbytes", "accelerate", "sqlglot")},
           "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
           "capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
           "vram_total_mib": torch.cuda.get_device_properties(0).total_memory // 2**20, "model": MODEL, "seed": SEED}

    # SQLGlot: every gold query must parse in the SQLite dialect, or the validity metric would be wrong
    bad = [r["id"] for r in train if not _parses(r["sql"])]
    rep["sqlglot_train_parse"] = f"{len(train) - len(bad)}/{len(train)}"

    tok = AutoTokenizer.from_pretrained(MODEL)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, dtype=torch.bfloat16, device_map={"": 0})
    rep["load_s"] = round(time.perf_counter() - t0, 1)
    rep["weights_mib_4bit"] = round(model.get_memory_footprint() / 2**20)
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rep["lora_trainable_params"] = trainable

    def example(r):
        # loss only on the SQL (answer) tokens: prompt positions get label -100, which cross-entropy ignores
        prompt = tok.apply_chat_template([{"role": "user", "content": f"Write SQLite SQL for: {r['question']}"}],
                                         tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(r["sql"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        ids = torch.tensor([p_ids + a_ids], device=0)
        return ids, torch.tensor([[-100] * len(p_ids) + a_ids], device=0)

    batch = [example(r) for r in train[:8]]          # 8 fixed examples: the loss must fall if training works
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    losses, t0 = [], time.perf_counter()
    for step in range(STEPS):
        ids, labels = batch[step % len(batch)]
        loss = model(input_ids=ids, labels=labels).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(round(loss.item(), 4))
    torch.cuda.synchronize()
    rep["train_steps"] = STEPS
    rep["train_s"] = round(time.perf_counter() - t0, 1)
    rep["losses"] = losses
    rep["loss_first_pass_mean"] = round(sum(losses[:8]) / 8, 4)
    rep["loss_last_pass_mean"] = round(sum(losses[-4:]) / 4, 4)
    rep["peak_vram_train_mib"] = torch.cuda.max_memory_allocated() // 2**20

    model.eval()
    prompt = tok.apply_chat_template([{"role": "user", "content": f"Write SQLite SQL for: {train[0]['question']}"}],
                                     tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt").to(0)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=96, do_sample=False)
    n = out.shape[1] - ids["input_ids"].shape[1]
    dt = time.perf_counter() - t0
    rep["generate_tokens"], rep["generate_tok_s"] = int(n), round(n / dt, 1)
    rep["generated_sql_parses"] = _parses(tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))

    rep["pass"] = (rep["loss_last_pass_mean"] < rep["loss_first_pass_mean"] and not bad)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))


def _parses(sql: str) -> bool:
    try:
        return sqlglot.parse_one(sql.strip().strip("`").removeprefix("sql").strip(), read="sqlite") is not None
    except sqlglot.errors.ParseError:
        return False


if __name__ == "__main__":
    main()
