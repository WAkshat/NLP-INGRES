"""M4: QLoRA supervised fine-tuning for Text-to-SQL (docs/DSLM_DECISION_LOG.md D-43..).

Model
    Base weights W0 are frozen and stored in 4-bit NF4. Each adapted linear layer computes
        h = W0 x + (alpha / r) * B A x          A: r x d_in (random init), B: d_out x r (zero init -> starts at W0)
    Only A and B (all 7 projections of every block) are trained, in bf16 compute with fp32 master copies.

Data
    One example = the evaluation prompt (same chat template, schema, conventions, k = 0 examples) followed by the gold
    answer "```sql\n<gold SQL>\n```" and the end-of-turn token. Training uses only TRAIN_v2.

Loss
    Causal-LM cross-entropy on the answer tokens only (prompt tokens are not predicted):
        L = - (1 / |a|) * sum_t log p(a_t | prompt, a_<t)
    Only the last |a| + 1 positions' logits are computed (`logits_to_keep`), so the 151k-way softmax is never built for
    the ~1,800 prompt positions. Per-example mean, averaged over the examples of an optimiser step.

Optimisation
    AdamW (lr 2e-4, no weight decay), linear warm-up for the first 10% of steps then linear decay to 0, gradient clipping
    at 1.0, effective batch = `accum` examples (micro-batch 1), gradient checkpointing. One adapter saved per epoch;
    the epoch is chosen on DEV (never on a test split).
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build_example(tok, render, messages: list[dict], sql: str) -> tuple[list[int], list[int]]:
    """Token ids of the prompt and of the answer (answer = fenced SQL + end-of-turn), exactly as generation sees them."""
    p_ids = tok(render(messages), add_special_tokens=False)["input_ids"]
    a_ids = tok(f"```sql\n{sql}\n```" + tok.eos_token, add_special_tokens=False)["input_ids"]
    return p_ids, a_ids


def answer_loss(model, p_ids: list[int], a_ids: list[int], torch):
    """Mean cross-entropy over the answer tokens, computing logits only where they are needed."""
    ids = torch.tensor([p_ids + a_ids], device=model.device)
    logits = model(input_ids=ids, logits_to_keep=len(a_ids) + 1).logits[0, :-1].float()   # predicts a_ids
    return torch.nn.functional.cross_entropy(logits, torch.tensor(a_ids, device=model.device))


def train(model_id: str, out_dir: Path, seed: int = 0, epochs: int = 3, r: int = 16, alpha: int = 32,
          dropout: float = 0.05, lr: float = 2e-4, accum: int = 8, max_steps: int | None = None,
          train_rows: list[dict] | None = None, log_every: int = 1) -> dict:
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model

    from src.dslm import harness as H
    from src.utils.safe_sql import connect_ro

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    backend = H.HFBackend(model_id, "4bit", "cuda")            # same loading, chat template and system folding as eval
    tok, model = backend.tok, backend.model
    # Not peft's prepare_model_for_kbit_training: it casts every non-quantised weight to fp32, including the
    # 389M-parameter (tied) embedding of Qwen3-4B (+0.8 GB), which pushed training past the 8 GB card (D-44).
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    train_rows = train_rows or H.load_split("train")
    pb = H.PromptBuilder(connect_ro(ROOT / "data/processed/ingres.db"), 0, train_rows)
    data = [build_example(tok, backend.render, pb.messages(r["question"]), r["sql"]) for r in train_rows]
    steps_per_epoch = math.ceil(len(data) / accum)
    total = max_steps or steps_per_epoch * epochs
    warm = max(1, int(0.1 * total))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / (total - warm)))

    out_dir.mkdir(parents=True, exist_ok=True)
    log = {"model": model_id, "seed": seed, "r": r, "alpha": alpha, "dropout": dropout, "lr": lr, "accum": accum,
           "epochs": epochs, "train_examples": len(data), "trainable_params": trainable,
           "prompt_tokens_mean": round(float(np.mean([len(p) for p, _ in data])), 1),
           "answer_tokens_mean": round(float(np.mean([len(a) for _, a in data])), 1),
           "seq_tokens_max": max(len(p) + len(a) for p, a in data), "steps": [], "epochs_done": []}
    model.train()
    torch.cuda.reset_peak_memory_stats()
    step, t0 = 0, time.perf_counter()
    for epoch in range(1, epochs + 1):
        order = list(range(len(data)))
        random.Random(seed * 1000 + epoch).shuffle(order)
        for b in range(0, len(order), accum):
            chunk = order[b:b + accum]
            loss_sum = 0.0
            for i in chunk:
                loss = answer_loss(model, *data[i], torch) / len(chunk)
                loss.backward()
                loss_sum += loss.item()
            gnorm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % log_every == 0:
                log["steps"].append({"step": step, "epoch": epoch, "loss": round(loss_sum, 4),
                                     "grad_norm": round(float(gnorm), 3), "lr": round(sched.get_last_lr()[0], 7),
                                     "elapsed_s": round(time.perf_counter() - t0, 1)})
            if max_steps and step >= max_steps:
                break
        if not max_steps:
            model.save_pretrained(out_dir / f"epoch{epoch}")
            log["epochs_done"].append({"epoch": epoch, "step": step, "elapsed_s": round(time.perf_counter() - t0, 1)})
        log["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
        log["train_s"] = round(time.perf_counter() - t0, 1)
        (out_dir / "train_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
        if max_steps and step >= max_steps:
            break
    log["s_per_step"] = round(log["train_s"] / step, 2)
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    return log
