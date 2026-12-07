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


def common_prefix_len(seqs: list[list[int]]) -> int:
    n = min(len(s) for s in seqs)
    for i in range(n):
        t = seqs[0][i]
        if any(s[i] != t for s in seqs):
            return i
    return n


def pack_layout(prefix: list[int], suffixes: list[tuple[list[int], int]]) -> dict:
    """Token ids, position ids, segment owner (-1 = shared prefix), positions whose logits are kept, and their targets."""
    L = len(prefix)
    ids, pos, owner = list(prefix), list(range(L)), [-1] * L
    keep, targets, ex_of_target = [], [], []
    for e, (s, a) in enumerate(suffixes):
        start = len(ids)
        ids += s
        pos += range(L, L + len(s))                      # each segment continues from the prefix, as if alone
        owner += [e] * len(s)
        first_ans = start + len(s) - a                   # absolute index of the first answer token
        keep += range(first_ans - 1, start + len(s) - 1)    # positions whose next token is an answer token
        targets += s[len(s) - a:]
        ex_of_target += [e] * a
    return {"ids": ids, "pos": pos, "owner": owner, "keep": keep, "targets": targets, "ex_of_target": ex_of_target}


def pack_allowed(owner: list[int], torch, device="cpu"):
    """Attention allowed[q, k]: causal, and the key is in the shared prefix or in the query's own segment."""
    own = torch.tensor(owner, device=device)
    idx = torch.arange(len(owner), device=device)
    causal = idx[None, :] <= idx[:, None]
    return causal & ((own[:, None] == own[None, :]) | (own[None, :] == -1))


def packed_loss(model, prefix: list[int], suffixes: list[tuple[list[int], int]], torch):
    """Shared-prefix packing (D-49): one sequence [prefix][s_1]...[s_n], each s_i = rest of example i's prompt + its
    answer (last a_i tokens). A 4-D mask lets s_i attend to the prefix and causally to itself only, and s_i's positions
    continue from len(prefix), so every token sees exactly what it would see in its own sequence: the loss and the
    gradients equal those of n separate passes (up to float rounding), while the prefix is computed once instead of n
    times. Returns the mean over examples of each example's mean answer cross-entropy.
    Dropout: the shared prefix is computed once per step, so its LoRA-dropout mask is shared by the step's examples
    (separate passes would draw one mask per example): same expected objective, slightly correlated gradient noise."""
    lay = pack_layout(prefix, suffixes)
    ids, pos, keep, targets, ex_of_target = lay["ids"], lay["pos"], lay["keep"], lay["targets"], lay["ex_of_target"]
    T, dev = len(ids), model.device
    allowed = pack_allowed(lay["owner"], torch, dev)
    mask = torch.zeros(1, 1, T, T, device=dev, dtype=model.dtype).masked_fill(~allowed, torch.finfo(model.dtype).min)
    out = model(input_ids=torch.tensor([ids], device=dev), position_ids=torch.tensor([pos], device=dev),
                attention_mask=mask, logits_to_keep=torch.tensor(keep, device=dev))
    ce = torch.nn.functional.cross_entropy(out.logits[0].float(), torch.tensor(targets, device=dev), reduction="none")
    ex = torch.tensor(ex_of_target, device=dev)
    per_ex = torch.zeros(len(suffixes), device=dev).index_add(0, ex, ce) / torch.bincount(ex, minlength=len(suffixes))
    return per_ex.mean()


def train(model_id: str, out_dir: Path, seed: int = 0, epochs: int = 3, r: int = 16, alpha: int = 32,
          dropout: float = 0.05, lr: float = 2e-4, accum: int = 8, max_steps: int | None = None, stop_epoch: int | None = None,
          train_rows: list[dict] | None = None, log_every: int = 1, ckpt_every: int = 8) -> dict:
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
    P = common_prefix_len([p for p, _ in data])          # identical system + schema + conventions tokens
    assert all(len(p) > P for p, _ in data)
    shared = data[0][0][:P]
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
           "seq_tokens_max": max(len(p) + len(a) for p, a in data), "shared_prefix_tokens": P, "packing": "shared-prefix",
           "steps": [], "epochs_done": []}
    model.train()
    torch.cuda.reset_peak_memory_stats()
    step, t0 = 0, time.perf_counter()
    # Resume (D-48): adapter + optimiser + scheduler + step saved every `ckpt_every` steps. The data order is a pure
    # function of (seed, epoch), so completed steps are skipped exactly. Dropout masks after a resume differ from an
    # uninterrupted run (RNG state not restored): resumed runs are close to, not bit-identical with, uninterrupted ones.
    latest, done_steps = out_dir / "latest", 0
    if (latest / "state.pt").exists() and not max_steps:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(str(latest / "adapter_model.safetensors")))
        st = torch.load(latest / "state.pt", weights_only=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        done_steps, log["steps"], log["epochs_done"] = st["step"], st["steps"], st["epochs_done"]
        log["resumed_at_steps"] = st.get("resumed_at_steps", []) + [done_steps]
        t0 -= st["elapsed_s"]
    for epoch in range(1, epochs + 1):
        order = list(range(len(data)))
        random.Random(seed * 1000 + epoch).shuffle(order)
        for b in range(0, len(order), accum):
            if step < done_steps:                     # already trained before the interruption
                step += 1
                continue
            chunk = order[b:b + accum]
            loss = packed_loss(model, shared, [((data[i][0] + data[i][1])[P:], len(data[i][1])) for i in chunk], torch)
            loss.backward()
            loss_sum = loss.item()
            gnorm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % log_every == 0:
                log["steps"].append({"step": step, "epoch": epoch, "loss": round(loss_sum, 4),
                                     "grad_norm": round(float(gnorm), 3), "lr": round(sched.get_last_lr()[0], 7),
                                     "elapsed_s": round(time.perf_counter() - t0, 1)})
                (out_dir / "train_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
            if not max_steps and step % ckpt_every == 0:
                model.save_pretrained(latest)
                torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "steps": log["steps"],
                            "epochs_done": log["epochs_done"], "elapsed_s": time.perf_counter() - t0,
                            "resumed_at_steps": log.get("resumed_at_steps", [])}, latest / "state.pt")
            if max_steps and step >= max_steps:
                break
        if not max_steps and not (out_dir / f"epoch{epoch}").exists():
            model.save_pretrained(out_dir / f"epoch{epoch}")
            log["epochs_done"].append({"epoch": epoch, "step": step, "elapsed_s": round(time.perf_counter() - t0, 1)})
        log["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
        log["train_s"] = round(time.perf_counter() - t0, 1)
        (out_dir / "train_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
        if (max_steps and step >= max_steps) or (stop_epoch and epoch >= stop_epoch):
            break             # stop_epoch: end early but keep the full `epochs` learning-rate schedule (D-50)
    log["stop_epoch"] = stop_epoch
    log["s_per_step"] = round(log["train_s"] / step, 2)
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    return log
