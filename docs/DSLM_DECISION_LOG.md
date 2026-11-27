# DSLM track — Research Decision Log

Every decision for the small-model / fine-tuning track: what was chosen, why, the alternatives, what it gained
(accuracy, speed, memory, rigour, effort) and what it cost. Numbers are measured unless marked *planned* or *estimate*.
Evidence files are under `experiments/dslm/`.

**Research question.** For multilingual (English, Hindi, Hinglish, Tamil) Text-to-SQL over INGRES groundwater data, does
QLoRA domain adaptation of a small model (1–4B) beat prompting the same model — on seen *and* unseen query
structures — and at what latency and memory cost?

**Hypotheses** (to be accepted or rejected, not tuned toward): H1 few-shot > zero-shot for every model; H2 QLoRA >
few-shot on seen structures; H3 QLoRA does *not* beat few-shot + retrieval on unseen structures (153 unique training
queries); H4 4-bit loses < 2 EX points vs FP16 at about half the memory; H5 Hindi/Tamil drop more than English/Hinglish,
partly explained by tokenizer fragmentation.

## Status

| Milestone | State |
|---|---|
| M0 Environment smoke test | **Done 2026-11-27 — pass** |
| M1 Benchmark v2 (unseen-structure split) + clustered statistics | Next |
| M2 Shared evaluation harness | Planned |
| M3 Baselines (3 small models × zero/few-shot) + tokenizer inspection | Planned |
| M4 QLoRA MVE (r = 16, 3 seeds) | Planned |
| M5 Ablations: rank, quantisation, CPU/GPU, API reference | Planned |
| M6 Serving / packaging, only what M5 justifies | Planned |

## Decisions

| ID | Date | Decision | Why | Alternatives rejected | Pros (gain) | Cons / cost |
|---|---|---|---|---|---|---|
| D-01 | 11-27 | Build the track **inside the INGRES repo** (`scripts/dslm/`, later `src/dslm/`) | The brief needs a benchmark, execution metric and safe executor; INGRES already has all three | New repo | Reuses the 4-language benchmark, EX metric, read-only executor and an 81.3% TEST reference; every model is compared on identical data; saves rebuilding ≈ 2 weeks of work (*estimate*) | Repo grows; v1 results must be kept frozen (D-10) |
| D-02 | 11-27 | **Keep Tamil** (brief lists only English/Hindi/Hinglish) | Tamil is the hardest language in the data and already has 153 TRAIN questions | Drop it to match the brief | Strongest test of multilingual robustness (H5); Tamil-script tokenizer fragmentation was the worst in the earlier study (0.63) | One more language per run (+33% eval time); some small models may barely support Tamil — that is a result, not a reason to drop it |
| D-03 | 11-27 | **No human-written test set** (team will not write one) | Team decision | ≈ 100 team-written questions | Saves ≈ 2 h of team time | **All evaluation data comes from one template generator**, so a fine-tuned model can learn generator style. Mitigation: unseen-structure split (M1) and HARD_TEST noise. Must be stated as a limitation in every report |
| D-04 | 11-27 | **Separate virtual env `.venv-dslm`** with its own `requirements-dslm.txt` | Fine-tuning needs a CUDA PyTorch and newer Transformers (5.24.1) than the app (CPU torch 2.14, Transformers 4.57.6) | Upgrade the main env | The working app, tests and published numbers cannot be broken by the fine-tuning stack | Two environments to maintain; ≈ 5 GB extra disk |
| D-05 | 11-27 | **PyTorch 2.11.0 + CUDA 12.8 wheel** | The RTX 5060 is compute capability 12.0 (Blackwell); this build lists `sm_120` in its arch list | Older CUDA builds (no `sm_120` kernels); WSL2; cloud GPU | Native Windows GPU training works — no WSL2 or cloud needed (risk from the proposal resolved) | Tied to CUDA 12.8+ drivers (driver 621.01 here) |
| D-06 | 11-27 | **Qwen2.5-Coder-1.5B-Instruct as the smoke-test and MVE model** | It is the planned MVE model, so the 3 GB download is reused | A tiny model (would not prove 1.5B fits) | Smoke test also measures the real MVE footprint | Download time (load 125 s including download, first run) |
| D-07 | 11-27 | **QLoRA config:** NF4, double quantisation, bf16 compute; LoRA r = 16, α = 32, dropout 0.05 on all 7 linear projections (q,k,v,o,gate,up,down) | Standard QLoRA settings (Dettmers et al., 2023); adapting all linear layers is reported to matter more than rank | Attention-only LoRA; full fine-tuning (does not fit) | 1,070 MiB 4-bit weights; 18,464,768 trainable params; **peak training VRAM 2,265 MiB** — leaves room for longer prompts / batch > 1 | r and target modules are untested choices until the M5 rank sweep |
| D-08 | 11-27 | **Loss on SQL tokens only** (prompt labels = −100) | The model should learn P(SQL │ question, schema), not to reproduce questions | Loss on the whole sequence | Gradient is spent only on the output we evaluate | None significant |
| D-09 | 11-27 | **Plain PyTorch loop for M0; TRL `SFTTrainer` decision deferred to M4** | The smoke test must expose each step (masking, optimiser, memory) | TRL from the start | Every line is defensible in an interview | M4 must decide: own loop (transparent) vs TRL (packing, logging) |
| D-10 | 11-27 | **Freeze benchmark v1; add v2 splits alongside** (*planned*, M1) | v1 splits by item: 376/384 TEST questions share a question type with TRAIN | Re-split v1 | Published 81.3% / 70.4% stay valid; v2 adds a true unseen-structure test | Two benchmark versions to explain |
| D-11 | 11-27 | **Cluster bootstrap by item** for CIs and paired tests (*planned*, M1) | TEST is 384 questions but only 96 items × 4 languages; treating them as independent overstates confidence | Plain bootstrap / McNemar on 384 | Honest uncertainty; earlier p-values will be re-checked and any that weaken reported | Wider intervals; some earlier claims may become non-significant |
| D-12 | 11-27 | **SQLGlot (SQLite dialect) for the SQL-validity metric** | Need a parser-level check separate from execution | Regex; execution only | Verified it does not false-flag gold: **612/612 TRAIN gold queries parse** | Parser dialect gaps possible for unusual SQL (checked at M2 on all splits) |
| D-13 | 11-27 | **Stack:** reject PostgreSQL; defer MLflow, FastAPI, Docker | Data is a 21.8 MB read-only file; PostgreSQL changes the dialect and every gold query without testing anything about language models | Adopt the full brief stack now | Less setup, fewer moving parts; one JSONL row per run records config, seed, hardware and metrics | Revisit MLflow beyond ≈ 30 runs, FastAPI/Docker only if M6 needs serving |

## Measurements

### M0 smoke test — `experiments/dslm/m0_smoke.json`

Command: `.venv-dslm\Scripts\python scripts\dslm\m0_smoke.py` (seed 0). Hardware: RTX 5060 8,123 MiB, driver 621.01,
Windows 11, Python 3.12.10. Packages: torch 2.11.0+cu128, transformers 5.24.1, peft 0.22.0, trl 1.19.0,
bitsandbytes 0.50.2, accelerate 1.16.0, sqlglot 30.35.0.

| Check | Result |
|---|---|
| GPU visible, `sm_120` kernels | yes (capability 12.0) |
| Qwen2.5-Coder-1.5B-Instruct in 4-bit NF4 | 1,070 MiB weights |
| LoRA r = 16 trainable parameters | 18,464,768 |
| 20 optimiser steps on 8 fixed TRAIN examples | 17.4 s; mean loss first pass 0.690 → last 4 steps 0.0037 |
| Peak VRAM during training (batch 1) | 2,265 MiB (allocated by this process) |
| Generation, 4-bit bitsandbytes | 83 tokens at 17.0 tokens/s |
| SQLGlot parses TRAIN gold SQL | 612/612 |
| **Pass** | **yes** |

**Read correctly:** the loss falling to ≈ 0 on 8 repeated examples proves the training path works (it memorises); it says
nothing about accuracy. 3,659 MiB of VRAM was already used by other applications during the run, so timings are
indicative only; M3+ timings will be taken with the GPU otherwise idle.

## Open issues raised by M0

| # | Issue | Plan |
|---|---|---|
| O-1 | bitsandbytes 4-bit generation is slow (17.0 tok/s for 1.5B, vs 51.8 tok/s for the 8B GGUF in Ollama). bitsandbytes is a training format, not a serving format | M5 compares deployment formats separately (merged LoRA → FP16 / GGUF); accuracy and latency must name the runtime |
| O-2 | Only 153 unique TRAIN SQL queries | M4 data-scaling curve (153 / ≈ 300 / ≈ 600 items, generator restricted to TRAIN question types and non-TEST places) |
| O-3 | Indus-1.1B-IT architecture, tokenizer, context length, Tamil support and licence unverified | M3, licence checked before any modified weights are shared |
