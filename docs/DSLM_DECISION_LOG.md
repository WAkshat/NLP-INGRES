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
| M1 Benchmark v2 (unseen-structure split) + clustered statistics | **Done 2026-11-27** |
| M2 Shared evaluation harness | Next |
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
| D-10 | 11-27 | **Freeze benchmark v1; add v2 splits alongside** (done in M1: `data/benchmark/v2/`) | v1 splits by item: 376/384 TEST questions share a question type with TRAIN | Re-split v1 | Published 81.3% / 70.4% stay valid; v2 adds a true unseen-structure test | Two benchmark versions to explain |
| D-11 | 11-27 | **Cluster bootstrap by item** for CIs and paired tests (done in M1, see D-18) | TEST is 384 questions but only 96 items × 4 languages; treating them as independent overstates confidence | Plain bootstrap / McNemar on 384 | Honest uncertainty; earlier p-values will be re-checked and any that weaken reported | Wider intervals; some earlier claims may become non-significant |
| D-12 | 11-27 | **SQLGlot (SQLite dialect) for the SQL-validity metric** | Need a parser-level check separate from execution | Regex; execution only | Verified it does not false-flag gold: **612/612 TRAIN gold queries parse** | Parser dialect gaps possible for unusual SQL (checked at M2 on all splits) |
| D-13 | 11-27 | **Stack:** reject PostgreSQL; defer MLflow, FastAPI, Docker | Data is a 21.8 MB read-only file; PostgreSQL changes the dialect and every gold query without testing anything about language models | Adopt the full brief stack now | Less setup, fewer moving parts; one JSONL row per run records config, seed, hardware and metrics | Revisit MLflow beyond ≈ 30 runs, FastAPI/Docker only if M6 needs serving |
| D-14 | 11-27 | **"Structure" = sqlglot AST skeleton** (pre-order node types; identifiers and literal values ignored); similarity = difflib ratio of two skeletons | 7 of 38 intents have a structural twin with similarity **1.0** (e.g. `unit_category` vs `unit_metric` differ only in the selected column). Holding out a single intent would leave its twin in TRAIN: a fake "unseen" | Hold out by intent; hand-made pattern families (subjective); `template_id` (a question-wording template, not SQL structure) | Objective and reproducible; the split guarantee is checked by a unit test | Ignoring identifiers is conservative (queries on different tables can count as the same structure); difflib ratio is a heuristic, not a tree edit distance |
| D-15 | 11-27 | **Single-linkage clusters at similarity >= 0.95; hold out whole clusters** | Guarantees no unseen query has a TRAIN query of (near-)identical structure | Lower threshold (fewer, larger clusters; one already holds 9 intents); complete linkage | 38 intents -> 27 clusters. **Every unseen query's nearest TRAIN skeleton <= 0.92 (median 0.844); seen TEST median 1.0** | 0.95 is a judgement call, fixed before any model ran on v2 and never tuned; single linkage can chain |
| D-16 | 11-27 | **Held-out clusters chosen by seeded shuffle (seed 0): one per difficulty first, then fill to 75-125 clean items** | Brief asks for 300-500 held-out queries; all 4 difficulty levels must be represented | Hand-pick clusters (cherry-picking risk); pure random (could miss a difficulty) | Chosen from structure and size only. Result: 13 clusters / 13 intents, **82 items = 328 questions** | **Difficulty skew**: multi-hop is 33% of unseen vs 6% of seen TEST, so seen-vs-unseen must also be reported per difficulty. TRAIN shrinks from 153 to 112 items (448 questions) |
| D-17 | 11-27 | Unseen set = held-out items from v1 TRAIN + DEV + TEST (clean); held-out HARD_TEST items kept apart as `hard_test_unseen` (16 items, 64 questions) | v1 TEST alone has too few items of any held-out cluster; noise is a separate factor | Mix noisy items in | Clean measure of novelty; noise effect measurable separately | `hard_test_unseen` is small (wide CIs) |
| D-18 | 11-27 | **Clustered statistics:** cluster-bootstrap CIs (2,000 resamples, seed 0), sign-flip permutation test on per-item differences (100,000, seed 0), design effect | Each item appears in 4 languages and outcomes are correlated (design effect 1.5-2.1 measured) | McNemar on 384 questions (anti-conservative); mixed-effects logistic regression (more assumptions, harder to defend) | No distributional assumptions; easy to explain; tested on synthetic data with known answers | Smallest reportable p is about 1e-5 with 100k permutations |
| D-19 | 11-27 | **Round percentages half-up from exact counts** | Python's `round` is half-even: 312/384 = 81.25% printed as 81.2% vs the published 81.3% | `round()` | Numbers match across all documents | None |
| D-20 | 11-27 | **Reference qwen3:8b pipeline to be re-run on v2 with the TRAIN_v2 retrieval pool** (*planned*, M3) | v3's retrieval pool is v1 TRAIN, which contains examples of every held-out structure | Reuse the v3 numbers | Fair comparison on `test_unseen` | One more ~20-min GPU run |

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

### M1 benchmark v2: `data/benchmark/v2/manifest.json`

Command: `.venv-dslm\Scripts\python scripts\dslm\m1_build_splits.py`. Held-out intents (13): count_category_two_years,
count_districts_soe_above, count_improved_state, district_largest_increase, district_min_soe_state,
national_category_by_year, state_largest_oe_decrease_stable, state_volume_bcm, top_k_units_state,
top_oe_districts_irrigation, transition_vs_state, units_above_district_soe, units_oe_all_years.

| Split | Items | Questions | simple / filtered / cross-year / multi-hop (questions) |
|---|---|---|---|
| train | 112 | 448 | 176 / 152 / 72 / 48 |
| dev | 45 | 180 | 44 / 84 / 12 / 40 |
| test_seen | 67 | 268 | 104 / 100 / 48 / 16 |
| **test_unseen** | **82** | **328** | 28 / 104 / 88 / 108 |
| hard_test_seen | 49 | 196 | 72 / 32 / 68 / 24 |
| hard_test_unseen | 16 | 64 | 4 / 8 / 32 / 20 |

Leakage tests (`tests/test_dslm_m1.py`, 8 pass): no item in two splits; no held-out intent in TRAIN/DEV; no gold SQL
shared between TRAIN and test_unseen; every unseen query < 0.95 similarity to all TRAIN queries; 4 languages per item;
v1 unchanged. Note: 2 test_seen items (`irrigation_share_state`, 8 questions) have no TRAIN example in v1 or v2
(nearest similarity 0.857).

### M1 clustered re-analysis of published results: `experiments/dslm/m1_reanalysis.json`

Design effect (variance inflation from the 4-language clustering): 1.54 (original, TEST), 1.59 (v3, TEST),
2.05 (original, HARD), 1.65 (v3, HARD). **Effective TEST sample is about 384 / 1.59 = 242 questions, not 384.**

| Comparison | Split | Wins/losses | Diff (cluster 95% CI), points | p naive (published) | p clustered |
|---|---|---|---|---|---|
| v3 vs original | TEST | 51/16 | +9.1 [+4.7, +13.5] | 2.2e-5 | **1.9e-4** |
| v3 vs original | HARD | 42/12 | +11.5 [+5.8, +17.7] | 5.2e-5 | **8.4e-4** |
| full (Tamil fix) vs original | TEST | 12/2 | +2.6 [+0.8, +4.7] | 0.013 | 0.019 |
| v2 (year rule) vs full | TEST | 21/7 | +3.6 [+0.8, +6.8] | 0.013 | 0.028 |
| v3 vs v2 | TEST | 24/13 | +2.9 [-0.5, +6.0] | 0.099 | 0.14 (still not significant) |
| v3 vs v2 | HARD | 34/11 | +8.8 [+2.7, +15.4] | 0.0008 | 0.012 |
| v3 vs v2 | DEV | 23/3 | +8.8 [+3.1, +15.4] | 8.8e-5 | 0.0049 |
| v3 vs v3_loio | TEST | 123/7 | +30.2 [+23.4, +37.5] | 1.6e-28 | <= 1e-5 (floor) |

Accuracy CIs, naive -> clustered: v3 TEST 81.3% [77.3, 85.2] -> [76.0, 85.9]; original TEST 72.1% [67.4, 76.3] -> [66.4, 77.6].

**Conclusion: every published claim that was significant at alpha = 0.05 stays significant; p-values grow 1.4x to 56x,
and the one non-significant step (v3 vs v2 on TEST) stays non-significant.** Earlier documents keep their numbers; new
reports use the clustered ones.

**Composition check.** v3, which had every structure in its retrieval pool, on the v2 subsets: test_seen 79.9% (268 q),
test_unseen 83.5% (164 q: only the v1 DEV/TEST part; v3 was not run on TRAIN items). So the unseen subset is not harder
*for a system that has seen its structures*; a drop there in M3/M4 can be attributed mainly to structural novelty.
Per-difficulty cells are small (e.g. unseen cross-year n = 24), so only the totals carry weight.

## Open issues

| # | Issue | Plan |
|---|---|---|
| O-1 | bitsandbytes 4-bit generation is slow (17.0 tok/s for 1.5B, vs 51.8 tok/s for the 8B GGUF in Ollama). bitsandbytes is a training format, not a serving format | M5 compares deployment formats separately (merged LoRA → FP16 / GGUF); accuracy and latency must name the runtime |
| O-2 | Only 153 unique TRAIN SQL queries | M4 data-scaling curve (153 / ≈ 300 / ≈ 600 items, generator restricted to TRAIN question types and non-TEST places) |
| O-3 | Indus-1.1B-IT architecture, tokenizer, context length, Tamil support and licence unverified | M3, licence checked before any modified weights are shared |
| O-4 | TRAIN v2 has 112 unique items (448 questions): even less data for fine-tuning | M4 data-scaling curve, generator restricted to TRAIN_v2 intents and non-test places |
| O-5 | Unseen set is 33% multi-hop vs 6% for seen TEST | Report every seen/unseen comparison overall **and** per difficulty |
