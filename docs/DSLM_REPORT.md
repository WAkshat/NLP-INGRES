# Small-Model Fine-Tuning for Multilingual Text-to-SQL (INGRES) — Final Report

December 2026. Every number here is measured and traceable to a file in `experiments/dslm/`; every design choice is
recorded with its reason and impact in [`DSLM_DECISION_LOG.md`](DSLM_DECISION_LOG.md) (D-01 to D-60). Reproduction:
[`DSLM_REPRODUCIBILITY.md`](DSLM_REPRODUCIBILITY.md).

## 1. Summary

**Question.** For questions in English, Hindi, Hinglish and Tamil over India's official groundwater database, does
QLoRA fine-tuning of a small model (1-4B) beat prompting the same model, on query structures it has seen *and* on
structures it has never seen, and at what cost?

**Answer.** Yes, on both. Qwen3-4B fine-tuned with QLoRA on 448 training questions, on one 8 GB laptop GPU:

| System | Seen structures (268 q) | Unseen structures (328 q) |
|---|---|---|
| Base Qwen3-4B, zero-shot | 25.4% | 14.6% |
| Base Qwen3-4B, 3 retrieved examples | 47.4% | 22.3% |
| **Fine-tuned Qwen3-4B (3 seeds)** | **61.1 +/- 2.7%** | **43.7 +/- 2.0%** |
| **Fine-tuned + value snapping** | **81.1 +/- 0.6%** | **44.2 +/- 2.4%** |
| qwen3:8b, 3 examples + value snapping (reference) | 71.3% | 30.5% |

Metric: execution accuracy (the predicted SQL must return the gold result). Every fine-tuned seed beats few-shot
prompting on both splits (+11.6 to +16.8 points seen, p <= 0.007; +19.8 to +23.8 unseen, p = 1e-5, item-clustered
permutation tests). With the same post-processing, the fine-tuned 4B model beats the 8B model on both splits for all
three seeds (p <= 0.015). Deployed in 4-bit it answers in 7.5 s (median, single request) with 4.1 GB of GPU memory.

## 2. Hypotheses (declared before any experiment)

| | Hypothesis | Result |
|---|---|---|
| H1 | Few-shot beats zero-shot for every model | **Supported** (3 models, both splits, p <= 0.016) |
| H2 | Fine-tuning beats few-shot on seen structures | **Supported** (3/3 seeds, p <= 0.007) |
| H3 | Fine-tuning does **not** beat few-shot on unseen structures (only 112 unique training queries) | **Rejected**: the gain on unseen structures (+19.8 to +23.8) is larger than on seen ones |
| H4 | 4-bit loses < 2 points vs 16-bit at half the memory | **Not testable as planned**: 16-bit does not fit the GPU; subset comparisons (12-45 questions) differ by 1-2 questions |
| H5 | Hindi and Tamil trail English, partly due to tokenization | **Supported in direction** for every model; tokenizer link not tested |

## 3. Evaluation methodology

- **Benchmark v2 with a held-out-structure split** (`data/benchmark/v2/`). Each gold query is reduced to a SQL skeleton
  (sqlglot syntax tree, names and literals ignored); question types whose skeletons are >= 95% similar are grouped
  (38 types -> 27 groups) and 13 whole groups are held out. Every unseen test query is at most 92% similar to any
  training query (median 84%; seen test queries: median 100%). Unit-tested for leakage. Splits: train 448 questions
  (112 items x 4 languages), dev 180, test_seen 268, test_unseen 328, plus noisy hard_test_seen 196 / hard_test_unseen 64.
- **Statistics that respect the 4-language clustering.** Each item appears in four languages, so outcomes are
  correlated (design effect 1.5-2.1). Confidence intervals use a cluster bootstrap by item; paired comparisons use a
  sign-flip permutation test on per-item differences. Re-analysing the earlier project with this method left every
  significant claim significant (p-values 1.4-56x larger).
- **One harness for every model** (`src/dslm/harness.py`): identical prompt (schema + conventions + optional k retrieved
  examples), greedy decoding, 512 output tokens, read-only execution; metrics: execution accuracy, SQL validity (parses
  and executes), failure types, latency, tokens/s, memory. Self-tests: gold SQL scores 100% on all 1,484 questions.
- **Discipline.** Design and epoch selection on DEV only; each test split run once per final configuration.

## 4. Baselines (M3)

| Model (4-bit unless stated) | k | Seen | Unseen |
|---|---|---|---|
| Qwen2.5-Coder-1.5B | 0 / 3 | 1.9 / 26.1 | 2.4 / 8.2 |
| Qwen3-4B | 0 / 3 | 25.4 / 47.4 | 14.6 / 22.3 |
| qwen3:8b (Ollama, Q4_K_M) | 0 / 3 | 20.5 / 56.0 | 16.8 / 30.2 |
| Indus-1.1B-IT | probe | no SQL in 40 attempts | — |

**Indus-1.1B-IT cannot run this task.** It is a GPT-2-architecture model with a 1,024-token context window; in its
tokenizer our zero-shot prompt is 5,492 tokens (English costs 6.2 tokens per word, Tamil 21.6), and the gold SQL alone
averages 288 tokens. Its tokenizer is the most efficient for Hindi (1.62 tokens/word vs 4.96 for Qwen) but it was
pre-trained on Hindi only. Licence OSL-3.0 (copyleft); the Qwen models are Apache-2.0.

## 5. Fine-tuning (M4)

**Model.** Qwen3-4B, base weights frozen in 4-bit NF4. Each of the 7 linear projections in all 36 blocks gets a LoRA
update: `h = W0 x + (alpha/r) B A x`, r = 16, alpha = 32, dropout 0.05, B initialised to zero (training starts at the base
model); 33,030,144 trainable parameters (0.8% of the model).

**Objective.** Cross-entropy on the answer tokens only (the fenced gold SQL plus the end-of-turn token, which teaches the
model to stop); prompt tokens are never targets. Logits are computed only at answer positions.

**Optimisation.** AdamW, lr 2e-4, 10% linear warm-up then linear decay, gradient clipping at 1.0, effective batch 8,
gradient checkpointing, 3-epoch schedule. Epoch chosen on DEV (seed 0: epochs 1/2/3 = 54.4/64.4/64.4% -> epoch 2);
seeds 1 and 2 reuse epoch 2 within the same schedule.

**Shared-prefix packing.** 1,696 of each example's ~1,860 tokens are the identical system + schema + conventions
prefix. Within one optimiser step the weights do not change, so the step's 8 examples are packed into one sequence
`[prefix][ex1]...[ex8]` with a 4-D attention mask (each example sees only the prefix and itself) and positions that
restart after the prefix for every example. Loss and every gradient equal separate passes exactly on a test model;
isolation, positions and the loss mask are each unit-tested. One difference: LoRA dropout on the shared prefix is drawn
once per step, not once per example (same expected objective, slightly correlated gradient noise).

**Results (3 seeds).**

| Seed | Seen | Unseen | Valid SQL seen / unseen |
|---|---|---|---|
| 0 | 59.0 [49.6, 68.7] | 43.0 [34.8, 51.8] | 99.3 / 83.8 |
| 1 | 64.2 [54.9, 73.5] | 46.0 [37.5, 55.2] | 98.1 / 83.8 |
| 2 | 60.1 [50.7, 69.4] | 42.1 [33.5, 50.9] | 98.9 / 75.6 |
| **Mean +/- sd** | **61.1 +/- 2.7** | **43.7 +/- 2.0** | |

By language (seen + unseen, mean of 3 seeds; base with 3 examples in brackets): English 60.0 (43.0), Hindi 49.2 (29.5),
Hinglish 53.7 (34.2), Tamil 43.2 (27.5). Every language gains 15-20 points; Tamil remains the weakest.

## 6. Post-generation pipeline (M5)

The earlier pipeline's components split into those that act **before** generation (schema hints, place hints,
retrieved examples, year hints, metric definitions: they change the prompt the adapter was trained on) and **after**
generation (value snapping, execution, repair loop). Only **value snapping** was applied: it is deterministic and needs
no new generation, so it runs on the saved predictions of every model. It replaces place literals in the SQL with the
exact database spelling.

| | Seen raw -> snapped | Unseen raw -> snapped |
|---|---|---|
| Base Qwen3-4B, k = 3 | 47.4 -> 60.8 | 22.3 -> 22.3 |
| qwen3:8b, k = 3 | 56.0 -> 71.3 | 30.2 -> 30.5 |
| Fine-tuned (3 seeds) | 61.1 -> **81.1 +/- 0.6** | 43.7 -> 44.2 |

Snapping never turned a correct answer into a wrong one (0 losses in every run). It fixes place spellings, which is
why it lifts seen structures and barely touches unseen ones, whose errors are mostly logic. It also removes most of the
seed-to-seed spread on seen structures (+/- 2.7 -> +/- 0.6): the seeds differ mainly in how they spell places.

## 7. Deployment (M5)

Single request, seed 0 model, predetermined DEV subsets (45 questions GPU, 12 CPU):

| Deployment | Latency p50 / p95 | Memory | Notes |
|---|---|---|---|
| **GPU, 4-bit NF4** | **7.5 / 14.1 s** | 4.1 GB VRAM | chosen configuration |
| GPU, 8-bit int8 | 15.3 / 22.7 s | 5.8 GB VRAM | 2.0x slower, no more accurate on the subset |
| CPU, bf16 (Ryzen 7 9700X) | 37.7 / 45.3 s | 11.1 GB RAM | runs offline without a GPU, about 5x slower |

Batched evaluation throughput (not single-request latency): left-padded batches of 4 are 2.48x faster than sequential;
a shared-prefix KV cache adds a further 1.22x (3.04x vs sequential) but was not adopted for the accuracy runs (below).

## 8. Efficiency engineering, reported separately

| What | Measurement | Speedup |
|---|---|---|
| Training: shared-prefix packing | 56.2 -> 7.1 s per optimiser step (3-step check vs 168-step run); same first 3 steps, same examples: 168.7 -> 20.9 s | **7.9x** (8.1x on identical steps) |
| Training: no fp32 up-cast of the base | 80.2 -> 56.2 s/step; peak VRAM 6,710 -> 5,471 MiB (other apps held 1,762 vs 268 MiB, so part of the gain is avoided spilling) | 1.4x |
| Inference: batch 4 vs sequential | 7.82 -> 3.14 s per question | 2.48x |
| Inference: shared-prefix cache vs batch 4 | 3.14 -> 2.57 s per question | 1.22x (incremental; 3.04x vs sequential) |

Peak VRAM over full packed training runs was 5,506-5,732 MiB; the unpacked setup was only measured over 3 steps
(5,471 MiB), so no memory saving is claimed for packing.

**Finding: batched GPU decoding is not batch-invariant.** On the real model, batch 4 changes the greedy output of 1 in
45 questions relative to batch 1 (4-bit/bf16 kernels sum in a different order for different batch shapes); the
shared-prefix cache path changes 2 in 45. All accuracy runs therefore use one method (left-padded batch 4) for every
model and seed.

## 9. Failure analysis

- **Wrong but valid answers** (fine-tuned, seen + unseen): for seed 0, 99 miss the exact place spelling, 17 use the
  wrong year set, 126 have other logic errors; snapping removes 59 of the place errors.
- **Non-executing queries on unseen structures** (16-24% of answers): across the 3 seeds, 156 of 186 cite a column that
  does not exist (the model reuses familiar column patterns in an unfamiliar query shape), 18 are runaway outputs that
  repeat until the 512-token limit, 10 are syntax errors. They concentrate in a few held-out types: transition-vs-state
  (64), two-year counts (31), largest-increase (28). On seen structures only 10 queries fail, all unknown columns.
- **Generalisation is the open problem.** Even the best system answers 44% of unseen-structure questions, against 81%
  of seen ones.

## 10. Limitations and threats to validity

- All questions come from one template generator (the team chose not to write a human test set). A fine-tuned model can
  learn the generator's style; the held-out-structure split limits this but does not remove it.
- No native-speaker validation of the Hindi, Hinglish and Tamil questions.
- Three seeds; the epoch was chosen on seed 0's DEV score (epochs 2 and 3 tied).
- Value snapping uses the database's place names: it is a deployment component, not a model ability.
- Deployment numbers come from one Windows machine with other applications holding 1-2.5 GB of GPU memory.
- Not run: the LoRA rank sweep (deferred) and a paid API reference model (needs approval).

## 11. Questions to check your understanding

1. Snapping raised the fine-tuned model from 61.1% to 81.1% on seen structures but left unseen ones almost unchanged.
   What does that say about which errors fine-tuning fixed, and which remain?
2. The seed spread on seen structures fell from 2.7 to 0.6 points after snapping. Why can post-processing reduce
   run-to-run variance, and what does that imply about where the seeds differ?
3. H3 predicted that 112 unique training queries would not generalise to new structures; the measured gain on unseen
   structures was the largest. Give two explanations, and an experiment that would tell them apart.
4. Packing shares one LoRA-dropout mask across the 8 examples of a step. Why is the expected gradient unchanged, and
   what happens to its variance?
5. 8-bit was twice as slow as 4-bit on the same GPU. Why can a less compressed format be slower, and what would you
   measure before choosing a serving precision on a different GPU?
6. Batch 4 changed 1 of 45 greedy outputs relative to batch 1. Why does that happen, and why does it matter more for
   comparing two systems than for reporting one system's accuracy?
