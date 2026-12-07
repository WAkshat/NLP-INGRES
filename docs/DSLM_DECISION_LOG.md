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

**Hypothesis status (2026-12-08).** H1 few-shot > zero-shot: **supported** for all three models (all p <= 0.016).
H2 fine-tuning > few-shot on seen structures: **supported** (3/3 seeds, p <= 0.007). H3 fine-tuning does not beat
few-shot on unseen structures: **rejected** (3/3 seeds, +19.8 to +23.8 points, p = 1e-5). H4 4-bit loses < 2 points vs
16-bit: **not testable as planned** (16-bit does not fit the GPU; CPU bf16 on 12 questions: 91.7% vs 83.3%, 1 question
apart; 8-bit on 45 questions: 60.0% vs 64.4%, 2 questions apart; neither difference is interpretable at these sizes).
H5 Hindi/Tamil trail English: **supported in direction** for every model (tokenizer link untested).

## Status

| Milestone | State |
|---|---|
| M0 Environment smoke test | **Done 2026-11-27 — pass** |
| M1 Benchmark v2 (unseen-structure split) + clustered statistics | **Done 2026-11-27** |
| M2 Shared evaluation harness | **Done 2026-11-27** |
| M3 Baselines (3 small models × zero/few-shot) + tokenizer inspection | **Done 2026-11-29** |
| M4 QLoRA MVE (r = 16, 3 seeds) | **Done 2026-12-08** |
| M5 Post-generation pipeline + deployment (rank sweep deferred; API needs approval) | **Done 2026-12-08** |
| M6 Serving / packaging, only what M5 justifies | **Done 2026-12-08** |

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
| D-21 | 11-27 | **One prompt for every model:** compact schema (incl. exact state spellings) + the shared `CONVENTIONS` + optional k examples + question, reusing `src/baselines/llm.py`; greedy decoding, 512 output tokens max | A model comparison is only fair if the inputs are identical | A prompt tuned per model (each model would get a different amount of help) | Fair comparison; no new prompt code; about 2,170 prompt tokens with k = 3 (measured), fits every candidate's context | `CONVENTIONS` was written from qwen3:8b's errors in earlier phases, so it may suit Qwen models slightly better; stated as a caveat |
| D-22 | 11-27 | **Model-level comparison excludes the pipeline's helpers** (place linker, year rule, value snapping, repair loop) | The brief's experiments compare models; the helpers would hide model differences. The full pipeline stays as a separate reference row | Run every model inside the full pipeline | Measures the model itself; simpler, faster runs | Absolute EX will be lower than the system's 81.3%; the reference must be labelled "system", not "model" |
| D-23 | 11-27 | **Retriever = base multilingual-e5-small; pool = TRAIN_v2 only** | The fine-tuned linker was trained on v1 TRAIN, which contains the held-out structures | Fine-tuned linker | No leakage into test_unseen through the retriever | Base e5 may retrieve worse examples than the fine-tuned one (not measured) |
| D-24 | 11-27 | **"Retrieval vs no retrieval" = k = 3 retrieved examples vs k = 0**; the full compact schema is always in the prompt; no schema hints | The compact schema fits every model's context, so schema retrieval is unnecessary; schema hints from the fine-tuned linker would leak (D-23), and base-e5 hints are weak (recall@3 0.409) | Schema-hint retrieval | One clean variable; matches the earlier finding that retrieved examples were the largest single gain (-36.5 points without them) | The brief's "schema grounding" is tested through examples, not column retrieval; revisit if a model's context is too short |
| D-25 | 11-27 | **SQL extraction rule:** fenced block if present, else text from the first SELECT/WITH, else "no SQL" | Models differ in how much prose they add; the old `extract_sql` treated any prose as SQL, so a refusal counted as an execution error | Fenced blocks only (punishes bare-SQL models); old rule | Same rule for every model; failure types become meaningful (the null backend now gives `no_sql`, not `exec_error`) | A query buried after prose that starts with the word "with" could be cut wrongly (not seen yet) |
| D-26 | 11-27 | **Metrics:** EX (existing metric); validity = SQLGlot parses (SQLite) **and** the read-only executor runs it; failure types no_sql / parse_error / exec_error / refused / timeout; all with item-clustered CIs, per split, language and difficulty | The brief asks for EX, SQL validity and failure rate; the clustered CIs follow D-18 | Validity = parse only (misses runtime errors) | One definition for every model | A query that is valid but answers a different question counts as valid; only EX catches that |
| D-27 | 11-27 | **Speed and cost:** latency = generation time only, after 3 TRAIN warm-up questions; p50/p95; tokens/s = total output tokens / total generation time; local cost = generation seconds per correct answer. Memory: HF = torch peak allocated VRAM + Windows peak working set; Ollama = server RAM + total GPU memory in use | Generation dominates (97.6% of the old pipeline's time); warm-up removes first-call effects | Wall-clock including execution; energy measurement (no meter) | Comparable across models on one machine | HF and Ollama memory figures are measured differently and must not be compared directly; API cost deferred to M5 |
| D-28 | 11-27 | **No response cache in the harness; per-question JSONL is resumable instead** | Cached replies would make latency meaningless | Reuse the old response cache | Every latency is real; an interrupted CPU run can resume | Re-running costs GPU time |
| D-29 | 11-27 | **Self-test backends:** `oracle` (gold SQL) and `null` (no SQL) | A harness bug would silently corrupt every result | Trust the code | **Oracle: 100% EX and 100% validity on all 1,484 v2 questions** (this also proves SQLGlot parses every gold query); null: 0% EX, 100% failure, all `no_sql` | None |
| D-30 | 11-27 | **API backend deferred to M5** | Needs your authorisation and a budget | Build it now | Nothing paid is run without approval | — |
| D-31 | 11-27 | **Baselines in 4-bit NF4** for every Transformers model (except the Indus probe, D-33) | QLoRA trains on a 4-bit base, so "base vs fine-tuned" must compare at the same precision; Qwen3-4B in bf16 (about 8 GB) does not fit the 8 GB GPU next to other apps | bf16 where it fits, 4-bit elsewhere (mixed precisions, unfair) | One precision for all; the precision effect itself is measured in M5 (FP16 vs 8-bit vs 4-bit) | Baseline numbers are 4-bit numbers; small models may lose more from 4-bit |
| D-32 | 11-27 | **Pure greedy decoding for every model:** the model's shipped `generation_config` is replaced (no sampling, no repetition penalty, no n-gram blocking) | Shipped defaults differ and hurt SQL: Qwen2.5-Coder ships `repetition_penalty` 1.1 (penalises repeating `JOIN`, `ON`, table aliases); Indus ships 5-beam sampling with `no_repeat_ngram_size` 3, and its `generation_config.json` is not valid JSON | Use each model's defaults | Same decoding for all; deterministic | Some models may be tuned to need their penalty (not observed) |
| D-33 | 11-27 | **Indus-1.1B-IT cannot run the shared protocol; it is evaluated with a question-only probe on DEV and excluded from the comparison and from fine-tuning** | Measured: context window **1,024** tokens (GPT-2, learned absolute positions); our zero-shot prompt is **5,492 tokens** in its tokenizer (max 5,868; 6,818 with k = 3); gold SQL alone averages 288 tokens (max 726); English costs 6.23 tokens/word, Tamil 21.6. Model card: pre-trained on 22 B tokens of Hindi and dialects; no code or SQL listed | Truncate the schema (1,024 tokens is about 1,070 English characters: no usable schema fits); extend positions (learned absolute embeddings need retraining); translate the prompt to Hindi (SQL identifiers are English) | Honest: a 0% from an impossible prompt would say nothing about the model. The probe still measures whether it can write SQL at all | The brief asked for Indus as a baseline; it is reported as a measured limitation instead. Its strength (Hindi: 1.62 tokens/word vs 4.96 for Qwen) cannot be used for this task |
| D-34 | 11-27 | **Fold the system message into the user turn when a chat template drops it** (detected automatically on the first prompt) | Indus's template renders only user/assistant turns, so the SQL instructions would silently disappear | Leave it (instructions lost) | Every model sees the same instructions; Qwen templates keep the system turn and are unchanged; unit-tested | None |
| D-35 | 11-27 | **A prompt longer than the context window is a failure (`context_overflow`), never silently truncated**; output length is capped at the remaining context | Silent truncation would cut the schema or the question and still produce a score | Truncate from the left | Failures are visible and counted; unit-tested | None |
| D-36 | 11-27 | **Qwen3-4B in non-thinking mode** (`enable_thinking=False`) | Matches the qwen3:8b reference (thinking off); keeps latency bounded and comparable | Thinking on (much longer outputs) | Comparable latency and output budget | Thinking might raise accuracy; untested (possible M5 ablation) |
| D-37 | 11-27 | **Larger reference model = qwen3:8b in Ollama (Q4_K_M) with the same prompt**; the paid API reference stays in M5 | The 8B model already runs locally and is the earlier project's model | API now (needs approval) | Free; same harness | GGUF in Ollama vs bitsandbytes in Transformers: two different runtimes (speed and memory not directly comparable) |
| D-38 | 11-27 | **Licences checked before use:** Qwen2.5-Coder-1.5B-Instruct and Qwen3-4B are Apache-2.0; Indus-1.1B-IT is **OSL-3.0** | The brief requires a licence check before distributing modified weights | — | Fine-tuned Qwen adapters can be shared under Apache-2.0 terms. OSL-3.0 is copyleft and treats network deployment as distribution, so modified Indus weights would have to be released under OSL-3.0 with source; we do not modify Indus | The separate licence agreement document in `nickmalhotra/ProjectIndus` was not reviewed |
| D-39 | 11-27 | **Batched generation for Transformers models** (8 prompts per call, left padding); latency in these runs = batch time / batch size | Single-prompt generation would have taken about 6 h for M3 | Unbatched; fewer runs | **Identical SQL on 32/32 check questions; 3.5x faster** (0.92 vs 3.22 s per question) | HF "latency" in M3 is throughput, not single-request latency, and is not comparable with Ollama's (single requests). Real p50/p95 latency is measured in M5 |
| D-40 | 11-29 | **Qwen3-4B zero-shot run on DEV and the two test splits only** (no hard splits) | Time (saved about 15 min); zero-shot is the least informative configuration | Full run | Faster | Noise-robustness table has no Qwen3-4B zero-shot row |
| D-41 | 11-29 | **Qwen3-4B with k = 3 at batch 4, not 8** | At batch 8, 8 prompts of about 2,260 tokens filled the 8 GB GPU (7.7 GB in use, other apps hold about 2.4 GB) and generation slowed to **11.8 s/question** with no runaway outputs, consistent with spilling into shared system memory | Keep batch 8 | **2.64 s/question (4.5x faster)**; batch size does not change outputs (D-39 check) | Batch size now differs between runs (latency comparison already excluded by D-39) |
| D-42 | 11-29 | **Recommended M4 model: Qwen3-4B** (best small model), with Qwen2.5-Coder-1.5B as the fallback if QLoRA does not fit in memory | Qwen3-4B beats Qwen2.5-Coder-1.5B at k = 3 on both test splits (+21.3 points seen, p = 1e-5; +14.0 unseen, p = 9e-5). The brief asks to adapt "the best small model" | Fine-tune the 1.5B model as originally planned (cheaper, but starts 21 points lower) | Fine-tuning starts from the strongest base | 4B inference already peaks at 5.2 GB VRAM; QLoRA memory must be checked first (M4 step 1) |
| D-43 | 11-30 | **Own training loop** (`src/dslm/train.py`), not TRL `SFTTrainer` (closes D-09) | Every step must be defensible: example construction, masking, loss, schedule | TRL `SFTTrainer` (less code, but hides masking and loss normalisation) | About 120 lines, all visible; answer-only loss **unit-tested against the library's masked-label loss** (`tests/test_dslm_m4.py`) | No sequence packing or distributed training (not needed on one GPU) |
| D-44 | 11-30 | **Answer-only loss with `logits_to_keep`, and no fp32 up-casting of the base model** | Measured: with peft's `prepare_model_for_kbit_training`, peak VRAM was 6,710 MiB (other apps held 1,762 MiB of 8,123), i.e. past the card, at **80.2 s/step**. That helper casts every non-quantised weight to fp32, including Qwen3-4B's 389M-parameter tied embedding | Keep the helper; shorter prompts | **Peak VRAM 5,471 MiB (-1,239 MiB); 56.2 s/step (-30%)**; the 151k-way softmax is computed only for the ~97 answer positions, not the ~1,766 prompt positions | Norm layers stay in bf16 (the helper's fp32 norms are a stability measure; no instability seen in the smoke run) |
| D-45 | 11-30 | **Training example = the exact evaluation prompt (k = 0) + "```sql\n<gold SQL>\n```" + end-of-turn token; TRAIN_v2 only (448 examples)** | Base and fine-tuned models then differ only in their weights, so "base vs fine-tuned" is a clean comparison; the end-of-turn token teaches the model to stop (zero-shot base runs often hit the 512-token limit) | Train with retrieved examples in the prompt (longer sequences, slower); schema-free prompt (faster, but changes two things at once) | Clean comparison; no new prompt format | 95% of each sequence is the same schema prefix (1,766 of ~1,862 tokens): most compute is spent re-reading it |
| D-46 | 11-30 | **Hyper-parameters:** LoRA r = 16, alpha = 32, dropout 0.05 on all 7 projections (33,030,144 trainable parameters); AdamW lr 2e-4, no weight decay, 10% linear warm-up then linear decay, clip 1.0, effective batch 8 (micro-batch 1); **2 epochs, adapter saved per epoch, epoch chosen by DEV EX** | Standard QLoRA settings (D-07); 2 not 3 epochs because one epoch takes about 52 min here and the loss falls from 1.25 to 0.23 within 3 steps, so the model learns the format fast and a 3rd pass over only 112 distinct queries mostly risks memorising | Tune lr / epochs on DEV (several hours per trial) | One pre-declared configuration; DEV-only selection, tests run once | Not tuned; rank is varied in M5 |
| D-47 | 11-30 | **Seed 0 first; seeds 1 and 2 after reviewing it** | One seed takes about 2.5 h (train about 1.75 h + evaluation); the brief's 3 seeds would take about 7.5 h | Launch all 3 at once | Results and problems seen after 2.5 h, not 7.5 h | A single seed cannot show run-to-run variance; reported as such until seeds 1-2 run |
| D-48 | 11-30 | **Resumable training:** adapter, optimiser, scheduler and step saved every 8 steps; log written every step | The PC is paused often; a stop before an epoch ended lost all progress (11 min once) | Epoch-level saves only | A stop costs at most 8 steps (about 1 min after D-49) | A resumed run is close to, not bit-identical with, an uninterrupted one (dropout RNG not restored) |
| D-49 | 12-07 | **Shared-prefix packing for training:** the 8 examples of an optimiser step form one sequence [prefix][s1]...[s8]; a 4-D mask lets each example see only the prefix and itself; positions continue from the prefix | 1,696 of each example's ~1,860 tokens are the same system + schema + conventions prefix; within one step the weights are fixed, so the prefix needs computing once | Prefix KV caching (not possible across steps: LoRA changes q/k/v); shorter prompts (changes the experiment) | Tokens per step **14,828 -> 2,956**; **56.2 -> 7.1 s/step** (whole run: 168 steps in 1,192 s; same first 3 steps 168.7 -> 20.9 s, 8.1x). Peak VRAM: 4,495 MiB on one packed step, but 5,506-5,732 MiB over full packed runs; the unpacked setup was measured over 3 steps only (5,471 MiB), so **no memory saving is claimed** (corrected 12-08). Loss and every gradient equal separate passes exactly on a tiny fp32 model (unit test); on Qwen3-4B (bf16/4-bit) loss 0.6160 vs 0.6112 (0.8%, rounding) | Different floating-point summation order than separate passes |
| D-46b | 12-07 | **3 epochs restored** (D-46 had cut to 2 for time only), epoch still chosen on DEV | With D-49 an epoch takes about 7 min instead of 52; decided before any result was seen | Keep 2 | Standard setting; DEV picks the epoch | — |
| D-50 | 12-07 | **Seeds 1-2 reuse seed 0's DEV-chosen epoch (2)**: same 3-epoch learning-rate schedule, training stops after epoch 2 | Saves 2 x (3 DEV evaluations + 1 epoch of training), about 40 min | Choose per seed on DEV (the original plan) | Same schedule position for every seed, so the checkpoints are comparable | The epoch choice rests on one seed's DEV score (epochs 2 and 3 tied at 64.4%; the earlier one is taken) |
| D-51 | 12-07 | **Hard splits (noise) evaluated for seed 0 only**; seeds 1-2 on test_seen + test_unseen | Saves about 13 min per seed; the hypotheses are tested on the two main splits | All splits for every seed | Faster | Noise-robustness numbers have no seed spread |
| D-52 | 12-07 | **Shared-prefix KV cache for inference implemented, not adopted for M4** (prefix computed once; rows laid out [prefix][pads][question], position ids from the attention mask) | Same 1,696-token prefix in every prompt | — | Exact on a tiny fp32 model (unit test, including batch size 1). On Qwen3-4B + adapter: **3.04x faster than sequential, 1.22x faster than left-padded batch 4**; peak allocated VRAM 4,132 vs 4,815 MiB | 43/45 identical greedy tokens vs sequential (left-pad batch 4: 44/45); adopting it would mix two evaluation paths across seeds for about 10 min of saving. Kept for M5's deployment-throughput measurement |
| D-53 | 12-07 | Length bucketing implemented (opt-in), not benchmarked | Prompt lengths vary only 1,717-1,888 tokens; batches wait for the longest *output*, which prompt length does not predict | — | Order restored in results and files | Expected gain small; not measured |
| D-54 | 12-07 | **Adapter evaluation at batch 4, not 8** | Measured: batch 8 with the LoRA adapter filled the card (7.8 GB in use, other apps about 2.4 GB) and ran at 7.5 s/question | Batch 8 | **3.06 s/question** at batch 4 (2.5x faster) | — |
| D-55 | 12-07 | **Seeds 1-2 evaluated exactly like seed 0 (left-padded batch 4).** Finding: on the GPU, batched greedy decoding is **not batch-invariant**: 1 of 45 DEV answers differs between batch 4 and batch 1 (bf16/4-bit kernels sum in a different order for different batch shapes) | Consistency across seeds matters more than 10 minutes | Prefix cache (D-52); sequential batch 1 (2.5x slower) | Identical evaluation path for all three seeds | Results depend very slightly on batch size; all M3/M4 runs are batched, and this sensitivity (about 1 in 45 answers) is now measured and stated |
| D-49b | 12-07 | **Packing verified component by component** (`test_pack_layout_isolation_positions_and_loss_mask`): attention allowed exactly when the key is earlier and in the shared prefix or the same example; each example's positions restart at the prefix length; kept logits predict exactly the answer tokens; no prompt token is a target | The equality test (loss and gradients) covers these only indirectly | Rely on the equality test alone | Each property fails its own assertion if broken | **Dropout difference:** the shared prefix is computed once per step, so its LoRA-dropout mask is shared by the step's 8 examples (separate passes draw one per example). Expected objective unchanged; gradient noise slightly correlated within a step |
| D-56 | 12-07 | **M5 "fine-tuned model in the pipeline" = post-generation value snapping only** | Pre-generation components (schema hints, place hints, retrieved examples, year hints, metric definitions) change the rendered prompt the adapter was trained on: every prediction would need regenerating with an untrained prompt format, a new experimental variable. The repair loop needs new multi-turn generations; on the earlier pipeline it changed nothing on DEV (first-attempt EX = final EX) | Full pipeline with regeneration | No new variable; deterministic; no GPU | Year errors (17 of 242 for seed 0) are not addressed; the comparison is "+ snapping", not "+ every pipeline component" |
| D-57 | 12-07 | **Reuse saved predictions; link places once.** Snapping is applied to the stored raw SQL of every base, 8B and fine-tuned run; the place linker runs once per question (it reads only the question) and is cached (`m5_places.json`, 1,036 questions in 67 s on CPU, TRAIN_v2 stop-words) | Regenerating would repeat hours of GPU work for identical model inputs | Re-run the pipeline end to end | **Zero regeneration**; every snapped run is paired question-by-question with its raw run | Snapping uses the linker's places only to choose between case variants; it never sees the gold SQL |
| D-58 | 12-07 | **Deployment benchmark on predetermined subsets:** GPU = the 45 DEV questions of the inference benchmark; CPU = their first 12 (3 per language); sequential single-request generation only; 4-bit numbers reused from the inference benchmark; GPU 8-bit (bitsandbytes int8); CPU in bf16 | 16-bit 4B weights (about 7.5 GiB) do not fit the 8 GB card next to other apps, so 16-bit runs on CPU; a full test pass at 8-bit or on CPU would cost hours for a deployment (not accuracy) question | Full test splits per precision | About 30 min instead of several hours | Subset accuracy is indicative only; headline accuracy stays on full test splits at 4-bit |
| D-59 | 12-07 | **Scheduling:** CPU-only work (place linking, snapping, tests) overlaps GPU evaluation only where no latency claim is made; deployment latency is measured with nothing else running (GPU run first, CPU run after it) | Parallelism must not contaminate a latency number | Run everything in parallel | About 5 min saved; no contaminated latency | M4 evaluation latencies are throughput figures anyway (D-39) |
| D-60 | 12-07 | **`indic_transliteration==2.3.69` added to the DSLM environment** (same pin as the main environment) | The pipeline's value snapper imports the gazetteer, which needs it | Reimplement folding | Reuses the pipeline's exact snapping code | One more small dependency |
| D-61 | 12-08 | **M6 packaging = a single-question command (`scripts/dslm/ask.py`), a final report and a reproducibility guide; no FastAPI, no Docker** | M5 justifies one deployment: 4-bit on the local GPU for one user. The command reuses the tested harness (same prompt, greedy decoding, value snapping, read-only execution), so it is exactly the configuration behind the 81.1% result | FastAPI service (no multi-user need measured); Docker (GPU containers on Windows need WSL2) | Smallest deployable artefact; smoke-tested: correct answer, snapping fixed 'Nalanda' -> 'NALANDA', 11.9 s cold | No concurrency; a web service is future work if users need it |
| D-62 | 12-08 | **Adapters stay out of git** (132 MB each) | GitHub rejects files over 100 MB; checkpoints were already git-ignored | Git LFS; a GitHub release (publishing: needs the owner's approval) | Repository stays small; retraining takes about 20 min per seed | A fresh clone must retrain (or receive the adapter separately) to run `ask.py` |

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

### M2 evaluation harness: `src/dslm/harness.py`, `scripts/dslm/evaluate.py`

One command, any model: `.venv-dslm\Scripts\python scripts\dslm\evaluate.py --backend hf|ollama|oracle|null --model ...
--quant fp32|fp16|bf16|8bit|4bit --device cuda|cpu --adapter <LoRA dir> --shots k --splits ...`. Output: one JSONL row per
question (resumable), a summary JSON, and one line in `experiments/dslm/runs_index.jsonl`. Tests: `tests/test_dslm_m2.py`
(7 pass; with M1, 15 DSLM tests).

| Check | Result |
|---|---|
| Oracle backend, all 6 v2 splits (1,484 questions) | 100% EX, 100% validity, 0 failures |
| Null backend | 0% EX, 100% failure, all `no_sql` |

**Smoke runs** (first questions of DEV only, 2-3 items: they prove the backends work, they are **not** accuracy results):

| Run | Questions | EX | Validity | p50 / p95 latency | Output tok/s | Prompt tokens (mean) | Memory |
|---|---|---|---|---|---|---|---|
| HF Qwen2.5-Coder-1.5B-Instruct, 4-bit NF4, k = 3, GPU | 12 (3 items) | 66.7% | 100% | 2.62 / 2.88 s | 33.0 | 2,169 | weights 1,070 MiB; peak VRAM 1,872 MiB; peak RAM 2,693 MiB |
| Ollama qwen3:8b (Q4_K_M), k = 3 | 8 (2 items) | 100% | 100% | 1.56 / 1.76 s | 55.5 | 2,184 | server RAM 1,050 MiB; GPU in use (all apps) 7,532 MiB |

Note on O-1: plain 4-bit inference ran at 33.0 tok/s here vs 17.0 tok/s in M0; M0 generated with the LoRA and
k-bit-training wrappers still attached (likely cause, not isolated).

### M3 tokenizer inspection: `experiments/dslm/m3_tokenizers.json`

Command: `.venv-dslm\Scripts\python scripts\dslm\m3_tokenizers.py`. Prompt lengths use each model's own chat template, on the
180 DEV_v2 questions. Revisions: Qwen2.5-Coder-1.5B-Instruct `2e1fd397ee`, Qwen3-4B `1cfa9a7208`, Indus-1.1B-IT `7474839a8f`.

| | Indus-1.1B-IT | Qwen2.5-Coder-1.5B-Instruct | Qwen3-4B |
|---|---|---|---|
| Architecture / context window | GPT-2, **1,024** | Qwen2, 32,768 | Qwen3, 40,960 |
| Vocabulary | 32,270 | 151,665 | 151,669 |
| Prompt tokens, zero-shot (mean / max) | **5,492 / 5,868** | 1,764 / 1,900 | 1,768 / 1,904 |
| Prompt tokens, k = 3 (mean / max) | 6,818 / 8,872 | 2,265 / 2,999 | 2,269 / 3,003 |
| DEV prompts that fit with 512 output tokens | **0 / 180** | 180 / 180 | 180 / 180 |
| Gold SQL tokens (mean / p95 / max) | 288 / 551 / 726 | 91 / 192 / 244 | 91 / 192 / 244 |
| Tokens per word: English / Hindi / Hinglish / Tamil | 6.23 / **1.62** / 6.03 / 21.62 | 1.96 / 4.96 / 2.07 / 9.10 | same as Qwen2.5 |
| Characters per token: English / Hindi / Hinglish / Tamil | 1.04 / 3.34 / 1.04 / 0.39 | 3.31 / 1.09 / 3.03 / 0.93 | same |
| Lossless encode/decode (TRAIN questions, each language) | 112/112 | 112/112 | 112/112 |

Reading: Indus's tokenizer is the most efficient for Hindi (1.62 tokens/word, about 3x better than Qwen) but splits
English and SQL into almost single characters (1.04 characters per token) and Tamil into bytes (0.39). For a task whose
schema and output are English SQL, the context window is exhausted before the question is reached. Qwen2.5 and Qwen3
share one tokenizer; Hindi costs them 2.5x and Tamil 4.6x the tokens of English.

Indus sanity check: on its own model-card example (a Hindi question about India's Prime Minister) it answers correctly in
Hindi, so the model loads and decodes correctly; on the 40-question question-only SQL probe it produced no SQL
(results in the M3 baselines section).

### M3 baselines: `experiments/dslm/m3_report.json`, `experiments/dslm/m3_errors.json`

Commands: `scripts/dslm/m3_baselines.py` (queue), `scripts/dslm/m3_report.py`, `scripts/dslm/m3_errors.py`. Same prompt for
every model (D-21), greedy (D-32), 512 output tokens, 4-bit NF4 for Transformers models (D-31), qwen3:8b Q4_K_M in Ollama.
EX with item-clustered 95% CIs.

| Model | k | DEV (180) | test_seen (268) | test_unseen (328) | hard_seen (196) | hard_unseen (64) | Valid SQL, test |
|---|---|---|---|---|---|---|---|
| Qwen2.5-Coder-1.5B | 0 | 4.4 | 1.9 [0.0, 4.5] | 2.4 [0.9, 4.3] | 0.0 | 1.6 | 39% |
| Qwen2.5-Coder-1.5B | 3 | 38.9 | 26.1 [19.4, 32.8] | 8.2 [5.2, 11.6] | 16.3 | 10.9 | 81% |
| Qwen3-4B | 0 | 26.1 | 25.4 [17.5, 34.3] | 14.6 [10.1, 20.1] | — (D-40) | — | 84% |
| **Qwen3-4B** | **3** | 64.4 | **47.4 [39.5, 55.2]** | **22.3 [16.2, 28.7]** | 35.2 | 12.5 | 92% |
| qwen3:8b (reference) | 0 | 25.6 | 20.5 [13.8, 28.0] | 16.8 [11.0, 23.2] | 13.3 | 18.8 | 91% |
| qwen3:8b (reference) | 3 | 71.7 | 56.0 [47.4, 65.3] | 30.2 [23.2, 37.5] | 38.8 | 26.6 | 93% |
| Indus-1.1B-IT | probe | 0/40 SQL statements (26 of 40 hit the 512-token limit) | | | | | 0% |

Paired tests (item-clustered permutation; wins/losses; difference in points with 95% CI):

| Comparison | Split | W/L | Difference | p |
|---|---|---|---|---|
| Qwen2.5-Coder-1.5B k3 vs k0 | seen | 65/0 | +24.2 [+18.7, +30.6] | 1e-5 |
| Qwen2.5-Coder-1.5B k3 vs k0 | unseen | 22/3 | +5.8 [+3.1, +8.8] | 1.2e-4 |
| Qwen3-4B k3 vs k0 | seen | 75/16 | +22.0 [+13.1, +30.6] | 1e-5 |
| Qwen3-4B k3 vs k0 | unseen | 51/26 | +7.6 [+1.8, +13.7] | 0.016 |
| qwen3:8b k3 vs k0 | seen | 104/9 | +35.5 [+26.5, +44.8] | 1e-5 |
| qwen3:8b k3 vs k0 | unseen | 55/11 | +13.4 [+8.8, +18.6] | 1e-5 |
| Qwen3-4B vs Qwen2.5-Coder-1.5B (k3) | seen | 71/14 | +21.3 [+14.2, +28.4] | 1e-5 |
| Qwen3-4B vs Qwen2.5-Coder-1.5B (k3) | unseen | 63/17 | +14.0 [+7.9, +20.4] | 9e-5 |
| qwen3:8b vs Qwen3-4B (k3) | seen | 40/17 | +8.6 [+2.6, +14.6] | 0.012 |
| qwen3:8b vs Qwen3-4B (k3) | unseen | 50/24 | +7.9 [+3.1, +13.4] | 0.0056 |

By language (test_seen + test_unseen, 149 questions each), k = 3:

| Model | English | Hindi | Hinglish | Tamil |
|---|---|---|---|---|
| Qwen2.5-Coder-1.5B | 26.2 | 14.1 | 19.5 | 5.4 |
| Qwen3-4B | 43.0 | 29.5 | 34.2 | 27.5 |
| qwen3:8b | 45.6 | 38.3 | 43.0 | 40.3 |

Valid-but-wrong answers on the two test splits, by first matching cause (`m3_errors.py`):

| Model (k = 3) | Valid but wrong | Wrong year set | Gold place spelling missing | Other (logic, column, aggregation) |
|---|---|---|---|---|
| Qwen2.5-Coder-1.5B | 383 | 119 | 133 | 131 |
| Qwen3-4B | 348 | 44 | 93 | 211 |
| qwen3:8b | 307 | 31 | 88 | 188 |

Speed and memory (Transformers latencies are batched throughput, D-39; not comparable with Ollama):

| Model | k | Time per question | Output tok/s | Peak VRAM | Hit 512-token limit |
|---|---|---|---|---|---|
| Qwen2.5-Coder-1.5B | 0 / 3 | 1.74 / 0.71 s (batch 8) | 128.7 / 126.1 | 2,535 / 3,358 MiB | 189 / 2 of 1,036 |
| Qwen3-4B | 0 / 3 | 3.76 (batch 8) / 2.64 s (batch 4) | 37.0 / 33.4 | 5,923 / 5,187 MiB | 11 / 0 |
| qwen3:8b (Ollama) | 0 / 3 | p50 1.88 / 1.71 s (single requests) | 68.5 / 55.0 | about 7.2 GB GPU in use (all apps) | 12 / 4 |

**Findings**
1. **H1 supported for every model:** retrieved examples help on both splits (all p <= 0.016), but the gain on unseen
   structures is 3 to 4x smaller than on seen ones (e.g. Qwen3-4B +22.0 vs +7.6). Examples mostly help by showing a
   near-identical query, which is what fine-tuning will also learn: the seen/unseen gap is the thing to watch in M4.
2. **Every model roughly halves from seen to unseen structures** (Qwen3-4B 47.4 -> 22.3; qwen3:8b 56.0 -> 30.2).
3. **Size helps and the ranking is significant:** 1.5B < 4B < 8B at k = 3 on both splits. The 4B model is 8.6 points
   below the 8B reference on seen structures at about half the weight memory.
4. **H5 supported in direction:** Hindi and Tamil trail English for every model; the gap shrinks with size (Tamil -20.8
   points for 1.5B, -15.5 for 4B, -5.3 for 8B vs English). The tokenizer link (Qwen spends 4.6x more tokens on Tamil) is
   a plausible cause, not tested.
5. **Zero-shot is not a usable baseline for small models:** Qwen2.5-Coder-1.5B writes valid SQL for only 39% of
   questions and 189 of 1,036 answers run to the token limit.
6. **Error mix:** the 1.5B model fails evenly on years, place spellings and logic; for 4B and 8B, logic errors dominate
   (61% of Qwen3-4B's wrong answers). The pipeline's year rule and value snapping would fix the first two kinds, which is
   why the full system reached 81.3% on v1 TEST while the bare 8B model reaches 56.0% here (different split; not a paired
   comparison).
7. **Indus-1.1B-IT** wrote no SQL in 40 question-only attempts; Qwen2.5-Coder-1.5B under the same prompt wrote SQL for
   40/40 (38 parse). With no schema, neither can execute correctly, as expected.

### M4 QLoRA memory and speed check: `experiments/dslm/train_logs/smoke_qwen3_4b.json`

Qwen3-4B, 4-bit NF4 base, LoRA r = 16 (33,030,144 trainable parameters), sequences of mean 1,862 tokens (prompt 1,765.5 +
answer 96.6; max 2,128), micro-batch 1, gradient checkpointing.

| Setup | Peak VRAM (this process) | Other apps on the GPU | Time per optimiser step (8 examples) |
|---|---|---|---|
| with `prepare_model_for_kbit_training` (fp32 up-cast) | 6,710 MiB | 1,762 MiB | 80.2 s |
| **without it (D-44)** | **5,471 MiB** | 268 MiB | **56.2 s** |

Loss over the first 3 steps of the second check: 1.251 -> 0.635 -> 0.230.

### M4 results, seed 0: `experiments/dslm/m4_report.json`

Qwen3-4B, 4-bit NF4 + LoRA r = 16, trained on TRAIN_v2 (448 questions) with the k = 0 prompt; epoch chosen on DEV:
epoch 1 54.4%, epoch 2 64.4%, epoch 3 64.4% (tie -> epoch 2). Training 168 steps in 1,192 s (D-49). Test evaluation once.

| Model | test_seen (268) | test_unseen (328) | hard_seen (196) | hard_unseen (64) | Valid SQL seen / unseen |
|---|---|---|---|---|---|
| Base, k = 0 | 25.4 | 14.6 | — | — | 85% / 83% |
| Base, k = 3 retrieved examples | 47.4 | 22.3 | 35.2 | 12.5 | 96% / 88% |
| **Fine-tuned, seed 0, k = 0** | **59.0 [49.6, 68.7]** | **43.0 [34.8, 51.8]** | 42.3 [32.1, 53.1] | 26.6 [10.9, 45.3] | 99.3% / 83.8% |

| Fine-tuned vs | Split | W/L | Difference (95% CI) | p |
|---|---|---|---|---|
| base k = 0 | seen | 99/9 | +33.6 [+23.1, +43.7] | 1e-5 |
| base k = 0 | unseen | 104/11 | +28.4 [+20.7, +36.3] | 1e-5 |
| base k = 3 | seen | 55/24 | **+11.6 [+4.1, +18.7]** | 0.0068 |
| base k = 3 | unseen | 81/13 | **+20.7 [+14.0, +27.7]** | 1e-5 |
| base k = 3 | hard seen | 29/15 | +7.1 [-0.5, +15.3] | 0.10 |
| base k = 3 | hard unseen | 12/3 | +14.1 [+1.6, +29.7] | 0.12 |

By language (test_seen + test_unseen): base k = 3 -> fine-tuned: English 43.0 -> 58.4, Hindi 29.5 -> 49.0, Hinglish 34.2 -> 53.7,
Tamil 27.5 -> 39.6.

**Hypotheses:** H2 (fine-tuning beats few-shot on seen structures) **supported**. H3 (fine-tuning does *not* beat few-shot
on unseen structures) **rejected**: the gain on unseen structures (+20.7) is larger than on seen ones. No leakage path:
training used TRAIN_v2 only (no held-out cluster), and the epoch was chosen on DEV_v2 (no held-out cluster). Remaining
weakness: 16% of the fine-tuned model's unseen-structure queries do not execute (83.8% valid vs 99.3% on seen).
Single seed so far; seeds 1-2 give the spread.

**Why some results use 856 questions and others 596.** Seed 0's adapter was evaluated on all four test splits
(268 seen + 328 unseen + 196 hard seen + 64 hard unseen = 856). Seeds 1-2 were evaluated on the two main splits only
(268 + 328 = 596, D-51). Every three-seed number uses the same 596 questions; noisy-split numbers (260 questions) come
from seed 0 alone.

**Seed 1** (epoch 2, same schedule as seed 0, D-50): test_seen **64.2%** [54.9, 73.5], test_unseen **46.0%** [37.5, 55.2];
valid SQL 98.1% / 83.8%. Two-seed mean: seen 61.6 +/- 3.7, unseen 44.5 +/- 2.1.

### Inference benchmark (D-52..D-55): `experiments/dslm/bench_inference.json`

Qwen3-4B + seed 0 adapter, 45 DEV questions (one per item, languages rotating), k = 0 prompt, greedy, 512 max tokens.

| Configuration | s / question | Speedup | Identical greedy tokens vs sequential | Peak allocated VRAM | Shared GPU memory |
|---|---|---|---|---|---|
| Sequential (batch 1) | 7.82 (single-request p50 7.51, p95 14.08) | 1.00x | 45/45 (reference) | 4,106 MiB | 142 MiB |
| Left-padded batch 4 (M3/M4 method) | 3.14 | 2.48x | 44/45 | 4,815 MiB | 78 MiB |
| Shared-prefix cache, batch 4 | 2.57 | 3.04x | 43/45 | 4,132 MiB | 142 MiB |

The run stopped after these three: the selection step required exact token identity with sequential decoding, which no
batched configuration meets on this GPU (D-55). Its "spill" flag counted the whole card (7,871 MiB including other apps);
the process's shared GPU memory never grew, so there was no spill. Both defects are fixed in the script.

### M5 post-generation pipeline (value snapping): `experiments/dslm/m5_pipeline.json` (seeds 0-1; seed 2 added when done)

Command: `.venv-dslm\Scripts\python scripts\dslm\m5_pipeline.py`. Same saved predictions, snapped, re-scored with the same
metric; paired with the raw run question by question.

| Run | test_seen raw -> snapped | test_unseen raw -> snapped | hard_seen raw -> snapped | Queries changed (seen) |
|---|---|---|---|---|
| Base Qwen3-4B, k = 0 | 25.4 -> 34.0 | 14.6 -> 14.6 | — | 81 |
| Base Qwen3-4B, k = 3 | 47.4 -> 60.8 | 22.3 -> 22.3 | 35.2 -> 62.8 | 60 |
| qwen3:8b, k = 3 | 56.0 -> 71.3 | 30.2 -> 30.5 | 38.8 -> 66.8 | 65 |
| Fine-tuned, seed 0 | 59.0 -> **80.6** | 43.0 -> 43.3 | 42.3 -> 73.5 | 64 |
| Fine-tuned, seed 1 | 64.2 -> **81.7** | 46.0 -> 47.0 | — | 60 |

Snapping vs raw, every run: **0 correct answers broken** (losses 0); gains on seen structures +8.6 (base k = 0) to +21.6
points (seed 0), all p <= 9e-5; on unseen structures +0 to +0.9 (not significant).

| Comparison (both snapped) | Split | W/L | Difference | p |
|---|---|---|---|---|
| Fine-tuned s0 vs base k = 3 | seen / unseen | 66/13, 82/13 | +19.8 / +21.0 | 1e-5 / 1e-5 |
| Fine-tuned s1 vs base k = 3 | seen / unseen | 67/11, 92/11 | +20.9 / +24.7 | 1e-5 / 1e-5 |
| Fine-tuned s0 vs qwen3:8b k = 3 | seen / unseen | 47/22, 68/26 | +9.3 / +12.8 | 0.015 / 0.00045 |
| Fine-tuned s1 vs qwen3:8b k = 3 | seen / unseen | 46/18, 79/25 | +10.4 / +16.5 | 0.0019 / 7e-5 |

Valid-but-wrong answers (seen + unseen) by cause, raw -> snapped: seed 0 place 99 -> 40, year 17 -> 17, other 126 -> 126;
base k = 3 place 93 -> 45, year 44 -> 44, other 211 -> 223 (fixing a place exposes a different error in 12 queries).
Two-seed spread on seen structures shrinks from +/- 3.7 to +/- 0.8 after snapping: the seeds differ mostly in place spelling.

**Reading:** snapping fixes place-spelling errors, which is why it lifts seen structures and leaves unseen ones (whose
errors are mostly logic) unchanged. With the same post-processing, the fine-tuned 4B model beats the 8B model with
retrieved examples on both splits.

### M4 final (3 seeds): `experiments/dslm/m4_report.json`

| Seed | test_seen (268) | test_unseen (328) | Valid SQL seen / unseen | vs base k = 3, seen (W/L, diff, p) | vs base k = 3, unseen |
|---|---|---|---|---|---|
| 0 | 59.0 [49.6, 68.7] | 43.0 [34.8, 51.8] | 99.3 / 83.8 | 55/24, +11.6, 0.0068 | 81/13, +20.7, 1e-5 |
| 1 | 64.2 [54.9, 73.5] | 46.0 [37.5, 55.2] | 98.1 / 83.8 | 59/14, +16.8, 4e-5 | 89/11, +23.8, 1e-5 |
| 2 | 60.1 [50.7, 69.4] | 42.1 [33.5, 50.9] | 98.9 / 75.6 | 55/21, +12.7, 0.002 | 81/16, +19.8, 1e-5 |
| **Mean +/- sd** | **61.1 +/- 2.7** | **43.7 +/- 2.0** | | | |

Base model with k = 3 retrieved examples: 47.4 / 22.3. The seed-to-seed spread (2.0-2.7 points) is small next to the
gain over few-shot prompting (11.6-23.8 points).

### M5 final: snapping with 3 seeds and deployment

**Value snapping, 3 seeds** (`m5_pipeline.json`): fine-tuned raw -> snapped, test_seen 61.1 +/- 2.7 -> **81.1 +/- 0.6**,
test_unseen 43.7 +/- 2.0 -> 44.2 +/- 2.4; 0 correct answers broken in any run. Seed 2 + snapping vs base k = 3 + snapping:
+20.1 / +20.1 (p = 1e-5); vs qwen3:8b k = 3 + snapping: +9.7 (p = 0.012) / +11.9 (p = 0.0028). All three seeds beat the
8B reference on both splits after the same post-processing.

**Deployment** (`m5_deploy.json`; seed 0 adapter; sequential single-request generation; predetermined subsets, D-58):

| Deployment | Questions | Latency p50 / p95 | Output tok/s | Memory | EX on subset (4-bit on same questions) | Same SQL as 4-bit |
|---|---|---|---|---|---|---|
| **GPU, 4-bit NF4** (reused from the inference benchmark) | 45 | **7.51 / 14.08 s** | 12.6 | 4,106 MiB VRAM (allocated) | 64.4 (reference) | — |
| GPU, 8-bit int8 | 45 | 15.30 / 22.69 s | 6.0 | 5,766 MiB VRAM; weights 4,333 MiB | 60.0 (64.4) | 32/45 |
| CPU, bf16 (Ryzen 7 9700X, 8 threads) | 12 | 37.70 / 45.28 s | 2.6 | 11,138 MiB RAM peak; weights 7,798 MiB | 91.7 (83.3) | 11/12 |

Generation seconds per correct answer: 8-bit GPU 26.8 s, CPU 42.9 s. The 4-bit "EX on subset" comes from the batch-4 DEV
run (D-55), not from sequential decoding.

**Reading:** 4-bit is the deployment choice on this machine: bitsandbytes 8-bit is **2.0x slower** than 4-bit (its int8
kernels are slower, not faster) and no more accurate on these questions. The model runs on CPU alone at about 38 s per
query with 11 GB of RAM: feasible offline, about 5x slower than the 4-bit GPU. Subset differences of 1-2 questions are
not evidence for either precision being more accurate.

## Open issues

| # | Issue | Plan |
|---|---|---|
| O-1 | bitsandbytes 4-bit generation is slower than GGUF: 33.0 tok/s for the 1.5B model (M2; 17.0 in M0 with training wrappers) vs 55.5 tok/s for the 8B GGUF in Ollama. bitsandbytes is a training format, not a serving format | M5 compares deployment formats separately (merged LoRA → FP16 / GGUF); accuracy and latency must name the runtime |
| O-2 | Only 153 unique TRAIN SQL queries | M4 data-scaling curve (153 / ≈ 300 / ≈ 600 items, generator restricted to TRAIN question types and non-TEST places) |
| O-3 | ~~Indus-1.1B-IT unverified~~ Resolved in M3: 1,024-token context, OSL-3.0, Hindi-only pre-training (D-33, D-38) | — |
| O-4 | TRAIN v2 has 112 unique items (448 questions): even less data for fine-tuning | M4 data-scaling curve, generator restricted to TRAIN_v2 intents and non-test places |
| O-5 | Unseen set is 33% multi-hop vs 6% for seen TEST | Report every seen/unseen comparison overall **and** per difficulty |
| O-6 | Unseen-structure answers fail to execute more often (75.6-83.8% valid vs 98-99% on seen) | **Analysed in M6:** of 186 non-executing unseen answers (3 seeds), 156 cite a column that does not exist, 18 are runaway outputs that hit the 512-token limit without closing the SQL block, 10 are syntax errors; they cluster in transition-vs-state (64), two-year counts (31) and largest-increase (28). Seen structures: 10 failures, all unknown columns. Fix needs more varied training structures, not post-processing |
| O-7 | API reference model and LoRA rank sweep not run | Need approval / deferred |
