# Small-Model Fine-Tuning Track — Reproducibility Guide

Measured on: Windows 11, AMD Ryzen 7 9700X (8 cores), 31 GB RAM, NVIDIA RTX 5060 8 GB (compute capability 12.0,
driver 621.01), Python 3.12.10. Times below are measured on that machine unless marked "about".

## 1. Environments

The fine-tuning track uses its own environment so the main app keeps working (D-04).

```powershell
python -m venv .venv-dslm
.venv-dslm\Scripts\python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv-dslm\Scripts\python -m pip install -r requirements-dslm.txt
```

Needs `data/processed/ingres.db` (see the main README). Models download from Hugging Face on first use:
Qwen/Qwen3-4B (revision `1cfa9a7208`, about 8 GB), Qwen/Qwen2.5-Coder-1.5B-Instruct (`2e1fd397ee`),
makers-lab/Indus-1.1B-IT (`7474839a8f`), intfloat/multilingual-e5-small. The qwen3:8b reference runs in Ollama 0.35.1.
`m5_places.py` runs in the **main** environment (it needs sentence-transformers).

## 2. Commands, in order

| Step | Command (`py` = `.venv-dslm\Scripts\python`) | Time | Output |
|---|---|---|---|
| M0 environment check | `py scripts/dslm/m0_smoke.py` | about 2 min | `experiments/dslm/m0_smoke.json` |
| M1 benchmark v2 | `py scripts/dslm/m1_build_splits.py` | about 1 min | `data/benchmark/v2/` |
| M1 clustered re-analysis | `py scripts/dslm/m1_reanalysis.py` | about 1 min | `experiments/dslm/m1_reanalysis.json` |
| M2 harness self-test | `py scripts/dslm/evaluate.py --backend oracle --splits dev --no-save` | seconds | 100% expected |
| M3 tokenizers | `py scripts/dslm/m3_tokenizers.py` | about 2 min | `m3_tokenizers.json` |
| M3 baselines | `py scripts/dslm/m3_baselines.py` (starts/stops Ollama for qwen3:8b) | about 3.5 h | `experiments/dslm/runs/m3_*` |
| M3 report | `py scripts/dslm/m3_report.py`, `py scripts/dslm/m3_errors.py` | seconds | `m3_report.json`, `m3_errors.json` |
| M4 seed 0 | `py scripts/dslm/m4_run.py --seed 0 --epochs 3` | train 20 min, DEV 3 x 9 min, test 47 min | adapter `experiments/dslm/checkpoints/qwen3_4b_r16_s0/epoch2` |
| M4 seeds 1, 2 | `py scripts/dslm/m4_run.py --seed 1 --epochs 3` (then `--seed 2`) | 43-47 min each | reuse seed 0's epoch (D-50) |
| M4 report | `py scripts/dslm/m4_report.py` | seconds | `m4_report.json` |
| Inference benchmark | `py scripts/dslm/bench_inference.py` | about 10 min | `bench_inference.json` |
| M5 place links (main env) | `python scripts/dslm/m5_places.py` | 67 s | `m5_places.json` |
| M5 snapping | `py scripts/dslm/m5_pipeline.py` | about 20 s | `m5_pipeline.json`, `runs/m5_snap_*` |
| M5 deployment | `py scripts/dslm/m5_deploy.py` | about 20 min | `m5_deploy.json` |
| Ask a question | `py scripts/dslm/ask.py "your question"` | about 8-15 s on GPU | SQL + rows |

All scripts are resumable or idempotent: finished runs are skipped, interrupted evaluations resume from their per-question
JSONL, and training resumes from its last 8-step checkpoint.

## 3. Tests

```powershell
.venv-dslm\Scripts\python -m pytest -q tests/test_dslm_m1.py tests/test_dslm_m2.py tests/test_dslm_m3.py tests/test_dslm_m4.py tests/test_dslm_m5.py tests/test_dslm_infer.py
python -m pytest -q
```

26 DSLM tests (benchmark leakage, clustered statistics, harness self-tests, chat-template handling, loss equivalence,
packing isolation and positions, inference-path equivalence, snapping). The main environment runs the other 80 tests.

## 4. Determinism and what can differ

- Training: seeds 0, 1, 2; data order is a pure function of (seed, epoch). A resumed run is close to, not bit-identical
  with, an uninterrupted one (dropout RNG not restored, D-48).
- Decoding is greedy, but GPU results depend slightly on batch size (1 in 45 greedy outputs changed between batch 1 and
  batch 4, D-55) and, from the earlier project, on the GPU driver version. Re-running on other hardware or drivers can
  move individual answers; compare within one environment.
- Adapters (132 MB each) exceed GitHub's 100 MB file limit and are git-ignored; retrain with `m4_run.py` (about 20 min
  per seed) or share them outside git.
