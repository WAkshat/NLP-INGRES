"""M4 MVE for one seed: QLoRA train (TRAIN_v2) -> evaluate every epoch's adapter on DEV -> pick the best epoch by DEV EX
-> evaluate that adapter once on the test splits. Resumable: finished steps are skipped.

    .venv-dslm/Scripts/python scripts/dslm/m4_run.py --seed 0
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / ".venv-dslm/Scripts/python.exe")
MODEL = "Qwen/Qwen3-4B"
TESTS = ["test_seen", "test_unseen", "hard_test_seen", "hard_test_unseen"]

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--r", type=int, default=16)
ap.add_argument("--alpha", type=int, default=32)
a = ap.parse_args()
if a.seed != 0 and (ROOT / "experiments/dslm/PAUSE_SEEDS").exists():
    sys.exit("seeds 1-2 paused (delete experiments/dslm/PAUSE_SEEDS to run them)")
# inference configuration validated by scripts/dslm/bench_inference.py (D-55); seed 0's DEV/test runs used batch 4
_ic = ROOT / "experiments/dslm/infer_config.json"
_c = json.loads(_ic.read_text()) if _ic.exists() else {"batch": 4, "prefix_cache": False, "bucket": False}
EVAL = ["--batch", str(_c["batch"]), *(["--prefix-cache"] if _c["prefix_cache"] else []), *(["--bucket"] if _c["bucket"] else [])]
name = f"qwen3_4b_r{a.r}_s{a.seed}"
ck = ROOT / "experiments/dslm/checkpoints" / name
runs = ROOT / "experiments/dslm/runs"


def sh(args, log):
    print(time.strftime("%H:%M:%S"), " ".join(args[1:4]), flush=True)
    with open(ROOT / f"experiments/dslm/runs/{log}.stderr.log", "w", encoding="utf-8") as err:
        r = subprocess.run([PY, *args], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=err)
    if r.returncode:
        sys.exit(f"failed: {args} (see {log}.stderr.log)")


sel0 = ROOT / f"experiments/dslm/m4_qwen3_4b_r{a.r}_s0_selection.json"
fixed = json.loads(sel0.read_text())["best_epoch"] if a.seed != 0 and sel0.exists() else None   # D-50
if not (ck / f"epoch{fixed or a.epochs}").exists():
    sh(["scripts/dslm/m4_train.py", "--model", MODEL, "--name", name, "--seed", str(a.seed), "--epochs", str(a.epochs),
        "--r", str(a.r), "--alpha", str(a.alpha), *(["--stop-epoch", str(fixed)] if fixed else [])], f"m4_train_{name}")
dev_ex = {}
for e in ([] if fixed else range(1, a.epochs + 1)):
    run = f"m4_{name}_e{e}_dev"
    if not (runs / f"{run}.summary.json").exists():
        sh(["scripts/dslm/evaluate.py", "--backend", "hf", "--model", MODEL, "--quant", "4bit", "--adapter", str(ck / f"epoch{e}"),
            "--shots", "0", "--splits", "dev", *EVAL, "--name", run], run)
    dev_ex[e] = json.loads((runs / f"{run}.summary.json").read_text(encoding="utf-8"))["by_split"]["dev"]["ex"]
best = fixed or max(dev_ex, key=lambda e: (dev_ex[e], -e))  # ties -> earlier epoch; seeds 1-2 reuse seed 0's
print("DEV EX by epoch:", dev_ex, "-> epoch", best, flush=True)
run = f"m4_{name}_best_test"
if not (runs / f"{run}.summary.json").exists():
    sh(["scripts/dslm/evaluate.py", "--backend", "hf", "--model", MODEL, "--quant", "4bit", "--adapter", str(ck / f"epoch{best}"),
        "--shots", "0", "--splits", *(TESTS if a.seed == 0 else TESTS[:2]), *EVAL, "--name", run], run)  # D-51
(ROOT / f"experiments/dslm/m4_{name}_selection.json").write_text(json.dumps({"dev_ex_by_epoch": dev_ex, "best_epoch": best,
                                                                    "epoch_from_seed0": bool(fixed), "eval_config": _c}, indent=1))
print(time.strftime("%H:%M:%S"), "DONE", flush=True)
