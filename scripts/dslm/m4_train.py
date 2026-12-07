"""QLoRA fine-tuning on TRAIN_v2 (src/dslm/train.py).

    .venv-dslm/Scripts/python scripts/dslm/m4_train.py --model Qwen/Qwen3-4B --max-steps 6 --name smoke   # memory check
    .venv-dslm/Scripts/python scripts/dslm/m4_train.py --model Qwen/Qwen3-4B --seed 0 --name qwen3_4b_r16_s0

Adapters: experiments/dslm/checkpoints/<name>/epoch<N>/ (git-ignored); log: .../train_log.json (copied to
experiments/dslm/train_logs/<name>.json).
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.dslm.train import train  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--r", type=int, default=16)
ap.add_argument("--alpha", type=int, default=32)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--max-steps", type=int)
ap.add_argument("--stop-epoch", type=int, help="stop after this epoch, keeping the --epochs LR schedule")
a = ap.parse_args()

out = ROOT / "experiments/dslm/checkpoints" / a.name
log = train(a.model, out, a.seed, a.epochs, a.r, a.alpha, lr=a.lr, accum=a.accum, max_steps=a.max_steps,
            stop_epoch=a.stop_epoch)
(ROOT / "experiments/dslm/train_logs").mkdir(parents=True, exist_ok=True)
shutil.copy(out / "train_log.json", ROOT / f"experiments/dslm/train_logs/{a.name}.json")
print(json.dumps({k: v for k, v in log.items() if k != "steps"}, indent=1))
print("last steps:", log["steps"][-3:])
