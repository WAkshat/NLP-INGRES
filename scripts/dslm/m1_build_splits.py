"""Build INGRES-Bench v2 (held-out structure split) -> data/benchmark/v2/*.jsonl + manifest.json.

    .venv-dslm/Scripts/python scripts/dslm/m1_build_splits.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.dslm.splits import build, write  # noqa: E402

result = build()
write(result)
print(json.dumps(result["manifest"], indent=1))
