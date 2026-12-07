"""Ask the fine-tuned model a question (M6: the deployment M5 justifies: 4-bit NF4 on the GPU, single user).

Same prompt as evaluation (k = 0), greedy decoding, value snapping, read-only execution: exactly the configuration
behind the 81.1% (seen structures) result. Needs the adapter from `scripts/dslm/m4_run.py --seed 0` (git-ignored).

    .venv-dslm\\Scripts\\python scripts\\dslm\\ask.py "How many blocks in Nalanda district, Bihar, were safe in 2021-22?"
    .venv-dslm\\Scripts\\python scripts\\dslm\\ask.py --device cpu "..."      # no GPU: bf16 on CPU, ~40 s per question
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.dslm import harness as H  # noqa: E402
from src.utils.safe_sql import connect_ro, execute  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("question", nargs="+")
ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
ap.add_argument("--adapter", default=None, help="default: seed 0's DEV-chosen epoch")
a = ap.parse_args()
question = " ".join(a.question)

adapter = a.adapter
if adapter is None:
    sel = json.loads((ROOT / "experiments/dslm/m4_qwen3_4b_r16_s0_selection.json").read_text())
    adapter = str(ROOT / f"experiments/dslm/checkpoints/qwen3_4b_r16_s0/epoch{sel['best_epoch']}")
if not Path(adapter).exists():
    sys.exit(f"adapter not found: {adapter}\ntrain it with: .venv-dslm\\Scripts\\python scripts\\dslm\\m4_run.py --seed 0 --epochs 3")

con = connect_ro(ROOT / "data/processed/ingres.db")
backend = H.HFBackend("Qwen/Qwen3-4B", "4bit" if a.device == "cuda" else "bf16", a.device, adapter)
gen = backend.generate(H.PromptBuilder(con, 0, H.load_split("train")).messages(question))
raw = H.get_sql(gen.text)

places = []
try:    # place hints for choosing between case variants; needs the main environment's sentence-transformers
    from sentence_transformers import SentenceTransformer
    from src.pipeline.agent import PlaceLinker
    from src.schema_linking.retrieval import EmbeddingRetriever
    places = PlaceLinker(con, SentenceTransformer(EmbeddingRetriever.model_id, device="cpu"), H.load_split("train")).link(question)
except ImportError:
    pass
from src.pipeline.values import ValueSnapper  # noqa: E402
sql, changes = ValueSnapper(con).snap(raw, places)

print(f"\nSQL ({gen.latency_s:.1f} s, {gen.output_tokens} tokens):\n{sql}")
if changes:
    print(f"value snapping: {changes}")
t0 = time.perf_counter()
res = execute(con, sql) if sql else None
if res is None or res.error:
    print("\nCould not run the query:", res.error if res else "no SQL in the reply")
else:
    print(f"\n{res.columns}")
    for row in res.rows[:20]:
        print(row)
    if len(res.rows) > 20:
        print(f"... {len(res.rows)} rows")
