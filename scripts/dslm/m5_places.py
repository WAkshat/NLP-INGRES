"""M5 step 1 (CPU, main environment): run the pipeline's place linker once on every v2 DEV/test question and cache
the result. The linker reads only the question (not the model's input or output), so one pass serves every model run.
Stop-word statistics come from TRAIN_v2 only.

    python scripts/dslm/m5_places.py         -> experiments/dslm/m5_places.json   {question id: [place, ...]}
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sentence_transformers import SentenceTransformer  # noqa: E402

from src.pipeline.agent import PlaceLinker  # noqa: E402
from src.schema_linking.retrieval import EmbeddingRetriever  # noqa: E402
from src.utils.safe_sql import connect_ro  # noqa: E402

V2 = ROOT / "data/benchmark/v2"
load = lambda s: [json.loads(l) for l in open(V2 / f"{s}.jsonl", encoding="utf-8")]  # noqa: E731
con = connect_ro(ROOT / "data/processed/ingres.db")
linker = PlaceLinker(con, SentenceTransformer(EmbeddingRetriever.model_id, device="cpu"), load("train"))
rows = [r for s in ("dev", "test_seen", "test_unseen", "hard_test_seen", "hard_test_unseen") for r in load(s)]
t0 = time.perf_counter()
out = {r["id"]: linker.link(r["question"]) for r in rows}
(ROOT / "experiments/dslm/m5_places.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
print(f"{len(out)} questions linked in {time.perf_counter() - t0:.1f} s")
