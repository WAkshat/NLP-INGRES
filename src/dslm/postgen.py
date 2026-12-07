"""M5: the full pipeline's post-generation components applied to saved predictions (D-56, D-57).

Pipeline components (src/pipeline/agent.py: Pipeline.sql), by when they act:
    before generation (change the model's input): schema-column hints, place-name hints, retrieved examples, year hints,
        metric definitions. Applying them to the fine-tuned model would change the rendered prompt it was trained on, so
        every prediction would have to be regenerated with an untrained prompt format: a new experimental variable.
    after generation (act on the model's SQL): value snapping (place literals -> exact database spellings), execution,
        repair loop (re-prompts the model on an error or an empty result: needs new generations with a multi-turn prompt).
M5 applies value snapping only: it is deterministic, needs no new generation, and reuses every saved raw prediction.
The place list snapping uses comes from the linker run once on the question (m5_places.py), not from the model.
"""
from __future__ import annotations

import re

from src.dslm.harness import score

YEAR = re.compile(r"'(\d{4}-\d{4})'")
LIT = re.compile(r"'([^']+)'")
CATS = {"Safe", "Semi-Critical", "Critical", "Over-Exploited", "Saline", "Hilly Area",
        "BLOCK", "TALUK", "TEHSIL", "MANDAL", "FIRKA"}


def error_category(pred: str, gold_sql: str) -> str:
    """First matching cause of a valid-but-wrong answer: wrong year set, missing exact gold place spelling, or other."""
    if set(YEAR.findall(pred)) != set(YEAR.findall(gold_sql)):
        return "year"
    places = {x for x in LIT.findall(gold_sql) if not YEAR.fullmatch(f"'{x}'") and x not in CATS}
    if any(f"'{p}'" not in pred for p in places):
        return "place"
    return "other"


def snap_row(row: dict, gold: dict, places: list[dict], snapper, con) -> dict:
    """Snapped copy of one saved prediction, re-scored with the same metric. Unchanged predictions keep their scores."""
    sql, changes = snapper.snap(row["pred_sql"], places)
    if not changes:
        return {**row, "snap_changes": []}
    return {**row, "raw_pred_sql": row["pred_sql"], "pred_sql": sql, "snap_changes": changes, **score(con, sql, gold)}
