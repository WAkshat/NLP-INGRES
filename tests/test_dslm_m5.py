"""M5: value snapping of saved predictions (no regeneration) restores exact spellings and re-scores correctly."""
import json
import re
from pathlib import Path

import pytest

pytest.importorskip("sqlglot")
pytest.importorskip("indic_transliteration")
from src.dslm.harness import V2  # noqa: E402
from src.dslm.postgen import error_category, snap_row  # noqa: E402

DB = Path(__file__).resolve().parents[1] / "data/processed/ingres.db"
pytestmark = pytest.mark.skipif(not DB.exists() or not (V2 / "test_seen.jsonl").exists(), reason="DB or v2 missing")


@pytest.fixture(scope="module")
def env():
    from src.pipeline.values import ValueSnapper
    from src.utils.safe_sql import connect_ro
    con = connect_ro(DB)
    return con, ValueSnapper(con)


def _mixed_case_gold():
    for l in open(V2 / "test_seen.jsonl", encoding="utf-8"):
        g = json.loads(l)
        m = re.search(r"(u\.unit_name|d\.district_name) = '([^']*[a-z][^']*)'", g["sql"])
        if m:
            return g, m.group(2)
    pytest.skip("no mixed-case place literal in test_seen")


def test_wrong_case_place_is_snapped_and_rescored(env):
    con, snapper = env
    g, lit = _mixed_case_gold()
    wrong = g["sql"].replace(f"'{lit}'", f"'{lit.upper()}'")
    row = {"id": g["id"], "pred_sql": wrong, "correct": False, "valid": True, "failure": None}
    out = snap_row(row, g, [], snapper, con)
    assert out["snap_changes"] and f"'{lit}'" in out["pred_sql"] and out["raw_pred_sql"] == wrong
    assert out["correct"] is True


def test_unchanged_prediction_keeps_its_score(env):
    con, snapper = env
    g, _ = _mixed_case_gold()
    row = {"id": g["id"], "pred_sql": g["sql"], "correct": True, "valid": True, "failure": None}
    out = snap_row(row, g, [], snapper, con)
    assert out["snap_changes"] == [] and out["pred_sql"] == g["sql"] and out["correct"] is True


def test_error_category():
    gold = "SELECT x FROM t WHERE a = 'Mahabubabad' AND y = '2024-2025'"
    assert error_category("SELECT x FROM t WHERE a = 'Mahabubabad' AND y = '2023-2024'", gold) == "year"
    assert error_category("SELECT x FROM t WHERE a = 'MAHABUBABAD' AND y = '2024-2025'", gold) == "place"
    assert error_category("SELECT z FROM t WHERE a = 'Mahabubabad' AND y = '2024-2025'", gold) == "other"
