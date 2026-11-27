"""M2: the shared evaluation harness scores known answers correctly (DSLM track)."""
from pathlib import Path

import pytest

pytest.importorskip("sqlglot")
from src.dslm import harness as H  # noqa: E402

DB = Path(__file__).resolve().parents[1] / "data/processed/ingres.db"
pytestmark = pytest.mark.skipif(not (H.V2 / "dev.jsonl").exists() or not DB.exists(), reason="v2 benchmark or DB missing")


def test_oracle_scores_100():
    r = H.evaluate(H.OracleBackend(), ["dev"])
    assert r["by_split"]["dev"]["ex"] == 100.0 and r["by_split"]["dev"]["validity"] == 100.0


def test_null_scores_0_and_all_failures_are_no_sql():
    r = H.evaluate(H.NullBackend(), ["dev"], limit=20)
    b = r["by_split"]["dev"]
    assert b["ex"] == 0.0 and b["failure_rate"] == 100.0 and b["failures"] == {"no_sql": 20}


@pytest.mark.parametrize("text,expected", [
    ("```sql\nSELECT 1\n```", "SELECT 1"),
    ("Here is the query: SELECT 1;", "SELECT 1"),
    ("WITH a AS (SELECT 1) SELECT * FROM a", "WITH a AS (SELECT 1) SELECT * FROM a"),
    ("I cannot answer that.", None),
])
def test_get_sql(text, expected):
    assert H.get_sql(text) == expected


def test_failure_types():
    from src.utils.safe_sql import connect_ro
    con = connect_ro(DB)
    gold = H.load_split("dev")[0]
    assert H.score(con, "SELECT nope FROM states", gold)["failure"] == "exec_error"
    assert H.score(con, "DELETE FROM states", gold)["failure"] == "refused"
    wrong = H.score(con, "SELECT 12345.678", gold)
    assert wrong["valid"] and not wrong["correct"] and wrong["failure"] is None
