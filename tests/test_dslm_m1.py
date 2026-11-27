"""M1: benchmark v2 leakage checks and clustered-statistics sanity checks (DSLM track)."""
import json
from pathlib import Path

import numpy as np
import pytest

from src.dslm.stats import cluster_ci, design_effect, naive_ci, paired_cluster_test

V2 = Path(__file__).resolve().parents[1] / "data/benchmark/v2"
SPLITS = ("train", "dev", "test_seen", "test_unseen", "hard_test_seen", "hard_test_unseen")


def _load(name):
    return [json.loads(l) for l in open(V2 / f"{name}.jsonl", encoding="utf-8")]


@pytest.fixture(scope="module")
def v2():
    if not (V2 / "manifest.json").exists():
        pytest.skip("benchmark v2 not built (scripts/dslm/m1_build_splits.py)")
    return {s: _load(s) for s in SPLITS}


def test_no_item_in_two_splits(v2):
    seen = {}
    for s, rows in v2.items():
        for i in {r["item_id"] for r in rows}:
            assert i not in seen, f"{i} in {seen.get(i)} and {s}"
            seen[i] = s


def test_unseen_intents_absent_from_train_and_dev(v2):
    unseen = {r["intent"] for s in ("test_unseen", "hard_test_unseen") for r in v2[s]}
    fit = {r["intent"] for s in ("train", "dev") for r in v2[s]}
    assert unseen and not unseen & fit


def test_no_gold_sql_shared_between_train_and_unseen(v2):
    assert not {r["sql"] for r in v2["train"]} & {r["sql"] for r in v2["test_unseen"]}


def test_unseen_structures_below_threshold(v2):
    pytest.importorskip("sqlglot")
    from src.dslm.splits import THRESHOLD, similarity
    train = {r["sql"] for r in v2["train"]}
    for sql in {r["sql"] for r in v2["test_unseen"]}:
        assert max(similarity(sql, t) for t in train) < THRESHOLD


def test_every_item_has_all_four_languages(v2):
    for rows in v2.values():
        langs = {}
        for r in rows:
            langs.setdefault(r["item_id"], set()).add(r["language"])
        assert all(len(v) == 4 for v in langs.values())


def test_v1_untouched():
    v1 = Path(__file__).resolve().parents[1] / "data/benchmark/test.jsonl"
    assert sum(1 for _ in open(v1, encoding="utf-8")) == 384


def test_cluster_ci_wider_when_items_are_perfectly_correlated():
    # 50 items x 4 identical outcomes: effective n is 50, not 200
    item_of, correct = {}, {}
    rng = np.random.default_rng(1)
    for i in range(50):
        c = int(rng.random() < 0.7)
        for l in range(4):
            item_of[f"{i}_{l}"] = str(i)
            correct[f"{i}_{l}"] = c
    lo_n, hi_n = naive_ci(correct)
    lo_c, hi_c = cluster_ci(correct, item_of)
    assert hi_c - lo_c > 1.6 * (hi_n - lo_n)            # sqrt(4) = 2 in theory
    assert 3.5 < design_effect(correct, item_of) < 4.5  # = cluster size for perfect correlation


def test_paired_test_detects_and_ignores():
    item_of = {f"{i}_{l}": str(i) for i in range(40) for l in range(4)}
    same = {q: 1 for q in item_of}
    assert paired_cluster_test(same, same, item_of, perms=2000)["p_cluster_permutation"] == 1.0
    better = {q: 1 for q in item_of}
    worse = {q: int(int(q.split("_")[0]) >= 20) for q in item_of}   # a wins on 20 items, never loses
    r = paired_cluster_test(better, worse, item_of, perms=2000)
    assert r["wins"] == 80 and r["losses"] == 0 and r["p_cluster_permutation"] < 0.001
