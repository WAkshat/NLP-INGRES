"""INGRES-Bench v2: a held-out *structure* split (M1, docs/DSLM_DECISION_LOG.md D-14..D-16).

v1 splits by item, so 376/384 TEST questions share a question type (intent) with TRAIN. Holding out single intents is not
enough either: several intents have identical SQL skeletons (e.g. unit_category vs unit_metric differ only in the
selected column). So:

1. skeleton(sql)      = pre-order list of sqlglot AST node types, ignoring identifiers and literal values.
2. similarity(a, b)   = difflib ratio of two skeletons; intent similarity = max over their queries.
3. clusters           = single-linkage groups of intents with similarity >= THRESHOLD.  By construction, every query in
                        a held-out cluster has similarity < THRESHOLD to every query of every other cluster.
4. held-out clusters  = seeded random choice, one per difficulty level first, then more until the clean (non-noisy)
                        unseen set has MIN_ITEMS..MAX_ITEMS items (x 4 languages = questions).
Choices are made from SQL structure and sizes only, before any model is run on v2.
"""
from __future__ import annotations

import difflib
import json
import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import sqlglot
from sqlglot import exp

ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT / "data/benchmark"
V2 = V1 / "v2"
THRESHOLD, SEED, MIN_ITEMS, MAX_ITEMS = 0.95, 0, 75, 125
DIFFICULTIES = ("multi_hop", "cross_year", "filtered_aggregate", "simple_lookup")
CLEAN = ("train", "dev", "test")


@lru_cache(maxsize=None)
def skeleton(sql: str) -> tuple[str, ...]:
    tree = sqlglot.parse_one(sql, read="sqlite")
    return tuple(type(n).__name__ for n in tree.walk() if not isinstance(n, exp.Identifier))


def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, skeleton(a), skeleton(b), autojunk=False).ratio()


def load_v1() -> list[dict]:
    return [json.loads(l) for s in (*CLEAN, "hard_test") for l in open(V1 / f"{s}.jsonl", encoding="utf-8")]


def intent_similarity(rows: list[dict]) -> dict[tuple[str, str], float]:
    sqls = defaultdict(set)
    for r in rows:
        sqls[r["intent"]].add(r["sql"])
    names = sorted(sqls)
    return {(a, b): max(similarity(x, y) for x in sqls[a] for y in sqls[b])
            for i, a in enumerate(names) for b in names[i + 1:]}


def clusters(intents: list[str], sim: dict[tuple[str, str], float], threshold: float = THRESHOLD) -> list[list[str]]:
    parent = {i: i for i in intents}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (a, b), s in sim.items():
        if s >= threshold:
            parent[find(a)] = find(b)
    groups = defaultdict(list)
    for i in intents:
        groups[find(i)].append(i)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])


def choose_heldout(groups: list[list[str]], rows: list[dict], seed: int = SEED) -> list[list[str]]:
    clean_items, diff = defaultdict(set), {}
    for r in rows:
        diff[r["intent"]] = r["difficulty"]
        if r["split"] in CLEAN:
            clean_items[r["intent"]].add(r["item_id"])
    size = {tuple(g): sum(len(clean_items[i]) for i in g) for g in groups}
    major = {tuple(g): max(DIFFICULTIES, key=lambda d: sum(diff[i] == d for i in g)) for g in groups}
    order = groups[:]
    random.Random(seed).shuffle(order)
    picked, total = [], 0
    for d in DIFFICULTIES:                                  # one cluster per difficulty level first
        for g in order:
            if g not in picked and major[tuple(g)] == d and total + size[tuple(g)] <= MAX_ITEMS:
                picked.append(g)
                total += size[tuple(g)]
                break
    for g in order:                                         # then fill to the minimum size
        if total >= MIN_ITEMS:
            break
        if g not in picked and total + size[tuple(g)] <= MAX_ITEMS:
            picked.append(g)
            total += size[tuple(g)]
    return picked


def build(rows: list[dict] | None = None) -> dict:
    rows = rows or load_v1()
    intents = sorted({r["intent"] for r in rows})
    sim = intent_similarity(rows)
    groups = clusters(intents, sim)
    held = choose_heldout(groups, rows)
    unseen = {i for g in held for i in g}
    out = defaultdict(list)
    for r in rows:
        if r["intent"] in unseen:
            name = "test_unseen" if r["split"] in CLEAN else "hard_test_unseen"
        else:
            name = {"train": "train", "dev": "dev", "test": "test_seen", "hard_test": "hard_test_seen"}[r["split"]]
        out[name].append({**r, "benchmark_version": "v2", "split_v2": name})
    # nearest TRAIN skeleton similarity for every item of the two test sets (quantifies how "unseen" they are)
    train_sql = {r["sql"] for r in out["train"]}
    nearest = {name: sorted(round(max(similarity(r["sql"], t) for t in train_sql), 3)
                            for r in {x["item_id"]: x for x in out[name]}.values())
               for name in ("test_seen", "test_unseen")}
    manifest = {
        "method": "single-linkage clusters of intents over sqlglot AST-skeleton similarity; whole clusters held out",
        "threshold": THRESHOLD, "seed": SEED, "target_clean_items": [MIN_ITEMS, MAX_ITEMS],
        "clusters": groups, "heldout_clusters": held, "heldout_intents": sorted(unseen),
        "sizes": {k: {"questions": len(v), "items": len({r["item_id"] for r in v})} for k, v in sorted(out.items())},
        "difficulty": {k: dict(sorted(_count(v, "difficulty").items())) for k, v in sorted(out.items())},
        "language": {k: dict(sorted(_count(v, "language").items())) for k, v in sorted(out.items())},
        "nearest_train_similarity": {k: {"min": v[0], "median": v[len(v) // 2], "max": v[-1]} for k, v in nearest.items()},
    }
    return {"splits": dict(out), "manifest": manifest}


def _count(rows, key):
    c = defaultdict(int)
    for r in rows:
        c[r[key]] += 1
    return c


def write(result: dict) -> None:
    V2.mkdir(parents=True, exist_ok=True)
    for name, rows in result["splits"].items():
        with open(V2 / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (V2 / "manifest.json").write_text(json.dumps(result["manifest"], indent=1), encoding="utf-8")
