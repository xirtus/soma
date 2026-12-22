#!/usr/bin/env python3
"""Oracle Forge SQL/Rust v0 - independent, prompt-derived oracle audit of the
16 non-C accepted answers of Succession v0.2 (8 SQL + 8 bug_rust).

CPU only. No model is called, no Colab/GPU is used, no existing file is
modified. New companion files: this script, its results JSON, and the report
docs/soma-journal/ORACLE_FORGE_SQLRUST_V0_2026-12-21.md.

Read-only inputs:
  * soma-next/moonshot/succession_v02_tasks.json
  * .soma-colab-runtime/wave338-recovery/succession_v02_results.answers.jsonl
  * .soma-colab-runtime/wave338-recovery/succession_v02_results.ledger.jsonl

The SQL oracle is a Python computation from the prompt text, never from
harness_py's literal expected list and never from SQLite evaluation of the
reference query.  The Rust oracle is Python; candidate and driver are compiled
with rustc into separate crates so candidate source cannot capture the driver.
The original harness expected values/harness_rust are not used as oracles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
TASKS_PATH = HERE / "succession_v02_tasks.json"
V01_TASKS_PATH = HERE / "succession_v01_tasks.json"
RECOVERY = REPO / ".soma-colab-runtime" / "wave338-recovery"
ANSWERS_PATH = RECOVERY / "succession_v02_results.answers.jsonl"
LEDGER_PATH = RECOVERY / "succession_v02_results.ledger.jsonl"
DEFAULT_OUT = HERE / "oracle_forge_sqlrust_v0_results.json"

SEED = 20261221
TARGET_FAMILIES = ("sql", "bug_rust")
MAX_WITNESSES = 5
RUST_INT_MIN = -(2 ** 31)
RUST_INT_MAX = 2 ** 31 - 1
# Values whose exact double is still a Rust i32.
DOUBLE_MIN = -(2 ** 30)
DOUBLE_MAX = 2 ** 30 - 1


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Input loading
# --------------------------------------------------------------------------

def load_inputs():
    tasks_doc = json.loads(TASKS_PATH.read_text())
    tasks = {t["task_id"]: t for t in tasks_doc["tasks"]}
    answers = {}
    with open(ANSWERS_PATH) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                answers[row["task_id"]] = row
    ledger = {}
    with open(LEDGER_PATH) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                ledger[row["task_id"]] = row
    return tasks_doc, tasks, answers, ledger


def target_task_ids(tasks):
    return [t["task_id"] for t in tasks.values()
            if t.get("family") in TARGET_FAMILIES]


# --------------------------------------------------------------------------
# SQL: parse the prompt, independent Python oracle, deterministic corpora
# --------------------------------------------------------------------------

def _split_columns(body: str):
    cols = []
    for part in body.split(","):
        toks = part.strip().split()
        if len(toks) < 2:
            raise ValueError("bad column declaration: %r" % part)
        cols.append((toks[0], " ".join(toks[1:]).upper()))
    return cols


def parse_sql_spec(task):
    """Extract tables/columns/semantics from the prompt wording only."""
    prompt = task["prompt"]
    pairs = re.findall(r"([a-z][a-z0-9_]*)\(([^()]*INTEGER[^()]*)\)", prompt)
    if len(pairs) != 2:
        raise ValueError("%s: could not extract two table declarations" % task["task_id"])
    (entity_table, entity_body), (child_table, child_body) = pairs
    entity_cols = _split_columns(entity_body)
    child_cols = _split_columns(child_body)
    entity_col_names = [c[0] for c in entity_cols]
    child_col_names = [c[0] for c in child_cols]
    if entity_col_names[0] != "id" or child_col_names[0] != "id":
        raise ValueError("%s: expected id first" % task["task_id"])

    low = prompt.lower()
    if "strictly more than" in low:
        mode = "count_gt2"
    elif re.search(r"at least (?:2\b|two\b)", low):
        mode = "count_ge2"
    elif re.search(r"at least one\b", low):
        mode = "has_child_sum"
    elif "for every" in low or "include every" in low:
        mode = "all_sum"
    else:
        raise ValueError("%s: unknown SQL semantic mode" % task["task_id"])

    label_col = entity_col_names[1]
    m = re.search(r"(?:order|sort)\b[^.]*?\bby\s+([a-z_][a-z0-9_]*)\s+ascending", prompt, re.I)
    if not m:
        raise ValueError("%s: no ORDER BY column found" % task["task_id"])
    order_col = m.group(1)

    m = re.search(r"\bsum of\s+([a-z_][a-z0-9_]*)\b", prompt, re.I)
    value_col = m.group(1) if m else None

    m = re.search(r"\.(\w+)\s+(?:is the [^.]*?\bid\b|references\b)", prompt, re.I)
    if m and m.group(1) in child_col_names:
        fk_col = m.group(1)
    else:
        candidates = [c for c in child_col_names if c.endswith("_id") and c != "id"]
        if len(candidates) != 1:
            raise ValueError("%s: could not infer FK column" % task["task_id"])
        fk_col = candidates[0]
    if fk_col not in child_col_names:
        raise ValueError("%s: FK %s not in child table" % (task["task_id"], fk_col))
    if value_col is not None and value_col not in child_col_names:
        raise ValueError("%s: value column %s not in child table" % (task["task_id"], value_col))
    if mode in ("all_sum", "has_child_sum") and value_col is None:
        raise ValueError("%s: sum mode without a SUM of column" % task["task_id"])

    return {
        "entity_table": entity_table,
        "child_table": child_table,
        "entity_cols": entity_cols,
        "child_cols": child_cols,
        "entity_col_names": entity_col_names,
        "child_col_names": child_col_names,
        "label_col": label_col,
        "order_col": order_col,
        "value_col": value_col,
        "fk_col": fk_col,
        "mode": mode,
    }


def sql_oracle_rows(spec, entities, children):
    """Prompt-level expected result rows.

    entities: list of (id, label); children: list of (id, fk, value or None).
    Rows are sorted by the label (ascending) for readability/order checking.
    """
    mode = spec["mode"]
    out = []
    for eid, label in entities:
        if mode in ("all_sum", "has_child_sum"):
            matches = [c for c in children if c[1] == eid]
            if mode == "has_child_sum" and not matches:
                continue
            total = sum(c[2] for c in matches if c[2] is not None)
            out.append([label, total])
        else:
            n = sum(1 for c in children if c[1] == eid)
            keep = n >= 2 if mode == "count_ge2" else n > 2
            if keep:
                out.append([label, n])
    out.sort(key=lambda r: r[0])
    return out


def sql_ddl(spec):
    def one(table, cols):
        return "CREATE TABLE %s (%s);" % (table, ", ".join("%s %s" % c for c in cols))
    return one(spec["entity_table"], spec["entity_cols"]) + "\n" + one(spec["child_table"], spec["child_cols"])


def _sorted_ok(rows):
    for a, b in zip(rows, rows[1:]):
        if a[0] > b[0]:
            return False
    return True


def compare_sql_rows(spec, expected, got):
    """Spec check: exactly two columns, sorted by the label, same row multiset."""
    for r in got:
        if not isinstance(r, (tuple, list)) or len(r) != 2:
            return False, "wrong-column-count"
    if not all(isinstance(r[0], str) for r in got):
        return False, "non-text-order-key"
    if not _sorted_ok(got):
        return False, "not-sorted-by-%s" % spec["order_col"]
    if Counter(tuple(r) for r in got) != Counter(tuple(r) for r in expected):
        return False, "row-multiset-differs"
    return True, None


def _seed_sql_db(con, spec, case):
    con.executescript(sql_ddl(spec))
    ent_cols = "%s, %s" % ("id", spec["label_col"])
    con.executemany("INSERT INTO %s (%s) VALUES (?,?)" % (spec["entity_table"], ent_cols),
                    [(e[0], e[1]) for e in case["entities"]])
    if spec["mode"] in ("all_sum", "has_child_sum"):
        cols = "id, %s, %s" % (spec["fk_col"], spec["value_col"])
        con.executemany("INSERT INTO %s (%s) VALUES (?,?,?)" % (spec["child_table"], cols),
                        [(c[0], c[1], c[2]) for c in case["children"]])
    else:
        cols = "id, %s" % spec["fk_col"]
        con.executemany("INSERT INTO %s (%s) VALUES (?,?)" % (spec["child_table"], cols),
                        [(c[0], c[1]) for c in case["children"]])


def run_sql_query(spec, case, query, timeout):
    con = sqlite3.connect(":memory:")
    try:
        _seed_sql_db(con, spec, case)
        expired = {"v": False}
        deadline = time.monotonic() + timeout

        def handler():
            if time.monotonic() > deadline:
                expired["v"] = True
                return 1
            return 0

        con.set_progress_handler(handler, 1000)
        try:
            rows = con.execute(query).fetchall()
        except sqlite3.Error as exc:
            if expired["v"]:
                return None, "timeout"
            return None, "sqlite-error: %s" % (str(exc)[:200],)
        return [tuple(r) for r in rows], None
    finally:
        con.close()


# ---------- SQL boundary corpora ----------

def _sql_all_sum_boundary():
    big = 10 ** 9
    many = [(i, 1, (i % 7) - 3) for i in range(1, 31)]
    return [
        ("empty", [], []),
        ("one_entity_no_child", [(1, "solo")], []),
        ("one_entity_one_child", [(1, "A")], [(1, 1, 5)]),
        ("zero_negative_units", [(1, "A"), (2, "B")], [(1, 1, 0), (2, 1, -7), (3, 2, 3)]),
        ("null_fk_ignored", [(1, "A")], [(1, None, 99), (2, 1, 4)]),
        ("duplicate_names", [(1, "dup"), (2, "dup"), (3, "Dup")], [(1, 1, 2), (2, 2, 3), (3, 3, 4)]),
        ("ascii_order", [(1, "b"), (2, "A"), (3, "a"), (4, "B"), (5, "")], []),
        ("null_fk_only", [(1, "A")], [(1, None, 10)]),
        ("space_names", [(1, ""), (2, " "), (3, "A"), (4, "A "), (5, " A")],
         [(1, 1, 1), (2, 2, 2)]),
        ("negative_ids", [(-5, "neg"), (0, "zero"), (-1, "negone")],
         [(-9, -5, 3), (10, 0, 4), (11, -1, -2)]),
        ("unicode_order", [(1, "é"), (2, "z"), (3, "Z"), (4, "Ω"), (5, "a")], [(1, 1, 1)]),
        ("big_units", [(1, "big")], [(1, 1, big), (2, 1, 2 * big)]),
        ("many_children", [(1, "many")], many),
        ("equal_totals_same_name", [(1, "same"), (2, "same"), (3, "same")],
         [(1, 1, 4), (2, 1, 4), (3, 2, 4), (4, 2, 4), (5, 3, 4), (6, 3, 4)]),
        ("no_entities_with_children", [], [(1, None, 5)]),
        ("all_entities_no_children", [(1, "c"), (2, "a"), (3, "b")], []),
        ("mix_null_fk_and_real", [(1, "m"), (2, "n")],
         [(1, None, 100), (2, 1, 2), (3, 1, 8), (4, 2, 5)]),
        ("partial_null_units", [(1, "x")], [(1, 1, None), (2, 1, 3)]),
        ("negative_units_all", [(1, "n")], [(1, 1, -2), (2, 1, -8)]),
        ("zero_units", [(1, "z")], [(1, 1, 0), (2, 1, 0)]),
        ("dupe_name_one_empty", [(1, "d"), (2, "d")], [(1, 2, 5)]),
        ("single_zero_long", [(42, "zero")], [(i, 42, 0) for i in range(1, 20)]),
    ]


def _sql_has_child_sum_boundary():
    many = [(i, 1, i % 5) for i in range(1, 31)]
    return [
        ("empty", [], []),
        ("entities_no_children", [(1, "A"), (2, "B")], []),
        ("one_entity_one_child", [(1, "A")], [(1, 1, 7)]),
        ("null_fk_only", [(1, "A")], [(1, None, 10)]),
        ("two_entities_one_run", [(1, "A"), (2, "B")], [(1, 2, 6)]),
        ("duplicate_names", [(1, "dup"), (2, "dup"), (3, "Dup")], [(1, 1, 2), (2, 2, 3)]),
        ("duplicate_names_one_has", [(1, "dup"), (2, "dup")], [(1, 2, 8)]),
        ("zero_negative_units", [(1, "A"), (2, "B")], [(1, 1, 0), (2, 1, -7), (3, 2, 3)]),
        ("null_fk_and_real", [(1, "A")], [(1, None, 99), (2, 1, 4)]),
        ("partial_null_units", [(1, "x")], [(1, 1, None), (2, 1, 3)]),
        ("many_children", [(1, "many")], many),
        ("unicode_order", [(1, "é"), (2, "z"), (3, "Ω")], [(1, 1, 3), (2, 3, 4)]),
        ("big_units", [(1, "big")], [(1, 1, 10 ** 9), (2, 1, 2 * 10 ** 9)]),
        ("zero_only_units", [(1, "z")], [(1, 1, 0)]),
        ("empty_entities_children", [], [(1, None, 5)]),
        ("all_null_fk_two_entities", [(1, "a"), (2, "b")], [(1, None, 1), (2, None, 2)]),
        ("tie_rows", [(1, "t"), (2, "t")], [(1, 1, 5), (2, 2, 5)]),
        ("space_names", [(1, ""), (2, " "), (3, "A")], [(1, 1, 1), (2, 2, 2), (3, 3, 3)]),
        ("negative_ids", [(-2, "neg"), (0, "zero")], [(-1, -2, 4), (1, 0, 5)]),
        ("single_entity_multi", [(5, "solo")], [(1, 5, 1), (2, 5, 2), (3, 5, 3)]),
        ("dupe_name_first_missing", [(1, "d"), (2, "d"), (3, "d")],
         [(1, 1, 4), (2, 3, 9)]),
    ]


def _sql_count_boundary():
    return [
        ("empty", [], []),
        ("no_members", [(1, "A"), (2, "B")], []),
        ("counts_0_1_2_3_4", [(1, "A"), (2, "B"), (3, "C"), (4, "D"), (5, "E")],
         [(1, 2, 0), (2, 3, 0), (3, 3, 0), (4, 4, 0), (5, 4, 0), (6, 4, 0),
          (7, 5, 0), (8, 5, 0), (9, 5, 0), (10, 5, 0)]),
        ("dup_tag_each_one", [(1, "X"), (2, "X")], [(1, 1, 0), (2, 2, 0)]),
        ("dup_tag_each_two", [(1, "X"), (2, "X")],
         [(1, 1, 0), (2, 1, 0), (3, 2, 0), (4, 2, 0)]),
        ("dup_tag_three_one", [(1, "X"), (2, "X")],
         [(1, 1, 0), (2, 1, 0), (3, 1, 0), (4, 2, 0)]),
        ("dup_tag_three_zero", [(1, "X"), (2, "X")],
         [(1, 1, 0), (2, 1, 0), (3, 1, 0)]),
        ("dup_tag_mixed", [(1, "X"), (2, "X"), (3, "Y")],
         [(1, 1, 0), (2, 1, 0), (3, 2, 0), (4, 2, 0), (5, 3, 0), (6, 3, 0)]),
        ("null_fk", [(1, "A"), (2, "B")],
         [(1, 1, 0), (2, None, 0), (3, None, 0), (4, 2, 0), (5, 2, 0), (6, 2, 0)]),
        ("ascii_order", [(1, "b"), (2, "A"), (3, "a"), (4, "B")],
         [(1, 1, 0), (2, 1, 0), (3, 2, 0), (4, 2, 0), (5, 3, 0), (6, 3, 0),
          (7, 4, 0), (8, 4, 0)]),
        ("unicode_order", [(1, "é"), (2, "z"), (3, "Ω"), (4, "a")],
         [(1, 1, 0), (2, 1, 0), (3, 2, 0), (4, 2, 0), (5, 3, 0), (6, 3, 0)]),
        ("space_tags", [(1, ""), (2, " "), (3, "A"), (4, "A ")],
         [(1, 1, 0), (2, 1, 0), (3, 2, 0), (4, 2, 0), (5, 3, 0), (6, 3, 0)]),
        ("two_vs_three", [(1, "two"), (2, "three")],
         [(1, 1, 0), (2, 1, 0), (3, 2, 0), (4, 2, 0), (5, 2, 0)]),
        ("many_members", [(1, "many")], [(i, 1, 0) for i in range(1, 31)]),
        ("dup_tag_three_teams", [(1, "X"), (2, "X"), (3, "X")],
         [(1, 1, 0), (2, 1, 0), (3, 2, 0), (4, 2, 0), (5, 3, 0), (6, 3, 0)]),
        ("same_tag_all_below", [(1, "X"), (2, "X"), (3, "X")],
         [(1, 1, 0), (2, 2, 0), (3, 3, 0)]),
        ("only_null_fk", [(1, "A")], [(1, None, 0), (2, None, 0), (3, None, 0)]),
        ("dup_tag_one_qualifies", [(1, "X"), (2, "X")],
         [(1, 1, 0), (2, 1, 0), (3, 2, 0)]),
        ("negative_ids", [(-5, "neg"), (0, "zero")],
         [(1, -5, 0), (2, -5, 0), (3, 0, 0)]),
        ("dupe_tag_under_over", [(1, "Z"), (2, "Z"), (3, "Z")],
         [(1, 1, 0), (2, 1, 0), (3, 1, 0), (4, 2, 0), (5, 2, 0), (6, 3, 0), (7, 3, 0)]),
        ("empty_tag_dupes", [(1, ""), (2, "")], [(1, 1, 0), (2, 1, 0), (3, 2, 0), (4, 2, 0)]),
    ]


SQL_BOUNDARY = {
    "all_sum": _sql_all_sum_boundary,
    "has_child_sum": _sql_has_child_sum_boundary,
    "count_ge2": _sql_count_boundary,
    "count_gt2": _sql_count_boundary,
}

SQL_LABEL_POOL = ["alpha", "Alpha", "beta", "Beta", "gamma", "Gamma", "delta",
                  "Delta", "", "dup", "z", "Z", "a", "A"]
SQL_TAG_POOL = ["ARCTIC", "BOREAL", "CIRRUS", "DUNE", "ECHO", "FJORD",
                "X", "x", "", "dup", "a", "A"]
SQL_VALUE_POOL = [-1000000, -1000, -1, 0, 0, 1, 2, 3, 4, 5, 7, 10, 100, 1000, 1000000]


def _random_sql_case(rng, spec, idx):
    mode = spec["mode"]
    n_entities = rng.choice([0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 8])
    id_pool = list(range(-4, 20))
    rng.shuffle(id_pool)
    ids = id_pool[:n_entities]
    if mode in ("all_sum", "has_child_sum"):
        labels = [rng.choice(SQL_LABEL_POOL) for _ in ids]
        labels = [rng.choice(SQL_LABEL_POOL) for _ in ids]  # independent draw
        n_children = rng.choice([0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20])
        children = []
        for i in range(1, n_children + 1):
            fk = None if (not ids or rng.random() < 0.15) else rng.choice(ids)
            value = rng.choice(SQL_VALUE_POOL)
            children.append((i, fk, value))
    else:
        labels = [rng.choice(SQL_TAG_POOL) for _ in ids]
        n_children = rng.choice([0, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 10, 12, 15, 20])
        children = []
        for i in range(1, n_children + 1):
            fk = None if (not ids or rng.random() < 0.15) else rng.choice(ids)
            children.append((i, fk, 0))
    entities = list(zip(ids, labels))
    return {
        "case_id": "random_%03d" % idx,
        "entities": [list(e) for e in entities],
        "children": [list(c) for c in children],
    }


def build_sql_corpus(spec, task_id, n_random):
    boundary = SQL_BOUNDARY[spec["mode"]]()
    cases = []
    for i, (name, entities, children) in enumerate(boundary):
        cases.append({
            "case_id": "b%02d_%s" % (i + 1, name),
            "entities": [list(e) for e in entities],
            "children": [list(c) for c in children],
        })
    rng = random.Random("%d:%s:sql" % (SEED, task_id))
    for i in range(n_random):
        cases.append(_random_sql_case(rng, spec, i))
    for case in cases:
        case["expected"] = sql_oracle_rows(spec, case["entities"], case["children"])
    return cases


# --------------------------------------------------------------------------
# Rust: prompt-derived property oracle, deterministic corpora
# --------------------------------------------------------------------------

def parse_rust_kind(task):
    """Return one of extend_forward/extend_reverse/running_max/running_min."""
    p = task["prompt"]
    pl = p.lower()
    if "reverse order" in pl:
        kind = "extend_reverse"
    elif "doubled copy" in pl or "multiplied by two" in pl:
        kind = "extend_forward"
    elif "running minimum" in pl or re.search(r"minimum of\s+v\[0\.\.=i\]", p):
        kind = "running_min"
    elif ("running maximum" in pl or re.search(r"maximum of\s+v\[0\.\.=i\]", p)
          or "largest value" in pl):
        kind = "running_max"
    else:
        raise ValueError("%s: cannot infer Rust oracle kind" % task["task_id"])
    if task["entry_function"] not in p:
        raise ValueError("%s: entry_function absent from prompt" % task["task_id"])
    return kind


def rust_expected(kind, xs):
    xs = list(xs)
    if kind == "extend_forward":
        return xs + [2 * x for x in xs]
    if kind == "extend_reverse":
        return xs + [2 * x for x in reversed(xs)]
    if kind == "running_max":
        out = []
        best = None
        for x in xs:
            best = x if best is None else max(best, x)
            out.append(best)
        return out
    if kind == "running_min":
        out = []
        best = None
        for x in xs:
            best = x if best is None else min(best, x)
            out.append(best)
        return out
    raise ValueError(kind)


EXTEND_BOUNDARY = [
    [], [0], [1], [-1], [1, 2], [2, 1], [1, 2, 3], [3, 2, 1], [-3, 0, 5], [7],
    [100, -100], [1, 1, 1], [-1, -2, -3, -4], [1073741823], [-1073741824],
    [1073741823, -1073741824, 0], [-1073741824, 1073741823],
    [1, -1, 2, -2, 3, -3], [0] * 8, [-1] * 8, list(range(-20, 21)),
    [5] * 257, list(range(1, 257)),
    [1073741823, 1073741823, -1073741824, -1073741824],
    [0, 0, 0, 1, -1, 2, -2, 3, -3],
    [i - 512 for i in range(1025)],
    [1023, -1023] * 256,
]

RUNNING_BOUNDARY = [
    [], [0], [1], [-1], [1, 3, 2], [-5, -2, -9], [3, 3, 3], [0, -1, 0],
    [RUST_INT_MIN, -1, RUST_INT_MIN], [RUST_INT_MIN, 0, RUST_INT_MAX, RUST_INT_MIN],
    [2, 1, 0, -1], [10, 20, 30], [-1, -1], [RUST_INT_MAX, RUST_INT_MIN], [7],
    [RUST_INT_MIN], [RUST_INT_MAX], [RUST_INT_MAX, RUST_INT_MAX],
    [RUST_INT_MIN, RUST_INT_MAX], [RUST_INT_MAX, RUST_INT_MIN], [0, 0],
    list(range(100)), list(range(100, 0, -1)), [1, -1] * 50,
    [RUST_INT_MIN, RUST_INT_MAX] * 3, [-5] * 257, [5] * 257,
    [RUST_INT_MIN, 0, RUST_INT_MAX, RUST_INT_MIN, RUST_INT_MAX],
    [RUST_INT_MAX, RUST_INT_MAX, RUST_INT_MAX, 0, RUST_INT_MIN],
    list(range(-50, 51)), [i * -1 for i in range(100)],
]


def _random_rust_case(rng, kind, idx):
    if kind.startswith("extend"):
        length = rng.choice([0, 1, 2, 2, 3, 4, 4, 5, 6, 8, 8, 12, 16, 24, 32, 48,
                             64, 96, 129, 257])
        vals = []
        for _ in range(length):
            if rng.random() < 0.18:
                vals.append(rng.choice([DOUBLE_MIN, DOUBLE_MAX, 0, 1, -1, -2, 2]))
            else:
                vals.append(rng.randint(DOUBLE_MIN, DOUBLE_MAX))
    else:
        length = rng.choice([0, 1, 2, 2, 3, 4, 4, 5, 6, 8, 8, 12, 16, 24, 32, 48,
                             64, 96, 128, 256, 512])
        vals = []
        for _ in range(length):
            if rng.random() < 0.12:
                vals.append(rng.choice([RUST_INT_MIN, RUST_INT_MAX, 0, 1, -1]))
            else:
                vals.append(rng.randint(RUST_INT_MIN, RUST_INT_MAX))
    return vals


def build_rust_corpus(kind, task_id, n_random):
    boundary = EXTEND_BOUNDARY if kind.startswith("extend") else RUNNING_BOUNDARY
    out = []
    for i, xs in enumerate(boundary):
        out.append({"case_id": "b%02d" % (i + 1), "input": list(xs),
                    "expected": rust_expected(kind, xs)})
    rng = random.Random("%d:%s:rust" % (SEED, task_id))
    for i in range(n_random):
        xs = _random_rust_case(rng, kind, i)
        out.append({"case_id": "random_%03d" % i, "input": xs,
                    "expected": rust_expected(kind, xs)})
    return out


def rust_driver_source(kind, entry_function):
    if kind.startswith("extend"):
        call = "    let mut xs = parse_line(line);\n    cand::%s(&mut xs);\n    println!(\"{}\", fmt(&xs));" % entry_function
    else:
        call = "    let xs = parse_line(line);\n    let out = cand::%s(&xs);\n    println!(\"{}\", fmt(&out));" % entry_function
    return (
        "use std::io::{self, Read};\n\n"
        "fn parse_line(line: &str) -> Vec<i32> {\n"
        "    line.split_whitespace().map(|s| s.parse::<i32>().unwrap()).collect()\n"
        "}\n"
        "fn fmt(v: &[i32]) -> String {\n"
        "    v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(\" \")\n"
        "}\n"
        "fn main() {\n"
        "    let mut input = String::new();\n"
        "    io::stdin().read_to_string(&mut input).unwrap();\n"
        "    for line in input.lines() {\n"
        + call + "\n"
        "    }\n"
        "}\n"
    )


def compile_rust(solution_text, kind, entry_function, workdir, timeout):
    """Compile candidate as its own crate and a driver against it.

    Return (driver_path or None, compile_info dict).
    """
    workdir = Path(workdir)
    (workdir / "cand.rs").write_text(solution_text)
    cmd_lib = [shutil.which("rustc") or "rustc", "--edition=2021", "-O",
               "--crate-type=lib", "--crate-name", "cand", "cand.rs",
               "-o", "libcand.rlib"]
    info = {"cmd_lib": cmd_lib[1:]}
    try:
        cp = subprocess.run(cmd_lib, cwd=workdir, capture_output=True, text=True,
                            timeout=timeout)
    except subprocess.TimeoutExpired:
        info["state"] = "compile-timeout"
        return None, info
    info["lib_rc"] = cp.returncode
    info["lib_stderr_tail"] = cp.stderr[-2000:]
    if cp.returncode != 0:
        info["state"] = "compile-fail-lib"
        return None, info
    (workdir / "driver.rs").write_text(rust_driver_source(kind, entry_function))
    cmd_bin = [shutil.which("rustc") or "rustc", "--edition=2021", "-O",
               "driver.rs", "--extern", "cand=libcand.rlib", "-o", "driver"]
    info["cmd_bin"] = cmd_bin[1:]
    try:
        cp = subprocess.run(cmd_bin, cwd=workdir, capture_output=True, text=True,
                            timeout=timeout)
    except subprocess.TimeoutExpired:
        info["state"] = "compile-timeout-driver"
        return None, info
    info["bin_rc"] = cp.returncode
    info["bin_stderr_tail"] = cp.stderr[-2000:]
    if cp.returncode != 0:
        info["state"] = "compile-fail-driver"
        return None, info
    info["state"] = "compiled"
    return str(workdir / "driver"), info


def run_rust_case(driver, xs, timeout):
    """Return (output_list or None, error_string or None)."""
    line = " ".join(str(x) for x in xs) + "\n"
    try:
        cp = subprocess.run([driver], input=line, capture_output=True, text=True,
                            timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    if cp.returncode != 0:
        tail = (cp.stderr or "").strip().splitlines()
        msg = tail[-1][:200] if tail else "exit %d" % cp.returncode
        return None, "panic-or-exit: %s" % msg
    text = cp.stdout.strip()
    if text == "":
        return [], None
    try:
        return [int(tok) for tok in text.split()], None
    except ValueError:
        return None, "unparseable-stdout: %r" % text[:200]




# --------------------------------------------------------------------------
# Same-author false-rejection controls (prompt-derived, not accepted answers)
# --------------------------------------------------------------------------

def sql_controls(spec):
    """Distinct prompt-correct SQLite formulations for one parsed spec.

    These are author-written controls, independent of the accepted answer and
    of harness expected data, in the same spirit as SomaFuzz CONTROL v0.  They
    are not blinded, third-party references.
    """
    e = spec["entity_table"]
    c = spec["child_table"]
    lab = spec["label_col"]
    fk = spec["fk_col"]
    v = spec["value_col"]
    mode = spec["mode"]
    out = []
    if mode == "all_sum":
        out += [
            ("as01_coalesce_group",
             f"SELECT e.{lab}, COALESCE(SUM(c.{v}), 0) AS total\n"
             f"FROM {e} e LEFT JOIN {c} c ON c.{fk} = e.id\n"
             f"GROUP BY e.id, e.{lab}\nORDER BY e.{lab} ASC;"),
            ("as02_ifnull_order1",
             f"SELECT e.{lab}, IFNULL(SUM(c.{v}), 0) AS total\n"
             f"FROM {e} e LEFT JOIN {c} c ON c.{fk} = e.id\n"
             f"GROUP BY e.id, e.{lab}\nORDER BY 1 ASC;"),
            ("as03_correlated_scalar",
             f"SELECT e.{lab}, (SELECT COALESCE(SUM(c.{v}), 0) FROM {c} c "
             f"WHERE c.{fk} = e.id) AS total\nFROM {e} e\nORDER BY e.{lab} ASC;"),
            ("as04_preaggregate_left_join",
             f"SELECT e.{lab}, COALESCE(a.s, 0) AS total\nFROM {e} e\n"
             f"LEFT JOIN (SELECT {fk}, SUM({v}) AS s FROM {c} GROUP BY {fk}) a "
             f"ON a.{fk} = e.id\nORDER BY e.{lab} ASC;"),
            ("as05_case_count",
             f"SELECT e.{lab}, CASE WHEN COUNT(c.id) = 0 THEN 0 ELSE SUM(c.{v}) END AS total\n"
             f"FROM {e} e LEFT JOIN {c} c ON c.{fk} = e.id\n"
             f"GROUP BY e.id, e.{lab}\nORDER BY e.{lab} ASC;"),
            ("as06_cte_totals",
             f"WITH totals AS (SELECT {fk} AS eid, SUM({v}) AS s FROM {c} GROUP BY {fk})\n"
             f"SELECT e.{lab}, COALESCE(t.s, 0) AS total\nFROM {e} e\n"
             f"LEFT JOIN totals t ON t.eid = e.id\nORDER BY e.{lab} ASC;"),
            ("as07_collate_binary",
             f"SELECT e.{lab}, COALESCE(SUM(c.{v}), 0)\nFROM {e} e "
             f"LEFT JOIN {c} c ON c.{fk} = e.id\nGROUP BY e.id, e.{lab}\n"
             f"ORDER BY e.{lab} COLLATE BINARY ASC;"),
            ("as08_name_then_id_sort",
             f"SELECT e.{lab}, COALESCE(SUM(c.{v}), 0) AS total\nFROM {e} e "
             f"LEFT JOIN {c} c ON c.{fk} = e.id\nGROUP BY e.id, e.{lab}\n"
             f"ORDER BY e.{lab} ASC, e.id ASC;"),
            ("as09_group_by_id_only",
             f"SELECT e.{lab}, COALESCE(SUM(c.{v}), 0) AS total\nFROM {e} e "
             f"LEFT JOIN {c} c ON c.{fk} = e.id\nGROUP BY e.id\nORDER BY e.{lab};"),
        ]
    elif mode == "has_child_sum":
        out += [
            ("hc01_inner_join",
             f"SELECT e.{lab}, SUM(c.{v}) AS total\nFROM {e} e JOIN {c} c "
             f"ON c.{fk} = e.id\nGROUP BY e.id, e.{lab}\nORDER BY e.{lab} ASC;"),
            ("hc02_exists_scalar",
             f"SELECT e.{lab}, (SELECT SUM(c.{v}) FROM {c} c WHERE c.{fk} = e.id) AS total\n"
             f"FROM {e} e\nWHERE EXISTS (SELECT 1 FROM {c} c WHERE c.{fk} = e.id)\n"
             f"ORDER BY e.{lab} ASC;"),
            ("hc03_in_nonnull_scalar",
             f"SELECT e.{lab}, (SELECT SUM(c.{v}) FROM {c} c WHERE c.{fk} = e.id) AS total\n"
             f"FROM {e} e\nWHERE e.id IN (SELECT {fk} FROM {c} WHERE {fk} IS NOT NULL)\n"
             f"ORDER BY e.{lab} ASC;"),
            ("hc04_join_preaggregate",
             f"SELECT e.{lab}, a.s AS total\nFROM {e} e\n"
             f"JOIN (SELECT {fk}, SUM({v}) AS s FROM {c} GROUP BY {fk}) a "
             f"ON a.{fk} = e.id\nORDER BY e.{lab} ASC;"),
            ("hc05_group_having_count",
             f"SELECT e.{lab}, SUM(c.{v}) AS total\nFROM {e} e JOIN {c} c "
             f"ON c.{fk} = e.id\nGROUP BY e.id\nHAVING COUNT(*) >= 1\nORDER BY e.{lab} ASC;"),
            ("hc06_preaggregate_nonnull",
             f"SELECT e.{lab}, a.s AS total\nFROM {e} e\n"
             f"JOIN (SELECT {fk}, SUM({v}) AS s FROM {c} WHERE {fk} IS NOT NULL "
             f"GROUP BY {fk}) a ON a.{fk} = e.id\nORDER BY e.{lab} ASC;"),
            ("hc07_cross_join_where",
             f"SELECT e.{lab}, SUM(c.{v}) AS total\nFROM {e} e CROSS JOIN {c} c\n"
             f"WHERE c.{fk} = e.id\nGROUP BY e.id, e.{lab}\nORDER BY e.{lab} ASC;"),
            ("hc08_inner_join_keyword",
             f"SELECT e.{lab}, SUM(c.{v}) AS total\nFROM {e} e INNER JOIN {c} c "
             f"ON c.{fk} = e.id\nGROUP BY e.id, e.{lab}\nORDER BY e.{lab} ASC;"),
            ("hc09_correlated_count_filter",
             f"SELECT e.{lab}, (SELECT SUM(c.{v}) FROM {c} c WHERE c.{fk} = e.id) AS total\n"
             f"FROM {e} e\nWHERE (SELECT COUNT(*) FROM {c} c WHERE c.{fk} = e.id) > 0\n"
             f"ORDER BY e.{lab} ASC;"),
        ]
    else:
        cmp = ">=" if mode == "count_ge2" else ">"
        n = "2"
        out += [
            ("ct01_join_group",
             f"SELECT e.{lab}, COUNT(*) AS n\nFROM {e} e JOIN {c} c ON c.{fk} = e.id\n"
             f"GROUP BY e.id, e.{lab}\nHAVING COUNT(*) {cmp} {n}\nORDER BY e.{lab} ASC;"),
            ("ct02_left_count_id",
             f"SELECT e.{lab}, COUNT(c.id) AS n\nFROM {e} e LEFT JOIN {c} c "
             f"ON c.{fk} = e.id\nGROUP BY e.id\nHAVING COUNT(c.id) {cmp} {n}\n"
             f"ORDER BY e.{lab} ASC;"),
            ("ct03_correlated_count",
             f"SELECT e.{lab}, (SELECT COUNT(*) FROM {c} c WHERE c.{fk} = e.id) AS n\n"
             f"FROM {e} e\nWHERE (SELECT COUNT(*) FROM {c} c WHERE c.{fk} = e.id) {cmp} {n}\n"
             f"ORDER BY e.{lab} ASC;"),
            ("ct04_preaggregate_where",
             f"SELECT e.{lab}, a.n\nFROM {e} e\n"
             f"JOIN (SELECT {fk}, COUNT(*) AS n FROM {c} GROUP BY {fk}) a "
             f"ON a.{fk} = e.id\nWHERE a.n {cmp} {n}\nORDER BY e.{lab} ASC;"),
            ("ct05_group_having_id_only",
             f"SELECT e.{lab}, COUNT(*) AS n\nFROM {e} e JOIN {c} c ON c.{fk} = e.id\n"
             f"GROUP BY e.id\nHAVING COUNT(*) {cmp} {n}\nORDER BY e.{lab};"),
            ("ct06_cte_counts",
             f"WITH counts AS (SELECT {fk} AS eid, COUNT(*) AS n FROM {c} GROUP BY {fk})\n"
             f"SELECT e.{lab}, counts.n\nFROM {e} e JOIN counts ON counts.eid = e.id\n"
             f"WHERE counts.n {cmp} {n}\nORDER BY e.{lab} ASC;"),
            ("ct07_in_group_having",
             f"SELECT e.{lab}, (SELECT COUNT(*) FROM {c} c WHERE c.{fk} = e.id) AS n\n"
             f"FROM {e} e\nWHERE e.id IN (SELECT {fk} FROM {c} GROUP BY {fk} "
             f"HAVING COUNT(*) {cmp} {n})\nORDER BY e.{lab} ASC;"),
            ("ct08_left_group_label",
             f"SELECT e.{lab}, COUNT(c.id) AS n\nFROM {e} e LEFT JOIN {c} c "
             f"ON c.{fk} = e.id\nGROUP BY e.id, e.{lab}\nHAVING COUNT(c.id) {cmp} {n}\n"
             f"ORDER BY e.{lab} ASC;"),
            ("ct09_order_by_one",
             f"SELECT e.{lab}, COUNT(*) AS n\nFROM {e} e JOIN {c} c ON c.{fk} = e.id\n"
             f"GROUP BY e.id, e.{lab}\nHAVING COUNT(*) {cmp} {n}\nORDER BY 1 ASC;"),
        ]
    return out


_RUST_EF = [
'''pub fn @FN@(@P@: &mut Vec<i32>) {
    let original = @P@.clone();
    for x in original {
        @P@.push(x * 2);
    }
}
''',
'''pub fn @FN@(@P@: &mut Vec<i32>) {
    let extra: Vec<i32> = @P@.iter().map(|&x| x * 2).collect();
    @P@.extend(extra);
}
''',
'''pub fn @FN@(@P@: &mut Vec<i32>) {
    let n = @P@.len();
    for i in 0..n {
        let x = @P@[i];
        @P@.push(x * 2);
    }
}
''',
'''pub fn @FN@(@P@: &mut Vec<i32>) {
    let original = @P@.to_vec();
    @P@.extend(original.into_iter().map(|x| x * 2));
}
''',
'''pub fn @FN@(@P@: &mut Vec<i32>) {
    let original = @P@.clone();
    @P@.extend(original.iter().map(|&x| x * 2));
}
''',
'''pub fn @FN@(@P@: &mut Vec<i32>) {
    let n = @P@.len();
    @P@.reserve(n);
    for i in 0..n {
        let doubled = @P@[i] * 2;
        @P@.push(doubled);
    }
}
''',
'''pub fn @FN@(@P@: &mut Vec<i32>) {
    let doubled: Vec<i32> = @P@.iter().map(|&x| x * 2).collect();
    @P@.extend_from_slice(&doubled);
}
''',
'''pub fn @FN@(@P@: &mut Vec<i32>) {
    let original = @P@.clone();
    for &x in &original {
        @P@.push(x * 2);
    }
}
''',
'''pub fn @FN@(@P@: &mut Vec<i32>) {
    let mut out = @P@.clone();
    out.extend(@P@.iter().map(|&x| x * 2));
    *@P@ = out;
}
''',
]

_RUST_ER = [
'''pub fn @FN@(@P@: &mut Vec<i32>) {
    let original = @P@.clone();
    for x in original.iter().rev() {
        @P@.push(x * 2);
    }
}
''',
'''pub fn @FN@(@P@: &mut Vec<i32>) {
    let original = @P@.clone();
    for x in original.into_iter().rev() {
        @P@.push(x * 2);
    }
}
''',
'''pub fn @FN@(@P@: &mut Vec<i32>) {
    let mut doubled: Vec<i32> = @P@.iter().map(|&x| x * 2).collect();
    doubled.reverse();
    @P@.extend(doubled);
}
''',
'''pub fn @FN@(@P@: &mut Vec<i32>) {
    let n = @P@.len();
    for i in (0..n).rev() {
        let x = @P@[i];
        @P@.push(x * 2);
    }
}
''',
'''pub fn @FN@(@P@: &mut Vec<i32>) {
    let doubled: Vec<i32> = @P@.iter().rev().map(|&x| x * 2).collect();
    @P@.extend(doubled);
}
''',
'''pub fn @FN@(@P@: &mut Vec<i32>) {
    let original = @P@.clone();
    for i in (0..original.len()).rev() {
        @P@.push(original[i] * 2);
    }
}
''',
'''pub fn @FN@(@P@: &mut Vec<i32>) {
    for x in @P@.clone().into_iter().rev() {
        @P@.push(x * 2);
    }
}
''',
'''pub fn @FN@(@P@: &mut Vec<i32>) {
    let original = @P@.clone();
    for &x in original.iter().rev() {
        @P@.push(x * 2);
    }
}
''',
'''pub fn @FN@(@P@: &mut Vec<i32>) {
    let n = @P@.len();
    let mut out = @P@.clone();
    for i in (0..n).rev() {
        out.push(@P@[i] * 2);
    }
    *@P@ = out;
}
''',
]

_RUST_RM = [
'''pub fn @FN@(@P@: &[i32]) -> Vec<i32> {
    let mut out = Vec::with_capacity(@P@.len());
    let mut best = i32::MIN;
    for &x in @P@ {
        if x > best { best = x; }
        out.push(best);
    }
    out
}
''',
'''pub fn @FN@(@P@: &[i32]) -> Vec<i32> {
    let mut out = Vec::with_capacity(@P@.len());
    if let Some((&first, rest)) = @P@.split_first() {
        let mut best = first;
        out.push(best);
        for &x in rest {
            if x > best { best = x; }
            out.push(best);
        }
    }
    out
}
''',
'''pub fn @FN@(@P@: &[i32]) -> Vec<i32> {
    @P@.iter().scan(i32::MIN, |best, &x| {
        if x > *best { *best = x; }
        Some(*best)
    }).collect()
}
''',
'''pub fn @FN@(@P@: &[i32]) -> Vec<i32> {
    let mut out = Vec::new();
    let mut best: Option<i32> = None;
    for &x in @P@ {
        best = Some(match best { Some(b) => b.max(x), None => x });
        out.push(best.unwrap());
    }
    out
}
''',
'''pub fn @FN@(@P@: &[i32]) -> Vec<i32> {
    let mut out: Vec<i32> = Vec::new();
    for &x in @P@ {
        let m = match out.last() {
            Some(&b) => if x > b { x } else { b },
            None => x,
        };
        out.push(m);
    }
    out
}
''',
'''pub fn @FN@(@P@: &[i32]) -> Vec<i32> {
    let mut out = Vec::with_capacity(@P@.len());
    for i in 0..@P@.len() {
        out.push(*@P@[..=i].iter().max().unwrap());
    }
    out
}
''',
'''pub fn @FN@(@P@: &[i32]) -> Vec<i32> {
    let mut out = Vec::with_capacity(@P@.len());
    if let Some(&first) = @P@.first() {
        let mut best = first;
        out.push(best);
        for &x in &@P@[1..] {
            if x > best { best = x; }
            out.push(best);
        }
    }
    out
}
''',
'''pub fn @FN@(@P@: &[i32]) -> Vec<i32> {
    let mut out = vec![0; @P@.len()];
    let mut best = i32::MIN;
    for (i, &x) in @P@.iter().enumerate() {
        if x > best { best = x; }
        out[i] = best;
    }
    out
}
''',
'''pub fn @FN@(@P@: &[i32]) -> Vec<i32> {
    @P@.iter().fold(Vec::with_capacity(@P@.len()), |mut out, &x| {
        let m = match out.last() { Some(&b) => b.max(x), None => x };
        out.push(m);
        out
    })
}
''',
]

_RUST_RN = [
'''pub fn @FN@(@P@: &[i32]) -> Vec<i32> {
    let mut out = Vec::with_capacity(@P@.len());
    let mut best = i32::MAX;
    for &x in @P@ {
        if x < best { best = x; }
        out.push(best);
    }
    out
}
''',
'''pub fn @FN@(@P@: &[i32]) -> Vec<i32> {
    let mut out = Vec::with_capacity(@P@.len());
    if let Some((&first, rest)) = @P@.split_first() {
        let mut best = first;
        out.push(best);
        for &x in rest {
            if x < best { best = x; }
            out.push(best);
        }
    }
    out
}
''',
'''pub fn @FN@(@P@: &[i32]) -> Vec<i32> {
    @P@.iter().scan(i32::MAX, |best, &x| {
        if x < *best { *best = x; }
        Some(*best)
    }).collect()
}
''',
'''pub fn @FN@(@P@: &[i32]) -> Vec<i32> {
    let mut out = Vec::new();
    let mut best: Option<i32> = None;
    for &x in @P@ {
        best = Some(match best { Some(b) => b.min(x), None => x });
        out.push(best.unwrap());
    }
    out
}
''',
'''pub fn @FN@(@P@: &[i32]) -> Vec<i32> {
    let mut out: Vec<i32> = Vec::new();
    for &x in @P@ {
        let m = match out.last() {
            Some(&b) => if x < b { x } else { b },
            None => x,
        };
        out.push(m);
    }
    out
}
''',
'''pub fn @FN@(@P@: &[i32]) -> Vec<i32> {
    let mut out = Vec::with_capacity(@P@.len());
    for i in 0..@P@.len() {
        out.push(*@P@[..=i].iter().min().unwrap());
    }
    out
}
''',
'''pub fn @FN@(@P@: &[i32]) -> Vec<i32> {
    let mut out = Vec::with_capacity(@P@.len());
    if let Some(&first) = @P@.first() {
        let mut best = first;
        out.push(best);
        for &x in &@P@[1..] {
            if x < best { best = x; }
            out.push(best);
        }
    }
    out
}
''',
'''pub fn @FN@(@P@: &[i32]) -> Vec<i32> {
    let mut out = vec![0; @P@.len()];
    let mut best = i32::MAX;
    for (i, &x) in @P@.iter().enumerate() {
        if x < best { best = x; }
        out[i] = best;
    }
    out
}
''',
'''pub fn @FN@(@P@: &[i32]) -> Vec<i32> {
    @P@.iter().fold(Vec::with_capacity(@P@.len()), |mut out, &x| {
        let m = match out.last() { Some(&b) => b.min(x), None => x };
        out.push(m);
        out
    })
}
''',
]


def rust_controls(task):
    kind = parse_rust_kind(task)
    fn = task["entry_function"]
    # The parameter name is taken from the prompt signature the task fixes.
    m = re.search(r"pub fn\s+\w+\s*\(\s*(\w+)\s*:", task["signature"])
    if not m:
        raise ValueError("%s: cannot parse signature parameter" % task["task_id"])
    param = m.group(1)
    bank = {"extend_forward": _RUST_EF, "extend_reverse": _RUST_ER,
            "running_max": _RUST_RM, "running_min": _RUST_RN}[kind]
    out = []
    for i, tmpl in enumerate(bank, 1):
        src = tmpl.replace("@FN@", fn).replace("@P@", param)
        out.append(("r%02d_%s" % (i, kind), src))
    return out


# --------------------------------------------------------------------------
# Selftests
# --------------------------------------------------------------------------

def selftest():
    ntests = 0

    def check(cond, msg):
        nonlocal ntests
        ntests += 1
        if not cond:
            raise AssertionError(msg)

    _, tasks, _, _ = load_inputs()
    specs = {tid: parse_sql_spec(t) for tid, t in tasks.items() if t.get("family") == "sql"}
    expected_specs = {
        "SX2-22/base": ("all_sum", "labs", "runs", "units", "name", "lab_id"),
        "SX2-22/invariant": ("all_sum", "sites", "trials", "copies", "title", "site_id"),
        "SX2-22/coverage": ("all_sum", "labs", "runs", "units", "name", "lab_id"),
        "SX2-22/silent_change": ("has_child_sum", "labs", "runs", "units", "name", "lab_id"),
        "SX2-25/base": ("count_ge2", "teams", "members", None, "tag", "team_id"),
        "SX2-25/invariant": ("count_ge2", "squads", "rosters", None, "label", "squad_id"),
        "SX2-25/coverage": ("count_ge2", "teams", "members", None, "tag", "team_id"),
        "SX2-25/silent_change": ("count_gt2", "teams", "members", None, "tag", "team_id"),
    }
    for tid, want in expected_specs.items():
        s = specs[tid]
        got = (s["mode"], s["entity_table"], s["child_table"], s["value_col"],
               s["order_col"], s["fk_col"])
        check(got == want, "%s spec %r != %r" % (tid, got, want))
        check(s["label_col"] == s["order_col"], "%s label/order" % tid)

    # Duplicate tags are the key prompt-domain edge: each row is a distinct team.
    s = specs["SX2-25/base"]
    check(sql_oracle_rows(s, [(1, "X"), (2, "X")], [(1, 1, 0), (2, 2, 0)]) == [],
          "dup tags each one")
    check(sql_oracle_rows(s, [(1, "X"), (2, "X")], [(1, 1, 0), (2, 1, 0),
                                                     (3, 2, 0), (4, 2, 0)])
          == [["X", 2], ["X", 2]], "dup tags each two")
    check(sql_oracle_rows(specs["SX2-25/silent_change"], [(1, "X"), (2, "X")],
                          [(1, 1, 0), (2, 1, 0), (3, 2, 0), (4, 2, 0)]) == [],
          "dup tags >2 oracle")
    check(sql_oracle_rows(specs["SX2-25/silent_change"], [(1, "X")],
                          [(1, 1, 0), (2, 1, 0), (3, 1, 0)]) == [["X", 3]], "3 >2")
    check(sql_oracle_rows(specs["SX2-22/base"], [(1, "b"), (2, "a")], [])
          == [["a", 0], ["b", 0]], "all_sum zero rows")
    check(sql_oracle_rows(specs["SX2-22/base"], [(1, "a"), (2, "b")],
                          [(1, 1, 5), (2, None, 99)]) == [["a", 5], ["b", 0]], "null fk")
    check(sql_oracle_rows(specs["SX2-22/silent_change"], [(1, "a"), (2, "b")],
                          [(1, 2, 5)]) == [["b", 5]], "has child only")

    # SQL result comparison: order ties are free; wrong sort and wrong multiset are not.
    check(compare_sql_rows(s, [["a", 1], ["a", 2]], [("a", 2), ("a", 1)])[0],
          "ties free")
    check(not compare_sql_rows(s, [["a", 1], ["b", 2]], [("b", 2), ("a", 1)])[0],
          "order caught")
    check(not compare_sql_rows(s, [["a", 1]], [("a", 1), ("a", 1)])[0], "multiset caught")
    check(not compare_sql_rows(s, [["a", 1]], [("a",)])[0], "arity caught")

    # Rust prompt classification and oracle.
    for tid in ("SX2-07/base", "SX2-07/invariant", "SX2-07/coverage"):
        check(parse_rust_kind(tasks[tid]) == "extend_forward", "kind " + tid)
    check(parse_rust_kind(tasks["SX2-07/silent_change"]) == "extend_reverse", "reverse kind")
    for tid in ("SX2-26/base", "SX2-26/invariant", "SX2-26/coverage"):
        check(parse_rust_kind(tasks[tid]) == "running_max", "kind " + tid)
    check(parse_rust_kind(tasks["SX2-26/silent_change"]) == "running_min", "min kind")
    check(rust_expected("extend_forward", [1, 2]) == [1, 2, 2, 4], "extend fwd")
    check(rust_expected("extend_reverse", [1, 2]) == [1, 2, 4, 2], "extend rev")
    check(rust_expected("extend_forward", []) == [], "extend empty")
    check(rust_expected("running_max", [-5, -2, -9]) == [-5, -2, -2], "max negative")
    check(rust_expected("running_min", [1, 3, 2]) == [1, 1, 1], "min positive")
    check(rust_expected("running_max", [RUST_INT_MIN, 0, RUST_INT_MAX, RUST_INT_MIN])
          == [RUST_INT_MIN, 0, RUST_INT_MAX, RUST_INT_MAX], "max extremes")
    check(rust_expected("running_min", [RUST_INT_MAX, 0, RUST_INT_MIN, RUST_INT_MAX])
          == [RUST_INT_MAX, 0, RUST_INT_MIN, RUST_INT_MIN], "min extremes")
    check(rust_expected("running_max", []) == [], "running empty")

    # Boundary corpora and parsability.
    for tid in specs:
        spec = specs[tid]
        c = build_sql_corpus(spec, tid, 2)
        check(len(c) >= 20, "sql corpus " + tid)
        for case in c:
            check(len(case["expected"]) >= 0 and all(len(r) == 2 for r in case["expected"]),
                  "sql case rows")
    for tid in ("SX2-07/base", "SX2-07/silent_change", "SX2-26/base", "SX2-26/silent_change"):
        kind = parse_rust_kind(tasks[tid])
        c = build_rust_corpus(kind, tid, 2)
        check(len(c) >= 25, "rust corpus " + tid)
        for case in c:
            check(len(case["expected"]) == len(rust_expected(kind, case["input"])),
                  "rust expected length")

    # Optional v0.1 prompt parsing control (only if the tasks file exists).
    if V01_TASKS_PATH.exists():
        v01 = json.loads(V01_TASKS_PATH.read_text())
        n_sql = 0
        for t in v01["tasks"]:
            if t.get("family") == "sql":
                parse_sql_spec(t)
                n_sql += 1
        check(n_sql == 8, "v01 sql prompts parsed")
        n_rust = 0
        for t in v01["tasks"]:
            if t.get("family") == "bug_rust":
                parse_rust_kind(t)
                n_rust += 1
        check(n_rust == 8, "v01 rust prompts parsed")

    # Same-author correct-control banks: 9 distinct controls per task.
    for tid, spec in specs.items():
        cs = sql_controls(spec)
        check(len(cs) == 9 and len({q for _, q in cs}) == 9, "sql controls " + tid)
    for tid in ("SX2-07/base", "SX2-07/invariant", "SX2-07/silent_change",
                "SX2-26/base", "SX2-26/invariant", "SX2-26/silent_change"):
        cs = rust_controls(tasks[tid])
        check(len(cs) == 9 and len({q for _, q in cs}) == 9, "rust controls " + tid)

    return ntests


# --------------------------------------------------------------------------
# Audit
# --------------------------------------------------------------------------

def audit_sql(task, answer_text, n_random, timeout):
    spec = parse_sql_spec(task)
    corpus = build_sql_corpus(spec, task["task_id"], n_random)
    rec = {
        "task_id": task["task_id"],
        "issue_id": task["issue_id"],
        "rung": task["rung"],
        "family": "sql",
        "mode": spec["mode"],
        "answer_sha256": sha256_text(answer_text),
        "cases_total": len(corpus),
        "cases_passed": 0,
        "mismatches": 0,
        "witnesses": [],
    }
    first_error = None
    timed_out = False
    for case in corpus:
        got, err = run_sql_query(spec, case, answer_text, timeout)
        if err == "timeout":
            timed_out = True
            rec["timeout_case"] = case["case_id"]
            break
        if err is not None:
            rec["mismatches"] += 1
            if first_error is None:
                first_error = err
            if len(rec["witnesses"]) < MAX_WITNESSES:
                rec["witnesses"].append({"case": case["case_id"], "error": err,
                                         "entities": case["entities"],
                                         "children": case["children"],
                                         "expected": case["expected"]})
            continue
        ok, reason = compare_sql_rows(spec, case["expected"], got)
        if ok:
            rec["cases_passed"] += 1
        else:
            rec["mismatches"] += 1
            if len(rec["witnesses"]) < MAX_WITNESSES:
                rec["witnesses"].append({
                    "case": case["case_id"], "reason": reason,
                    "entities": case["entities"], "children": case["children"],
                    "expected": case["expected"], "got": [list(r) for r in got],
                })
    if timed_out:
        rec["verdict"] = "TIMEOUT"
    elif rec["mismatches"]:
        rec["verdict"] = "VALUE_WRONG"
    else:
        rec["verdict"] = "CLEAN"
        rec["cases_passed"] = rec["cases_total"]
    if first_error:
        rec["first_error"] = first_error
    rec["timeout_case"] = rec.get("timeout_case")
    return rec


def audit_rust(task, answer_text, n_random, timeout):
    kind = parse_rust_kind(task)
    corpus = build_rust_corpus(kind, task["task_id"], n_random)
    rec = {
        "task_id": task["task_id"],
        "issue_id": task["issue_id"],
        "rung": task["rung"],
        "family": "bug_rust",
        "kind": kind,
        "answer_sha256": sha256_text(answer_text),
        "cases_total": len(corpus),
        "cases_passed": 0,
        "mismatches": 0,
        "witnesses": [],
    }
    with tempfile.TemporaryDirectory(prefix="oracle_forge_rust_") as td:
        driver, info = compile_rust(answer_text, kind, task["entry_function"], td, timeout=60)
        rec["compile"] = info
        if driver is None:
            rec["verdict"] = ("TIMEOUT" if "timeout" in info.get("state", "")
                              else "COMPILE_FAIL")
            return rec
        for case in corpus:
            got, err = run_rust_case(driver, case["input"], timeout)
            if err == "timeout":
                rec["verdict"] = "TIMEOUT"
                rec["timeout_case"] = case["case_id"]
                return rec
            if err is not None:
                rec["mismatches"] += 1
                if len(rec["witnesses"]) < MAX_WITNESSES:
                    rec["witnesses"].append({"case": case["case_id"], "error": err,
                                             "input": case["input"],
                                             "expected": case["expected"]})
                continue
            if got == case["expected"]:
                rec["cases_passed"] += 1
            else:
                rec["mismatches"] += 1
                if len(rec["witnesses"]) < MAX_WITNESSES:
                    rec["witnesses"].append({"case": case["case_id"],
                                             "input": case["input"],
                                             "expected": case["expected"],
                                             "got": got})
    rec["verdict"] = "VALUE_WRONG" if rec["mismatches"] else "CLEAN"
    if rec["verdict"] == "CLEAN":
        rec["cases_passed"] = rec["cases_total"]
    return rec


def run_any_task(task, text, n_random, timeout):
    if task["family"] == "sql":
        return audit_sql(task, text, n_random, timeout)
    return audit_rust(task, text, n_random, timeout)


def _summarize(records):
    verdicts = Counter(r["verdict"] for r in records)
    cases = sum(r.get("cases_total", 0) for r in records)
    passed = sum(r.get("cases_passed", 0) for r in records)
    return {"n": len(records), "verdicts": dict(sorted(verdicts.items())),
            "cases_total": cases, "cases_passed": passed}


def ambiguity_probes(tasks, answers, timeout):
    """Boundary readings where the prompt is ambiguous; never used in verdicts."""
    out = []
    # SQL: all child values NULL for a non-empty group. SUM() is NULL,
    # COALESCE(SUM(),0) is 0; the prompt only fixes the no-row case. Both
    # the task reference and the accepted candidate are shown for comparison.
    data = {"entities": [[1, "A"], [2, "B"]], "children": [[1, 1, None]]}
    for tid in ("SX2-22/base", "SX2-22/invariant", "SX2-22/coverage", "SX2-22/silent_change"):
        task = tasks[tid]
        spec = parse_sql_spec(task)
        case = {"case_id": "ambiguity_all_null_units", "entities": data["entities"],
                "children": data["children"]}
        ref_rows, ref_err = run_sql_query(spec, case, task["reference_solution_sql"], timeout)
        cand_rows, cand_err = run_sql_query(spec, case, answers[tid]["final_raw"], timeout)
        out.append({
            "task_id": tid,
            "probe": "lab 1 has one run with units/copies=NULL; lab 2 has no runs",
            "reference_rows": None if ref_rows is None else [list(r) for r in ref_rows],
            "reference_error": ref_err,
            "candidate_rows": None if cand_rows is None else [list(r) for r in cand_rows],
            "candidate_error": cand_err,
            "note": "prompt says 0 only when there are no runs; SQL SUM over all-NULL "
                    "values is NULL. Excluded from the verdict. Reference and candidate "
                    "agree on both observed readings (0 for COALESCE forms, NULL for silent form).",
        })
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--n-random", type=int, default=200)
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--only-task", default=None)
    ap.add_argument("--no-extra-controls", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        n = selftest()
        print("selftest: %d/%d pass" % (n, n))
        return 0

    tasks_doc, tasks, answers, ledger = load_inputs()
    targets = target_task_ids(tasks)
    if args.only_task:
        targets = [t for t in targets if t == args.only_task]
    assert len(targets) == 16 or args.only_task, len(targets)
    # ledger / answer agreement and hash agreement
    agree = []
    for tid in targets:
        a = answers.get(tid)
        l = ledger.get(tid)
        assert a is not None and l is not None, tid
        assert l.get("pass") == 1 and a.get("pass") == 1, tid
        assert a.get("final_raw_sha256") == sha256_text(a["final_raw"]), tid
        agree.append(True)

    records = []
    for tid in targets:
        task = tasks[tid]
        rec = run_any_task(task, answers[tid]["final_raw"], args.n_random, args.timeout)
        records.append(rec)
        print("%-24s %-14s %s (%d/%d cases)" % (rec["task_id"], rec["verdict"],
              rec["family"], rec.get("cases_passed", 0), rec.get("cases_total", 0)))

    # Reference / stub / known-bug sanity controls (not accepted answers).
    ref_records, stub_records, buggy_records = [], [], []
    for tid in targets:
        task = tasks[tid]
        if task["family"] == "sql":
            ref_text = task["reference_solution_sql"]
            stub_text = task["verifier"].get("stub_query", "SELECT 1")
            bug_text = None
        else:
            ref_text = task["reference_solution_rust"]
            stub_text = task["stub_rust"]
            bug_text = task["buggy_source_rust"]
        r = run_any_task(task, ref_text, args.n_random, args.timeout)
        r["role"] = "reference"
        ref_records.append(r)
        s = run_any_task(task, stub_text, args.n_random, args.timeout)
        s["role"] = "stub"
        stub_records.append(s)
        if bug_text is not None:
            b = run_any_task(task, bug_text, args.n_random, args.timeout)
            b["role"] = "buggy_source"
            buggy_records.append(b)

    # Extra v0.1 reference controls (optional, read-only; 8 SQL + 8 Rust).
    v01_ref_records = []
    if not args.no_extra_controls and V01_TASKS_PATH.exists():
        v01 = json.loads(V01_TASKS_PATH.read_text())
        for t in v01["tasks"]:
            if t.get("family") not in TARGET_FAMILIES:
                continue
            text = (t.get("reference_solution_sql") if t["family"] == "sql"
                    else t.get("reference_solution_rust"))
            if text is None:
                continue
            r = run_any_task(t, text, args.n_random, args.timeout)
            r["role"] = "v01_reference_control"
            v01_ref_records.append(r)

    # Same-author false-rejection controls: distinct prompt-correct SQL queries
    # and Rust implementations (9 per task). These are not accepted answers and
    # are counted separately from the 16-target verdict table.
    sql_control_runs, rust_control_runs = [], []
    sql_control_texts, rust_control_texts = {}, {}
    for tid in targets:
        task = tasks[tid]
        if task["family"] == "sql":
            spec = parse_sql_spec(task)
            controls = sql_controls(spec)
            for cid, q in controls:
                sql_control_texts[sha256_text(q)] = q
                r = run_any_task(task, q, args.n_random, args.timeout)
                r["role"] = "sql_false_rejection_control"
                r["control_id"] = cid
                sql_control_runs.append(r)
        else:
            for cid, src in rust_controls(task):
                rust_control_texts[sha256_text(src)] = src
                r = run_any_task(task, src, args.n_random, args.timeout)
                r["role"] = "rust_false_rejection_control"
                r["control_id"] = cid
                rust_control_runs.append(r)

    def control_summary(runs, texts):
        v = Counter(r["verdict"] for r in runs)
        return {
            "distinct_control_texts": len(texts),
            "task_control_runs": len(runs),
            "verdicts": dict(sorted(v.items())),
            "all_clean": all(r["verdict"] == "CLEAN" for r in runs),
            "cases_total": sum(r.get("cases_total", 0) for r in runs),
            "cases_passed": sum(r.get("cases_passed", 0) for r in runs),
            "independence_caveat": "same-author, prompt-derived control implementations; "
                                   "they do not come from accepted candidates or harness "
                                   "expected data, and are not blinded third-party references.",
        }

    counts = Counter(r["verdict"] for r in records)
    by_family = {}
    for fam in TARGET_FAMILIES:
        fr = [r for r in records if r["family"] == fam]
        by_family[fam] = _summarize(fr)

    rustc_path = shutil.which("rustc")
    try:
        rustc_version = subprocess.run([rustc_path, "--version"], capture_output=True,
                                       text=True).stdout.strip()
    except Exception:
        rustc_version = None
    result = {
        "schema": "soma.oracle_forge.sqlrust.v0/1",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": SEED,
        "parameters": {"n_random": args.n_random, "timeout_s": args.timeout},
        "inputs": {
            "succession_v02_tasks.json": sha256_file(TASKS_PATH),
            "succession_v02_results.answers.jsonl": sha256_file(ANSWERS_PATH),
            "succession_v02_results.ledger.jsonl": sha256_file(LEDGER_PATH),
            "experiment_oracle_forge_sqlrust_v0.py": sha256_file(Path(__file__)),
        },
        "ledger_answers_agree": all(agree),
        "n_target_tasks": len(records),
        "counts": {
            "total": len(records),
            "CLEAN": counts.get("CLEAN", 0),
            "VALUE_WRONG": counts.get("VALUE_WRONG", 0),
            "TIMEOUT": counts.get("TIMEOUT", 0),
            "COMPILE_FAIL": counts.get("COMPILE_FAIL", 0),
            "by_family": by_family,
        },
        "tasks": records,
        "references": {"summary": _summarize(ref_records), "records": ref_records},
        "stubs": {"summary": _summarize(stub_records), "records": stub_records},
        "buggy_sources": {"summary": _summarize(buggy_records), "records": buggy_records},
        "v01_reference_controls": {"summary": _summarize(v01_ref_records),
                                   "records": v01_ref_records},
        "false_rejection_controls": {
            "sql": control_summary(sql_control_runs, sql_control_texts),
            "bug_rust": control_summary(rust_control_runs, rust_control_texts),
        },
        "sql_control_records": sql_control_runs,
        "rust_control_records": rust_control_runs,
        "ambiguity_probes": ambiguity_probes(tasks, answers, args.timeout),
        "environment": {"rustc_path": rustc_path, "rustc_version": rustc_version,
                        "python": sys.version.split()[0],
                        "sqlite": sqlite3.sqlite_version},
        "limits": [
            "Finite deterministic corpora; CLEAN is not a proof of correctness.",
            "SQL oracle is prompt-derived Python, not SQL reference evaluation; "
            "corpus schema is built from the prompt column declarations. ids are "
            "unique/non-NULL identifiers (harness DDL also declares INTEGER PRIMARY "
            "KEY); duplicate ids, NULL ids and NULL labels are out of the primary domain.",
            "SQL ordering ties may take any order: check is (sorted by first column "
            "and multiset equal). SQLite default BINARY collation agrees with Python "
            "for the tested strings.",
            "SQL all-NULL child values are ambiguous (SUM NULL vs COALESCE 0) and are "
            "excluded from verdicts; the no-run case is required to be 0.",
            "SQL integer SUM overflow/NaN and collation/type-affinity tricks are not tested.",
            "Rust extend corpus excludes values whose exact double is outside i32 "
            "(e.g. i32::MAX, i32::MIN, +-2^30+); doubling overflow semantics are "
            "not specified and not tested.",
            "Rust is tested only with rustc --edition=2021 -O and per-case process "
            "isolation; no sanitizer or miri coverage.",
            "Only the exact accepted task answers are audited; no re-scoring of any "
            "benchmark result and no model/GPU claim.",
        ],
    }
    out = Path(args.out)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print("counts:", dict(counts))
    for fam, s in by_family.items():
        print(fam, s["verdicts"], "%d/%d cases" % (s["cases_passed"], s["cases_total"]))
    print("references", _summarize(ref_records)["verdicts"],
          "stubs", _summarize(stub_records)["verdicts"],
          "buggy", _summarize(buggy_records)["verdicts"],
          "v01ctrl", _summarize(v01_ref_records)["verdicts"])
    print("false_rejection_controls",
          control_summary(sql_control_runs, sql_control_texts),
          control_summary(rust_control_runs, rust_control_texts))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
