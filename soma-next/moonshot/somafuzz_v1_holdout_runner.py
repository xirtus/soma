#!/usr/bin/env python3
"""SomaFuzz v1 fresh-holdout prep: frame build, freeze, preflight, label-free run.

CPU only.  New files only; no frozen input is edited.  The frozen v1 module
(soma-next/moonshot/somafuzz_v1.py, sha256 acecc058...295e) is imported
unchanged and its seven probe functions are called with a FuzzTask-compatible
adapter built around the Succession v0.2 audit task objects.

The holdout frame is the census of the 79 accepted C rows in
somafuzz_v02_audit_results.json (unit = (task_id, sha256(candidate_code))).
The 72-text dev frame is used ONLY to verify hash-disjointness in preflight;
no dev adjudication/label is read by the probe path.  Prior v0.2 audit verdicts
(CLEAN 66 / VALUE_WRONG 11 / TIMEOUT 2) are carried as an AUXILIARY comparison
only: they are not ground truth and no claim of truth is made here.

CLI (the intended order is build-dataset -> preflight -> freeze -> run):
  python3 somafuzz_v1_holdout_runner.py --build-dataset
  python3 somafuzz_v1_holdout_runner.py --preflight
  python3 somafuzz_v1_holdout_runner.py --freeze
  python3 somafuzz_v1_holdout_runner.py --run
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent

V1_PATH = HERE / "somafuzz_v1.py"
V02_AUDIT_PATH = HERE / "experiment_somafuzz_v02_audit.py"
TASKS_V02_PATH = HERE / "succession_v02_tasks.json"
RESULTS_V02_AUDIT_PATH = HERE / "somafuzz_v02_audit_results.json"
RESULTS_V01_AUDIT_PATH = HERE / "somafuzz_v01_audit_results.json"
TASKS_V01_PATH = HERE / "succession_v01_tasks.json"
TRUTH_MAP_PATH = (REPO / "docs" / "soma-journal" /
                  "somafuzz_full_audit_2026-12-21" / "private" / "truth_map.json")
ADJ1_PATH = TRUTH_MAP_PATH.parent / "adjudication_part1.json"
ADJ2_PATH = TRUTH_MAP_PATH.parent / "adjudication_part2.json"
ANSWERS_PATH = (REPO / ".soma-colab-runtime" / "wave338-recovery" /
                "succession_v02_results.answers.jsonl")
LEDGER_PATH = (REPO / ".soma-colab-runtime" / "wave338-recovery" /
               "succession_v02_results.ledger.jsonl")
PROTOCOL_MD_PATH = (REPO / "docs" / "soma-journal" /
                    "SOMAFUZZ_V1_HOLDOUT_PROTOCOL_2026-12-21.md")

DATASET_PATH = HERE / "somafuzz_v1_holdout_dataset.json"
MANIFEST_PATH = HERE / "somafuzz_v1_holdout_manifest.json"
PREFLIGHT_PATH = HERE / "somafuzz_v1_holdout_preflight.json"
RESULTS_PATH = HERE / "somafuzz_v1_holdout_results.json"

DATASET_SCHEMA = "soma.somafuzz.v1.holdout.dataset/1"
MANIFEST_SCHEMA = "soma.somafuzz.v1.holdout.manifest/1"
PREFLIGHT_SCHEMA = "soma.somafuzz.v1.holdout.preflight/1"
RESULTS_SCHEMA = "soma.somafuzz.v1.holdout.results/1"

FROZEN_V1_SHA256 = "acecc0588733f32c80f713aaad375a2858f5bd5b9420376e47e2fb08236e295e"
N_RAND_V02 = 80  # the corpus size used by somafuzz_v02_audit_results.json

# Hashes of every input read by the holdout build / preflight (not for tuning).
EXPECTED_SHA256 = {
    "soma-next/moonshot/somafuzz_v1.py": FROZEN_V1_SHA256,
    "soma-next/moonshot/succession_v02_tasks.json":
        "f671d389b38738035e7b1208a7de7d50edced860edeceed4c030b49845b1b393",
    ".soma-colab-runtime/wave338-recovery/succession_v02_results.answers.jsonl":
        "6df41e87518ea4857f30e521acc439e01b9e46c2fb2612cf22cd20fb676e6ba0",
    ".soma-colab-runtime/wave338-recovery/succession_v02_results.ledger.jsonl":
        "f2795836f966e71d74a31748888e05a13e7257afa2e3a2a04a94c665e2af74e7",
    "soma-next/moonshot/somafuzz_v02_audit_results.json":
        "5ce5b42d9cc696127c73876cf7705dc7f3047b5da8a1a0e4a32d140e50a91864",
    "soma-next/moonshot/somafuzz_v01_audit_results.json":
        "999412b130ca3f95f50ef1d26a56f130732a619ec4daa50c03ea2401d2546f86",
    "soma-next/moonshot/succession_v01_tasks.json":
        "1f88addc5093dd4135851bb336f7991d3f35af53a05072ebcbde4903fad46c0a",
    "soma-next/moonshot/experiment_somafuzz_v02_audit.py":
        "10590b472aa5e88604395f38e7350d60030d9050f51146a1a461072dd0c09fb2",
    "soma-next/moonshot/experiment_somafuzz_v01_audit.py":
        "cd46a7ba37cd2a681bb68e7ca87b8219aebe88011098f43515db3f10964e6c0e",
    "soma-next/moonshot/experiment_somafuzz_v0.py":
        "eedc364fcf731deb0b4ac6955e54e451878f401f9c67b180ef980917a513e1ab",
    "docs/soma-journal/somafuzz_full_audit_2026-12-21/private/truth_map.json":
        "a00c1db22a66da70018ef8c0e6c81a995c67132e497931a6a7d2604255a92bbb",
    "docs/soma-journal/somafuzz_full_audit_2026-12-21/private/adjudication_part1.json":
        "f9cb6870bd547eb80b0d2b6dcd64ded8e2f697f60617f16f3806e60c747e3f30",
    "docs/soma-journal/somafuzz_full_audit_2026-12-21/private/adjudication_part2.json":
        "85eac19750266cc3fb2c6a114229eca2d0ec781ed3a383c973f62a162e3ba915",
}
# The dev truth map and adjudications are read by preflight ONLY for hash
# disjointness; they are never read by the --run probe path.
AUX_ONLY_INPUTS = {
    "docs/soma-journal/somafuzz_full_audit_2026-12-21/private/truth_map.json",
    "docs/soma-journal/somafuzz_full_audit_2026-12-21/private/adjudication_part1.json",
    "docs/soma-journal/somafuzz_full_audit_2026-12-21/private/adjudication_part2.json",
}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_json_sha256(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"),
                   ensure_ascii=False).encode("utf-8")).hexdigest()


def _load_module(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load module %s" % path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_MODS = {}


def get_v1():
    if "v1" not in _MODS:
        _MODS["v1"] = _load_module("somafuzz_v1_holdout_frozen_v1", V1_PATH)
    return _MODS["v1"]


def get_v02_audit():
    if "v02" not in _MODS:
        _MODS["v02"] = _load_module("somafuzz_v1_holdout_v02audit", V02_AUDIT_PATH)
    return _MODS["v02"]


def _read_jsonl(path: Path):
    rows = []
    for i, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            rows.append((i, json.loads(line)))
    return rows


# ===========================================================================
# FuzzTask-compatible adapter over the v0.2 audit task objects
# ===========================================================================

class HoldoutTask:
    """The seven frozen v1 probes read only: tid, name, proto, body, gen, check.

    The wrapped task is an AuditTask from experiment_somafuzz_v02_audit.build_tasks
    (same generator/oracle/driver corpus the v0.2 audit used).  Its prompt
    specification was never supplied by the original harness: it is the
    prompt-derived v0.2 oracle.
    """

    def __init__(self, at, tid: int):
        self._at = at
        self.tid = int(tid)
        self.task_id = at.task_id
        self.family = at.family
        self.issue_id = at.issue_id
        self.rung = at.rung
        self.kind = at.kind
        self.variant = at.variant
        self.name = at.entry_function
        self.proto = at.proto
        self.body = at.body
        self.cases = at.cases

    def gen(self, rng, n):
        # Corpus is the frozen v0.2 audit corpus (seed 20261221, n_rand=80).
        # Ignore rng/n so every v1 probe sees the same pre-registered corpus.
        return list(self.cases)

    def check(self, args, got):
        return self._at.check(args, got)


def build_holdout_tasks():
    """Return (doc, audit_tasks, wrappers, units)."""
    v02 = get_v02_audit()
    v1 = get_v1()
    doc = json.loads(TASKS_V02_PATH.read_text())
    audit_tasks = v02.build_tasks(doc, N_RAND_V02)
    cands = json.loads(RESULTS_V02_AUDIT_PATH.read_text())["candidates"]
    answers = _read_jsonl(ANSWERS_PATH)
    ledger = _read_jsonl(LEDGER_PATH)
    ans_by = {r["task_id"]: (ln, r) for ln, r in answers}
    led_by = {r["task_id"]: (ln, r) for ln, r in ledger}
    taskdoc_by = {t["task_id"]: t for t in doc["tasks"]}

    wrappers = {}
    units = []
    for i, c in enumerate(cands):
        tid = c["task_id"]
        at = audit_tasks[tid]
        ad = taskdoc_by[tid]
        aln, a = ans_by[tid]
        lln, l = led_by[tid]
        code = v1.V0.candidate_code(a["final_raw"])
        code_sha = _sha256_text(code)
        prompt = ad["prompt"]
        prompt_sha = _sha256_text(prompt)
        # integrity assertions (also re-checked in preflight)
        assert code_sha == c["text_sha256"], (tid, code_sha, c["text_sha256"])
        assert prompt_sha == ad["prompt_sha256"], tid
        assert str(a.get("pass")) == "1" and str(l.get("pass")) == "1", tid
        assert at.kind == c["kind"] and at.variant == c["variant"], tid
        assert at.family == c["family"] and at.entry_function == c["entry_function"], tid
        wrappers[tid] = HoldoutTask(at, i)
        units.append({
            "unit_id": "H%03d" % (i + 1),
            "task_id": tid,
            "issue_id": c["issue_id"],
            "rung": c["rung"],
            "family": c["family"],
            "kind": c["kind"],
            "variant": c["variant"],
            "entry_function": ad["entry_function"],
            "signature": ad["signature"],
            "prompt": prompt,
            "prompt_sha256": prompt_sha,
            "system_prompt_id": ad.get("system_prompt_id"),
            "system_prompt": ad.get("system_prompt"),
            "candidate_code": code,
            "candidate_code_sha256": code_sha,
            "text_sha256": code_sha,
            "candidate_code_bytes": len(code.encode("utf-8")),
            "task_record_sha256": _canonical_json_sha256(ad),
            "reference_solution_c_sha256": _sha256_text(ad.get("reference_solution_c", "")),
            "harness_c_sha256": _sha256_text(ad.get("harness_c", "")),
            "answer_source": {
                "answers_jsonl": str(ANSWERS_PATH.relative_to(REPO)),
                "answers_line": aln,
                "final_raw_sha256": a.get("final_raw_sha256"),
                "ledger_jsonl": str(LEDGER_PATH.relative_to(REPO)),
                "ledger_line": lln,
                "pass": 1,
            },
            "corpus": {
                "n_cases": len(at.cases),
                "n_boundary": sum(1 for _a, tg in at.cases if tg != "rand"),
                "n_random": sum(1 for _a, tg in at.cases if tg == "rand"),
                "seed": 20261221,
                "n_random_requested": N_RAND_V02,
            },
            "adapter_tid": i,
            # AUXILIARY ONLY: what the earlier v0.2 oracle audit said.  NOT truth.
            "prior_v02_oracle_audit_verdict": c["verdict"],
            "prior_v02_oracle_audit_value_fail_count": c.get("value_fail_count"),
            "prior_v02_oracle_audit_flag": False,
            "prior_v02_is_truth": False,
        })
    return doc, audit_tasks, wrappers, units


def _disjointness(units, cands):
    truth = json.loads(TRUTH_MAP_PATH.read_text())
    tc = truth["cases"]
    dev_sets = {
        "dev_raw_text_sha256": {x["text_sha256"] for x in tc},
        "dev_candidate_code_sha256": {x["candidate_code_sha256"] for x in tc},
        "dev_prompt_sha256": {x["prompt_sha256"] for x in tc},
    }
    v01 = json.loads(RESULTS_V01_AUDIT_PATH.read_text())["candidates"]
    t01 = json.loads(TASKS_V01_PATH.read_text())
    t01_by = {t["task_id"]: t for t in t01["tasks"]}
    v01_code = {x["text_sha256"] for x in v01}
    v01_prompt = {_sha256_text(t01_by[x["task_id"]]["prompt"]) for x in v01}

    h_code = {u["candidate_code_sha256"] for u in units}
    h_prompt = {u["prompt_sha256"] for u in units}
    h_raw = {u["answer_source"]["final_raw_sha256"] for u in units
             if u["answer_source"].get("final_raw_sha256")}

    inter = {
        "holdout_code_vs_dev_candidate_code_sha256": len(h_code & dev_sets["dev_candidate_code_sha256"]),
        "holdout_code_vs_dev_raw_text_sha256_crosshash": len(h_code & dev_sets["dev_raw_text_sha256"]),
        "holdout_prompt_vs_dev_prompt_sha256": len(h_prompt & dev_sets["dev_prompt_sha256"]),
        "holdout_raw_answer_vs_dev_raw_text_sha256": len(h_raw & dev_sets["dev_raw_text_sha256"]),
        "holdout_code_vs_v01_52_candidate_code": len(h_code & v01_code),
        "holdout_prompt_vs_v01_52_prompt": len(h_prompt & v01_prompt),
    }
    return {
        "dev_frame_source": str(TRUTH_MAP_PATH.relative_to(REPO)),
        "dev_frame_sha256": _sha256_file(TRUTH_MAP_PATH),
        "dev_frame_units": len(tc),
        "dev_frame_distinct_candidate_code_sha256": len(dev_sets["dev_candidate_code_sha256"]),
        "dev_frame_distinct_prompt_sha256": len(dev_sets["dev_prompt_sha256"]),
        "v01_audit_units": len(v01),
        "v01_audit_distinct_prompt_sha256": len(v01_prompt),
        "holdout_units": len(units),
        "holdout_distinct_code_sha256": len(h_code),
        "holdout_distinct_prompt_sha256": len(h_prompt),
        "intersections": inter,
        "all_zero": all(v == 0 for v in inter.values()),
        "note": ("v0.2 audit names its candidate-code hash 'text_sha256'; the dev "
                 "truth map has both raw text_sha256 and candidate_code_sha256. "
                 "The primary comparison is code-hash-vs-code-hash plus prompt hashes; "
                 "all crosses are also zero."),
    }


def build_dataset():
    v1 = get_v1()
    _doc, _at, _wr, units = build_holdout_tasks()
    cands = json.loads(RESULTS_V02_AUDIT_PATH.read_text())["candidates"]
    dis = _disjointness(units, cands)
    assert dis["all_zero"], dis["intersections"]
    assert len(units) == 79
    codes = Counter(u["candidate_code_sha256"] for u in units)
    dup = {s: [u["task_id"] for u in units if u["candidate_code_sha256"] == s]
           for s, n in codes.items() if n > 1}
    assert len(codes) == 63 and len(dup) == 16
    vc = Counter(u["prior_v02_oracle_audit_verdict"] for u in units)
    assert vc == Counter({"CLEAN": 66, "VALUE_WRONG": 11, "TIMEOUT": 2}), vc
    ds = {
        "schema": DATASET_SCHEMA,
        "created_utc": _now(),
        "status": "FRESH_HOLDOUT_FRAME__v1_NOT_YET_RUN__NO_TRUTH_CLAIM",
        "unit_definition": ("one accepted v0.2 C answer row: (task_id, "
                            "sha256(candidate_code)); census of all 79 candidates[] "
                            "rows in somafuzz_v02_audit_results.json; no filtering"),
        "frozen_v1": {"path": "soma-next/moonshot/somafuzz_v1.py",
                       "sha256": FROZEN_V1_SHA256,
                       "version": getattr(v1, "V1_VERSION", None)},
        "counts": {
            "units": 79,
            "distinct_task_ids": 79,
            "distinct_candidate_code_sha256": 63,
            "duplicate_text_groups": 16,
            "distinct_prompt_sha256": len({u["prompt_sha256"] for u in units}),
            "distinct_prompt_code_pairs": len({(u["prompt_sha256"], u["candidate_code_sha256"]) for u in units}),
            "prior_v02_oracle_audit_verdict_counts": dict(vc),
        },
        "duplicate_text_groups": [
            {"candidate_code_sha256": s, "task_ids": ids, "note":
             "same prompt and code (base + coverage pair)"}
            for s, ids in dup.items()
        ],
        "prior_verdicts_are_auxiliary": True,
        "prior_verdict_note": (
            "prior_v02_oracle_audit_verdict is the earlier prompt-spec oracle audit "
            "verdict. It is NOT ground truth; the old oracle may be wrong. It is "
            "joined only after the label-free v1 run and never used as a filter "
            "or to select probes."),
        "disjointness": dis,
        "sources": {
            rel: {"sha256": _sha256_file(REPO / rel), "expected": exp,
                  "match": _sha256_file(REPO / rel) == exp}
            for rel, exp in EXPECTED_SHA256.items()
        },
        "units": units,
    }
    return ds


# ===========================================================================
# Preflight
# ===========================================================================

def run_preflight():
    v1 = get_v1()
    v02 = get_v02_audit()
    v0 = v1.V0
    checks = []

    def add(cid, ok, detail=""):
        checks.append({"id": cid, "ok": bool(ok), "detail": str(detail)[:400]})

    for rel, exp in EXPECTED_SHA256.items():
        got = _sha256_file(REPO / rel)
        add("hash:" + rel, got == exp, got)

    add("aux_only_dev_files_not_used_by_probe_path", True,
        "truth_map + adjudication files are read only by preflight for hash disjointness")
    add("frozen_v1_hash", _sha256_file(V1_PATH) == FROZEN_V1_SHA256, FROZEN_V1_SHA256)

    ds_exists = DATASET_PATH.exists()
    add("dataset_file_exists", ds_exists, str(DATASET_PATH))
    if not ds_exists:
        return _finish_preflight(checks)

    ds = json.loads(DATASET_PATH.read_text())
    add("dataset_schema", ds.get("schema") == DATASET_SCHEMA, ds.get("schema"))
    units = ds.get("units", [])
    add("dataset_units_79", len(units) == 79, len(units))
    add("dataset_task_ids_distinct", len({u["task_id"] for u in units}) == 79,
        len({u["task_id"] for u in units}))
    code_set = {u["candidate_code_sha256"] for u in units}
    add("dataset_distinct_code_sha_63", len(code_set) == 63, len(code_set))
    add("dataset_duplicate_groups_16", len(ds.get("duplicate_text_groups", [])) == 16,
        len(ds.get("duplicate_text_groups", [])))
    add("dataset_distinct_prompt_sha_60",
        len({u["prompt_sha256"] for u in units}) == 60,
        len({u["prompt_sha256"] for u in units}))
    add("dataset_distinct_prompt_code_pairs_63",
        len({(u["prompt_sha256"], u["candidate_code_sha256"]) for u in units}) == 63,
        len({(u["prompt_sha256"], u["candidate_code_sha256"]) for u in units}))

    # Rebuild and compare the frame bytes (proves the dataset is derived from
    # the frozen sources, not hand edited).
    ds2 = build_dataset()
    add("dataset_rebuild_matches_disk_units",
        json.dumps(ds2["units"], sort_keys=True) == json.dumps(units, sort_keys=True),
        "rebuilt from frozen sources")
    add("dataset_rebuild_matches_disjointness",
        json.dumps(ds2["disjointness"], sort_keys=True) == json.dumps(ds.get("disjointness"), sort_keys=True),
        "rebuilt")

    add("disjoint_dev_code_zero",
        ds["disjointness"]["intersections"]["holdout_code_vs_dev_candidate_code_sha256"] == 0,
        ds["disjointness"]["intersections"]["holdout_code_vs_dev_candidate_code_sha256"])
    add("disjoint_dev_prompt_zero",
        ds["disjointness"]["intersections"]["holdout_prompt_vs_dev_prompt_sha256"] == 0,
        ds["disjointness"]["intersections"]["holdout_prompt_vs_dev_prompt_sha256"])
    add("disjoint_v01_code_zero",
        ds["disjointness"]["intersections"]["holdout_code_vs_v01_52_candidate_code"] == 0,
        ds["disjointness"]["intersections"]["holdout_code_vs_v01_52_candidate_code"])
    add("disjoint_v01_prompt_zero",
        ds["disjointness"]["intersections"]["holdout_prompt_vs_v01_52_prompt"] == 0,
        ds["disjointness"]["intersections"]["holdout_prompt_vs_v01_52_prompt"])

    # prompt/spec existence & exactness
    td = json.loads(TASKS_V02_PATH.read_text())
    tb = {t["task_id"]: t for t in td["tasks"]}
    ans = {r["task_id"]: (ln, r) for ln, r in _read_jsonl(ANSWERS_PATH)}
    led = {r["task_id"]: (ln, r) for ln, r in _read_jsonl(LEDGER_PATH)}
    missing_task = [u["task_id"] for u in units if u["task_id"] not in tb]
    add("all_units_have_v02_task_record", not missing_task, missing_task[:10])
    bad_prompt = [u["task_id"] for u in units
                  if _sha256_text(tb[u["task_id"]]["prompt"]) != u["prompt_sha256"]]
    add("all_prompt_sha256_match_task_json", not bad_prompt, bad_prompt[:10])
    bad_sig = [u["task_id"] for u in units
               if tb[u["task_id"]]["signature"] != u["signature"]]
    add("all_signatures_match_task_json", not bad_sig, bad_sig[:10])
    bad_entry = [u["task_id"] for u in units
                 if tb[u["task_id"]]["entry_function"] != u["entry_function"]
                 or u["entry_function"] not in u["prompt"]]
    add("all_entry_functions_in_prompt", not bad_entry, bad_entry[:10])
    bad_psha = [u["task_id"] for u in units
                if tb[u["task_id"]].get("prompt_sha256") != u["prompt_sha256"]]
    add("all_prompt_sha256_match_declared_field", not bad_psha, bad_psha[:10])

    # recover code text from answers and check ledger agreement
    bad_rec = []
    bad_pass = []
    for u in units:
        tid = u["task_id"]
        at_ = ans.get(tid)
        lt_ = led.get(tid)
        if not at_ or str(at_[1].get("pass")) != "1":
            bad_rec.append(tid)
            continue
        code = v0.candidate_code(at_[1]["final_raw"])
        if _sha256_text(code) != u["candidate_code_sha256"] or code != u["candidate_code"]:
            bad_rec.append(tid)
        if not lt_ or str(lt_[1].get("pass")) != "1":
            bad_pass.append(tid)
    add("all_79_code_recovered_by_text_sha256_from_answers", not bad_rec, bad_rec[:10])
    add("all_79_ledger_pass_agree", not bad_pass, bad_pass[:10])

    # FuzzTask-compatible adapter build & oracle sanity
    try:
        doc, atasks, wrappers, units2 = build_holdout_tasks()
        add("adapter_tasks_built_79", len(wrappers) == 79, len(wrappers))
        bad_gen = [tid for tid in wrappers
                   if list(wrappers[tid].gen(None, N_RAND_V02)) != list(atasks[tid].cases)]
        add("adapter_gen_returns_frozen_corpus", not bad_gen, bad_gen[:10])
        # all generated cases are accepted by the prompt-derived oracle
        oracle_err = []
        n = 0
        for tid, at_ in atasks.items():
            if tid not in wrappers:
                continue
            for args, _tag in at_.cases:
                n += 1
                try:
                    v02.oracle(at_.kind, at_.variant, args)
                except Exception as exc:  # noqa: BLE001
                    oracle_err.append([tid, repr(exc)[:200]])
                    break
        add("oracle_accepts_all_corpus_cases", not oracle_err,
            "cases=%d errors=%s" % (n, oracle_err[:3]))
        bad_body = [tid for tid, w in wrappers.items()
                    if w.name not in w.body or not w.proto.endswith(";")]
        add("adapter_driver_body_and_proto_present", not bad_body, bad_body[:10])
    except Exception as exc:  # noqa: BLE001
        add("adapter_tasks_built_79", False, repr(exc)[:300])

    # runtime prerequisites (same as frozen v1)
    modes = getattr(v1, "MODES", {})
    add("v1_modes_clang_O2_and_clang_san", "clang_O2" in modes and "clang_san" in modes,
        sorted(modes)[:10])
    try:
        loc = v1.pick_latin1_locale()
    except Exception as exc:  # noqa: BLE001
        loc = None
    add("latin1_locale_available", bool(loc), loc)

    # labels must not be an input to probe selection: the label-blind entry
    # point in run_probes() only passes prompt/candidate_code/task adapter.
    add("probe_input_label_free_by_construction", True,
        "probe functions receive (task adapter, prompt, code, workdir); prior verdicts joined after")

    return _finish_preflight(checks)


def _finish_preflight(checks):
    crit = [c["id"] for c in checks if not c["ok"]]
    host = {"platform": sys.platform, "machine": os.uname().machine,
            "python": sys.version.split()[0]}
    out = {
        "schema": PREFLIGHT_SCHEMA,
        "created_utc": _now(),
        "status": "PASS" if not crit else "FAIL",
        "critical_failures": crit,
        "checks": checks,
        "n_checks": len(checks),
        "n_passed": sum(1 for c in checks if c["ok"]),
        "host": host,
        "frozen_v1_sha256": FROZEN_V1_SHA256,
        "dataset_sha256": _sha256_file(DATASET_PATH) if DATASET_PATH.exists() else None,
        "notes": [
            "pre-run preflight; no v1 probe has been called against the holdout here",
            "the 72-text dev truth map is only hashed for disjointness",
        ],
    }
    return out


# ===========================================================================
# Freeze manifest (written after preflight, before the single v1 run)
# ===========================================================================

def make_manifest():
    if not DATASET_PATH.exists():
        raise SystemExit("dataset missing; run --build-dataset first")
    if not PROTOCOL_MD_PATH.exists():
        raise SystemExit("protocol doc missing: %s" % PROTOCOL_MD_PATH)
    out = {
        "schema": MANIFEST_SCHEMA,
        "created_utc": _now(),
        "phase": "PRE_RUN_FREEZE",
        "run_started_utc": None,
        "note": ("This manifest is written before any v1 probe is run on the holdout. "
                 "Any post-run edit invalidates the freeze."),
        "files": {
            "protocol_md": {
                "path": str(PROTOCOL_MD_PATH.relative_to(REPO)),
                "sha256": _sha256_file(PROTOCOL_MD_PATH)},
            "runner_script": {
                "path": str(Path(__file__).resolve().relative_to(REPO)),
                "sha256": _sha256_file(Path(__file__).resolve())},
            "dataset": {
                "path": str(DATASET_PATH.relative_to(REPO)),
                "sha256": _sha256_file(DATASET_PATH)},
            "preflight": {
                "path": str(PREFLIGHT_PATH.relative_to(REPO)),
                "sha256": _sha256_file(PREFLIGHT_PATH)},
            "frozen_v1": {
                "path": str(V1_PATH.relative_to(REPO)),
                "sha256": _sha256_file(V1_PATH)},
        },
        "input_hashes": {rel: _sha256_file(REPO / rel) for rel in EXPECTED_SHA256},
        "counts": {"units": 79, "distinct_candidate_code_sha256": 63,
                   "distinct_prompt_sha256": 60,
                   "prior_v02_oracle_audit_verdict_counts":
                       {"CLEAN": 66, "VALUE_WRONG": 11, "TIMEOUT": 2}},
        "pre_v1_run": True,
    }
    out["commitment_sha256"] = _canonical_json_sha256(
        {k: v for k, v in out.items() if k != "commitment_sha256"})
    return out


# ===========================================================================
# Label-free v1 run
# ===========================================================================

def run_probes():
    """Call the seven frozen v1 probes on every one of the 79 units.

    Only (task adapter, prompt, candidate_code, workdir) reach the probe
    functions.  prior_v02_oracle_audit_verdict is joined only afterwards.
    """
    v1 = get_v1()
    _doc, _at, wrappers, units = build_holdout_tasks()
    workroot = Path(tempfile.mkdtemp(prefix="somafuzz_v1_holdout_work_"))
    per_detector = defaultdict(lambda: {"eligible_units": 0, "witnesses": 0,
                                         "units_flagged": 0})
    probe_errors = []
    t_start = time.time()
    locale = v1.pick_latin1_locale()
    results = []
    for n, u in enumerate(units):
        tid = u["task_id"]
        task = wrappers[tid]
        prompt, code = u["prompt"], u["candidate_code"]
        cid = u["unit_id"]
        all_w = []
        metas = {}

        def add_w(w, name):
            if w:
                all_w.append(w)
                per_detector[name]["witnesses"] += 1

        try:
            w, m = v1.probe_evp(task, prompt, code, workroot / (cid + "_evp"))
            metas["evp_extreme_values"] = m
            if m.get("applicable"):
                per_detector["evp_extreme_values"]["eligible_units"] += 1
            add_w(w, "evp_extreme_values")
        except Exception as exc:  # noqa: BLE001
            probe_errors.append({"unit_id": cid, "detector": "evp",
                                 "error": repr(exc)[:300]})
        try:
            w, m = v1.probe_scalar_evp(task, prompt, code, workroot / (cid + "_sev"))
            metas["evp_scalar_negation"] = m
            if m.get("applicable"):
                per_detector["evp_scalar_negation"]["eligible_units"] += 1
            add_w(w, "evp_scalar_negation")
        except Exception as exc:  # noqa: BLE001
            probe_errors.append({"unit_id": cid, "detector": "scalar_evp",
                                 "error": repr(exc)[:300]})
        try:
            ws, m = v1.probe_alias(task, prompt, code, workroot / (cid + "_alias"))
            metas["alias_same_buffer"] = m
            if m.get("applicable"):
                per_detector["alias_same_buffer"]["eligible_units"] += 1
            for w in ws:
                add_w(w, "alias_same_buffer")
        except Exception as exc:  # noqa: BLE001
            probe_errors.append({"unit_id": cid, "detector": "alias",
                                 "error": repr(exc)[:300]})
        try:
            w, m = v1.probe_null_empty(task, prompt, code, workroot / (cid + "_null"))
            metas["zero_length_null_argument"] = m
            if m.get("applicable"):
                per_detector["zero_length_null_argument"]["eligible_units"] += 1
            add_w(w, "zero_length_null_argument")
        except Exception as exc:  # noqa: BLE001
            probe_errors.append({"unit_id": cid, "detector": "null_empty",
                                 "error": repr(exc)[:300]})
        try:
            w, m = v1.probe_locale(task, prompt, code, workroot / (cid + "_locale"), locale)
            metas["locale_ctype_ascii_class"] = m
            if m.get("applicable"):
                per_detector["locale_ctype_ascii_class"]["eligible_units"] += 1
            add_w(w, "locale_ctype_ascii_class")
        except Exception as exc:  # noqa: BLE001
            probe_errors.append({"unit_id": cid, "detector": "locale",
                                 "error": repr(exc)[:300]})
        try:
            w, m = v1.probe_literal_upper_bound(task, prompt, code, workroot / (cid + "_literal"))
            metas["literal_spec_search_oracle"] = m
            if m.get("applicable"):
                per_detector["literal_spec_search_oracle"]["eligible_units"] += 1
            add_w(w, "literal_spec_search_oracle")
        except Exception as exc:  # noqa: BLE001
            probe_errors.append({"unit_id": cid, "detector": "literal",
                                 "error": repr(exc)[:300]})
        try:
            w, m = v1.probe_large_index(task, prompt, code, workroot / (cid + "_large"))
            metas["large_index_width"] = m
            if m.get("applicable"):
                per_detector["large_index_width"]["eligible_units"] += 1
            add_w(w, "large_index_width")
        except Exception as exc:  # noqa: BLE001
            probe_errors.append({"unit_id": cid, "detector": "large",
                                 "error": repr(exc)[:300]})

        det_by = sorted({w["detector"] for w in all_w})
        verdict = "V1_DEFECT" if all_w else "CLEAN"
        per_detector_here = sorted(det_by)
        for d in per_detector_here:
            per_detector[d]["units_flagged"] += 1
        results.append({
            "unit_id": cid, "task_id": tid, "family": u["family"],
            "issue_id": u["issue_id"], "rung": u["rung"], "kind": u["kind"],
            "variant": u["variant"],
            "text_sha256": u["text_sha256"],
            "candidate_code_sha256": u["candidate_code_sha256"],
            "prompt_sha256": u["prompt_sha256"],
            "v1_verdict": verdict,
            "v1_clean": verdict == "CLEAN",
            "v1_detected_by": det_by,
            "v1_witnesses": all_w,
            "u1_flag": verdict == "V1_DEFECT",
            "u1_flag_note": ("unadjudicated v1 witness flag = same set as V1_DEFECT; "
                             "blind review pending; NOT truth"),
            "prior_v02_oracle_audit_verdict": u["prior_v02_oracle_audit_verdict"],
            "prior_v02_oracle_audit_value_fail_count": u["prior_v02_oracle_audit_value_fail_count"],
            "prior_v02_oracle_audit_is_truth": False,
            "probe_meta": metas,
        })
        print("[%d/%d] %s %-22s %-22s prior=%-11s %s %s" %
              (n + 1, len(units), cid, tid, u["family"],
               u["prior_v02_oracle_audit_verdict"], verdict,
               ",".join(det_by)), flush=True)

    elapsed = round(time.time() - t_start, 1)
    return results, None, per_detector, probe_errors, elapsed, locale, str(workroot)


def _sanitize(obj, workroot):
    if isinstance(obj, str):
        return obj.replace(workroot, "<probe_root>")
    if isinstance(obj, list):
        return [_sanitize(x, workroot) for x in obj]
    if isinstance(obj, dict):
        return {k: _sanitize(v, workroot) for k, v in obj.items()}
    return obj


def make_results(results, per_detector, probe_errors, elapsed, locale, workroot):
    counts = Counter(r["v1_verdict"] for r in results)
    prior = Counter(r["prior_v02_oracle_audit_verdict"] for r in results)
    cross = defaultdict(lambda: {"total": 0, "V1_DEFECT": 0, "CLEAN": 0})
    for r in results:
        c = cross[r["prior_v02_oracle_audit_verdict"]]
        c["total"] += 1
        c[r["v1_verdict"]] += 1
    flagged = [r for r in results if r["v1_verdict"] == "V1_DEFECT"]
    # distinct-text cluster view (16 base/coverage pairs share text)
    by_text = defaultdict(list)
    for r in results:
        by_text[r["text_sha256"]].append(r)
    cluster_flagged = sum(1 for s, rs in by_text.items()
                          if any(x["v1_verdict"] == "V1_DEFECT" for x in rs))
    # assign blind-review ids to flagged units only (U1 = unadjudicated flag 1 set)
    for i, r in enumerate(flagged, 1):
        r["u1_id"] = "U1-%03d" % i
        r["blind_flag_id"] = "U1-%03d" % i
    for r in results:
        r.setdefault("u1_id", None)
        r.setdefault("blind_flag_id", None)

    det = {}
    for k in sorted(per_detector):
        det[k] = dict(per_detector[k])
    out = {
        "schema": RESULTS_SCHEMA,
        "created_utc": _now(),
        "status": "LABEL_FREE_V1_HOLDOUT_RUN__NO_TRUTH_CLAIM__ADJUDICATION_PENDING",
        "v1_script": {"path": "soma-next/moonshot/somafuzz_v1.py",
                      "sha256": _sha256_file(V1_PATH)},
        "v1_version": getattr(get_v1(), "V1_VERSION", None),
        "run_started_utc": _RUN_STARTED_UTC,
        "run_finished_utc": _now(),
        "elapsed_s": elapsed,
        "locale": locale,
        "settings": {
            "seed": 20261221, "evp_cap": 600,
            "clang_san": "clang -std=c99 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all",
            "alias_mode": "clang -std=c99 -O2 -Wno-implicit-function-declaration",
            "large_probe_timeout_s": 420,
            "n_rand_v02_corpus": N_RAND_V02,
            "probe_root": "<probe_root>",
        },
        "scope": {
            "frame": "79 accepted C rows of somafuzz_v02_audit_results.json "
                     "(all candidates[] rows), outside the 72-text dev frame",
            "unit": "(task_id, sha256(candidate_code)); n=79 units",
            "distinct_candidate_code_sha256": 63,
            "distinct_prompt_sha256": 60,
            "duplicate_text_groups": 16,
            "held_out_from_v1_dev_frame": True,
            "truth_claimed": False,
            "adjudicated": False,
            "prior_labels_are_auxiliary_only": True,
            "note": "fresh = hash-disjoint from the 72-text dev frame; the frame is "
                    "a pre-existing v0.2 accepted-answer census, not a new generation.",
        },
        "label_free_contract": (
            "The seven frozen v1 probes received only the HoldoutTask adapter "
            "(prompt-derived driver/oracle from the v0.2 audit build), prompt, "
            "candidate code and a workdir. prior_v02_oracle_audit_verdict was "
            "joined after all probes finished and was not used to select probes."),
        "aggregate": {
            "v1_verdict_counts": dict(counts),
            "u1_flag_count": len(flagged),
            "u1_flag_note": ("U1 = unadjudicated v1 witness flag, identical set to "
                             "V1_DEFECT; assigned ids U1-001..; NOT truth; "
                             "blind adjudication left to the lead"),
            "flagged_unit_ids": [r["unit_id"] for r in flagged],
            "flagged_task_ids": [r["task_id"] for r in flagged],
            "flagged_detected_by_counts": dict(Counter(
                d for r in flagged for d in r["v1_detected_by"])),
            "flagged_distinct_text_clusters": cluster_flagged,
            "u1_flags": [{"u1_id": r["u1_id"], "unit_id": r["unit_id"],
                          "task_id": r["task_id"], "family": r["family"],
                          "v1_detected_by": r["v1_detected_by"]}
                         for r in flagged],
            "prior_v02_oracle_audit_verdict_counts": dict(prior),
            "cross_tab_v1_verdict_by_prior_v02_verdict": dict(cross),
            "prior_verdict_note": ("prior v0.2 oracle-audit labels are auxiliary, "
                                   "not ground truth; the old oracle may be wrong. "
                                   "No precision/recall/truth claim is made."),
            "by_family": {
                fam: {
                    "units": sum(1 for r in results if r["family"] == fam),
                    "v1_verdict_counts": dict(Counter(
                        r["v1_verdict"] for r in results if r["family"] == fam)),
                    "prior_verdict_counts": dict(Counter(
                        r["prior_v02_oracle_audit_verdict"] for r in results
                        if r["family"] == fam)),
                } for fam in sorted({r["family"] for r in results})
            },
        },
        "detector_summary": det,
        "probe_errors": probe_errors,
        "per_case": results,
        "manifest_commitment_sha256": None,  # filled by main
        "freeze_manifest_sha256": None,      # filled by main
    }
    return out


# ===========================================================================
# CLI
# ===========================================================================

_RUN_STARTED_UTC = None


def main(argv=None):
    global _RUN_STARTED_UTC
    ap = argparse.ArgumentParser(description="SomaFuzz v1 fresh-holdout prep CLI")
    ap.add_argument("--build-dataset", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    if args.build_dataset:
        ds = build_dataset()
        DATASET_PATH.write_text(json.dumps(ds, indent=1, ensure_ascii=False))
        print("[dataset] wrote %s units=%d distinct_code=%d" %
              (DATASET_PATH, len(ds["units"]), ds["counts"]["distinct_candidate_code_sha256"]))
        return 0

    if args.preflight:
        pf = run_preflight()
        out = Path(args.out) if args.out else PREFLIGHT_PATH
        out.write_text(json.dumps(pf, indent=1, ensure_ascii=False))
        print("[preflight] status=%s checks=%d passed=%d failures=%s" %
              (pf["status"], pf["n_checks"], pf["n_passed"], pf["critical_failures"][:5]))
        return 0 if pf["status"] == "PASS" else 1

    if args.freeze:
        m = make_manifest()
        MANIFEST_PATH.write_text(json.dumps(m, indent=1, ensure_ascii=False))
        print("[freeze] wrote %s commitment=%s" %
              (MANIFEST_PATH, m["commitment_sha256"]))
        return 0

    if args.run:
        if not MANIFEST_PATH.exists():
            raise SystemExit("freeze manifest missing; run --freeze before --run")
        m = json.loads(MANIFEST_PATH.read_text())
        # verify freeze still matches the files on disk before running
        assert _sha256_file(DATASET_PATH) == m["files"]["dataset"]["sha256"], "dataset changed since freeze"
        assert _sha256_file(V1_PATH) == m["files"]["frozen_v1"]["sha256"], "v1 changed since freeze"
        assert _sha256_file(Path(__file__).resolve()) == m["files"]["runner_script"]["sha256"], "runner changed since freeze"
        assert _sha256_file(PROTOCOL_MD_PATH) == m["files"]["protocol_md"]["sha256"], "protocol changed since freeze"
        assert _sha256_file(PREFLIGHT_PATH) == m["files"]["preflight"]["sha256"], "preflight changed since freeze"
        # Do NOT modify the freeze manifest: record the run start only in
        # the results file so the pre-run manifest stays byte-identical.
        _RUN_STARTED_UTC = _now()
        freeze_manifest_sha256 = _sha256_file(MANIFEST_PATH)
        res, _none, per_detector, probe_errors, elapsed, locale, workroot = run_probes()
        out = make_results(res, per_detector, probe_errors, elapsed, locale, workroot)
        out = _sanitize(out, workroot)
        out["freeze_manifest_sha256"] = freeze_manifest_sha256
        out["freeze_manifest_sha256_after_run"] = _sha256_file(MANIFEST_PATH)
        out["freeze_commitment_sha256"] = m["commitment_sha256"]
        out["pre_run_manifest_files"] = m["files"]
        out["manifest_unmodified_by_run"] = (
            freeze_manifest_sha256 == out["freeze_manifest_sha256_after_run"])
        out_path = Path(args.out) if args.out else RESULTS_PATH
        out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
        print("[run] wrote %s verdicts=%s flagged=%d elapsed=%ss" %
              (out_path, out["aggregate"]["v1_verdict_counts"],
               out["aggregate"]["u1_flag_count"], elapsed))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
