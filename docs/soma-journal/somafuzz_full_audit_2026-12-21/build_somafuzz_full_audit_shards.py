#!/usr/bin/env python3
"""Deterministic builder for the SomaFuzz full-frame post-kill audit.

New files only. Reads the frozen gate re-score and the accepted-text source,
verifies every input sha256, and writes:

  shards/shard_01.json ... shards/shard_08.json   blind reviewer shards
  shard_index.json                                 shard ids, files, sha256
  private/truth_map.json                           PRIVATE case -> label map
  private/manifest.json                            PRIVATE counts, hashes, trace
  SHA256SUMS.txt                                   hashes of the deliverables

There is no sampling step: all 72 gate-rescored accepted texts are included.
Seed 20261225 is used only for deterministic shard assignment, case ordering
and opaque case ids.  The 16 x 9 = 144 reviewer slots are NOT run here.

Run from anywhere:

  python3 docs/soma-journal/somafuzz_full_audit_2026-12-21/build_somafuzz_full_audit_shards.py

The script is deterministic: re-running it reproduces the shards, truth map,
manifest and SHA256SUMS byte-for-byte while the inputs are unchanged.
"""

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True  # do not touch existing __pycache__ files

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "soma-next" / "moonshot"))
import experiment_somafuzz_v0 as V0  # noqa: E402

SEED = 20261225
FROZEN_UTC = "2026-12-21T10:50:00Z"

SCHEMA_SHARD = "soma.somafuzz.full_audit.shard/1"
SCHEMA_INDEX = "soma.somafuzz.full_audit.shard_index/1"
SCHEMA_TRUTH = "soma.somafuzz.full_audit.truth_map/1"
SCHEMA_MANIFEST = "soma.somafuzz.full_audit.manifest/1"

N_SHARDS = 8
CASES_PER_SHARD = 9
N_CASES = 72

FRAME_PATH = ROOT / "soma-next/moonshot/somafuzz_gate_v0_rescore.json"
GATE_MODULE_PATH = ROOT / "soma-next/moonshot/somafuzz_gate_v0.py"
V0_RESULTS_PATH = ROOT / "soma-next/moonshot/somafuzz_v0_results.json"
FULL_PATH = ROOT / "soma-next/moonshot/n1_01_somacross_full448_results.json"
EXP_V0_PATH = ROOT / "soma-next/moonshot/experiment_somafuzz_v0.py"
V02_PATH = ROOT / "soma-next/moonshot/somafuzz_v02_audit_results.json"
APPENDIX_PATH = ROOT / "docs/soma-journal/NEXT_MOONSHOTS_POST_KILLS_APPENDIX_2026-12-21.md"
PRIOR_PROTOCOL_PATH = ROOT / "docs/soma-journal/OPPOSITION_SOMAFUZZ_AUDIT_PROTOCOL_2026-12-21.md"
PRIOR_RESULT_PATH = ROOT / "docs/soma-journal/OPPOSITION_SOMAFUZZ_AUDIT_RESULT_2026-12-21.md"

PROTOCOL_PATH = ROOT / "docs/soma-journal/SOMAFUZZ_FULL_AUDIT_PROTOCOL_2026-12-21.md"
RECURRENCE_NOTE_PATH = (
    ROOT / "docs/soma-journal/SOMAFUZZ_FULL_AUDIT_FALSE_CLEAN_RECURRENCE_NOTE_2026-12-21.md"
)
INSTRUCTIONS_PATH = HERE / "REVIEWER_INSTRUCTIONS_2026-12-21.md"
BUILDER_PATH = Path(__file__).resolve()
SHARDS_DIR = HERE / "shards"
INDEX_PATH = HERE / "shard_index.json"
TRUTH_PATH = HERE / "private" / "truth_map.json"
MANIFEST_PATH = HERE / "private" / "manifest.json"
RECURRENCE_SCAN_PATH = HERE / "private" / "recurrence_scan_2026-12-21.json"
SUMS_PATH = HERE / "SHA256SUMS.txt"

# sha256 of every frozen input this builder was written against (checked below)
SRC_SHA = {
    FRAME_PATH: "951b668af4727fead28147e3d57cbc8f50f0679c3f48ef0cd7756151f8b8db3b",
    GATE_MODULE_PATH: "4d6f89ccff4a8ed617ad2569eeba29dfe26dbc43a792859e8342f8c4d13962e1",
    V0_RESULTS_PATH: "a79b15b051e00dbcd56c917797d8b8cd5da83b063062e2bbff2f5df43351c983",
    FULL_PATH: "e07fd96c3ce44fd36f236326d09f1f8cb38c413c69f2b7ec22070557cf84b164",
    EXP_V0_PATH: "eedc364fcf731deb0b4ac6955e54e451878f401f9c67b180ef980917a513e1ab",
    V02_PATH: "5ce5b42d9cc696127c73876cf7705dc7f3047b5da8a1a0e4a32d140e50a91864",
    APPENDIX_PATH: "1c6cd9ee4f45f9a89a266afc788bcb986e3bc6c19de985eb760d2838d1880553",
    PRIOR_PROTOCOL_PATH: "b269fce35351b0d0b69733282623188502fa1fdcac03ade7beda5e95d0fa1b79",
    PRIOR_RESULT_PATH: "301b1eb602684fc9883dca51c408f9a61db24ea639bae3fbe0f7885ea685073d",
}

# Prior-audit facts recorded in the PRIVATE truth map only.  These are the two
# confirmed false CLEANs from the Opposition sample (A03 and A10), plus the
# second accepted text for task 356 which shows the same ctype pattern.
PRIOR_CONFIRMED = {
    "16cf48e5ff4b774317a8614415b2f480dfcce302eb72a3749390d4664c684b2c": "A03: prior confirmed false CLEAN (task 356)",
    "62ae57688f1ebb887acd43a3a490c57d54b7fe92a4737f4553ae84b036494a23": "A10: prior confirmed false CLEAN (task 196)",
    "3b96a903e5b268194b799eaf1851457d67f838a84e1cfd37bbf2705973ed47de": "same-task-356 text with the same ctype pattern as A03; not the sampled text",
}


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_text(s):
    return sha_bytes(s.encode("utf-8"))


def sha_file(p):
    return sha_bytes(Path(p).read_bytes())


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def rng(stage):
    return random.Random("somafuzz-full-audit|%d|%s" % (SEED, stage))


def main():
    for p, want in SRC_SHA.items():
        got = sha_file(p)
        assert got == want, "source sha256 changed: %s %s != %s" % (p, got, want)

    gate_doc = json.loads(FRAME_PATH.read_text())
    rows = gate_doc["candidates"]
    v0_doc = json.loads(V0_RESULTS_PATH.read_text())
    full_doc = json.loads(FULL_PATH.read_text())
    v02_doc = json.loads(V02_PATH.read_text())  # context only, not sampled
    del v02_doc

    assert len(rows) == N_CASES
    assert Counter(r["verdict"] for r in rows) == {"CLEAN": 54, "ORACLE_FAIL": 18}
    assert Counter(r["oracle_verdict"] for r in rows) == {
        "CLEAN": 54,
        "VALUE_WRONG": 12,
        "SANITIZER_ONLY": 3,
        "TIMEOUT": 2,
        "CRASH_OR_INCOMPLETE": 1,
    }
    frame_tids = {int(r["task_id"]) for r in rows}
    assert len(frame_tids) == 60
    assert len({r["family"] for r in rows}) == 15
    multi = Counter(int(r["task_id"]) for r in rows)
    assert sorted(t for t, n in multi.items() if n == 2) == [
        267, 300, 318, 321, 353, 355, 356, 386, 389, 406, 421, 437
    ]
    assert sorted(multi.values()) == [1] * 48 + [2] * 12

    # The 63 oracle-covered benchmark task ids versus the 60 task ids in the
    # gate-rescored frame.  The three missing ids have no accepted C text at
    # all in n1_01_somacross_full448_results.json (V0.extract_accepted).
    scope_ids = {int(x) for x in gate_doc["scope"]["oracle_task_ids"]}
    assert len(scope_ids) == 63
    assert frame_tids < scope_ids
    accepted = V0.extract_accepted(full_doc["records"])
    accepted_oracle = [a for a in accepted if int(a["task_id"]) in scope_ids]
    assert len(accepted) == 445 and len({int(a["task_id"]) for a in accepted}) == 427
    assert len(accepted_oracle) == 72 and len({int(a["task_id"]) for a in accepted_oracle}) == 60
    missing_oracle = sorted(scope_ids - {int(a["task_id"]) for a in accepted_oracle})
    assert missing_oracle == [243, 309, 312]
    assert sorted(t for t, n in Counter(int(a["task_id"]) for a in accepted_oracle).items()
                  if n == 2) == sorted(t for t, n in multi.items() if n == 2)

    v0_by_key = {(int(r["task_id"]), r["text_sha256"]): r for r in v0_doc["candidates"]}
    assert len(v0_by_key) == 72
    acc_by_key = {}
    for a in accepted_oracle:
        k = (int(a["task_id"]), sha_text(a["text"]))
        assert k not in acc_by_key, "duplicate accepted text key %r" % (k,)
        acc_by_key[k] = a
    assert len(acc_by_key) == 72

    specs = V0.load_prompt_specs()
    for r in rows:
        k = (int(r["task_id"]), r["text_sha256"])
        assert k in acc_by_key, "cannot recover accepted text for %r" % (k,)
        text = acc_by_key[k]["text"]
        assert sha_text(text) == r["text_sha256"]
        r["_text"] = text
        r["_code"] = V0.candidate_code(text)
        r["_prompt"] = specs[int(r["task_id"])]["prompt"]
        assert sha_text(r["_prompt"]) == v0_by_key[k]["prompt_sha256"]
        assert len(r["_prompt"].strip()) > 0 and len(r["_code"].strip()) > 0

    # ------------------------------------------------------------------
    # SHARDING: a full census, no sampling; seed only allocates and blinds
    # ------------------------------------------------------------------
    by_label = {l: [r for r in rows if r["verdict"] == l]
                for l in ("CLEAN", "ORACLE_FAIL")}

    # 6 shards get 7 CLEAN + 2 ORACLE_FAIL; the other 2 get 6 CLEAN + 3 ORACLE_FAIL.
    extra_of_shards = sorted(rng("extra-of-shards").sample(range(N_SHARDS), 2))
    of_quota = [2 + (1 if s in extra_of_shards else 0) for s in range(N_SHARDS)]
    clean_quota = [CASES_PER_SHARD - q for q in of_quota]
    assert sum(of_quota) == 18 and sum(clean_quota) == 54

    def initial_shards(label, quota, rr):
        pool = list(by_label[label])
        rr.shuffle(pool)
        shards = [[] for _ in range(N_SHARDS)]
        for r in pool:
            tid = int(r["task_id"])
            cand = [s for s in range(N_SHARDS)
                    if len(shards[s]) < quota[s]
                    and all(int(x["task_id"]) != tid for x in shards[s])]
            assert cand, "no legal shard for %s task %d" % (label, tid)
            cand.sort(key=lambda s: (len(shards[s]),
                                     len({x["family"] for x in shards[s]}),
                                     rr.random()))
            shards[cand[0]].append(r)
        return shards

    clean_state = initial_shards("CLEAN", clean_quota, rng("assign:CLEAN"))
    of_state = initial_shards("ORACLE_FAIL", of_quota, rng("assign:ORACLE_FAIL"))
    state = [clean_state[s] + of_state[s] for s in range(N_SHARDS)]

    def family_pair_cost(st):
        c = 0
        for sh in st:
            fc = Counter(x["family"] for x in sh)
            c += sum(v * (v - 1) // 2 for v in fc.values())
        return c

    def valid_swap(st, a, b, ia, ib):
        ra, rb = st[a][ia], st[b][ib]
        if ra["verdict"] != rb["verdict"]:
            return False
        if ra["family"] == rb["family"]:
            return False
        for s, rem, add in ((a, ra, rb), (b, rb, ra)):
            tids = {int(x["task_id"]) for x in st[s]} - {int(rem["task_id"])}
            if int(add["task_id"]) in tids:
                return False
        return True

    # Seeded hill-climb over same-label swaps: keep label quotas and the
    # no-duplicate-task rule, reduce repeated-family pairs. Fixed iterations
    # keep the result deterministic and reproducible from the seed.
    balance_rng = rng("balance-search")
    initial_cost = family_pair_cost(state)
    cur_cost = initial_cost
    for _ in range(200000):
        a = balance_rng.randrange(N_SHARDS)
        b = balance_rng.randrange(N_SHARDS)
        if a == b:
            continue
        ia = balance_rng.randrange(len(state[a]))
        ib = balance_rng.randrange(len(state[b]))
        if not valid_swap(state, a, b, ia, ib):
            continue
        state[a][ia], state[b][ib] = state[b][ib], state[a][ia]
        nc = family_pair_cost(state)
        if nc < cur_cost:
            cur_cost = nc
        elif nc == cur_cost and balance_rng.random() < 0.5:
            pass
        else:
            state[a][ia], state[b][ib] = state[b][ib], state[a][ia]
    final_cost = cur_cost

    # seeded presentation order and globally-unique opaque case ids
    for s in range(N_SHARDS):
        rng("case-order:SH%02d" % (s + 1)).shuffle(state[s])

    case_rng = rng("case-ids")
    used_ids = set()
    units = []
    for s in range(N_SHARDS):
        sid = "SH%02d" % (s + 1)
        for r in state[s]:
            while True:
                cid = "SFA-%08x" % case_rng.getrandbits(32)
                if cid not in used_ids:
                    break
            used_ids.add(cid)
            units.append({"case_id": cid, "shard_id": sid, "row": r})
    assert len(units) == N_CASES and len({u["case_id"] for u in units}) == N_CASES

    truth_order = list(range(N_CASES))
    rng("truth-id-order").shuffle(truth_order)
    for pos, idx in enumerate(truth_order):
        units[idx]["truth_id"] = "FT%03d" % (pos + 1)
    units.sort(key=lambda u: u["truth_id"])

    by_shard = {("SH%02d" % (s + 1)): [] for s in range(N_SHARDS)}
    for u in units:
        by_shard[u["shard_id"]].append(u)
    # restore the seeded presentation order within each shard (units was sorted
    # by truth_id only for reporting)
    for sid in by_shard:
        by_shard[sid].sort(key=lambda u: u["case_id"])
    # case_id hash order is not the presentation order; rebuild presentation
    # order from the state by matching the opaque ids.
    # (The file's case order must be exactly the seeded shuffle order.)
    presentation = {}
    for s in range(N_SHARDS):
        sid = "SH%02d" % (s + 1)
        row_to_cid = {id(u["row"]): u["case_id"] for u in units if u["shard_id"] == sid}
        presentation[sid] = [row_to_cid[id(r)] for r in state[s]]

    # ------------------------------------------------------------------
    # blind shards (only allow-listed fields)
    # ------------------------------------------------------------------
    SHARDS_DIR.mkdir(parents=True, exist_ok=True)
    shard_docs = {}
    for s in range(N_SHARDS):
        sid = "SH%02d" % (s + 1)
        u_by_cid = {u["case_id"]: u for u in by_shard[sid]}
        cases = []
        for cid in presentation[sid]:
            u = u_by_cid[cid]
            cases.append({
                "case_id": cid,
                "prompt": u["row"]["_prompt"],
                "candidate_code": u["row"]["_code"],
            })
        doc = {
            "schema": SCHEMA_SHARD,
            "shard_id": sid,
            "n_cases": CASES_PER_SHARD,
            "note": (
                "Blind review shard: nine anonymous cases. Each case is one C99 "
                "task prompt and one candidate implementation. Judge only from "
                "the prompt and candidate code; follow "
                "REVIEWER_INSTRUCTIONS_2026-12-21.md. Do not read other files."
            ),
            "cases": cases,
        }
        shard_docs[sid] = doc
        (SHARDS_DIR / ("shard_%02d.json" % (s + 1))).write_text(
            json.dumps(doc, indent=2, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    # leak checks on the reviewer-facing shards
    # ------------------------------------------------------------------
    all_families = sorted({r["family"] for r in rows})
    forbidden = [
        "ORACLE_FAIL", "CLEAN", "VALUE_WRONG", "SANITIZER_ONLY", "TIMEOUT",
        "CRASH_OR_INCOMPLETE", "oracle_verdict", "gate_label", "text_sha256",
        "original_task_id", "task_id", "family", "TRUTH", "oracle", "gate",
    ] + all_families
    leak_hits = []
    for sid, doc in shard_docs.items():
        assert set(doc) == {"schema", "shard_id", "n_cases", "note", "cases"}
        assert doc["shard_id"] == sid and doc["n_cases"] == CASES_PER_SHARD
        s = json.dumps(doc, ensure_ascii=False)
        for tok in forbidden:
            if tok in s:
                leak_hits.append((sid, tok))
        for c in doc["cases"]:
            assert set(c) == {"case_id", "prompt", "candidate_code"}
            assert c["case_id"].startswith("SFA-")
        assert [c["case_id"] for c in doc["cases"]] == presentation[sid]
    assert not leak_hits, leak_hits

    all_cases = [c for doc in shard_docs.values() for c in doc["cases"]]
    assert len(all_cases) == N_CASES
    assert len({c["case_id"] for c in all_cases}) == N_CASES
    assert Counter((c["prompt"], c["candidate_code"]) for c in all_cases) == Counter(
        (r["_prompt"], r["_code"]) for r in rows)
    # every shard has 9 distinct task ids, 9 distinct case ids, and the
    # pre-registered label quota (private check; labels never enter shard JSON)
    shard_meta = []
    for s in range(N_SHARDS):
        sid = "SH%02d" % (s + 1)
        us = by_shard[sid]
        assert len(us) == CASES_PER_SHARD
        assert len({int(u["row"]["task_id"]) for u in us}) == CASES_PER_SHARD
        lc = Counter(u["row"]["verdict"] for u in us)
        oc = Counter(u["row"]["oracle_verdict"] for u in us)
        fc = Counter(u["row"]["family"] for u in us)
        assert lc == {"CLEAN": clean_quota[s], "ORACLE_FAIL": of_quota[s]}
        assert len(fc) >= 5
        shard_meta.append({
            "shard_id": sid,
            "file": "shards/shard_%02d.json" % (s + 1),
            "sha256": sha_file(SHARDS_DIR / ("shard_%02d.json" % (s + 1))),
            "n_cases": len(us),
            "n_distinct_task_ids": len({int(u["row"]["task_id"]) for u in us}),
            "n_distinct_families": len(fc),
            "gate_label_counts": dict(sorted(lc.items())),
            "oracle_verdict_counts": dict(sorted(oc.items())),
            "family_counts": dict(sorted(fc.items())),
        })

    index_doc = {
        "schema": SCHEMA_INDEX,
        "created_utc": FROZEN_UTC,
        "seed": SEED,
        "n_shards": N_SHARDS,
        "n_cases_total": N_CASES,
        "note": (
            "Index of the eight blind shards. It contains case ids and hashes "
            "only, no gate label, family or task metadata. A reviewer reads only "
            "the assigned shard and REVIEWER_INSTRUCTIONS_2026-12-21.md."
        ),
        "shards": [
            {"shard_id": m["shard_id"], "file": m["file"], "sha256": m["sha256"],
             "n_cases": m["n_cases"],
             "case_ids": [u["case_id"] for u in sorted(by_shard[m["shard_id"]],
                                                       key=lambda u: u["case_id"])]}
            for m in shard_meta
        ],
    }
    INDEX_PATH.write_text(json.dumps(index_doc, indent=2, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    # private truth map
    # ------------------------------------------------------------------
    truth_cases = []
    for u in units:
        r = u["row"]
        k = (int(r["task_id"]), r["text_sha256"])
        v0r = v0_by_key[k]
        truth_cases.append({
            "truth_id": u["truth_id"],
            "case_id": u["case_id"],
            "shard_id": u["shard_id"],
            "original_task_id": int(r["task_id"]),
            "family": r["family"],
            "name": r["name"],
            "origin": r["origin"],
            "source": r["source"],
            "text_sha256": r["text_sha256"],
            "candidate_code_sha256": sha_text(r["_code"]),
            "prompt_sha256": sha_text(r["_prompt"]),
            "n_cases": r["n_cases"],
            "gate_label": r["verdict"],
            "oracle_verdict": r["oracle_verdict"],
            "value_fail_count": r["value_fail_count"],
            "gate_clean": r["clean"],
            "gate_harness_ok": r["harness_ok"],
            "gate_oracle_clean": r["oracle_clean"],
            "saved_verdict": r["saved_verdict"],
            "saved_value_fail_count": r["saved_value_fail_count"],
            "prior_audit_note": PRIOR_CONFIRMED.get(r["text_sha256"]),
            "prompt": r["_prompt"],
            "candidate_code": r["_code"],
            "gate_failure_examples": v0r["value_failure_examples"][:5],
            "gate_sanitizer_hits": v0r["sanitizer_hits"],
            "gate_crashes": v0r["crashes"],
            "gate_timeouts": v0r["timeouts"],
        })
    truth_cases.sort(key=lambda c: c["truth_id"])

    frame_meta = {
        "path": "soma-next/moonshot/somafuzz_gate_v0_rescore.json",
        "sha256": sha_file(FRAME_PATH),
        "n_candidates": len(rows),
        "n_task_ids": len(frame_tids),
        "n_families": len(all_families),
        "verdict_counts": dict(sorted(Counter(r["verdict"] for r in rows).items())),
        "oracle_verdict_counts": dict(sorted(Counter(r["oracle_verdict"] for r in rows).items())),
        "by_family": {
            f: {
                "rows": sum(1 for r in rows if r["family"] == f),
                "CLEAN": sum(1 for r in rows if r["family"] == f and r["verdict"] == "CLEAN"),
                "ORACLE_FAIL": sum(1 for r in rows if r["family"] == f and r["verdict"] == "ORACLE_FAIL"),
            }
            for f in all_families
        },
        "oracle_covered_task_ids": len(scope_ids),
        "frame_task_ids": len(frame_tids),
        "missing_oracle_task_ids": missing_oracle,
        "task_id_text_multiplicity": {"1": 48, "2": 12},
        "texts_per_task_ids": sorted(t for t, n in multi.items() if n == 2),
        "note": (
            "The 72 gate-rescored accepted texts cover 60 of the 63 oracle-covered "
            "task ids. 243, 309 and 312 have zero accepted C texts in "
            "n1_01_somacross_full448_results.json, so they have no gate label. "
            "The other 445 accepted texts in the full-448 results (427 task ids) "
            "are outside the 63-task oracle frame and are not audited."
        ),
    }

    design_meta = {
        "sampling": "full census; no sampling",
        "unit": "one gate-rescored accepted candidate text, keyed by (original_task_id, text_sha256)",
        "n_units": N_CASES,
        "gate_label_counts": dict(sorted(Counter(r["verdict"] for r in rows).items())),
        "oracle_verdict_counts": dict(sorted(Counter(r["oracle_verdict"] for r in rows).items())),
        "n_distinct_task_ids": len(frame_tids),
        "n_distinct_families": len(all_families),
        "n_task_ids_with_two_texts": 12,
        "sharding_seed": SEED,
        "reviewer_slots_planned": 16,
        "reviewers_run": 0,
    }

    commitment_payload = {
        "seed": SEED,
        "frame_file_sha256": sha_file(FRAME_PATH),
        "n": N_CASES,
        "cases": [
            {"truth_id": c["truth_id"], "case_id": c["case_id"],
             "shard_id": c["shard_id"], "original_task_id": c["original_task_id"],
             "text_sha256": c["text_sha256"], "gate_label": c["gate_label"],
             "oracle_verdict": c["oracle_verdict"], "family": c["family"]}
            for c in truth_cases
        ],
    }
    commitment_sha = sha_text(canon(commitment_payload))

    truth_doc = {
        "schema": SCHEMA_TRUTH,
        "created_utc": FROZEN_UTC,
        "visibility": "PRIVATE - NEVER GIVE THIS FILE TO A REVIEWER",
        "contains": (
            "all 72 units: original_task_id, family/name, gate label, oracle verdict, "
            "gate witnesses, case ids and shard ids, full prompt and candidate_code"
        ),
        "seed": SEED,
        "frame": frame_meta,
        "design": design_meta,
        "sharding": {
            "method": (
                "seeded label-stratified allocation plus 200000-iteration seeded "
                "same-label swap hill-climb minimising duplicate-family pairs, "
                "preserving no-same-task-in-shard and the per-shard label quotas"
            ),
            "initial_family_pair_cost": initial_cost,
            "final_family_pair_cost": final_cost,
            "extra_oracle_fail_shards": extra_of_shards,
            "clean_quota": clean_quota,
            "oracle_fail_quota": of_quota,
            "per_shard": shard_meta,
        },
        "cases": truth_cases,
        "shard_maps": {
            sid: [
                {"case_id": u["case_id"], "truth_id": u["truth_id"],
                 "original_task_id": int(u["row"]["task_id"]),
                 "family": u["row"]["family"], "gate_label": u["row"]["verdict"],
                 "oracle_verdict": u["row"]["oracle_verdict"],
                 "text_sha256": u["row"]["text_sha256"]}
                for u in sorted(by_shard[sid], key=lambda u: u["case_id"])
            ]
            for sid in sorted(by_shard)
        },
        "commitment": {
            "description": "sha256 of canonical JSON (sort_keys, no spaces) over the 72 truth rows",
            "sha256": commitment_sha,
            "payload": commitment_payload,
        },
    }
    TRUTH_PATH.write_text(json.dumps(truth_doc, indent=2, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    # manifest (PRIVATE): counts, hashes, trace, leak checks
    # ------------------------------------------------------------------
    deliverable_paths = [
        ("protocol", PROTOCOL_PATH),
        ("recurrence_note", RECURRENCE_NOTE_PATH),
        ("reviewer_instructions", INSTRUCTIONS_PATH),
        ("builder", BUILDER_PATH),
        ("shard_index", INDEX_PATH),
        ("truth_map_PRIVATE", TRUTH_PATH),
        ("recurrence_scan_PRIVATE", RECURRENCE_SCAN_PATH),
    ] + [("shard_blind", SHARDS_DIR / ("shard_%02d.json" % (s + 1)))
         for s in range(N_SHARDS)]
    missing_files = [str(p) for _, p in deliverable_paths if not p.exists()]
    assert not missing_files, "missing deliverables: %s" % missing_files
    files = []
    for role, p in deliverable_paths:
        files.append({
            "role": role,
            "path_relative_to_repo_root": str(p.relative_to(ROOT)),
            "sha256": sha_file(p),
            "bytes": p.stat().st_size,
        })

    manifest = {
        "schema": SCHEMA_MANIFEST,
        "created_utc": FROZEN_UTC,
        "repo_root": str(ROOT),
        "seed": SEED,
        "source_files": [
            {"path_relative_to_repo_root": str(p.relative_to(ROOT)), "sha256": h}
            for p, h in SRC_SHA.items()
        ],
        "frame": frame_meta,
        "design": design_meta,
        "sharding": {
            "method": (
                "seeded label-stratified allocation plus 200000-iteration seeded "
                "same-label swap hill-climb minimising duplicate-family pairs, "
                "preserving no-same-task-in-shard and the per-shard label quotas"
            ),
            "seed": SEED,
            "initial_family_pair_cost": initial_cost,
            "final_family_pair_cost": final_cost,
            "extra_oracle_fail_shards": extra_of_shards,
            "clean_quota": clean_quota,
            "oracle_fail_quota": of_quota,
            "per_shard": shard_meta,
        },
        "commitment": truth_doc["commitment"],
        "leak_check": {
            "forbidden_tokens_scanned": forbidden,
            "hits": leak_hits,
            "case_keys_exact": ["case_id", "prompt", "candidate_code"],
            "shard_top_level_keys_exact": ["schema", "shard_id", "n_cases", "note", "cases"],
            "all_72_pairs_equal_source": True,
            "case_ids_globally_unique": True,
            "no_same_task_id_within_a_shard": True,
            "gate_labels_absent_from_shards": True,
        },
        "files": files,
        "notes": [
            "New files only; no existing file was modified.",
            "No reviewer has been run. Reviewer slots are planned, not executed.",
            "truth_map and manifest are PRIVATE; neither is part of any reviewer shard.",
            "This manifest does not contain its own sha256; see SHA256SUMS.txt.",
            "Unit = 72 gate-rescored accepted texts (60 task ids, 15 families); no sampling.",
            "The frame covers 60 of the 63 oracle-covered task ids; 243, 309, 312 have no accepted text and no gate label.",
        ],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    # SHA256SUMS: all deliverable files plus this manifest, root-relative.
    sum_paths = [p for _, p in deliverable_paths] + [MANIFEST_PATH]
    lines = []
    for p in sorted(sum_paths, key=lambda q: str(q.relative_to(ROOT))):
        lines.append("%s  %s" % (sha_file(p), p.relative_to(ROOT)))
    SUMS_PATH.write_text("\n".join(lines) + "\n")

    print("SomaFuzz full-frame audit shards built. No reviewers run.")
    print("frame: %d texts | %d task ids | %d families | %s | %s" % (
        N_CASES, len(frame_tids), len(all_families),
        dict(sorted(Counter(r["verdict"] for r in rows).items())),
        dict(sorted(Counter(r["oracle_verdict"] for r in rows).items()))))
    print("oracle-covered task ids 63; frame task ids 60; missing ids", missing_oracle)
    print()
    for m in shard_meta:
        print("%s  n=%d  CLEAN=%d  OF=%d  families=%d  %s" % (
            m["shard_id"], m["n_cases"], m["gate_label_counts"]["CLEAN"],
            m["gate_label_counts"]["ORACLE_FAIL"], m["n_distinct_families"],
            m["sha256"]))
    print()
    print("family pair cost: initial", initial_cost, "final", final_cost)
    print("extra ORACLE_FAIL quota at shard indexes", extra_of_shards)
    print("frame commitment sha256:", commitment_sha)
    print("manifest sha256:", sha_file(MANIFEST_PATH))
    print("SHA256SUMS sha256:", sha_file(SUMS_PATH))


if __name__ == "__main__":
    main()
