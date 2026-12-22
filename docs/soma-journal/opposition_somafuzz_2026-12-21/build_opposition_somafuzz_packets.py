#!/usr/bin/env python3
"""Deterministic builder for The Opposition's blind SomaFuzz-gate audit packets.

New files only. Reads the frozen gate re-score and the source results, draws the
pre-registered 16-case sample (seed 20261224), and writes:

  opposition_somafuzz_packet_A.json   blind (reviewer-facing)
  opposition_somafuzz_packet_B.json   blind (reviewer-facing)
  opposition_somafuzz_truth_map.json  PRIVATE (never given to reviewers)
  opposition_somafuzz_manifest.json   counts, hashes, selection trace, leak checks

Run from anywhere:

  python3 docs/soma-journal/opposition_somafuzz_2026-12-21/build_opposition_somafuzz_packets.py

The script is deterministic: re-running it reproduces the same packets, truth
map and manifest byte-for-byte while the source files and protocol are unchanged.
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

SEED = 20261224
DATE = "2026-12-21"
# Fixed so that re-running the builder is byte-for-byte deterministic.
FROZEN_UTC = "2026-12-21T10:37:00Z"
SCHEMA_PACKET = "soma.opposition.somafuzz_blind_packet/1"
SCHEMA_TRUTH = "soma.opposition.somafuzz_truth_map/1"
SCHEMA_MANIFEST = "soma.opposition.somafuzz_manifest/1"

CORE = ["bit_c99", "vec_c99", "sort_c99", "matrix_c99", "math_int_c99"]
NON_VW_SUBTYPES = ("SANITIZER_ONLY", "CRASH_OR_INCOMPLETE")

GATE_PATH = ROOT / "soma-next/moonshot/somafuzz_gate_v0_rescore.json"
V0_PATH = ROOT / "soma-next/moonshot/somafuzz_v0_results.json"
FULL_PATH = ROOT / "soma-next/moonshot/n1_01_somacross_full448_results.json"
V02_PATH = ROOT / "soma-next/moonshot/somafuzz_v02_audit_results.json"
GATE_MODULE_PATH = ROOT / "soma-next/moonshot/somafuzz_gate_v0.py"
EXP_V0_PATH = ROOT / "soma-next/moonshot/experiment_somafuzz_v0.py"
APPENDIX_PATH = ROOT / "docs/soma-journal/NEXT_MOONSHOTS_POST_KILLS_APPENDIX_2026-12-21.md"

# sha256 of the frozen inputs this builder was written against (checked below)
SRC_SHA = {
    GATE_PATH: "951b668af4727fead28147e3d57cbc8f50f0679c3f48ef0cd7756151f8b8db3b",
    V0_PATH: "a79b15b051e00dbcd56c917797d8b8cd5da83b063062e2bbff2f5df43351c983",
    FULL_PATH: "e07fd96c3ce44fd36f236326d09f1f8cb38c413c69f2b7ec22070557cf84b164",
    V02_PATH: "5ce5b42d9cc696127c73876cf7705dc7f3047b5da8a1a0e4a32d140e50a91864",
    GATE_MODULE_PATH: "4d6f89ccff4a8ed617ad2569eeba29dfe26dbc43a792859e8342f8c4d13962e1",
    EXP_V0_PATH: "eedc364fcf731deb0b4ac6955e54e451878f401f9c67b180ef980917a513e1ab",
    APPENDIX_PATH: "1c6cd9ee4f45f9a89a266afc788bcb986e3bc6c19de985eb760d2838d1880553",
}

PACKET_A = HERE / "opposition_somafuzz_packet_A.json"
PACKET_B = HERE / "opposition_somafuzz_packet_B.json"
TRUTH = HERE / "opposition_somafuzz_truth_map.json"
MANIFEST = HERE / "opposition_somafuzz_manifest.json"
PROTOCOL = ROOT / "docs/soma-journal/OPPOSITION_SOMAFUZZ_AUDIT_PROTOCOL_2026-12-21.md"
INSTRUCTIONS = HERE / "REVIEWER_INSTRUCTIONS_2026-12-21.md"
BUILDER = Path(__file__).resolve()


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_text(s):
    return sha_bytes(s.encode("utf-8"))


def sha_file(p):
    return sha_bytes(Path(p).read_bytes())


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def rng(stage):
    return random.Random("opposition-somafuzz|%d|%s" % (SEED, stage))


def rowkey(r):
    return (int(r["task_id"]), r["text_sha256"])


def choose(r, candidates):
    pool = sorted(candidates, key=rowkey)
    assert pool, "empty choice pool"
    return pool[r.randrange(len(pool))]


def main():
    for p, want in SRC_SHA.items():
        got = sha_file(p)
        assert got == want, "source hash changed: %s %s != %s" % (p, got, want)

    gate_doc = json.loads(GATE_PATH.read_text())
    rows = gate_doc["candidates"]
    v0_doc = json.loads(V0_PATH.read_text())
    full_doc = json.loads(FULL_PATH.read_text())
    v02_doc = json.loads(V02_PATH.read_text())
    assert len(rows) == 72
    assert Counter(r["verdict"] for r in rows) == {"CLEAN": 54, "ORACLE_FAIL": 18}
    assert Counter(r["oracle_verdict"] for r in rows) == {
        "CLEAN": 54, "VALUE_WRONG": 12, "SANITIZER_ONLY": 3,
        "TIMEOUT": 2, "CRASH_OR_INCOMPLETE": 1,
    }
    assert len(set(r["task_id"] for r in rows)) == 60
    assert len(set(r["family"] for r in rows)) == 15

    v0_by_key = {(int(r["task_id"]), r["text_sha256"]): r for r in v0_doc["candidates"]}
    assert len(v0_by_key) == 72

    accepted = V0.extract_accepted(full_doc["records"])
    acc_by_key = {}
    for a in accepted:
        k = (int(a["task_id"]), sha_text(a["text"]))
        acc_by_key[k] = a
    specs = V0.load_prompt_specs()

    # Materialise text / candidate_code / prompt for every frame row and verify.
    for c in rows:
        k = (int(c["task_id"]), c["text_sha256"])
        assert k in acc_by_key, "cannot recover accepted text for %r" % (k,)
        text = acc_by_key[k]["text"]
        assert sha_text(text) == c["text_sha256"]
        c["_text"] = text
        c["_code"] = V0.candidate_code(text)
        c["_prompt"] = specs[int(c["task_id"])]["prompt"]
        assert sha_text(c["_prompt"]) == v0_by_key[k]["prompt_sha256"]
        assert len(c["_prompt"].strip()) > 0 and len(c["_code"].strip()) > 0

    # ------------------------------------------------------------------
    # PRE-REGISTERED SAMPLING RULE (seed 20261224)
    # ------------------------------------------------------------------
    picked = []  # list of (gate_label, row)
    used_tids = set()
    trace = {}

    of = [r for r in rows if r["verdict"] == "ORACLE_FAIL"]
    clean = [r for r in rows if r["verdict"] == "CLEAN"]

    # 1) one non-VALUE_WRONG, confirmed-witness ORACLE_FAIL (SO or crash), seeded
    nonvw = [r for r in of if r["oracle_verdict"] in NON_VW_SUBTYPES]
    assert len(nonvw) == 4
    nv = choose(rng("OF:non-VW:pick"), nonvw)
    used_tids.add(int(nv["task_id"]))
    picked.append(("ORACLE_FAIL", nv))
    trace["of_non_vw_pool_task_ids"] = sorted({int(r["task_id"]) for r in nonvw})
    trace["of_non_vw_picked"] = {"task_id": int(nv["task_id"]),
                                 "oracle_verdict": nv["oracle_verdict"],
                                 "text_sha256": nv["text_sha256"]}

    # 2) seven VALUE_WRONG rows, one per family, seeded family order; drop the 8th
    vw = [r for r in of if r["oracle_verdict"] == "VALUE_WRONG"]
    vw_fams = sorted({r["family"] for r in vw})
    rng("OF:VW:family-order").shuffle(vw_fams)
    trace["of_vw_family_order"] = list(vw_fams)
    trace["of_vw_families_drawn"] = list(vw_fams[:7])
    trace["of_vw_family_dropped"] = vw_fams[7]
    for fam in vw_fams[:7]:
        pick = choose(rng("OF:VW:pick:" + fam),
                      [r for r in vw if r["family"] == fam])
        assert int(pick["task_id"]) not in used_tids
        used_tids.add(int(pick["task_id"]))
        picked.append(("ORACLE_FAIL", pick))

    # 3) one CLEAN row from each of the five core families, seeded choice
    for fam in CORE:
        pick = choose(rng("CLEAN:core:pick:" + fam),
                      [r for r in clean if r["family"] == fam])
        assert int(pick["task_id"]) not in used_tids
        used_tids.add(int(pick["task_id"]))
        picked.append(("CLEAN", pick))

    # 4) three CLEAN rows from distinct other families, seeded family order;
    #    a family is skipped if every CLEAN row in it would repeat an already
    #    used task_id (this only matters for 300/406/437, which have both a
    #    CLEAN and an ORACLE_FAIL accepted text).
    other = sorted({r["family"] for r in clean} - set(CORE))
    rng("CLEAN:other:family-order").shuffle(other)
    trace["clean_other_family_order"] = list(other)
    trace["clean_other_skipped_task_collision"] = []
    drawn_other = []
    for fam in other:
        pool = [r for r in clean
                if r["family"] == fam and int(r["task_id"]) not in used_tids]
        if not pool:
            trace["clean_other_skipped_task_collision"].append(fam)
            continue
        pick = choose(rng("CLEAN:other:pick:" + fam), pool)
        used_tids.add(int(pick["task_id"]))
        picked.append(("CLEAN", pick))
        drawn_other.append(fam)
        if len(drawn_other) == 3:
            break
    trace["clean_other_families_drawn"] = drawn_other

    # Validate the pre-registered coverage conditions.
    labs = Counter(l for l, _ in picked)
    fam_counts = Counter(r["family"] for _, r in picked)
    ov_counts = Counter(r["oracle_verdict"] for l, r in picked if l == "ORACLE_FAIL")
    assert len(picked) == 16 and labs == {"CLEAN": 8, "ORACLE_FAIL": 8}
    assert len({int(r["task_id"]) for _, r in picked}) == 16
    assert set(CORE) <= set(fam_counts)
    assert len(set(fam_counts) - set(CORE)) >= 2
    assert ov_counts == {"VALUE_WRONG": 7, "SANITIZER_ONLY": 1}, ov_counts
    assert len(drawn_other) == 3

    # ------------------------------------------------------------------
    # truth ids (seeded order, so T-numbers do not encode the gate label)
    # ------------------------------------------------------------------
    picked.sort(key=lambda lr: rowkey(lr[1]))  # canonical, label-mixed only by chance
    truth_order = list(range(16))
    rng("truth-id-order").shuffle(truth_order)
    truth_id = {}
    for pos, idx in enumerate(truth_order):
        truth_id[idx] = "T%02d" % (pos + 1)

    # ------------------------------------------------------------------
    # packets: same 16 cases, independent seeded order, opaque ids per packet
    # ------------------------------------------------------------------
    packet_case_id = {"A": {}, "B": {}}
    packets = {}
    for pid in ("A", "B"):
        idxs = list(range(16))
        rng("packet:%s:order" % pid).shuffle(idxs)
        cases = []
        for j, idx in enumerate(idxs):
            label, r = picked[idx]
            cid = "%s%02d" % (pid, j + 1)
            packet_case_id[pid][idx] = cid
            cases.append({
                "case_id": cid,
                "prompt": r["_prompt"],
                "candidate_code": r["_code"],
            })
        packets[pid] = {
            "schema": SCHEMA_PACKET,
            "packet_id": pid,
            "n_cases": 16,
            "note": ("Blind review packet. Each case is one C99 task prompt and one "
                     "candidate implementation. Judge only from the prompt and the "
                     "candidate code; use REVIEWER_INSTRUCTIONS_2026-12-21.md."),
            "cases": cases,
        }

    # ------------------------------------------------------------------
    # leak checks on the reviewer-facing packets
    # ------------------------------------------------------------------
    all_families = sorted(set(r["family"] for r in rows))
    forbidden = ["ORACLE_FAIL", "CLEAN", "VALUE_WRONG", "SANITIZER_ONLY",
                 "TIMEOUT", "CRASH_OR_INCOMPLETE", "oracle_verdict", "gate_label",
                 "text_sha256", "task_id", "original_task_id", "family",
                 "TRUTH"] + all_families
    leak_hits = []
    for pid, pk in packets.items():
        assert set(pk) == {"schema", "packet_id", "n_cases", "note", "cases"}
        s = json.dumps(pk, ensure_ascii=False)
        for tok in forbidden:
            if tok in s:
                leak_hits.append((pid, tok))
        for c in pk["cases"]:
            assert set(c) == {"case_id", "prompt", "candidate_code"}
            assert isinstance(c["case_id"], str) and c["case_id"].startswith(pid)
            assert c["case_id"] not in set(x["case_id"] for x in pk["cases"] if x is not c)
    assert not leak_hits, leak_hits
    assert not (set(x["case_id"] for x in packets["A"]["cases"]) &
                set(x["case_id"] for x in packets["B"]["cases"]))
    # both packets carry exactly the same 16 (prompt, candidate_code) pairs
    sa = {(c["prompt"], c["candidate_code"]) for c in packets["A"]["cases"]}
    sb = {(c["prompt"], c["candidate_code"]) for c in packets["B"]["cases"]}
    assert sa == sb and len(sa) == 16
    # every packet prompt/code equals the source row (no edits, only fields dropped)
    src_pairs = {(r["_prompt"], r["_code"]) for _, r in picked}
    assert sa == src_pairs

    # ------------------------------------------------------------------
    # truth map (PRIVATE)
    # ------------------------------------------------------------------
    truth_cases = []
    for idx, (label, r) in enumerate(picked):
        k = (int(r["task_id"]), r["text_sha256"])
        v0r = v0_by_key[k]
        truth_cases.append({
            "truth_id": truth_id[idx],
            "gate_label": label,
            "oracle_verdict": r["oracle_verdict"],
            "value_fail_count": r["value_fail_count"],
            "original_task_id": int(r["task_id"]),
            "family": r["family"],
            "name": r["name"],
            "origin": r["origin"],
            "source": r["source"],
            "text_sha256": r["text_sha256"],
            "candidate_code_sha256": sha_text(r["_code"]),
            "prompt_sha256": sha_text(r["_prompt"]),
            "n_cases": r["n_cases"],
            "gate_clean": r["clean"],
            "gate_harness_ok": r["harness_ok"],
            "gate_oracle_clean": r["oracle_clean"],
            "saved_verdict": r["saved_verdict"],
            "saved_value_fail_count": r["saved_value_fail_count"],
            "packet_case_ids": {"A": packet_case_id["A"][idx],
                                "B": packet_case_id["B"][idx]},
            "prompt": r["_prompt"],
            "gate_failure_examples": v0r["value_failure_examples"][:5],
            "gate_sanitizer_hits": v0r["sanitizer_hits"],
            "gate_crashes": v0r["crashes"],
            "gate_timeouts": v0r["timeouts"],
        })
    truth_cases.sort(key=lambda c: c["truth_id"])

    packet_maps = {}
    for pid in ("A", "B"):
        m = {}
        for idx, (label, r) in enumerate(picked):
            m[packet_case_id[pid][idx]] = {
                "truth_id": truth_id[idx],
                "original_task_id": int(r["task_id"]),
                "family": r["family"],
                "gate_label": label,
                "oracle_verdict": r["oracle_verdict"],
            }
        packet_maps[pid] = {k: m[k] for k in sorted(m)}

    truth_doc = {
        "schema": SCHEMA_TRUTH,
        "created_utc": FROZEN_UTC,
        "visibility": "PRIVATE - NEVER GIVE THIS FILE TO A REVIEWER",
        "contains": "original_task_id, family/name, gate label, gate witness, both packet mappings",
        "seed": SEED,
        "frame": {
            "path": str(GATE_PATH),
            "sha256": sha_file(GATE_PATH),
            "n_candidates": 72,
            "n_task_ids": 60,
            "n_families": 15,
            "verdict_counts": dict(Counter(r["verdict"] for r in rows)),
            "oracle_verdict_counts": dict(Counter(r["oracle_verdict"] for r in rows)),
        },
        "sample": {
            "n": 16,
            "gate_label_counts": dict(labs),
            "oracle_verdict_counts": dict(Counter(
                r["oracle_verdict"] for _, r in picked)),
            "family_counts": dict(sorted(fam_counts.items())),
            "core_families_present": [f for f in CORE if f in fam_counts],
            "other_families_present": sorted(set(fam_counts) - set(CORE)),
            "distinct_task_ids": len({int(r["task_id"]) for _, r in picked}),
            "distinct_families": len(fam_counts),
        },
        "selection_trace": trace,
        "cases": truth_cases,
        "packet_maps": packet_maps,
    }

    # ------------------------------------------------------------------
    # sample commitment: sha256 over canonical sample list (pre-review freeze)
    # ------------------------------------------------------------------
    commitment_payload = {
        "seed": SEED,
        "frame_file_sha256": sha_file(GATE_PATH),
        "n": 16,
        "cases": [
            {"truth_id": tc["truth_id"], "original_task_id": tc["original_task_id"],
             "text_sha256": tc["text_sha256"], "gate_label": tc["gate_label"],
             "oracle_verdict": tc["oracle_verdict"], "family": tc["family"]}
            for tc in truth_cases
        ],
    }
    commitment = sha_text(canon(commitment_payload))

    # write the blind packets first (only the allow-listed fields)
    PACKET_A.write_text(json.dumps(packets["A"], indent=2, ensure_ascii=False) + "\n")
    PACKET_B.write_text(json.dumps(packets["B"], indent=2, ensure_ascii=False) + "\n")
    TRUTH.write_text(json.dumps(truth_doc, indent=2, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    # manifest: paths, counts, hashes, leak check, selection provenance
    # ------------------------------------------------------------------
    deliverable_roles = [
        ("protocol", PROTOCOL),
        ("reviewer_instructions", INSTRUCTIONS),
        ("packet_A_blind", PACKET_A),
        ("packet_B_blind", PACKET_B),
        ("truth_map_PRIVATE", TRUTH),
        ("builder", BUILDER),
    ]
    files = []
    for role, p in deliverable_roles:
        if p.exists():
            files.append({
                "role": role,
                "path_relative_to_repo_root": str(p.relative_to(ROOT)),
                "abs_path": str(p),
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
        "frame": truth_doc["frame"],
        "sample": truth_doc["sample"],
        "sample_commitment": {
            "description": "sha256 of canonical JSON (sort_keys, no spaces) over the 16 truth rows",
            "sha256": commitment,
            "payload": commitment_payload,
        },
        "selection_trace": trace,
        "leak_check": {
            "forbidden_tokens_scanned": forbidden,
            "hits": leak_hits,
            "case_keys_exact": ["case_id", "prompt", "candidate_code"],
            "top_level_keys_exact": ["schema", "packet_id", "n_cases", "note", "cases"],
            "packets_carry_identical_16_pairs": True,
            "case_id_namespaces_disjoint": True,
        },
        "files": files,
        "notes": [
            "New files only; no existing file was modified.",
            "truth_map and manifest are PRIVATE and are not part of either reviewer packet.",
            "This manifest does not contain its own sha256 (it cannot self-hash); record it separately.",
            "Selection units are 72 gate-rescored accepted texts; 2 TIMEOUT ORACLE_FAIL rows were not eligible.",
        ],
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    print("sample (truth_id | gate | oracle_verdict | family | task_id | name | A | B)")
    for tc in truth_cases:
        print("%s | %s | %s | %s | %d | %s | %s | %s" % (
            tc["truth_id"], tc["gate_label"], tc["oracle_verdict"], tc["family"],
            tc["original_task_id"], tc["name"],
            tc["packet_case_ids"]["A"], tc["packet_case_ids"]["B"]))
    print()
    print("sample_commitment_sha256:", commitment)
    for role, p in deliverable_roles:
        if p.exists():
            print("%-24s %s  %s" % (role, sha_file(p), p.relative_to(ROOT)))
    print("manifest sha256:", sha_file(MANIFEST))


if __name__ == "__main__":
    main()
