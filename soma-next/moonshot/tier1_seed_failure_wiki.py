#!/usr/bin/env python3
"""Seed ``.soma/failure_wiki`` with the last 10 KILL waves (including v4.16).

Every incident is derived from an on-disk result receipt; record ids use the
frozen recipes (see failure_wiki.py).  Re-running is idempotent: identical
records are no-ops and the manifest is not bumped.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from failure_wiki import (  # noqa: E402
    append_incident,
    append_pattern,
    b3_bytes,
    b3_text,
    init_wiki,
    load_wiki,
)

WIKI = ROOT / ".soma" / "failure_wiki"
MOON = ROOT / "soma-next" / "moonshot"


def _result_file(wave: int, slug: str) -> Path:
    p = MOON / f"wave{wave}_{slug}_results.json"
    if not p.exists():
        raise FileNotFoundError(p)
    return p


# One row per KILL, newest -> oldest.  Ten distinct KILL waves ending at 348.
KILLS = [
    {
        "wave": 348,
        "slug": "v416_ternary",
        "script": "experiment_wave348_soma_v416_ternary_44skill.py",
        "candidate": "soma-v4.16-ternary-44skill",
        "task_cluster": "cascade448",
        "task_id": "cascade448:wave348:full",
        "root_cause_tag": "linear_alpha_blend_regression",
        "step_sig": "full448_gate",
        "mechanism": "linear_alpha_merge_cascade",
        "adapter_set": ["sort_c99", "dsu_graph_c99", "rle_hist_c99", "matrix_c99", "sql"],
        "alpha_band": [0.65, 0.65],
        "severity": "critical",
        "summary": (
            "v4.15 (357/426) + SQL 14B-teacher @alpha 0.65 -> Stage1 352, total 420 "
            "(vs v4.15 357/426; both gates failed). Linear alpha stacking did not compose "
            "the isolated SQL gain; the 5-skill merge regressed 5 Stage-1 tasks."
        ),
        "step_span": "stage1=352;stage2_3b=68;total=420;gate_stage1=354;gate_total=423",
    },
    {
        "wave": 345,
        "slug": "bigteach_regex",
        "script": "experiment_wave345_bigteacher_regex_distill.py",
        "candidate": "bigteacher14b_regex_rank4_qera",
        "task_cluster": "skill_suite_unseen10",
        "task_id": "skill_suite_unseen10:regex",
        "root_cause_tag": "14b_teacher_distill_no_net_gain",
        "step_sig": "skill_bo4_gate",
        "mechanism": "bigteacher_rank4_qera_distill",
        "adapter_set": ["regex"],
        "alpha_band": [0.35, 0.35],
        "severity": "medium",
        "summary": (
            "regex: teacher greedy 7/10, BO4 8/10; gen1 student greedy 4/10, BO4 5/10 "
            "(v4.7 baseline BO4 6/10); gate gen1_bo4>=8 failed. 14B win did not transfer "
            "into the rank-4 QERA cartridge."
        ),
        "step_span": "teacher_bo4=8;gen0_bo4=6;gen1_bo4=5;gate_bo4=8;best_alpha=0.35",
    },
    {
        "wave": 344,
        "slug": "bigteach_ringbuf",
        "script": "experiment_wave344_bigteacher_ringbuf_distill.py",
        "candidate": "bigteacher14b_ringbuf_c99_rank4_qera",
        "task_cluster": "skill_suite_unseen10",
        "task_id": "skill_suite_unseen10:ringbuf_c99",
        "root_cause_tag": "14b_teacher_distill_no_net_gain",
        "step_sig": "skill_bo4_gate",
        "mechanism": "bigteacher_rank4_qera_distill",
        "adapter_set": ["ringbuf_c99"],
        "alpha_band": [0.85, 0.85],
        "severity": "medium",
        "summary": (
            "ringbuf_c99: teacher BO4 8/10; gen1 student BO4 7/10 vs v4.7 baseline 8/10; "
            "gate gen1_bo4>=8 failed; core drift -0.1649%."
        ),
        "step_span": "teacher_bo4=8;gen0_bo4=8;gen1_bo4=7;gate_bo4=8;best_alpha=0.85",
    },
    {
        "wave": 343,
        "slug": "v414_ternary",
        "script": "experiment_wave343_soma_v414_ternary_44skill.py",
        "candidate": "soma-v4.14-ternary-44skill",
        "task_cluster": "cascade448",
        "task_id": "cascade448:wave343:full",
        "root_cause_tag": "linear_alpha_blend_regression",
        "step_sig": "full448_gate",
        "mechanism": "linear_alpha_merge_cascade",
        "adapter_set": ["sort_c99", "dsu_graph_c99", "rle_hist_c99", "sql"],
        "alpha_band": [0.45, 0.45],
        "severity": "high",
        "summary": (
            "v4.12 champion + SQL 14B @alpha 0.45 (v4.14) -> Stage1 352, total 424; "
            "below v4.12 355/427 and below both gates. SQL alpha repair did not recover."
        ),
        "step_span": "stage1=352;stage2_3b=72;total=424;gate_stage1=354;gate_total=423",
    },
    {
        "wave": 342,
        "slug": "bigteach_math_int",
        "script": "experiment_wave342_bigteacher_math_int_distill.py",
        "candidate": "bigteacher14b_math_int_c99_rank4_qera",
        "task_cluster": "skill_suite_unseen10",
        "task_id": "skill_suite_unseen10:math_int_c99",
        "root_cause_tag": "14b_teacher_distill_no_net_gain",
        "step_sig": "skill_bo4_gate",
        "mechanism": "bigteacher_rank4_qera_distill",
        "adapter_set": ["math_int_c99"],
        "alpha_band": [0.45, 0.45],
        "severity": "medium",
        "summary": (
            "math_int_c99: teacher BO4 8/10; gen1 BO4 7/10 == v4.7 baseline 7/10; "
            "gate gen1_bo4>=8 failed; no net gain."
        ),
        "step_span": "teacher_bo4=8;gen0_bo4=7;gen1_bo4=7;gate_bo4=8;best_alpha=0.45",
    },
    {
        "wave": 339,
        "slug": "bigteach_parse_lex",
        "script": "experiment_wave339_bigteacher_parse_lex_distill.py",
        "candidate": "bigteacher14b_parse_lex_c99_rank4_qera",
        "task_cluster": "skill_suite_unseen10",
        "task_id": "skill_suite_unseen10:parse_lex_c99",
        "root_cause_tag": "14b_teacher_distill_no_net_gain",
        "step_sig": "skill_bo4_gate",
        "mechanism": "bigteacher_rank4_qera_distill",
        "adapter_set": ["parse_lex_c99"],
        "alpha_band": [0.65, 0.65],
        "severity": "medium",
        "summary": (
            "parse_lex_c99: gen1 BO4 7/10 (up from baseline 4/10) but below gate 8/10; "
            "teacher was 10/10. KILL by pre-registered skill gate."
        ),
        "step_span": "teacher_bo4=10;gen0_bo4=4;gen1_bo4=7;gate_bo4=8;best_alpha=0.65",
    },
    {
        "wave": 336,
        "slug": "v411_ternary",
        "script": "experiment_wave336_soma_v411_ternary_44skill.py",
        "candidate": "soma-v4.11-ternary-44skill",
        "task_cluster": "cascade448",
        "task_id": "cascade448:wave336:full",
        "root_cause_tag": "single_skill_cart_swap_regression",
        "step_sig": "full448_gate",
        "mechanism": "single_skill_lora_cart_swap",
        "adapter_set": ["rle_hist_c99"],
        "alpha_band": [0.35, 0.35],
        "severity": "high",
        "summary": (
            "v4.7 + rle_hist_c99 14B-teacher cartridge @alpha 0.35 (v4.11) -> "
            "Stage1 343, total 422 (v4.7 354/423). Replacing one cartridge caused an "
            "11-task Stage-1 regression."
        ),
        "step_span": "stage1=343;stage2_3b=79;total=422;gate_stage1=354;gate_total=423",
    },
    {
        "wave": 333,
        "slug": "v49_seeded",
        "script": "experiment_wave333_soma_v49_seeded.py",
        "candidate": "soma-v4.9-ternary-seeded-20261219",
        "task_cluster": "cascade448",
        "task_id": "cascade448:wave333:full",
        "root_cause_tag": "seed_variance_unreplicated_gain",
        "step_sig": "full448_gate",
        "mechanism": "single_skill_lora_cart_swap",
        "adapter_set": ["sort_c99"],
        "alpha_band": [0.45, 0.45],
        "severity": "high",
        "summary": (
            "v4.9 (sort_c99 14B-teacher cart alpha 0.45) at predeclared seed 20261219: "
            "Stage1 347, total 428; the paired A/B Stage1 356 did not replicate; "
            "gate stage1>=354 failed."
        ),
        "step_span": "seed=20261219;stage1=347;stage2_3b=81;total=428;gate_stage1=354",
    },
    {
        "wave": 330,
        "slug": "bigteach_graph_bfs",
        "script": "experiment_wave330_bigteacher_graph_bfs_distill.py",
        "candidate": "bigteacher14b_graph_bfs_c99_rank4_qera",
        "task_cluster": "skill_suite_unseen10",
        "task_id": "skill_suite_unseen10:graph_bfs_c99",
        "root_cause_tag": "14b_teacher_distill_no_net_gain",
        "step_sig": "skill_bo4_gate",
        "mechanism": "bigteacher_rank4_qera_distill",
        "adapter_set": ["graph_bfs_c99"],
        "alpha_band": [0.35, 0.35],
        "severity": "medium",
        "summary": (
            "graph_bfs_c99: teacher BO4 7/10; gen1 BO4 7/10 == v4.7 baseline 7/10; "
            "gate gen1_bo4>=8 failed; no net gain."
        ),
        "step_span": "teacher_bo4=7;gen0_bo4=7;gen1_bo4=7;gate_bo4=8;best_alpha=0.35",
    },
    {
        "wave": 329,
        "slug": "v49_r002",
        "script": "experiment_wave329_soma_v49_r002_turn5.py",
        "candidate": "soma-v4.9-r002-turn5-ternary",
        "task_cluster": "cascade448",
        "task_id": "cascade448:wave329:full",
        "root_cause_tag": "stage2_turn_extension_no_gain",
        "step_sig": "full448_gate",
        "mechanism": "extra_stage2_escalation_turn",
        "adapter_set": ["sort_c99"],
        "alpha_band": [0.45, 0.45],
        "severity": "high",
        "summary": (
            "v4.9 + a fifth Stage-2 3B escalation turn -> Stage1 343 (unchanged), total 427; "
            "gate stage1>=354 failed. Extra Stage-2 turns cannot recover Stage-1 regressions."
        ),
        "step_span": "stage1=343;stage2_3b=84;total=427;extra_turn=5;gate_stage1=354",
    },
]


def main() -> int:
    init_wiki(WIKI)
    created_inc = 0
    created_pat = 0
    incident_ids = {}
    for k in KILLS:
        rf = _result_file(k["wave"], k["slug"])
        result_bytes = rf.read_bytes()
        result = json.loads(result_bytes)
        script_path = MOON / k["script"]
        evidence_hash = b3_bytes(result_bytes)
        candidate_hash = evidence_hash  # candidate is identified by its frozen result receipt
        step_hash = b3_text(k["step_span"])
        doc = {
            "candidate": k["candidate"],
            "candidate_hash": candidate_hash,
            "wave": k["wave"],
            "task_id": k["task_id"],
            "step_hash": step_hash,
            "task_cluster": k["task_cluster"],
            "root_cause_tag": k["root_cause_tag"],
            "step_sig": k["step_sig"],
            "source_kind": "eval_kill",
            "severity": k["severity"],
            "summary": k["summary"],
            "step_span": k["step_span"],
            "evidence_path": str(rf.relative_to(ROOT)),
            "evidence_hash": evidence_hash,
            "script_path": str(script_path.relative_to(ROOT)),
            "script_hash": b3_bytes(script_path.read_bytes()) if script_path.exists() else "",
            "mechanism": k["mechanism"],
            "adapter_set": k["adapter_set"],
            "alpha_band": k["alpha_band"],
            "verdict": "KILL",
            "created_at": "2026-12-19T13:10:00Z",
        }
        if "stage1_1p5b_ok" in result:
            doc["stage1_1p5b_ok"] = int(result["stage1_1p5b_ok"])
            doc["cascade_total"] = int(result.get("cascade_total", 0))
        iid, created = append_incident(WIKI, doc, now="2026-12-19T13:10:00Z")
        created_inc += int(created)
        incident_ids.setdefault((k["task_cluster"], k["root_cause_tag"], k["step_sig"]), []).append(iid)

    for (cluster, tag, sig), ids in incident_ids.items():
        pid, created = append_pattern(
            WIKI,
            task_cluster=cluster,
            root_cause_tag=tag,
            step_sig=sig,
            incident_ids=ids,
            summary=f"Seeded aggregate: {len(ids)} KILL incident(s) for {cluster}/{tag}/{sig}.",
            severity="high",
            dead=True,
            now="2026-12-19T13:10:00Z",
        )
        created_pat += int(created)

    snap = load_wiki(WIKI)
    print(json.dumps({
        "wiki": str(WIKI),
        "root": snap["manifest"]["root"],
        "epoch": snap["manifest"]["epoch"],
        "incident_count": snap["manifest"]["incident_count"],
        "pattern_count": snap["manifest"]["pattern_count"],
        "created_incidents": created_inc,
        "created_patterns": created_pat,
        "pattern_ids": [p["pattern_id"] for p in snap["patterns"]],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
