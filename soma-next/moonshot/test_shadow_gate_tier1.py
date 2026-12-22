"""Unit tests for the Tier-1 shadow gate (run with the soma venv python)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from shadow_gate import (  # noqa: E402
    FrontierTracker,
    GateConfig,
    bisect_causal_flip,
    build_wave_report,
    compare_checksums,
    early_futility_reason,
    evaluate_canary,
    logits_checksum,
    margin_delta_from_logprobs,
    mcnemar_one_sided_p,
    promotion_rule,
)


def test_mcnemar_exact_values():
    assert mcnemar_one_sided_p(0, 0) == 1.0
    # P(Bin(9,.5)>=8) = (9+1)/512
    assert math.isclose(mcnemar_one_sided_p(8, 1), 10 / 512)
    # symmetric case
    assert math.isclose(mcnemar_one_sided_p(5, 5), (sum(math.comb(10, k) for k in range(5, 11))) / 1024)
    assert mcnemar_one_sided_p(5, 0) == 1 / 32


def test_early_futility_rules():
    cfg = GateConfig()
    assert early_futility_reason(4, 0, 4, cfg) == "unanimous_loss_4_wins_0"
    assert early_futility_reason(3, 0, 3, cfg) is None
    assert early_futility_reason(24, 0, 24, cfg) == "unanimous_loss_4_wins_0"
    assert early_futility_reason(25, 10, 15, cfg) == "net_loss_5_at_25"
    assert early_futility_reason(24, 10, 15, cfg) is None
    assert early_futility_reason(30, 30, 0, cfg) is None
    assert early_futility_reason(4, 1, 4, cfg) is None  # not unanimous because a win exists


def test_promotion_rule_dichotomous_and_continuous():
    r = promotion_rule(8, 1, 0.0)
    assert r["promote"] and r["mcnemar_ok"]
    assert not r["lp_margin_ok"]
    # p ~ 0.5 but delta-LP >= .15 and wins > losses -> continuous path
    r = promotion_rule(3, 2, 0.2)
    assert r["promote"] and r["lp_margin_ok"] and not r["mcnemar_ok"]
    r = promotion_rule(3, 2, 0.149)
    assert not r["promote"]
    r = promotion_rule(2, 3, 5.0)
    assert not r["promote"]


def test_frontier_early_abort_and_savings():
    tr = FrontierTracker(GateConfig())
    for i in range(4):
        tr.add(f"t{i}", True, False, -0.1)
    s = tr.summary()
    assert s["verdict"] == "KILL_EARLY"
    assert s["aborted"] and s["aborted_at"] == 4
    assert s["wins"] == 0 and s["losses"] == 4
    assert s["frontier_tasks_not_evaluated"] == 81
    assert s["early_abort_savings"]["frontier_tasks_skipped"] == 81
    with pytest.raises(RuntimeError):
        tr.add("t4", False, True, 0.0)


def test_frontier_net_loss_abort_at_25():
    tr = FrontierTracker(GateConfig())
    # 8 wins + 14 losses = 22 at idx 22; then 3 more losses to reach 25.
    for i in range(8):
        tr.add(f"w{i}", False, True, 0.2)
    for i in range(14):
        tr.add(f"l{i}", True, False, -0.2)
    assert tr.aborted_reason is None  # 22 < 25
    assert tr.add("l14", True, False, -0.2)["abort_reason"] is None  # 23
    assert tr.add("l15", True, False, -0.2)["abort_reason"] is None  # 24
    rec = tr.add("l16", True, False, -0.2)  # 25, wins 8 losses 17 -> diff 9
    assert rec["abort_reason"] == "net_loss_5_at_25"


def test_frontier_promotion_after_full_set():
    tr = FrontierTracker(GateConfig())
    for i in range(85):
        if i < 20:
            tr.add(f"t{i}", False, True, 0.2)
        elif i < 22:
            tr.add(f"t{i}", True, False, -0.1)
        else:
            tr.add(f"t{i}", True, True, 0.01)
    s = tr.summary()
    assert s["complete"] and s["verdict"] == "PROMOTE" and s["promote"]
    assert s["wins"] == 20 and s["losses"] == 2
    assert s["mcnemar_one_sided_p"] <= 0.10

    # incomplete frontier must never promote
    tr2 = FrontierTracker(GateConfig())
    for i in range(10):
        tr2.add(f"t{i}", False, True, 0.2)
    assert tr2.summary()["verdict"] == "INCOMPLETE"
    assert not tr2.summary()["promote"]


def test_canary_two_of_three_retry():
    ids = [f"c{i}" for i in range(35)]
    calls = {"n": 0, "c11": []}

    def runner(tid, attempt):
        calls["n"] += 1
        if tid == "c11":
            calls["c11"].append(attempt)
            return attempt != 0  # single jitter miss, recovered in retry
        if tid == "c22":
            return False  # confirmed regression
        return True

    out = evaluate_canary(ids, runner)
    assert not out["canary_ok"]
    assert out["n_confirmed_regressions"] == 1
    assert out["confirmed_regressions"][0]["task_id"] == "c22"
    assert out["records"]["c11"]["pass"] is True
    assert out["records"]["c11"]["attempts"] == [False, True, True]
    assert len(calls["c11"]) == 3


def test_canary_requires_exactly_35_unique():
    with pytest.raises(ValueError):
        evaluate_canary(["a"] * 35, lambda t, a: True)
    with pytest.raises(ValueError):
        evaluate_canary(["a"] * 34, lambda t, a: True)


def test_logits_checksum_and_compare():
    base_rows = [[0.1, -0.2, 1.3], [0.5, 0.25, -0.75]]
    a = logits_checksum(base_rows)
    b = logits_checksum([list(r) for r in base_rows])
    assert a["checksum"] == b["checksum"]
    assert compare_checksums(a, b, expected_prompts=2)["ok"]
    changed = [list(base_rows[0]), [0.5, 0.26, -0.75]]
    c = logits_checksum(changed)
    assert c["checksum"] != a["checksum"]
    cmp = compare_checksums(a, c, expected_prompts=2)
    assert not cmp["ok"]
    assert "prompt_1_digest_mismatch" in cmp["reasons"]


def test_logits_checksum_five_prompt_defaults_scale_and_scalar_shape():
    rows = [[0.0] * 4 for _ in range(5)]
    out = logits_checksum(rows, scale=1000)
    assert out["n_prompts"] == 5 and len(out["per_prompt"]) == 5
    with pytest.raises(ValueError):
        logits_checksum([[float("nan")]])


def test_margin_delta_from_logprobs():
    # champion margin -0.5, candidate margin +0.2 => delta +0.7
    assert math.isclose(
        margin_delta_from_logprobs(-2.0, -1.5, -0.3, -0.5), 0.7, abs_tol=1e-12
    )


def test_bisect_causal_flip_logarithmic():
    champ = [f"step{i}" for i in range(16)]
    target = "step11"  # candidate begins passing once champion step 11 is included

    def complete(prefix):
        return list(prefix)

    def judge(outcome):
        return target in outcome

    res = bisect_causal_flip(champ, complete, judge)
    assert res["reason"] == "ok", res
    assert res["causal_flip_step"] == 11
    assert res["champion_step"] == "step11"
    assert res["probes_used"] <= 2 + math.ceil(math.log2(16))


def test_bisect_causal_flip_small_and_errors():
    champ = ["a", "b", "c", "d", "e", "f", "g", "h"]
    judge = lambda out: "d" in out
    res = bisect_causal_flip(champ, lambda p: list(p), judge)
    assert res["causal_flip_step"] == 3
    assert res["champion_step"] == "d"
    assert res["probes_used"] <= 2 + math.ceil(math.log2(8))
    res2 = bisect_causal_flip(champ, lambda p: ["oops"], lambda o: False)
    assert res2["reason"] == "champion_prefix_does_not_pass" and res2["causal_flip_step"] is None


def test_bisect_probe_budget_enforced():
    champ = list(range(100))
    with pytest.raises(RuntimeError):
        bisect_causal_flip(champ, lambda p: (50 in p), lambda o: o, max_probes=2)


def test_build_wave_report_required_fields():
    rep = build_wave_report(
        wave=349,
        candidate="cand",
        wiki_root="blake3:" + "a" * 64,
        cited_pattern_ids=["blake3:" + "b" * 64],
        determinism={"ok": True, "baseline_checksum": "x", "current_checksum": "x"},
        canary={"canary_ok": True, "confirmed_regressions": [], "n_confirmed_regressions": 0, "canary_size": 35},
        frontier={"wins": 8, "losses": 1, "mean_delta_lp": 0.2, "mcnemar_one_sided_p": 0.02,
                  "evaluated": 85, "verdict": "PROMOTE", "aborted": False,
                  "early_abort_savings": {"frontier_tasks_skipped": 0}},
        verdict="KEEP",
    )
    assert rep["wiki_root"].startswith("blake3:")
    assert rep["frontier"]["p_val"] == 0.02
    assert rep["canary"]["size"] == 35
    assert rep["causal_flip_steps"] == []
