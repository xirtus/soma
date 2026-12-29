"""Tests for pure-MLX dynamic disk-backed QLoRA slot allocator & Stage-2 dreaming."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import pytest

from mlx_recover.context_sleep_distill import LowRankCraftExpansion
from mlx_recover.inplace_ttt import InPlaceDownProjHook, chunked_inplace_ttt_adapt
from mlx_recover.scratch_arch import PRESETS, SomaScratchModel
from mlx_recover.sleep_dream_cycle import (
    DreamCandidate,
    DreamGradientUtilityFilter,
    DynamicCraftSlotAllocator,
    SleepStageOrchestrator,
    SlotFreezeError,
    apply_slot_logits,
)


def _tiny_model(seed: int = 42) -> SomaScratchModel:
    mx.random.seed(seed)
    model = SomaScratchModel(PRESETS["soma-tiny-test"])
    mx.eval(model.parameters())
    return model


def _write_consolidation_jsonl(path: Path, records: list[dict]) -> Path:
    lines = [json.dumps(rec) for rec in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_dynamic_craft_slot_allocator_persists_reloads_and_freezes_older_slots(
    tmp_path: Path,
) -> None:
    slots_dir = tmp_path / "craft_slots"
    allocator = DynamicCraftSlotAllocator(slots_dir)

    mx.random.seed(7)
    slot_math = allocator.allocate_or_load_slot("math", d_model=64, vocab_size=256, rank=8)
    slot_math.B = mx.random.normal(slot_math.B.shape) * 0.25
    mx.eval(slot_math.A, slot_math.B)

    math_path = allocator.save_slot("math", slot_math)
    assert math_path == slots_dir / "math.craft.safetensors"
    assert math_path.exists()
    assert allocator.verify_older_slots_frozen() is True
    math_hash_initial = allocator.slot_hashes()["math"]

    # Consolidate a second domain slot and verify the first slot stays bit-identical.
    mx.random.seed(19)
    slot_code = allocator.allocate_or_load_slot("rust_nostd", d_model=64, vocab_size=256, rank=8)
    slot_code.B = mx.random.normal(slot_code.B.shape) * 0.15
    mx.eval(slot_code.A, slot_code.B)

    code_path = allocator.save_slot("rust_nostd", slot_code)
    assert code_path == slots_dir / "rust_nostd.craft.safetensors"
    assert code_path.exists()
    assert allocator.verify_older_slots_frozen() is True
    assert allocator.slot_hashes()["math"] == math_hash_initial
    assert allocator.list_domains() == ["math", "rust_nostd"]

    # Reload via a fresh allocator instance and verify bit-exact tensor & logit equality.
    reloaded_allocator = DynamicCraftSlotAllocator(slots_dir)
    reloaded_math = reloaded_allocator.allocate_or_load_slot(
        "math", d_model=64, vocab_size=256, rank=8
    )
    reloaded_code = reloaded_allocator.load_slot("rust_nostd")

    assert mx.array_equal(slot_math.A, reloaded_math.A).item()
    assert mx.array_equal(slot_math.B, reloaded_math.B).item()
    assert mx.array_equal(slot_code.A, reloaded_code.A).item()
    assert mx.array_equal(slot_code.B, reloaded_code.B).item()

    model = _tiny_model(seed=11)
    tokens = mx.array([[3, 9, 27, 81]])
    logits_orig = apply_slot_logits(model, slot_math, tokens)
    logits_reload = apply_slot_logits(model, reloaded_math, tokens)
    mx.eval(logits_orig, logits_reload)
    assert mx.array_equal(logits_orig, logits_reload).item()

    # Overwriting an already-consolidated frozen slot fails closed.
    with pytest.raises(SlotFreezeError):
        reloaded_allocator.save_slot("math", reloaded_math)

    # External disk mutation to an older slot fails SHA-256 verification fail-closed.
    raw = bytearray(math_path.read_bytes())
    raw[-1] ^= 0xFF
    math_path.write_bytes(bytes(raw))
    with pytest.raises(SlotFreezeError):
        reloaded_allocator.verify_older_slots_frozen()


def test_dream_gradient_utility_filter_drops_trivial_and_failing_dreams() -> None:
    model = _tiny_model(seed=21)
    d_model = PRESETS["soma-tiny-test"].hidden_size
    vocab_size = PRESETS["soma-tiny-test"].vocab_size

    slot = LowRankCraftExpansion(hidden_size=d_model, vocab_size=vocab_size, rank=8, scale=1.0)
    mx.eval(slot.A, slot.B)

    dream_filter = DreamGradientUtilityFilter()
    active_egm = [
        {"domain": "sql_planner", "prompt": "SELECT join edge-case", "tokens": [12, 34, 56, 78]},
        {"domain": "sql_planner", "prompt": "INDEX scan invariant", "tokens": [22, 44, 66, 88]},
    ]
    dreams = dream_filter.synthesize_cross_domain_dreams(
        active_egm, ["math", "rust_nostd"], max_dreams=4
    )
    assert len(dreams) == 4
    assert all(isinstance(d, DreamCandidate) for d in dreams)
    assert {d.historical_domain for d in dreams} == {"math", "rust_nostd"}

    # Construct 3 distinct candidates:
    # 1) failing verifier (even if high gradient utility),
    # 2) trivial zero-gradient dream (empty token sequence -> grad norm == 0.0),
    # 3) verified high-gradient-utility dream.
    c_fail = DreamCandidate(
        dream_id="fail-verifier",
        active_domain="sql_planner",
        historical_domain="math",
        prompt="invalid rule",
    )
    c_zero_grad = DreamCandidate(
        dream_id="zero-grad",
        active_domain="sql_planner",
        historical_domain="math",
        prompt="empty trivial",
    )
    c_high_grad = DreamCandidate(
        dream_id="high-grad",
        active_domain="sql_planner",
        historical_domain="rust_nostd",
        prompt="verified hard dream",
    )

    # Also test a saturated zero-gradient sequence where the slot already predicts target=5
    # with overwhelming logit margin so softmax gradient vanishes (< 1e-4).
    from mlx_recover.context_sleep_distill import _base_logits_and_hidden

    sat_tokens = mx.array([[5, 5]], dtype=mx.int32)
    _, h_sat = _base_logits_and_hidden(model, sat_tokens)
    mx.eval(h_sat)
    slot_saturated = LowRankCraftExpansion(
        hidden_size=d_model, vocab_size=vocab_size, rank=4, scale=1.0
    )
    a_sat = mx.zeros((d_model, 4), dtype=mx.float32)
    a_sat[:, 0] = h_sat[0, 0]
    b_sat = mx.zeros((4, vocab_size), dtype=mx.float32)
    b_sat[0, 5] = 10.0
    slot_saturated.A = a_sat
    slot_saturated.B = b_sat
    mx.eval(slot_saturated.A, slot_saturated.B)

    zero_sat_grad = dream_filter.score_gradient_utility(model, slot_saturated, sat_tokens)
    assert zero_sat_grad < 1e-4
    sat_dream = DreamCandidate(
        dream_id="sat-zero",
        active_domain="sql_planner",
        historical_domain="math",
        prompt="saturated",
    )
    assert (
        dream_filter.filter_verified_dreams(
            [sat_dream],
            model=model,
            slot=slot_saturated,
            tokenizer_fn=lambda _: sat_tokens,
            verifier_fn=lambda _: True,
            min_grad_utility=1e-4,
        )
        == []
    )

    non_zero_grad = dream_filter.score_gradient_utility(
        model, slot, mx.array([[10, 20, 30, 40]], dtype=mx.int32)
    )
    assert non_zero_grad > 1e-2

    def _tok(prompt: str) -> list[int]:
        if prompt == "empty trivial":
            return []
        if prompt == "invalid rule":
            return [11, 22, 33, 44]
        return [15, 25, 35, 45]

    def _verify(dream: DreamCandidate) -> bool:
        return dream.dream_id != "fail-verifier"

    kept = dream_filter.filter_verified_dreams(
        [c_fail, c_zero_grad, c_high_grad],
        model=model,
        slot=slot,
        tokenizer_fn=_tok,
        verifier_fn=_verify,
        min_grad_utility=1e-4,
    )
    assert [d.dream_id for d in kept] == ["high-grad"]
    assert kept[0].verifier_passed is True
    assert kept[0].grad_utility >= 1e-4
    assert c_fail.verifier_passed is False
    assert c_zero_grad.grad_utility == 0.0


def test_sleep_stage_orchestrator_e2e_and_regression_rollback(tmp_path: Path) -> None:
    model = _tiny_model(seed=42)
    hook = InPlaceDownProjHook(model, max_delta_norm=1.5)

    # Simulate wake-time In-Place TTT overflow in upper down_proj modules.
    wake_tokens = mx.array(
        [[5, 19, 37, 61, 83, 107, 131, 157, 179, 199, 211, 227, 239, 241, 13, 29]] * 2,
        dtype=mx.int32,
    ).reshape(1, 32)
    chunked_inplace_ttt_adapt(model, hook, wake_tokens, chunk_size=16, inner_steps=2, lr=5e-2)
    assert hook.is_at_tier0() is False

    slots_dir = tmp_path / "slots"
    allocator = DynamicCraftSlotAllocator(slots_dir)
    orchestrator = SleepStageOrchestrator(
        model,
        allocator,
        inplace_hook=hook,
        rank=8,
        anchor_beta=0.5,
    )

    batch_path = _write_consolidation_jsonl(
        tmp_path / "sleep_consolidation_batch.jsonl",
        [
            {
                "domain": "rust_nostd",
                "context_tokens": [1, 2, 3, 4, 5, 6],
                "query_tokens": [10, 11, 12, 13, 14],
                "anchor_tokens": [20, 21, 22, 23],
                "prompt": "no_std allocator invariant",
            },
            {
                "domain": "sql_planner",
                "context_tokens": [30, 31, 32, 33],
                "query_tokens": [40, 41, 42, 43],
                "anchor_tokens": [50, 51, 52, 53],
                "prompt": "hash join cardinality bound",
            },
        ],
    )

    def _tok(text):
        raw = str(text).encode("utf-8")
        return [((b % 125) + 1) for b in raw][:32] or [1, 2]

    def _verifier(dream):
        return bool(dream.prompt.strip())

    # Missing real verifier/tokenizer must fail closed.
    with pytest.raises(ValueError, match="tokenizer_fn and verifier_fn"):
        orchestrator.run_sleep_cycle(
            "rust_nostd", batch_path, regression_eval_fn=lambda m, s: 1.0
        )

    # Happy path: Stage 1 + Stage 2 passes held-out regression gate, saves slot, wipes hook.
    res_1 = orchestrator.run_sleep_cycle(
        "rust_nostd",
        batch_path,
        tokenizer_fn=_tok,
        verifier_fn=_verifier,
        regression_eval_fn=lambda m, s: 1.0,
        max_regression=0.05,
        stage1_steps=6,
        stage2_steps=3,
    )
    assert res_1["accepted"] is True
    assert res_1["rolled_back"] is False
    assert res_1["stage1_spans"] == 1
    assert res_1["stage1_stats"][0]["kl_after"] < res_1["stage1_stats"][0]["kl_before"]
    assert res_1["dreams_verified"] >= 1
    assert res_1["older_slots_frozen"] is True
    assert res_1["inplace_at_tier0"] is True
    assert hook.is_at_tier0() is True
    assert hook.verify_tier0_integrity() is True
    assert (slots_dir / "rust_nostd.craft.safetensors").exists()
    rust_hash = allocator.slot_hashes()["rust_nostd"]

    # Second domain fails held-out regression gate -> must reject, roll back, and NOT save.
    def _failing_regression_eval(_m, slot: LowRankCraftExpansion) -> float:
        b_norm = float(mx.sqrt(mx.sum(slot.B * slot.B)).item())
        return 1.0 if b_norm == 0.0 else 0.25

    res_2 = orchestrator.run_sleep_cycle(
        "sql_planner",
        batch_path,
        tokenizer_fn=_tok,
        verifier_fn=_verifier,
        regression_eval_fn=_failing_regression_eval,
        max_regression=0.05,
        stage1_steps=6,
        stage2_steps=3,
    )
    assert res_2["accepted"] is False
    assert res_2["rolled_back"] is True
    assert res_2["reason"] == "held_out_regression"
    assert res_2["baseline_reg_score"] == pytest.approx(1.0)
    assert res_2["post_reg_score"] == pytest.approx(0.25)
    assert res_2["slot_path"] is None
    assert not (slots_dir / "sql_planner.craft.safetensors").exists()

    # Older consolidated slot remained strictly frozen and bit-identical.
    assert allocator.verify_older_slots_frozen() is True
    assert allocator.slot_hashes()["rust_nostd"] == rust_hash
    assert allocator.list_domains() == ["rust_nostd"]
