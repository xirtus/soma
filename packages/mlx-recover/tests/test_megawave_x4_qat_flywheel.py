"""Tests for STE 4-bit QAT WSD cooldown and Overnight Verified Claude Batch-API Flywheel."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mlx_recover.qat_flywheel import (
    FlywheelTask,
    QatLinear,
    VerifiedBatchFlywheel,
    run_qat_cooldown_steps,
    set_qat_enabled,
    ste_group_quantize_4bit,
)
from mlx_recover.tokenizer_lab import SomaBpeTokenizer


class _SyntheticQatMlp(nn.Module):
    def __init__(self, in_dims: int, hidden_dims: int, out_dims: int, group_size: int = 32) -> None:
        super().__init__()
        self.fc1 = QatLinear(in_dims, hidden_dims, group_size=group_size, qat_enabled=False)
        self.fc2 = QatLinear(hidden_dims, out_dims, group_size=group_size, qat_enabled=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.gelu(self.fc1(x)))


def test_ste_group_quantize_4bit_exact_levels_and_finite_gradients():
    mx.random.seed(42)
    w = mx.random.normal((4, 128), dtype=mx.float32) * 0.75
    group_size = 64
    w_q = ste_group_quantize_4bit(w, group_size=group_size)
    mx.eval(w, w_q)

    assert w_q.shape == w.shape
    assert w_q.dtype == w.dtype

    # Verify exact MLX affine 4-bit per-group levels: q in {0, ..., 15}.
    w_np = np.array(w)
    wq_np = np.array(w_q)
    for row in range(4):
        for g_idx in range(2):
            sl = slice(g_idx * group_size, (g_idx + 1) * group_size)
            grp = w_np[row, sl]
            grp_q = wq_np[row, sl]
            lo, hi = float(np.min(grp)), float(np.max(grp))
            scale = (hi - lo) / 15.0
            assert scale > 0.0
            levels = (grp_q - lo) / scale
            rounded_levels = np.round(levels)
            assert np.allclose(levels, rounded_levels, atol=1e-5)
            assert np.all(rounded_levels >= -1e-5)
            assert np.all(rounded_levels <= 15.0 + 1e-5)

    # Non-divisible last dimension and zero group stability.
    w_partial = mx.concatenate(
        [mx.zeros((1, 40), dtype=mx.float32), mx.random.normal((1, 40), dtype=mx.float32)],
        axis=0,
    )
    w_partial_q = ste_group_quantize_4bit(w_partial, group_size=64)
    mx.eval(w_partial_q)
    assert mx.all(mx.isfinite(w_partial_q)).item()
    assert mx.allclose(w_partial_q[0], mx.zeros((40,), dtype=mx.float32)).item()

    # Verify Straight-Through Estimator passes non-zero finite gradients to full-precision weights.
    target_coeff = mx.linspace(0.5, 2.0, 4 * 128).reshape((4, 128))

    def loss_fn(weights: mx.array) -> mx.array:
        return mx.sum(ste_group_quantize_4bit(weights, group_size=group_size) * target_coeff)

    grad_w = mx.grad(loss_fn)(w)
    mx.eval(grad_w)
    assert grad_w.shape == w.shape
    assert mx.all(mx.isfinite(grad_w)).item()
    assert mx.all(mx.abs(grad_w) > 0.0).item()
    assert mx.allclose(grad_w, target_coeff, atol=1e-5).item()


def test_qat_linear_toggle_and_rmse_diagnostic():
    mx.random.seed(7)
    base = nn.Linear(64, 32, bias=True)
    layer = QatLinear.from_linear(base, group_size=64, qat_enabled=False)
    x = mx.random.normal((8, 64), dtype=mx.float32)

    out_fp = layer(x)
    out_base = base(x)
    mx.eval(out_fp, out_base)
    assert mx.allclose(out_fp, out_base, atol=1e-6).item()

    layer.qat_enabled = True
    out_qat = layer(x)
    mx.eval(out_qat)
    assert not mx.allclose(out_qat, out_fp, atol=1e-6).item()

    rmse = layer.quantization_error_rmse()
    assert math.isfinite(rmse)
    assert rmse > 0.0

    toggled = set_qat_enabled(layer, False)
    assert toggled == 1
    assert layer.qat_enabled is False


def test_run_qat_cooldown_steps_decreases_quantized_loss():
    mx.random.seed(123)
    mlp = _SyntheticQatMlp(in_dims=32, hidden_dims=64, out_dims=16, group_size=32)
    x_fixed = mx.random.normal((24, 32), dtype=mx.float32)
    true_proj = mx.random.normal((32, 16), dtype=mx.float32) * 0.5
    y_fixed = mx.tanh(x_fixed @ true_proj)
    mx.eval(x_fixed, y_fixed, mlp.parameters())

    assert mlp.fc1.qat_enabled is False
    assert mlp.fc2.qat_enabled is False

    stats = run_qat_cooldown_steps(
        mlp,
        batch_fn=lambda: (x_fixed, y_fixed),
        steps=8,
        lr=5e-2,
        group_size=32,
    )

    assert mlp.fc1.qat_enabled is True
    assert mlp.fc2.qat_enabled is True
    assert stats["steps"] == 8
    assert len(stats["loss_history"]) == 8
    assert math.isfinite(stats["quant_rmse_before"])
    assert math.isfinite(stats["quant_rmse_after"])
    assert stats["quant_rmse_before"] > 0.0
    assert stats["loss_after"] < stats["loss_before"]

    # Held-out evaluation batch is used for before/after loss when supplied.
    eval_calls = []

    def eval_batch_fn():
        eval_calls.append(True)
        return x_fixed, y_fixed

    stats_heldout = run_qat_cooldown_steps(
        mlp,
        batch_fn=lambda: (x_fixed, y_fixed),
        steps=2,
        lr=5e-2,
        group_size=32,
        eval_batch_fn=eval_batch_fn,
    )
    assert len(eval_calls) == 1
    assert math.isfinite(stats_heldout["loss_before"])
    assert math.isfinite(stats_heldout["loss_after"])


def test_verified_batch_flywheel_budget_and_ingest_shards(tmp_path: Path):
    tasks = [
        FlywheelTask(
            task_id="blender_01",
            domain="blender_3d",
            prompt="Create a Blender bpy script that adds a chamfered cube mesh.",
            verifier_spec={"required_substring": "bpy.ops.mesh", "min_length": 20},
            max_tokens=1024,
        ),
        FlywheelTask(
            task_id="rust_01",
            domain="rust_systems",
            prompt="Write a Rust function using Result without unwrap().",
            verifier_spec={"required_substring": "Result<", "forbidden": "unwrap()"},
            max_tokens=1024,
        ),
        FlywheelTask(
            task_id="math_01",
            domain="math",
            prompt="Compute 17 * 23 and wrap answer in \\boxed{...}.",
            verifier_spec={"required_substring": "\\boxed{391}"},
            max_tokens=512,
        ),
        FlywheelTask(
            task_id="math_02",
            domain="math",
            prompt="Compute 19 * 29 and wrap answer in \\boxed{...}.",
            verifier_spec={"required_substring": "\\boxed{551}"},
            max_tokens=512,
        ),
    ]

    # Verify bounded USD budget enforcement under 50%-off batch pricing.
    capped_flywheel = VerifiedBatchFlywheel(monthly_budget_usd=0.01)
    capped_jsonl = tmp_path / "capped_batch.jsonl"
    capped_reqs = capped_flywheel.build_batch_requests(
        tasks,
        model="claude-sonnet-4-20250514",
        out_jsonl_path=capped_jsonl,
    )
    assert len(capped_reqs) == 1
    assert capped_flywheel.spent_usd <= 0.01 + 1e-9
    assert len(capped_flywheel.skipped_task_ids) == 3
    assert capped_jsonl.exists()

    # Full default $200/mo budget flywheel builds all 4 Anthropic batch requests.
    flywheel = VerifiedBatchFlywheel()
    assert flywheel.monthly_budget_usd == 200.0
    batch_reqs = flywheel.build_batch_requests(tasks, model="claude-sonnet-4-20250514")
    assert len(batch_reqs) == 4
    assert batch_reqs[0]["custom_id"] == "blender_01"
    assert batch_reqs[0]["params"]["messages"][0]["role"] == "user"
    assert flywheel.spent_usd < 0.05

    # Offline mocked Anthropic Message Batches API results: 2 pass, 1 fails verifier, 1 batch error.
    mocked_results = [
        {
            "custom_id": "blender_01",
            "result": {
                "type": "succeeded",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": "import bpy\nbpy.ops.mesh.primitive_cube_add(size=2.0)\n",
                        }
                    ],
                },
            },
        },
        {
            "custom_id": "rust_01",
            "result": {
                "type": "succeeded",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": "fn parse_port(s: &str) -> u16 { s.parse().unwrap() }",
                        }
                    ],
                },
            },
        },
        {
            "custom_id": "math_01",
            "result": {
                "type": "succeeded",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "17 * 23 = 391, so \\boxed{391}."}],
                },
            },
        },
        {
            "custom_id": "math_02",
            "result": {
                "type": "errored",
                "error": {"type": "server_error", "message": "transient upstream error"},
            },
        },
    ]

    def offline_verifier(candidate: dict) -> dict:
        completion = candidate["completion"]
        spec = candidate["verifier_spec"]
        req = spec.get("required_substring", "")
        forbidden = spec.get("forbidden")
        if forbidden and forbidden in completion:
            return {"passed": False, "reason": "forbidden_token"}
        if req and req not in completion:
            return {"passed": False, "reason": "missing_required_substring"}
        if len(completion) < spec.get("min_length", 1):
            return {"passed": False, "reason": "too_short"}
        return {"passed": True, "score": 1.0}

    tokenizer = SomaBpeTokenizer.train_from_texts(
        [
            "import bpy\nbpy.ops.mesh.primitive_cube_add(size=2.0)\n",
            "17 * 23 = 391, so \\boxed{391}.",
            "<|user|>\n<|assistant|>\n<|eos|>",
        ]
        * 3,
        vocab_size=360,
        backend="python_bpe",
    )

    shards_dir = tmp_path / "verified_shards"
    summary = flywheel.ingest_and_verify_batch_results(
        mocked_results,
        verifier_fn=offline_verifier,
        out_shards_dir=shards_dir,
        tokenizer=tokenizer,
        shard_tokens=24,
    )

    assert summary["total"] == 4
    assert summary["accepted"] == 2
    assert summary["rejected"] == 2
    assert summary["pass_rate"] == pytest.approx(0.5)
    assert summary["rejection_reasons"]["forbidden_token"] == 1
    assert summary["rejection_reasons"]["batch_status:errored"] == 1

    verified_jsonl = Path(summary["verified_jsonl_path"])
    assert verified_jsonl.exists()
    rows = [json.loads(line) for line in verified_jsonl.read_text(encoding="utf-8").splitlines() if line]
    assert [r["task_id"] for r in rows] == ["blender_01", "math_01"]
    assert all(r["passed"] is True for r in rows)

    manifest = summary["shards_manifest"]
    assert manifest is not None
    assert manifest["total_tokens"] > 0
    assert len(manifest["shards"]) >= 1

    unpacked_ids: list[int] = []
    for shard in manifest["shards"]:
        shard_path = Path(shard["path"])
        assert shard_path.exists()
        raw = shard_path.read_bytes()
        assert len(raw) == shard["num_bytes"]
        unpacked_ids.extend(struct.unpack(f"<{shard['num_tokens']}I", raw))

    decoded = tokenizer.decode(unpacked_ids)
    assert "bpy.ops.mesh.primitive_cube_add" in decoded
    assert "\\boxed{391}" in decoded
    assert "unwrap()" not in decoded


def test_verified_batch_flywheel_reconciles_actual_usage(tmp_path: Path) -> None:
    flywheel = VerifiedBatchFlywheel(monthly_budget_usd=1.0)
    task = FlywheelTask(
        task_id="usage_01",
        domain="math",
        prompt="Compute 2 + 2 and wrap answer in \\boxed{...}.",
        verifier_spec={"required_substring": "\\boxed{4}"},
        max_tokens=2048,
    )
    flywheel.build_batch_requests(
        [task],
        model="claude-sonnet-4-20250514",
        out_jsonl_path=tmp_path / "batch.jsonl",
    )
    estimated_spend = flywheel.spent_usd
    assert estimated_spend > 0.0

    results = [
        {
            "custom_id": "usage_01",
            "result": {
                "type": "succeeded",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "2 + 2 = 4, so \\boxed{4}."}],
                    "usage": {"input_tokens": 12, "output_tokens": 8},
                },
            },
        }
    ]
    summary = flywheel.ingest_and_verify_batch_results(
        results,
        verifier_fn=lambda candidate: candidate["verifier_spec"]["required_substring"]
        in candidate["completion"],
        out_shards_dir=tmp_path / "shards",
    )
    assert summary["accepted"] == 1
    assert summary["reconciled_batches"] == 1
    # Actual usage was far below the max_tokens reservation, freeing budget.
    assert summary["spent_usd"] < round(estimated_spend, 6)
    assert summary["spent_usd"] == pytest.approx(flywheel.spent_usd, abs=1e-6)
    assert flywheel.remaining_budget_usd > 1.0 - estimated_spend
