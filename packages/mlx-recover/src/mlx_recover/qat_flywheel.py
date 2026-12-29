"""STE 4-Bit QAT WSD Cooldown and Overnight Verified Claude Batch-API Distillation Flywheel."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import inspect
import json
import logging
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Iterable, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

logger = logging.getLogger(__name__)

ALLOWED_FLYWHEEL_DOMAINS: frozenset[str] = frozenset(
    {"blender_3d", "rust_systems", "math"}
)

# Standard Anthropic API rates in USD per 1M tokens (input, output) before the 50% Batch API discount.
_MODEL_PRICING_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-4": (15.0, 75.0),
    "claude-sonnet-4": (3.0, 15.0),
    "claude-3-7-sonnet": (3.0, 15.0),
    "claude-3-5-sonnet": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
    "claude-3-5-haiku": (0.80, 4.0),
}
_DEFAULT_PRICING_PER_MTOK: tuple[float, float] = (3.0, 15.0)

_INT_DTYPES = frozenset(
    {
        mx.int8,
        mx.int16,
        mx.int32,
        mx.int64,
        mx.uint8,
        mx.uint16,
        mx.uint32,
        mx.uint64,
    }
)


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via a same-directory temp file and replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def ste_group_quantize_4bit(w: mx.array, group_size: int = 64) -> mx.array:
    """Affine per-group 4-bit fake quantization with Straight-Through Estimator.

    Matches MLX ``mx.quantize(..., bits=4, mode="affine")`` semantics: each
    group maps into unsigned levels ``[0, 15]`` via
    ``q = round(clip((w - lo) / scale, 0, 15))`` and
    ``w_q = q * scale + lo`` where ``scale = (hi - lo) / 15``.

    Forward outputs match exact 4-bit quantized levels, while backward gradients
    flow directly into ``w`` via ``w + mx.stop_gradient(w_q - w)``.
    """
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if w.size == 0:
        return w

    orig_dtype = w.dtype
    orig_shape = w.shape
    squeeze_scalar = w.ndim == 0

    w_work = w.reshape((1,)) if squeeze_scalar else w
    w_f32 = w_work.astype(mx.float32)

    last_dim = w_f32.shape[-1]
    rem = last_dim % group_size
    if rem != 0:
        pad = group_size - rem
        pad_width = [(0, 0)] * (w_f32.ndim - 1) + [(0, pad)]
        w_padded = mx.pad(w_f32, pad_width)
        mask_padded = mx.pad(mx.ones(w_f32.shape, dtype=mx.float32), pad_width)
        padded_dim = last_dim + pad
    else:
        w_padded = w_f32
        mask_padded = mx.ones(w_f32.shape, dtype=mx.float32)
        padded_dim = last_dim

    leading_shape = w_f32.shape[:-1]
    num_groups = padded_dim // group_size
    grouped = w_padded.reshape(*leading_shape, num_groups, group_size)
    group_mask = (
        mask_padded.reshape(*leading_shape, num_groups, group_size) > 0.5
    )

    pos_inf = mx.array(float("inf"), dtype=mx.float32)
    neg_inf = mx.array(float("-inf"), dtype=mx.float32)
    lo = mx.min(mx.where(group_mask, grouped, pos_inf), axis=-1, keepdims=True)
    hi = mx.max(mx.where(group_mask, grouped, neg_inf), axis=-1, keepdims=True)
    span = hi - lo
    scale = mx.where(span > 1e-30, span / 15.0, mx.array(1.0, dtype=mx.float32))
    q_int = mx.round(mx.clip((grouped - lo) / scale, 0.0, 15.0))
    w_q_grouped = q_int * scale + lo

    w_q_padded = w_q_grouped.reshape(*leading_shape, padded_dim)
    if rem != 0:
        slices = (slice(None),) * (w_q_padded.ndim - 1) + (slice(0, last_dim),)
        w_q_f32 = w_q_padded[slices]
    else:
        w_q_f32 = w_q_padded

    if squeeze_scalar:
        w_q_f32 = w_q_f32.reshape(orig_shape)

    w_q = w_q_f32.astype(orig_dtype)
    return w + mx.stop_gradient(w_q - w)


class QatLinear(nn.Module):
    """Drop-in linear layer with toggleable STE 4-bit quantization-aware training."""

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        bias: bool = True,
        group_size: int = 64,
        qat_enabled: bool = False,
    ) -> None:
        super().__init__()
        if group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {group_size}")

        scale = math.sqrt(1.0 / max(1, input_dims))
        self.weight = mx.random.uniform(
            low=-scale,
            high=scale,
            shape=(output_dims, input_dims),
        )
        if bias:
            self.bias = mx.random.uniform(
                low=-scale,
                high=scale,
                shape=(output_dims,),
            )
        self.group_size = int(group_size)
        self.qat_enabled = bool(qat_enabled)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        group_size: int = 64,
        qat_enabled: bool = False,
    ) -> QatLinear:
        """Construct a ``QatLinear`` wrapping an existing ``nn.Linear`` layer."""
        out_dims, in_dims = linear.weight.shape
        has_bias = "bias" in linear
        layer = cls(
            input_dims=in_dims,
            output_dims=out_dims,
            bias=has_bias,
            group_size=group_size,
            qat_enabled=qat_enabled,
        )
        layer.weight = linear.weight
        if has_bias:
            layer.bias = linear.bias
        return layer

    def effective_weight(self) -> mx.array:
        """Return quantized STE weight when QAT is enabled, otherwise full precision."""
        if self.qat_enabled:
            return ste_group_quantize_4bit(self.weight, group_size=self.group_size)
        return self.weight

    def quantization_error_rmse(self) -> float:
        """Compute root-mean-square 4-bit quantization error of this layer's weights."""
        w_f32 = self.weight.astype(mx.float32)
        w_q = ste_group_quantize_4bit(w_f32, group_size=self.group_size)
        rmse = mx.sqrt(mx.mean((w_f32 - w_q) ** 2))
        mx.eval(rmse)
        return float(rmse.item())

    def __call__(self, x: mx.array) -> mx.array:
        w = self.effective_weight()
        y = x @ w.T
        if "bias" in self:
            y = y + self.bias
        return y


def set_qat_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle ``qat_enabled`` across all ``QatLinear`` layers in ``model``."""
    count = 0
    for module in model.modules():
        if isinstance(module, QatLinear):
            module.qat_enabled = bool(enabled)
            count += 1
    return count


def measure_model_quant_rmse(model: nn.Module, group_size: int = 64) -> float:
    """Measure average 4-bit quantization RMSE across ``QatLinear`` or 2D weights."""
    qat_layers = [m for m in model.modules() if isinstance(m, QatLinear)]
    if qat_layers:
        errors = [layer.quantization_error_rmse() for layer in qat_layers]
        return sum(errors) / len(errors)

    sq_errors: list[mx.array] = []
    for _, param in tree_flatten(model.trainable_parameters()):
        if param.ndim >= 2:
            w_f32 = param.astype(mx.float32)
            w_q = ste_group_quantize_4bit(w_f32, group_size=group_size)
            sq_errors.append(mx.sqrt(mx.mean((w_f32 - w_q) ** 2)))
    if not sq_errors:
        return 0.0
    mx.eval(*sq_errors)
    return float(sum(float(e.item()) for e in sq_errors) / len(sq_errors))


def _call_batch_fn(
    batch_fn: Callable[..., tuple[mx.array, mx.array]],
    step: int,
    accepts_step: bool,
) -> tuple[mx.array, mx.array]:
    if accepts_step:
        return batch_fn(step)
    return batch_fn()


def _default_loss_fn(model: nn.Module, x: mx.array, y: mx.array) -> mx.array:
    preds = model(x)
    if y.dtype in _INT_DTYPES:
        return nn.losses.cross_entropy(preds, y, reduction="mean")
    return mx.mean((preds - y) ** 2)


def run_qat_cooldown_steps(
    model: nn.Module,
    batch_fn: Callable[..., tuple[mx.array, mx.array]],
    steps: int = 6,
    lr: float = 1e-3,
    *,
    group_size: int = 64,
    weight_decay: float = 0.0,
    loss_fn: Callable[[nn.Module, mx.array, mx.array], mx.array] | None = None,
    eval_batch_fn: Callable[..., tuple[mx.array, mx.array]] | None = None,
) -> dict[str, Any]:
    """Run STE 4-bit QAT WSD decay cooldown steps and return loss/RMSE diagnostics.

    When ``eval_batch_fn`` is supplied, loss before/after is measured on that
    held-out batch instead of reusing a training batch.
    """
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if lr <= 0.0:
        raise ValueError(f"lr must be positive, got {lr}")

    set_qat_enabled(model, True)
    active_loss_fn = loss_fn or _default_loss_fn

    sig = inspect.signature(batch_fn)
    positional_params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    accepts_step = len(positional_params) >= 1

    if eval_batch_fn is not None:
        eval_sig = inspect.signature(eval_batch_fn)
        eval_positional = [
            p
            for p in eval_sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        eval_x, eval_y = _call_batch_fn(eval_batch_fn, 0, len(eval_positional) >= 1)
    else:
        eval_x, eval_y = _call_batch_fn(batch_fn, 0, accepts_step)
    loss_before_arr = active_loss_fn(model, eval_x, eval_y)
    mx.eval(loss_before_arr)
    loss_before = float(loss_before_arr.item())
    quant_rmse_before = measure_model_quant_rmse(model, group_size=group_size)

    optimizer = optim.AdamW(learning_rate=lr, weight_decay=weight_decay)
    loss_and_grad = nn.value_and_grad(model, active_loss_fn)

    loss_history: list[float] = []
    for step in range(steps):
        bx, by = _call_batch_fn(batch_fn, step, accepts_step)
        progress = step / max(1, steps)
        # Cosine WSD decay annealing from lr down to 0.1 * lr over cooldown steps.
        step_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        optimizer.learning_rate = step_lr
        step_loss, grads = loss_and_grad(model, bx, by)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, step_loss)
        loss_history.append(float(step_loss.item()))

    loss_after_arr = active_loss_fn(model, eval_x, eval_y)
    mx.eval(loss_after_arr)
    loss_after = float(loss_after_arr.item())
    quant_rmse_after = measure_model_quant_rmse(model, group_size=group_size)

    return {
        "loss_before": loss_before,
        "loss_after": loss_after,
        "quant_rmse_before": quant_rmse_before,
        "quant_rmse_after": quant_rmse_after,
        "steps": steps,
        "loss_history": loss_history,
    }


@dataclass(frozen=True)
class FlywheelTask:
    """Distillation prompt task paired with an execution/verification spec."""

    task_id: str
    domain: str
    prompt: str
    verifier_spec: dict[str, Any] = field(default_factory=dict)
    max_tokens: int = 2048
    system: str | None = None

    def __post_init__(self) -> None:
        if not self.task_id:
            raise ValueError("task_id must be non-empty")
        if self.domain not in ALLOWED_FLYWHEEL_DOMAINS:
            raise ValueError(
                f"domain must be one of {sorted(ALLOWED_FLYWHEEL_DOMAINS)}, got {self.domain!r}"
            )
        if self.max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {self.max_tokens}")


def _resolve_model_pricing(model: str) -> tuple[float, float]:
    lower = model.lower()
    for prefix, rates in _MODEL_PRICING_PER_MTOK.items():
        if prefix in lower:
            return rates
    return _DEFAULT_PRICING_PER_MTOK


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type", "text") == "text" and isinstance(block.get("text"), str):
                    parts.append(block["text"])
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return ""


def _extract_usage_tokens(item: dict[str, Any]) -> tuple[int, int] | None:
    """Extract ``(input_tokens, output_tokens)`` from a batch result when reported."""
    candidates: list[Any] = []
    result_obj = item.get("result")
    if isinstance(result_obj, dict):
        message = result_obj.get("message")
        if isinstance(message, dict):
            candidates.append(message.get("usage"))
        candidates.append(result_obj.get("usage"))
    candidates.append(item.get("usage"))
    for usage in candidates:
        if not isinstance(usage, dict):
            continue
        in_tokens = usage.get("input_tokens", usage.get("prompt_tokens"))
        out_tokens = usage.get("output_tokens", usage.get("completion_tokens"))
        if isinstance(in_tokens, (int, float)) and isinstance(out_tokens, (int, float)):
            return int(in_tokens), int(out_tokens)
    return None


def _extract_batch_candidate(
    item: dict[str, Any],
    task_registry: dict[str, FlywheelTask],
) -> tuple[dict[str, Any], bool, str | None]:
    task_id = str(item.get("custom_id") or item.get("task_id") or "")
    registered = task_registry.get(task_id)

    domain = str(item.get("domain") or (registered.domain if registered else "unknown"))
    prompt = str(item.get("prompt") or (registered.prompt if registered else ""))
    verifier_spec = item.get("verifier_spec")
    if verifier_spec is None:
        verifier_spec = registered.verifier_spec if registered else {}

    completion = ""
    status_ok = True
    error_reason: str | None = None

    result_obj = item.get("result")
    if isinstance(result_obj, dict):
        result_type = str(result_obj.get("type", "succeeded"))
        if result_type != "succeeded":
            status_ok = False
            error_reason = f"batch_status:{result_type}"
        else:
            message = result_obj.get("message")
            if isinstance(message, dict):
                completion = _extract_text_from_content(message.get("content"))
            if not completion:
                completion = (
                    _extract_text_from_content(result_obj.get("content"))
                    or str(result_obj.get("completion") or result_obj.get("text") or "")
                )
    else:
        for key in ("completion", "response", "output", "text"):
            val = item.get(key)
            if isinstance(val, str) and val:
                completion = val
                break
        if not completion and "content" in item:
            completion = _extract_text_from_content(item.get("content"))

    if status_ok and not completion.strip():
        status_ok = False
        error_reason = "empty_completion"

    candidate = {
        "task_id": task_id,
        "domain": domain,
        "prompt": prompt,
        "completion": completion,
        "response": completion,
        "text": completion,
        "verifier_spec": dict(verifier_spec) if isinstance(verifier_spec, dict) else {},
        "raw": item,
    }
    return candidate, status_ok, error_reason


def _invoke_verifier(
    verifier_fn: Callable[..., Any],
    candidate: dict[str, Any],
) -> tuple[bool, dict[str, Any]]:
    sig = inspect.signature(verifier_fn)
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) >= 2:
        raw_verdict = verifier_fn(candidate["completion"], candidate["verifier_spec"])
    else:
        raw_verdict = verifier_fn(candidate)

    if isinstance(raw_verdict, bool):
        return raw_verdict, {"passed": raw_verdict}
    if isinstance(raw_verdict, dict):
        passed = bool(raw_verdict.get("passed", False))
        details = dict(raw_verdict)
        details["passed"] = passed
        return passed, details
    if hasattr(raw_verdict, "passed"):
        passed = bool(getattr(raw_verdict, "passed"))
        details = asdict(raw_verdict) if hasattr(raw_verdict, "__dataclass_fields__") else {"passed": passed}
        details["passed"] = passed
        return passed, details
    if hasattr(raw_verdict, "execution_ok"):
        passed = bool(getattr(raw_verdict, "execution_ok"))
        details = asdict(raw_verdict) if hasattr(raw_verdict, "__dataclass_fields__") else {"execution_ok": passed}
        details["passed"] = passed
        return passed, details

    passed = bool(raw_verdict)
    return passed, {"passed": passed}


class VerifiedBatchFlywheel:
    """Overnight verified Claude Message Batches API distillation flywheel."""

    def __init__(
        self,
        *,
        monthly_budget_usd: float = 200.0,
        spent_usd: float = 0.0,
        batch_discount: float = 0.5,
        default_model: str = "claude-sonnet-4-20250514",
        default_max_tokens: int = 2048,
    ) -> None:
        if monthly_budget_usd < 0.0:
            raise ValueError(f"monthly_budget_usd must be >= 0, got {monthly_budget_usd}")
        if spent_usd < 0.0:
            raise ValueError(f"spent_usd must be >= 0, got {spent_usd}")
        if not (0.0 < batch_discount <= 1.0):
            raise ValueError(f"batch_discount must be in (0, 1], got {batch_discount}")

        self.monthly_budget_usd = float(monthly_budget_usd)
        self.spent_usd = float(spent_usd)
        self.batch_discount = float(batch_discount)
        self.default_model = default_model
        self.default_max_tokens = int(default_max_tokens)
        self._task_registry: dict[str, FlywheelTask] = {}
        self.skipped_task_ids: list[str] = []
        self._pending_estimates: dict[str, dict[str, Any]] = {}

    @property
    def remaining_budget_usd(self) -> float:
        return max(0.0, self.monthly_budget_usd - self.spent_usd)

    def estimate_request_cost_usd(
        self,
        prompt: str,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        system: str | None = None,
    ) -> float:
        """Estimate bounded USD cost for one batch request using 50%-off batch pricing."""
        active_model = model or self.default_model
        active_max_tokens = max_tokens if max_tokens is not None else self.default_max_tokens
        in_rate, out_rate = _resolve_model_pricing(active_model)

        est_input_tokens = max(1, (len(prompt) + len(system or "")) // 4)
        est_output_tokens = max(1, active_max_tokens)
        standard_usd = (est_input_tokens / 1_000_000.0) * in_rate + (
            est_output_tokens / 1_000_000.0
        ) * out_rate
        return standard_usd * self.batch_discount

    def budget_summary(self) -> dict[str, Any]:
        return {
            "monthly_budget_usd": self.monthly_budget_usd,
            "spent_usd": round(self.spent_usd, 6),
            "remaining_usd": round(self.remaining_budget_usd, 6),
            "batch_discount": self.batch_discount,
            "skipped_count": len(self.skipped_task_ids),
        }

    def build_batch_requests(
        self,
        tasks: Sequence[FlywheelTask],
        model: str | None = None,
        *,
        max_tokens: int | None = None,
        out_jsonl_path: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        """Build 50%-off Anthropic Message Batches JSONL payloads bounded by monthly USD cap."""
        active_model = model or self.default_model
        requests: list[dict[str, Any]] = []

        for task in tasks:
            req_max_tokens = max_tokens if max_tokens is not None else task.max_tokens
            est_cost = self.estimate_request_cost_usd(
                task.prompt,
                model=active_model,
                max_tokens=req_max_tokens,
                system=task.system,
            )
            if self.spent_usd + est_cost > self.monthly_budget_usd + 1e-12:
                self.skipped_task_ids.append(task.task_id)
                logger.info(
                    "Skipping task %s: estimated cost $%.5f exceeds remaining budget $%.5f",
                    task.task_id,
                    est_cost,
                    self.remaining_budget_usd,
                )
                continue

            self.spent_usd += est_cost
            self._task_registry[task.task_id] = task
            self._pending_estimates[task.task_id] = {
                "est_cost": est_cost,
                "model": active_model,
            }

            params: dict[str, Any] = {
                "model": active_model,
                "max_tokens": req_max_tokens,
                "messages": [{"role": "user", "content": task.prompt}],
            }
            if task.system:
                params["system"] = task.system

            requests.append(
                {
                    "custom_id": task.task_id,
                    "params": params,
                }
            )

        if out_jsonl_path is not None:
            jsonl_body = "\n".join(json.dumps(req, ensure_ascii=False) for req in requests)
            if jsonl_body:
                jsonl_body += "\n"
            _atomic_write_text(Path(out_jsonl_path), jsonl_body)

        return requests

    def ingest_and_verify_batch_results(
        self,
        raw_results: Iterable[dict[str, Any]],
        verifier_fn: Callable[..., Any],
        out_shards_dir: str | Path,
        tokenizer: Any = None,
        *,
        shard_tokens: int = 1_000_000,
        append_eos: bool = False,
    ) -> dict[str, Any]:
        """Verify batch completions, retain only passing traces, write JSONL and optional .bin shards."""
        out_dir = Path(out_shards_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        total = 0
        accepted = 0
        rejected = 0
        reconciled_batches = 0
        reconciled_usd = 0.0
        rejection_reasons: dict[str, int] = {}
        verified_records: list[dict[str, Any]] = []

        for item in raw_results:
            total += 1
            # Reconcile the actual billed token usage against the estimate
            # reserved when the batch request was built.
            item_task_id = str(item.get("custom_id") or item.get("task_id") or "")
            usage = _extract_usage_tokens(item)
            pending = self._pending_estimates.pop(item_task_id, None)
            if usage is not None and pending is not None:
                in_tokens, out_tokens = usage
                in_rate, out_rate = _resolve_model_pricing(str(pending["model"]))
                actual_cost = (
                    (in_tokens / 1_000_000.0) * in_rate
                    + (out_tokens / 1_000_000.0) * out_rate
                ) * self.batch_discount
                self.spent_usd = max(
                    0.0, self.spent_usd + actual_cost - float(pending["est_cost"])
                )
                reconciled_batches += 1
                reconciled_usd += actual_cost

            candidate, status_ok, extract_error = _extract_batch_candidate(
                item,
                self._task_registry,
            )
            if not status_ok:
                rejected += 1
                reason = extract_error or "invalid_batch_result"
                rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
                continue

            passed, details = _invoke_verifier(verifier_fn, candidate)
            if not passed:
                rejected += 1
                reason = str(
                    details.get("reason")
                    or details.get("error")
                    or "verification_failed"
                )
                rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
                continue

            prompt = candidate["prompt"]
            completion = candidate["completion"]
            trace_text = (
                f"<|user|>\n{prompt}\n<|assistant|>\n{completion}<|eos|>"
                if prompt
                else completion
            )
            verified_records.append(
                {
                    "task_id": candidate["task_id"],
                    "domain": candidate["domain"],
                    "prompt": prompt,
                    "completion": completion,
                    "text": trace_text,
                    "passed": True,
                    "verifier": details,
                }
            )
            accepted += 1

        pass_rate = (accepted / total) if total > 0 else 0.0
        logger.info(
            "Batch verification complete: accepted=%d rejected=%d total=%d pass_rate=%.3f",
            accepted,
            rejected,
            total,
            pass_rate,
        )

        verified_jsonl_path = out_dir / "verified_traces.jsonl"
        jsonl_content = "\n".join(
            json.dumps(rec, ensure_ascii=False) for rec in verified_records
        )
        if jsonl_content:
            jsonl_content += "\n"
        _atomic_write_text(verified_jsonl_path, jsonl_content)

        shards_manifest: dict[str, Any] | None = None
        if tokenizer is not None:
            shards_manifest = tokenizer.pack_binary_shards(
                [rec["text"] for rec in verified_records],
                out_dir=out_dir,
                shard_tokens=shard_tokens,
                append_eos=append_eos,
            )
            manifest_path = out_dir / "shards_manifest.json"
            _atomic_write_text(
                manifest_path,
                json.dumps(shards_manifest, indent=2) + "\n",
            )

        return {
            "total": total,
            "accepted": accepted,
            "rejected": rejected,
            "pass_rate": pass_rate,
            "rejection_reasons": rejection_reasons,
            "verified_jsonl_path": str(verified_jsonl_path),
            "shards_manifest": shards_manifest,
            "reconciled_batches": reconciled_batches,
            "reconciled_usd": round(reconciled_usd, 6),
            "spent_usd": round(self.spent_usd, 6),
        }


__all__ = [
    "ALLOWED_FLYWHEEL_DOMAINS",
    "FlywheelTask",
    "QatLinear",
    "VerifiedBatchFlywheel",
    "measure_model_quant_rmse",
    "run_qat_cooldown_steps",
    "set_qat_enabled",
    "ste_group_quantize_4bit",
]
