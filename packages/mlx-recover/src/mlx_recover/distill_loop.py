"""Progressive Loop ILSD Distillation and synthetic Relativity EGM fixtures.

Implements Tier-2 (LT2) progressive loop curriculum distillation in pure MLX:
- ``ProgressiveLoopCurriculum``: ramps active loop count ``K = 2 -> 4 -> 8``
  across training progress (``0%..30%``, ``30%..65%``, ``65%..100%``).
- ``compute_lt2_distill_loss``: multi-target distillation loss combining
  teacher KL (``L_kl``), Intra-Loop Self-Distillation (``L_ilsd``) aligning
  intermediate loops ``k < K`` with ``stop_gradient(student_K)``, and
  Relativity EGM energy minimization (``L_egm``).
- ``ProgressiveLoopDistiller``: composes ``MuonAdamWHybrid``, ``WsdScheduler``,
  and ``ProgressiveLoopCurriculum`` for any looped spine exposing
  ``forward_looped(tokens, rel_coords=None, num_loops=K, return_all_loops=True)``.
- Synthetic sanity fixtures (toy MLPs, NOT architectural superiority evidence
  about ``SomaLt2EgmModel`` or ``RelativityEgmBlock``):
  - ``run_zero_shot_structural_scaling_benchmark``
  - ``run_bidirectional_repair_benchmark``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_map

from mlx_recover.mlx_muon import MuonAdamWHybrid, WsdScheduler

try:
    from mlx_recover.soma_spine_config import (
        LT2_PRESETS,
        RelativityEgmBlock,
        SomaLt2EgmModel,
    )
except ImportError:  # pragma: no cover - optional sibling module
    LT2_PRESETS = None
    RelativityEgmBlock = None
    SomaLt2EgmModel = None


@dataclass(frozen=True)
class ProgressiveLoopCurriculum:
    """Curriculum mapping training progress ``step / total_steps`` to loop count ``K``.

    Schedule:
    - ``0%..30%`` (``progress < 0.30``) -> ``K = 2``
    - ``30%..65%`` (``0.30 <= progress < 0.65``) -> ``K = 4``
    - ``65%..100%`` (``progress >= 0.65``) -> ``K = 8``
    """

    total_steps: int
    stage1_end: float = 0.30
    stage2_end: float = 0.65
    loops_stage1: int = 2
    loops_stage2: int = 4
    loops_stage3: int = 8

    def __post_init__(self) -> None:
        if self.total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {self.total_steps}")
        if not (0.0 <= self.stage1_end <= self.stage2_end <= 1.0):
            raise ValueError(
                f"Expected 0 <= stage1_end <= stage2_end <= 1, got "
                f"({self.stage1_end}, {self.stage2_end})"
            )

    def progress_at(self, step: int) -> float:
        """Return bounded progress in ``[0.0, 1.0]`` for ``step``."""
        if step < 0:
            raise ValueError(f"step must be >= 0, got {step}")
        return min(1.0, float(step) / float(self.total_steps))

    def loops_for_step(self, step: int) -> int:
        """Return active loop count ``K`` for training ``step``."""
        progress = self.progress_at(step)
        if progress < self.stage1_end:
            return self.loops_stage1
        if progress < self.stage2_end:
            return self.loops_stage2
        return self.loops_stage3

    def __call__(self, step: int) -> int:
        return self.loops_for_step(step)


def _kl_divergence(
    student_logits: mx.array,
    teacher_logits: mx.array,
    temperature: float = 2.0,
    teacher_indices: mx.array | None = None,
    loss_mask: mx.array | None = None,
) -> mx.array:
    """Compute temperature-scaled ``KL(p_teacher || q_student)``.

    Supports both dense ``teacher_logits`` of shape ``(..., vocab)`` and
    sparse top-k ``teacher_logits`` of shape ``(..., top_k)`` accompanied by
    integer ``teacher_indices`` of shape ``(..., top_k)``.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")

    inv_t = 1.0 / float(temperature)
    s_scaled = student_logits.astype(mx.float32) * inv_t
    log_q = s_scaled - mx.logsumexp(s_scaled, axis=-1, keepdims=True)

    t_scaled = teacher_logits.astype(mx.float32) * inv_t
    log_p = t_scaled - mx.logsumexp(t_scaled, axis=-1, keepdims=True)
    p = mx.exp(log_p)

    if teacher_indices is not None:
        log_q_sel = mx.take_along_axis(
            log_q, teacher_indices.astype(mx.int32), axis=-1
        )
        kl = mx.sum(p * (log_p - log_q_sel), axis=-1)
    else:
        kl = mx.sum(p * (log_p - log_q), axis=-1)

    kl = mx.maximum(kl, 0.0) * (float(temperature) ** 2)

    if loss_mask is not None:
        mask = loss_mask.astype(mx.float32)
        denom = mx.maximum(mx.sum(mask), mx.array(1.0, dtype=mx.float32))
        return mx.sum(kl * mask) / denom
    return mx.mean(kl)


def _extract_loop_sequence(loop_logits: Any) -> list[mx.array]:
    """Normalize ``loop_logits`` (sequence or stacked tensor) into a list."""
    if loop_logits is None:
        return []
    if isinstance(loop_logits, mx.array):
        if loop_logits.ndim >= 3 and loop_logits.shape[0] > 0:
            return [loop_logits[i] for i in range(loop_logits.shape[0])]
        return [loop_logits]
    return list(loop_logits)


def compute_lt2_distill_loss(
    model_output: dict[str, Any],
    teacher_logits: mx.array,
    temperature: float = 2.0,
    lambda_ilsd: float = 0.5,
    lambda_egm: float = 0.05,
    teacher_indices: mx.array | None = None,
    loss_mask: mx.array | None = None,
) -> tuple[mx.array, dict[str, mx.array]]:
    """Compute Multi-Target ILSD + Relativity EGM distillation loss.

    Components:
    - ``l_kl``: KL divergence between final loop ``student_K`` logits and teacher logits.
    - ``l_ilsd``: Intra-Loop Self-Distillation KL forcing intermediate loops
      ``k < K`` to match ``stop_gradient(student_K)`` logits.
    - ``l_egm``: Mean Relativity EGM energy driving ``grad E = 0``.

    Total loss:
    ``total_loss = l_kl + lambda_ilsd * l_ilsd + lambda_egm * l_egm``.
    """
    student_final = model_output["logits"]
    l_kl = _kl_divergence(
        student_final,
        teacher_logits,
        temperature=temperature,
        teacher_indices=teacher_indices,
        loss_mask=loss_mask,
    )

    loops = _extract_loop_sequence(model_output.get("loop_logits"))
    if len(loops) > 1:
        target_final = mx.stop_gradient(loops[-1])
        ilsd_terms = [
            _kl_divergence(
                inter_logits,
                target_final,
                temperature=temperature,
                teacher_indices=None,
                loss_mask=loss_mask,
            )
            for inter_logits in loops[:-1]
        ]
        l_ilsd = mx.mean(mx.stack(ilsd_terms))
    else:
        l_ilsd = mx.array(0.0, dtype=mx.float32)

    egm_raw = model_output.get("egm_energy")
    if egm_raw is None:
        l_egm = mx.array(0.0, dtype=mx.float32)
    else:
        egm_arr = egm_raw if isinstance(egm_raw, mx.array) else mx.array(egm_raw, dtype=mx.float32)
        l_egm = mx.mean(egm_arr.astype(mx.float32))

    total_loss = l_kl + float(lambda_ilsd) * l_ilsd + float(lambda_egm) * l_egm
    return total_loss, {
        "l_kl": l_kl,
        "l_ilsd": l_ilsd,
        "l_egm": l_egm,
    }


def _clip_grad_norm(grads: Any, max_norm: float) -> Any:
    """Bound global L2 gradient norm to ``max_norm``."""
    flat = tree_flatten(grads)
    if not flat:
        return grads
    sq_sum = mx.array(0.0, dtype=mx.float32)
    for _, g in flat:
        gf = g.astype(mx.float32)
        sq_sum = sq_sum + mx.sum(gf * gf)
    norm = mx.sqrt(sq_sum)
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), float(max_norm) / (norm + 1e-6))
    return tree_map(lambda g: g * scale.astype(g.dtype), grads)


class ProgressiveLoopDistiller:
    """Progressive LT2 loop distiller composing MuonAdamW + WSD + loop curriculum."""

    def __init__(
        self,
        model: nn.Module,
        total_steps: int,
        *,
        peak_lr: float = 3e-3,
        min_lr: float = 1e-4,
        warmup_steps: int | None = None,
        decay_steps: int | None = None,
        temperature: float = 2.0,
        lambda_ilsd: float = 0.5,
        lambda_egm: float = 0.05,
        muon_lr_scale: float = 1.0,
        weight_decay: float = 0.01,
        grad_clip_norm: float | None = 1.0,
        curriculum: ProgressiveLoopCurriculum | None = None,
        scheduler: WsdScheduler | None = None,
        optimizer: MuonAdamWHybrid | None = None,
    ) -> None:
        if not hasattr(model, "forward_looped"):
            raise TypeError("model must expose forward_looped(tokens, rel_coords=None, num_loops=K, return_all_loops=True)")

        self.model = model
        self.total_steps = int(total_steps)
        self.temperature = float(temperature)
        self.lambda_ilsd = float(lambda_ilsd)
        self.lambda_egm = float(lambda_egm)
        self.grad_clip_norm = grad_clip_norm

        self.curriculum = curriculum or ProgressiveLoopCurriculum(total_steps=self.total_steps)

        if scheduler is None:
            if warmup_steps is None:
                warmup_steps = 0 if self.total_steps <= 10 else max(1, self.total_steps // 10)
            if decay_steps is None:
                remaining = max(0, self.total_steps - warmup_steps)
                decay_steps = min(remaining, max(1, self.total_steps // 5)) if self.total_steps >= 5 else 0
            scheduler = WsdScheduler(
                peak_lr=peak_lr,
                total_steps=self.total_steps,
                warmup_steps=warmup_steps,
                decay_steps=decay_steps,
                min_lr=min_lr,
                decay_type="cosine",
            )
        self.scheduler = scheduler

        self.optimizer = optimizer or MuonAdamWHybrid(
            lr=peak_lr,
            scheduler=self.scheduler,
            muon_lr_scale=muon_lr_scale,
            weight_decay=weight_decay,
        )
        self._step = 0

    @property
    def current_step(self) -> int:
        return self._step

    def train_step(
        self,
        tokens: mx.array,
        teacher_logits: mx.array,
        *,
        step: int | None = None,
        rel_coords: mx.array | None = None,
        teacher_indices: mx.array | None = None,
        loss_mask: mx.array | None = None,
    ) -> dict[str, float | int]:
        """Run a single progressive ILSD + EGM distillation step."""
        active_step = self._step if step is None else int(step)
        k_loops = self.curriculum.loops_for_step(active_step)

        def loss_fn(model: nn.Module) -> tuple[mx.array, dict[str, mx.array]]:
            out = model.forward_looped(
                tokens,
                rel_coords=rel_coords,
                num_loops=k_loops,
                return_all_loops=True,
            )
            return compute_lt2_distill_loss(
                out,
                teacher_logits,
                temperature=self.temperature,
                lambda_ilsd=self.lambda_ilsd,
                lambda_egm=self.lambda_egm,
                teacher_indices=teacher_indices,
                loss_mask=loss_mask,
            )

        value_and_grad_fn = nn.value_and_grad(self.model, loss_fn)
        (total_loss, aux), grads = value_and_grad_fn(self.model)

        if self.grad_clip_norm is not None:
            grads = _clip_grad_norm(grads, self.grad_clip_norm)

        lr_info = self.optimizer.step(self.model, grads, active_step)
        mx.eval(
            total_loss,
            aux["l_kl"],
            aux["l_ilsd"],
            aux["l_egm"],
            self.model.parameters(),
        )

        if step is None:
            self._step += 1
        else:
            self._step = max(self._step, active_step + 1)

        return {
            "step": active_step,
            "k_loops": k_loops,
            "total_loss": float(total_loss.item()),
            "l_kl": float(aux["l_kl"].item()),
            "l_ilsd": float(aux["l_ilsd"].item()),
            "l_egm": float(aux["l_egm"].item()),
            "lr": float(lr_info["lr"]),
        }

    def train(
        self,
        batches: Iterable[Any],
        num_steps: int | None = None,
    ) -> list[dict[str, float | int]]:
        """Run distillation across ``batches`` (cycling if ``num_steps`` exceeds len)."""
        batch_list = list(batches)
        if not batch_list:
            raise ValueError("batches must not be empty")

        steps_to_run = len(batch_list) if num_steps is None else int(num_steps)
        if steps_to_run < 1:
            raise ValueError(f"num_steps must be >= 1, got {steps_to_run}")

        history: list[dict[str, float | int]] = []
        for idx in range(steps_to_run):
            batch = batch_list[idx % len(batch_list)]
            if isinstance(batch, dict):
                metrics = self.train_step(
                    batch["tokens"],
                    batch["teacher_logits"],
                    rel_coords=batch.get("rel_coords"),
                    teacher_indices=batch.get("teacher_indices"),
                    loss_mask=batch.get("loss_mask"),
                )
            else:
                tokens, teacher_logits = batch
                metrics = self.train_step(tokens, teacher_logits)
            history.append(metrics)
        return history


# ---------------------------------------------------------------------------
# Synthetic Relativity Sanity Fixtures (toy MLPs, not model benchmarks)
# ---------------------------------------------------------------------------

_PRIMITIVE_SPECS: tuple[tuple[int, int], ...] = (
    (1, 1),  # u8 / i8
    (2, 2),  # u16 / i16
    (4, 4),  # u32 / f32
    (8, 8),  # u64 / usize / f64
)


def _align_up(offset: int, align: int) -> int:
    rem = offset % align
    return offset if rem == 0 else offset + (align - rem)


def _compute_struct_layout(
    field_type_ids: Sequence[int],
) -> tuple[list[int], list[int], int]:
    """Compute exact C/Rust ABI field byte offsets, pads, and total byte size."""
    offsets: list[int] = []
    pads: list[int] = []
    cursor = 0
    max_align = 1
    for tid in field_type_ids:
        size, align = _PRIMITIVE_SPECS[tid]
        max_align = max(max_align, align)
        aligned = _align_up(cursor, align)
        pads.append(aligned - cursor)
        offsets.append(aligned)
        cursor = aligned + size
    total_size = _align_up(cursor, max_align)
    return offsets, pads, total_size


def _generate_struct_dataset(
    rng: np.random.Generator,
    count: int,
    min_bytes: int,
    max_bytes: int,
    nested: bool = False,
) -> list[dict[str, Any]]:
    """Deterministically generate C/Rust flat or nested struct layouts."""
    samples: list[dict[str, Any]] = []
    attempts = 0
    while len(samples) < count and attempts < count * 80:
        attempts += 1
        if not nested:
            num_fields = int(rng.integers(3, 9))
            type_ids = [int(x) for x in rng.integers(0, len(_PRIMITIVE_SPECS), size=num_fields)]
        else:
            # Compose 3 to 5 nested sub-structs, preserving each sub-struct's ABI alignment.
            num_subs = int(rng.integers(3, 6))
            type_ids = []
            for _ in range(num_subs):
                sub_len = int(rng.integers(3, 6))
                sub_fields = [int(x) for x in rng.integers(0, len(_PRIMITIVE_SPECS), size=sub_len)]
                type_ids.extend(sub_fields)
        offsets, pads, total_size = _compute_struct_layout(type_ids)
        if min_bytes <= total_size <= max_bytes:
            samples.append(
                {
                    "type_ids": type_ids,
                    "offsets": offsets,
                    "pads": pads,
                    "total_size": total_size,
                }
            )
    if len(samples) < count:
        raise RuntimeError(
            f"Generated only {len(samples)}/{count} structs in [{min_bytes}, {max_bytes}] bytes"
        )
    return samples


class _RelPaddingEgmNet(nn.Module):
    """Translation-invariant relative-coordinate EGM edge predictor for byte padding."""

    def __init__(self, hidden_dim: int = 32) -> None:
        super().__init__()
        # Input: 8-dim residue one-hot (prev_end % 8) + 4-dim field alignment/type one-hot.
        self.fc1 = nn.Linear(12, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, 8)

    def __call__(self, rel_features: mx.array) -> mx.array:
        h = nn.gelu(self.fc1(rel_features))
        h = h + nn.gelu(self.fc2(h))
        return self.head(h)

    def egm_relax_offsets(
        self,
        type_ids: Sequence[int],
    ) -> tuple[list[int], float]:
        """Settle field byte offsets along relative edges ``i-1 -> i`` to ``grad E = 0``."""
        n = len(type_ids)
        offsets = [0] * n
        prev_end = 0
        pad_values = mx.arange(8, dtype=mx.float32)
        energy = 0.0

        for idx, tid in enumerate(type_ids):
            size, _ = _PRIMITIVE_SPECS[tid]
            if idx == 0:
                offsets[0] = 0
                prev_end = size
                continue
            residue = prev_end % 8
            feat = np.zeros((1, 12), dtype=np.float32)
            feat[0, residue] = 1.0
            feat[0, 8 + tid] = 1.0
            logits = self(mx.array(feat))
            probs = mx.softmax(logits, axis=-1)[0]
            pred_pad = int(mx.argmax(logits, axis=-1).item())
            expected_pad = float(mx.sum(probs * pad_values).item())
            offsets[idx] = prev_end + pred_pad
            # Local edge energy ||o_i - (prev_end + E[pad])||^2
            diff = float(offsets[idx] - (prev_end + expected_pad))
            energy += 0.5 * diff * diff
            prev_end = offsets[idx] + size

        return offsets, energy / max(1, n)


class _AbsPosOffsetBaseline(nn.Module):
    """Absolute-position baseline mapping ``(type_id, abs_pos)`` directly to byte offset."""

    def __init__(self, max_train_fields: int, train_max_bytes: int, d_model: int = 32) -> None:
        super().__init__()
        self.max_train_fields = max_train_fields
        self.train_max_bytes = float(train_max_bytes)
        self.type_emb = nn.Embedding(len(_PRIMITIVE_SPECS), d_model)
        self.pos_emb = nn.Embedding(max_train_fields, d_model)
        self.fc1 = nn.Linear(d_model, d_model)
        self.fc2 = nn.Linear(d_model, 1)

    def __call__(self, type_ids: mx.array, abs_pos: mx.array) -> mx.array:
        clamped_pos = mx.minimum(abs_pos, self.max_train_fields - 1)
        h = self.type_emb(type_ids) + self.pos_emb(clamped_pos)
        # Causal prefix context so the baseline observes the full preceding field
        # sequence rather than scoring each field in isolation.
        seq_len = h.shape[1]
        idx = mx.arange(seq_len, dtype=mx.float32)
        lower = (idx[None, :] <= idx[:, None]).astype(h.dtype)
        context = mx.matmul(lower[None, :, :], h) / (idx + 1.0)[None, :, None]
        h = h + context
        h = nn.gelu(self.fc1(h))
        return self.fc2(h).squeeze(-1) * self.train_max_bytes


def run_zero_shot_structural_scaling_benchmark(
    train_max_bytes: int = 32,
    test_max_bytes: int = 128,
) -> dict[str, Any]:
    """Compare zero-shot structural scaling from 16-32B layouts to 64-128B nested layouts.

    Trains:
    1. Relative-coordinate EGM offset predictor on 16..``train_max_bytes`` layouts.
    2. Absolute-position baseline on the exact same 16..``train_max_bytes`` layouts.

    This is a synthetic fixture comparing two toy MLPs on a hand-generated
    layout task. It is not evidence about ``SomaLt2EgmModel`` or
    ``RelativityEgmBlock`` architecture superiority.
    """
    mx.random.seed(42)
    rng = np.random.default_rng(42)

    train_structs = _generate_struct_dataset(
        rng, count=160, min_bytes=16, max_bytes=train_max_bytes, nested=False
    )
    test_structs = _generate_struct_dataset(
        rng, count=64, min_bytes=64, max_bytes=test_max_bytes, nested=True
    )

    # Build relative transition table from training structs.
    rel_feats_list: list[np.ndarray] = []
    rel_targets_list: list[int] = []
    max_train_fields = max(len(s["type_ids"]) for s in train_structs)

    for sample in train_structs:
        tids = sample["type_ids"]
        offs = sample["offsets"]
        pads = sample["pads"]
        for i in range(1, len(tids)):
            prev_size, _ = _PRIMITIVE_SPECS[tids[i - 1]]
            prev_end = offs[i - 1] + prev_size
            vec = np.zeros(12, dtype=np.float32)
            vec[prev_end % 8] = 1.0
            vec[8 + tids[i]] = 1.0
            rel_feats_list.append(vec)
            rel_targets_list.append(pads[i])

    rel_x = mx.array(np.stack(rel_feats_list, axis=0))
    rel_y = mx.array(np.array(rel_targets_list, dtype=np.int32))

    rel_model = _RelPaddingEgmNet(hidden_dim=32)
    rel_steps = 80
    rel_sched = WsdScheduler(peak_lr=0.05, total_steps=rel_steps, warmup_steps=0, decay_steps=16, min_lr=5e-3)
    rel_opt = MuonAdamWHybrid(lr=0.05, scheduler=rel_sched, weight_decay=0.0)

    def rel_loss_fn(model: _RelPaddingEgmNet) -> mx.array:
        logits = model(rel_x)
        return mx.mean(nn.losses.cross_entropy(logits, rel_y))

    rel_vg = nn.value_and_grad(rel_model, rel_loss_fn)
    for step in range(rel_steps):
        _, grads = rel_vg(rel_model)
        rel_opt.step(rel_model, grads, step)
        mx.eval(rel_model.parameters())

    # Train absolute-position baseline on the exact same training structs.
    abs_tids_np = np.zeros((len(train_structs), max_train_fields), dtype=np.int32)
    abs_pos_np = np.broadcast_to(
        np.arange(max_train_fields, dtype=np.int32)[None, :],
        (len(train_structs), max_train_fields),
    ).copy()
    abs_offs_np = np.zeros((len(train_structs), max_train_fields), dtype=np.float32)
    abs_mask_np = np.zeros((len(train_structs), max_train_fields), dtype=np.float32)

    for b, sample in enumerate(train_structs):
        n = len(sample["type_ids"])
        abs_tids_np[b, :n] = sample["type_ids"]
        abs_offs_np[b, :n] = sample["offsets"]
        abs_mask_np[b, :n] = 1.0

    abs_tids = mx.array(abs_tids_np)
    abs_pos = mx.array(abs_pos_np)
    abs_offs = mx.array(abs_offs_np)
    abs_mask = mx.array(abs_mask_np)

    abs_model = _AbsPosOffsetBaseline(
        max_train_fields=max_train_fields, train_max_bytes=train_max_bytes, d_model=32
    )
    abs_steps = 80
    abs_sched = WsdScheduler(peak_lr=0.01, total_steps=abs_steps, warmup_steps=0, decay_steps=16, min_lr=1e-3)
    abs_opt = MuonAdamWHybrid(lr=0.01, scheduler=abs_sched, weight_decay=0.0)

    def abs_loss_fn(model: _AbsPosOffsetBaseline) -> mx.array:
        preds = model(abs_tids, abs_pos)
        err = (preds - abs_offs) ** 2
        return mx.sum(err * abs_mask) / mx.maximum(mx.sum(abs_mask), 1.0)

    abs_vg = nn.value_and_grad(abs_model, abs_loss_fn)
    for step in range(abs_steps):
        _, grads = abs_vg(abs_model)
        abs_opt.step(abs_model, grads, step)
        mx.eval(abs_model.parameters())

    def _eval_rel(dataset: list[dict[str, Any]]) -> tuple[float, float]:
        correct = 0
        total = 0
        energy_sum = 0.0
        for s in dataset:
            pred_offs, energy = rel_model.egm_relax_offsets(s["type_ids"])
            energy_sum += energy
            for p, t in zip(pred_offs, s["offsets"]):
                correct += int(p == t)
                total += 1
        return correct / max(1, total), energy_sum / max(1, len(dataset))

    def _eval_abs(dataset: list[dict[str, Any]]) -> float:
        correct = 0
        total = 0
        for s in dataset:
            n = len(s["type_ids"])
            tids_arr = mx.array(np.array([s["type_ids"]], dtype=np.int32))
            pos_arr = mx.array(np.arange(n, dtype=np.int32)[None, :])
            preds = abs_model(tids_arr, pos_arr)[0]
            mx.eval(preds)
            pred_ints = [int(round(float(v))) for v in np.array(preds)]
            for p, t in zip(pred_ints, s["offsets"]):
                correct += int(p == t)
                total += 1
        return correct / max(1, total)

    train_acc_rel, _ = _eval_rel(train_structs)
    train_acc_abs = _eval_abs(train_structs)
    rel_egm_acc, test_energy = _eval_rel(test_structs)
    abs_baseline_acc = _eval_abs(test_structs)

    return {
        "rel_egm_acc": float(rel_egm_acc),
        "abs_baseline_acc": float(abs_baseline_acc),
        "train_acc_rel": float(train_acc_rel),
        "train_acc_abs": float(train_acc_abs),
        "train_max_bytes": int(train_max_bytes),
        "test_max_bytes": int(test_max_bytes),
        "num_train_structs": len(train_structs),
        "num_test_structs": len(test_structs),
        "egm_final_energy": float(test_energy),
        "synthetic_fixture": True,
        "claims_model_superiority": False,
    }


class _CausalRepairBaseline(nn.Module):
    """Unidirectional causal attention baseline predicting the masked final slot."""

    def __init__(self, vocab_size: int, num_classes: int, seq_len: int, d_model: int = 32) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.head = nn.Linear(d_model, num_classes)
        self.scale = d_model ** -0.5

    def __call__(self, tokens: mx.array) -> mx.array:
        bsz, seq_len = tokens.shape
        pos = mx.arange(seq_len, dtype=mx.int32)
        h = self.tok_emb(tokens) + self.pos_emb(pos)[None, :, :]
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)
        scores = (q @ k.transpose(0, 2, 1)) * self.scale
        causal = pos[:, None] >= pos[None, :]
        mask = mx.where(causal, mx.array(0.0, dtype=mx.float32), mx.array(-1e9, dtype=mx.float32))
        probs = mx.softmax(scores + mask[None, :, :], axis=-1)
        out = h + self.o_proj(probs @ v)
        # Read the target/masked slot after observing the preceding constraint.
        return self.head(out[:, -1, :])


class _BidirectionalRelativityEgm(nn.Module):
    """Toy bidirectional relative-attention fixture (not ``RelativityEgmBlock``)."""

    def __init__(self, vocab_size: int, num_classes: int, seq_len: int, d_model: int = 32) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        # Relative displacement bias across offsets [-(seq_len-1), ..., +(seq_len-1)].
        self.max_rel = seq_len - 1
        self.rel_bias = nn.Embedding(2 * self.max_rel + 1, 1)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.head = nn.Linear(d_model, num_classes)
        self.scale = d_model ** -0.5

    def forward_relax(self, tokens: mx.array) -> tuple[mx.array, mx.array]:
        """Single-pass bidirectional relative attention + EGM energy calculation."""
        _, seq_len = tokens.shape
        h = self.tok_emb(tokens)
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)

        pos = mx.arange(seq_len, dtype=mx.int32)
        rel_idx = (pos[None, :] - pos[:, None]) + self.max_rel
        bias = self.rel_bias(rel_idx).squeeze(-1)

        scores = (q @ k.transpose(0, 2, 1)) * self.scale + bias[None, :, :]
        probs = mx.softmax(scores, axis=-1)
        eq_state = self.o_proj(probs @ v)
        # Equilibrium energy between the masked target slot and the observed constraint.
        anchor_state = self.o_proj(v[:, 0, :])
        egm_energy = 0.5 * mx.mean((eq_state[:, -1, :] - anchor_state) ** 2)
        logits = self.head(h[:, -1, :] + eq_state[:, -1, :])
        return logits, egm_energy


def run_bidirectional_repair_benchmark(seq_len: int = 40) -> dict[str, Any]:
    """Synthetic sequence-infill fixture with a constraint and a masked target slot.

    Line 1 (index 0) reveals one of 4 lock/type constraints, lines 2..``seq_len-1``
    are neutral bridge tokens, and the final line (index ``seq_len - 1``) is
    masked. Both toy baselines predict at that final target position after
    observing the full preceding constraint. This is a synthetic unit fixture,
    not evidence about ``SomaLt2EgmModel`` or bidirectional architecture.
    """
    if seq_len < 4:
        raise ValueError(f"seq_len must be >= 4, got {seq_len}")

    mx.random.seed(42)
    num_classes = 4
    vocab_size = 2 + num_classes  # 0=MASK, 1=NEUTRAL, 2..5=LOCK_0..3

    # Build deterministic dataset covering all 4 lock/type invariants.
    batch_size = 32
    tokens_np = np.ones((batch_size, seq_len), dtype=np.int32)  # NEUTRAL everywhere
    labels_np = np.arange(batch_size, dtype=np.int32) % num_classes
    tokens_np[:, 0] = 2 + labels_np  # Reveal lock/type constraint up front
    tokens_np[:, -1] = 0  # Masked target slot at the final line

    tokens = mx.array(tokens_np)
    labels = mx.array(labels_np)

    causal_model = _CausalRepairBaseline(
        vocab_size=vocab_size, num_classes=num_classes, seq_len=seq_len, d_model=32
    )
    egm_model = _BidirectionalRelativityEgm(
        vocab_size=vocab_size, num_classes=num_classes, seq_len=seq_len, d_model=32
    )

    steps = 50
    causal_opt = MuonAdamWHybrid(
        lr=0.03,
        scheduler=WsdScheduler(peak_lr=0.03, total_steps=steps, warmup_steps=0, decay_steps=10, min_lr=3e-3),
        weight_decay=0.0,
    )
    egm_opt = MuonAdamWHybrid(
        lr=0.04,
        scheduler=WsdScheduler(peak_lr=0.04, total_steps=steps, warmup_steps=0, decay_steps=10, min_lr=4e-3),
        weight_decay=0.0,
    )

    def causal_loss_fn(model: _CausalRepairBaseline) -> mx.array:
        return mx.mean(nn.losses.cross_entropy(model(tokens), labels))

    def egm_loss_fn(model: _BidirectionalRelativityEgm) -> mx.array:
        logits, egm_energy = model.forward_relax(tokens)
        return mx.mean(nn.losses.cross_entropy(logits, labels)) + 0.05 * egm_energy

    causal_vg = nn.value_and_grad(causal_model, causal_loss_fn)
    egm_vg = nn.value_and_grad(egm_model, egm_loss_fn)

    for step in range(steps):
        _, c_grads = causal_vg(causal_model)
        causal_opt.step(causal_model, c_grads, step)
        _, e_grads = egm_vg(egm_model)
        egm_opt.step(egm_model, e_grads, step)
        mx.eval(causal_model.parameters(), egm_model.parameters())

    causal_logits = causal_model(tokens)
    egm_logits, egm_energy = egm_model.forward_relax(tokens)
    mx.eval(causal_logits, egm_logits, egm_energy)

    causal_acc = float(mx.mean((mx.argmax(causal_logits, axis=-1) == labels).astype(mx.float32)).item())
    egm_repair_acc = float(mx.mean((mx.argmax(egm_logits, axis=-1) == labels).astype(mx.float32)).item())

    return {
        "egm_repair_acc": egm_repair_acc,
        "causal_acc": causal_acc,
        "seq_len": int(seq_len),
        "num_classes": int(num_classes),
        "egm_energy": float(egm_energy.item()),
        "passes": 1,
        "synthetic_fixture": True,
        "claims_model_superiority": False,
    }


__all__ = [
    "LT2_PRESETS",
    "ProgressiveLoopCurriculum",
    "ProgressiveLoopDistiller",
    "RelativityEgmBlock",
    "SomaLt2EgmModel",
    "compute_lt2_distill_loss",
    "run_bidirectional_repair_benchmark",
    "run_zero_shot_structural_scaling_benchmark",
]
