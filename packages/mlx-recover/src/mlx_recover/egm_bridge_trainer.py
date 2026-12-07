"""Megawave XVII-3: MLX Contrastive Multi-Backbone EGM Latent Bridge Trainer.

Trains lightweight orthogonal linear + bottleneck-MLP adapters (~2-8 MB per
backbone) that map heterogeneous model families (for example Qwen3 ``d=1024``,
Soma-Spine-9B ``d=3072``, SmolVLA ``d=768``) into ONE shared ``512``-dim
Holographic EGM space so distinct architectures can collaborate through
``EgmPort``.

Exports atomic, SHA-256-verified ``soma.capsule/0.1`` projector bundles
(``projector.safetensors`` + ``capsule.json`` with ``kind = "egm_port_projector"``)
ready for hot-swapping into ``soma-runtime``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten
from safetensors.numpy import load_file as load_safetensors
from safetensors.numpy import save_file as save_safetensors

CAPSULE_SCHEMA = "soma.capsule/0.1"
CAPSULE_KIND = "egm_port_projector"
DEFAULT_EGM_DIM = 512


def _utc_now_rfc3339() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` atomically via a temporary sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _atomic_save_safetensors(
    tensors: dict[str, np.ndarray],
    path: Path,
    metadata: dict[str, str] | None = None,
) -> None:
    """Write a ``.safetensors`` file atomically via ``tempfile`` + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        save_safetensors(tensors, str(tmp_path), metadata=metadata)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _file_digests(path: Path) -> dict[str, str]:
    """Compute SHA-256 and BLAKE2b-256 hex digests for ``path``."""
    data = path.read_bytes()
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "blake2b": hashlib.blake2b(data, digest_size=32).hexdigest(),
    }


def _orthonormal_init(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    """Return a semi-orthogonal float32 matrix of shape ``(rows, cols)``."""
    if rows <= 0 or cols <= 0:
        raise ValueError(f"Expected positive dimensions, got ({rows}, {cols})")
    if rows <= cols:
        mat = rng.standard_normal((cols, rows), dtype=np.float32)
        q, _ = np.linalg.qr(mat, mode="reduced")
        return np.ascontiguousarray(q.T.astype(np.float32))
    mat = rng.standard_normal((rows, cols), dtype=np.float32)
    q, _ = np.linalg.qr(mat, mode="reduced")
    return np.ascontiguousarray(q.astype(np.float32))


def _l2_normalize(x: mx.array, eps: float = 1e-8) -> mx.array:
    """L2-normalize ``x`` along the last axis with bounded denominator."""
    xf = x.astype(mx.float32)
    denom = mx.maximum(mx.linalg.norm(xf, axis=-1, keepdims=True), eps)
    return xf / denom


def orthogonality_reg(weight: mx.array) -> mx.array:
    """Soft orthonormality penalty ``||W^T W - I||_F^2 / r`` (or ``W W^T`` when wide).

    For tall/square ``weight`` of shape ``(m, n)`` with ``m >= n``, computes
    ``||W^T W - I_n||_F^2 / n``. For wide linear projection weights (``m < n``),
    computes ``||W W^T - I_m||_F^2 / m`` so the ``r = min(m, n)`` projection
    directions remain orthonormal and preserve relational geometry.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {weight.shape}")
    m, n = int(weight.shape[0]), int(weight.shape[1])
    r = min(m, n)
    if r <= 0:
        raise ValueError(f"Expected non-empty weight matrix, got shape {weight.shape}")

    w = weight.astype(mx.float32)
    gram = (w.T @ w) if m >= n else (w @ w.T)
    diff = gram - mx.eye(r, dtype=mx.float32)
    return mx.sum(diff * diff) / float(r)


def info_nce_alignment_loss(
    z_a: mx.array,
    z_b: mx.array,
    temperature: float = 0.07,
) -> mx.array:
    """Symmetric cross-backbone InfoNCE contrastive loss in shared EGM space.

    Pulls semantically equivalent anchor pairs ``(z_a[i], z_b[i])`` together
    while pushing mismatched pairs ``(z_a[i], z_b[j])`` (``j != i``) apart.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if z_a.shape != z_b.shape:
        raise ValueError(
            f"Expected matching shapes for InfoNCE, got {z_a.shape} vs {z_b.shape}"
        )

    za = z_a.astype(mx.float32)
    zb = z_b.astype(mx.float32)
    if za.ndim == 1:
        za = za[None, :]
        zb = zb[None, :]
    elif za.ndim > 2:
        za = za.reshape(-1, za.shape[-1])
        zb = zb.reshape(-1, zb.shape[-1])

    n = int(za.shape[0])
    if n == 0:
        raise ValueError("Cannot compute InfoNCE loss on empty batch")

    za_norm = _l2_normalize(za)
    zb_norm = _l2_normalize(zb)
    logits = (za_norm @ zb_norm.T) / float(temperature)
    labels = mx.arange(n, dtype=mx.int32)
    loss_a2b = mx.mean(nn.losses.cross_entropy(logits, labels))
    loss_b2a = mx.mean(nn.losses.cross_entropy(logits.T, labels))
    return 0.5 * (loss_a2b + loss_b2a)


class EgmProjectorAdapter(nn.Module):
    """Bidirectional orthogonal linear + optional bottleneck-MLP EGM adapter.

    Maps ``backbone_dim -> egm_dim`` via :meth:`project_to_egm` and
    ``egm_dim -> backbone_dim`` via :meth:`project_from_egm`.
    """

    def __init__(
        self,
        backbone_dim: int,
        egm_dim: int = DEFAULT_EGM_DIM,
        *,
        use_mlp_residual: bool = True,
        bottleneck_dim: int | None = None,
        unit_norm: bool = True,
        use_bias: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if backbone_dim <= 0 or egm_dim <= 0:
            raise ValueError(
                f"backbone_dim and egm_dim must be > 0, got {backbone_dim}, {egm_dim}"
            )

        self.backbone_dim = int(backbone_dim)
        self.egm_dim = int(egm_dim)
        self.use_mlp_residual = bool(use_mlp_residual)
        self.unit_norm = bool(unit_norm)
        self.use_bias = bool(use_bias)
        self.bottleneck_dim = (
            int(bottleneck_dim)
            if bottleneck_dim is not None
            else max(16, min(128, self.egm_dim // 4))
        )
        if self.bottleneck_dim <= 0:
            raise ValueError(f"bottleneck_dim must be > 0, got {self.bottleneck_dim}")

        self.encoder = nn.Linear(self.backbone_dim, self.egm_dim, bias=self.use_bias)
        self.decoder = nn.Linear(self.egm_dim, self.backbone_dim, bias=self.use_bias)

        rng = np.random.default_rng(int(seed))
        w_enc = _orthonormal_init(self.egm_dim, self.backbone_dim, rng)
        self.encoder.weight = mx.array(w_enc)
        self.decoder.weight = mx.array(np.ascontiguousarray(w_enc.T))
        if self.use_bias:
            self.encoder.bias = mx.zeros((self.egm_dim,), dtype=mx.float32)
            self.decoder.bias = mx.zeros((self.backbone_dim,), dtype=mx.float32)

        # Learnable global scalar lets decoder.weight stay strictly orthonormal
        # even when project_to_egm produces unit-norm vectors.
        self.decoder_scale = mx.ones((1,), dtype=mx.float32)

        if self.use_mlp_residual:
            self.fwd_norm = nn.RMSNorm(self.egm_dim)
            self.fwd_down = nn.Linear(self.egm_dim, self.bottleneck_dim, bias=False)
            self.fwd_up = nn.Linear(self.bottleneck_dim, self.egm_dim, bias=False)
            self.fwd_up.weight = mx.zeros_like(self.fwd_up.weight)

            self.inv_norm = nn.RMSNorm(self.egm_dim)
            self.inv_down = nn.Linear(self.egm_dim, self.bottleneck_dim, bias=False)
            self.inv_up = nn.Linear(self.bottleneck_dim, self.egm_dim, bias=False)
            self.inv_up.weight = mx.zeros_like(self.inv_up.weight)

    def project_to_egm(
        self,
        h: mx.array,
        *,
        unit_norm: bool | None = None,
    ) -> mx.array:
        """Project backbone hidden states ``h`` (``..., backbone_dim``) to EGM space."""
        z = self.encoder(h.astype(mx.float32))
        if self.use_mlp_residual:
            z = z + self.fwd_up(nn.silu(self.fwd_down(self.fwd_norm(z))))
        do_norm = self.unit_norm if unit_norm is None else bool(unit_norm)
        if do_norm:
            z = _l2_normalize(z)
        return z

    def project_from_egm(self, z: mx.array) -> mx.array:
        """Reconstruct backbone activations (``..., backbone_dim``) from EGM states."""
        z_in = z.astype(mx.float32)
        if self.use_mlp_residual:
            z_in = z_in + self.inv_up(nn.silu(self.inv_down(self.inv_norm(z_in))))
        return self.decoder(z_in) * self.decoder_scale

    def __call__(self, h: mx.array) -> mx.array:
        return self.project_to_egm(h)

    def reconstruct(self, h: mx.array) -> tuple[mx.array, mx.array]:
        """Return ``(z_egm, h_reconstructed)`` for ``h``."""
        z = self.project_to_egm(h)
        return z, self.project_from_egm(z)

    def orthogonality_penalty(self) -> mx.array:
        """Mean soft-orthonormality penalty over encoder and decoder matrices."""
        return 0.5 * (
            orthogonality_reg(self.encoder.weight)
            + orthogonality_reg(self.decoder.weight)
        )

    def parameter_bytes(self) -> int:
        """Exact in-memory parameter byte count of this adapter."""
        total = 0
        for _, arr in tree_flatten(self.parameters()):
            total += int(arr.size) * int(arr.dtype.size)
        return total

    def parameter_size_mb(self) -> float:
        """Adapter footprint in megabytes (decimal ``1e6`` bytes)."""
        return float(self.parameter_bytes()) / 1_000_000.0


class _AdapterBank(nn.Module):
    """Internal MLX module container holding named ``EgmProjectorAdapter``s."""

    def __init__(self) -> None:
        super().__init__()
        self.adapters: dict[str, EgmProjectorAdapter] = {}


@dataclass(frozen=True)
class BridgeTrainReport:
    """Training summary returned by :meth:`MultiBackboneEgmBridgeTrainer.train`."""

    egm_dim: int
    steps: int
    backbones: dict[str, int]
    loss_before: float
    loss_after: float
    info_nce_before: float
    info_nce_after: float
    cycle_loss_before: float
    cycle_loss_after: float
    ortho_loss_before: float
    ortho_loss_after: float
    cross_backbone_retrieval_at_1: float
    pairwise_retrieval_at_1: dict[str, float]
    adapter_size_mb: dict[str, float]
    total_adapter_size_mb: float
    loss_history: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_retrieval_metrics(
    projected: Mapping[str, mx.array],
) -> tuple[float, dict[str, float]]:
    """Compute top-1 retrieval accuracy for every ordered backbone pair."""
    names = sorted(projected.keys())
    if len(names) < 2:
        return 0.0, {}

    normed = {name: _l2_normalize(projected[name]) for name in names}
    pairwise: dict[str, float] = {}
    for i, src in enumerate(names):
        for j, dst in enumerate(names):
            if i == j:
                continue
            zs = normed[src]
            zd = normed[dst]
            if zs.shape[0] != zd.shape[0]:
                raise ValueError(
                    f"Anchor count mismatch between {src!r} ({zs.shape[0]}) and {dst!r} ({zd.shape[0]})"
                )
            n = int(zs.shape[0])
            sim = zs @ zd.T
            preds = mx.argmax(sim, axis=1)
            targets = mx.arange(n, dtype=preds.dtype)
            acc = mx.mean((preds == targets).astype(mx.float32))
            mx.eval(acc)
            pairwise[f"{src}->{dst}"] = float(acc.item())

    mean_acc = sum(pairwise.values()) / float(len(pairwise)) if pairwise else 0.0
    return mean_acc, pairwise


class MultiBackboneEgmBridgeTrainer:
    """Joint contrastive bridge trainer aligning heterogeneous model backbones."""

    def __init__(
        self,
        egm_dim: int = DEFAULT_EGM_DIM,
        backbone_dims: Mapping[str, int] | None = None,
        *,
        temperature: float = 0.07,
        ortho_weight: float = 0.1,
        cycle_weight: float = 0.25,
        learning_rate: float = 1e-2,
        weight_decay: float = 1e-4,
        use_mlp_residual: bool = True,
        bottleneck_dim: int | None = None,
        unit_norm: bool = True,
        use_bias: bool = False,
        seed: int = 42,
    ) -> None:
        if egm_dim <= 0:
            raise ValueError(f"egm_dim must be > 0, got {egm_dim}")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if ortho_weight < 0.0 or cycle_weight < 0.0:
            raise ValueError("ortho_weight and cycle_weight must be >= 0")

        self.egm_dim = int(egm_dim)
        self.temperature = float(temperature)
        self.ortho_weight = float(ortho_weight)
        self.cycle_weight = float(cycle_weight)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.use_mlp_residual = bool(use_mlp_residual)
        self.bottleneck_dim = bottleneck_dim
        self.unit_norm = bool(unit_norm)
        self.use_bias = bool(use_bias)
        self.seed = int(seed)

        self._bank = _AdapterBank()
        self.backbone_dims: dict[str, int] = {}
        self.step_count = 0

        if backbone_dims is not None:
            for name, dim in backbone_dims.items():
                self.register_backbone(name, dim)

    @property
    def adapters(self) -> dict[str, EgmProjectorAdapter]:
        return self._bank.adapters

    def register_backbone(self, name: str, backbone_dim: int) -> EgmProjectorAdapter:
        """Register a heterogeneous backbone ``name -> backbone_dim``."""
        if not name or not isinstance(name, str):
            raise ValueError(f"Backbone name must be a non-empty string, got {name!r}")
        if name in self.backbone_dims:
            raise ValueError(f"Backbone {name!r} is already registered")
        if int(backbone_dim) <= 0:
            raise ValueError(f"backbone_dim must be > 0, got {backbone_dim}")

        offset = len(self.backbone_dims)
        adapter = EgmProjectorAdapter(
            backbone_dim=int(backbone_dim),
            egm_dim=self.egm_dim,
            use_mlp_residual=self.use_mlp_residual,
            bottleneck_dim=self.bottleneck_dim,
            unit_norm=self.unit_norm,
            use_bias=self.use_bias,
            seed=self.seed + offset * 97,
        )
        mx.eval(adapter.parameters())
        self._bank.adapters[name] = adapter
        self.backbone_dims[name] = int(backbone_dim)
        return adapter

    def adapter_sizes_mb(self) -> dict[str, float]:
        """Return each registered backbone adapter's footprint in MB."""
        return {
            name: adapter.parameter_size_mb()
            for name, adapter in self._bank.adapters.items()
        }

    def project_to_egm(self, backbone_name: str, h: mx.array) -> mx.array:
        """Project activations from ``backbone_name`` into the shared EGM space."""
        if backbone_name not in self._bank.adapters:
            raise KeyError(f"Unknown backbone {backbone_name!r}")
        return self._bank.adapters[backbone_name].project_to_egm(h)

    def project_from_egm(self, backbone_name: str, z: mx.array) -> mx.array:
        """Reconstruct ``backbone_name`` activations from shared EGM coordinates."""
        if backbone_name not in self._bank.adapters:
            raise KeyError(f"Unknown backbone {backbone_name!r}")
        return self._bank.adapters[backbone_name].project_from_egm(z)

    def _validate_batch(
        self, batch: Mapping[str, mx.array]
    ) -> dict[str, mx.array]:
        if len(batch) < 2:
            raise ValueError(
                f"Expected at least 2 backbones per anchor batch, got {len(batch)}"
            )
        normalized: dict[str, mx.array] = {}
        anchor_count: int | None = None
        for name, arr in batch.items():
            if name not in self._bank.adapters:
                raise KeyError(f"Backbone {name!r} is not registered")
            h = arr.astype(mx.float32)
            if h.ndim == 1:
                h = h[None, :]
            elif h.ndim > 2:
                h = h.reshape(-1, h.shape[-1])
            expected_dim = self.backbone_dims[name]
            if int(h.shape[-1]) != expected_dim:
                raise ValueError(
                    f"Backbone {name!r} expected dim {expected_dim}, got {h.shape[-1]}"
                )
            if anchor_count is None:
                anchor_count = int(h.shape[0])
            elif int(h.shape[0]) != anchor_count:
                raise ValueError(
                    f"Mismatched anchor count in batch: expected {anchor_count}, got {h.shape[0]} for {name!r}"
                )
            normalized[name] = h
        return normalized

    def _compute_losses(
        self,
        bank: _AdapterBank,
        batch: Mapping[str, mx.array],
    ) -> tuple[mx.array, dict[str, mx.array]]:
        names = sorted(batch.keys())
        z_by_name: dict[str, mx.array] = {}
        h_hat_self: dict[str, mx.array] = {}

        for name in names:
            adapter = bank.adapters[name]
            h = batch[name]
            z = adapter.project_to_egm(h)
            z_by_name[name] = z
            h_hat_self[name] = adapter.project_from_egm(z)

        # Pairwise symmetric InfoNCE alignment across all backbones in batch.
        pair_losses: list[mx.array] = []
        cross_cycle_losses: list[mx.array] = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                na, nb = names[i], names[j]
                za, zb = z_by_name[na], z_by_name[nb]
                pair_losses.append(
                    info_nce_alignment_loss(za, zb, temperature=self.temperature)
                )
                # Cross-backbone translation consistency: A -> EGM -> B and B -> EGM -> A.
                ha_from_b = bank.adapters[na].project_from_egm(zb)
                hb_from_a = bank.adapters[nb].project_from_egm(za)
                ha, hb = batch[na], batch[nb]
                rel_a = mx.mean((ha_from_b - ha) ** 2) / mx.maximum(
                    mx.mean(ha ** 2), 1e-6
                )
                rel_b = mx.mean((hb_from_a - hb) ** 2) / mx.maximum(
                    mx.mean(hb ** 2), 1e-6
                )
                cross_cycle_losses.append(0.5 * (rel_a + rel_b))

        info_nce = sum(pair_losses) / float(len(pair_losses))

        # Self-cycle reconstruction + cross-backbone cycle consistency.
        self_cycle_losses = [
            mx.mean((h_hat_self[name] - batch[name]) ** 2)
            / mx.maximum(mx.mean(batch[name] ** 2), 1e-6)
            for name in names
        ]
        self_cycle = sum(self_cycle_losses) / float(len(self_cycle_losses))
        cross_cycle = sum(cross_cycle_losses) / float(len(cross_cycle_losses))
        cycle_loss = 0.5 * self_cycle + 0.5 * cross_cycle

        ortho_losses = [
            bank.adapters[name].orthogonality_penalty() for name in names
        ]
        ortho_loss = sum(ortho_losses) / float(len(ortho_losses))

        total_loss = (
            info_nce
            + self.cycle_weight * cycle_loss
            + self.ortho_weight * ortho_loss
        )
        return total_loss, {
            "total": total_loss,
            "info_nce": info_nce,
            "cycle": cycle_loss,
            "ortho": ortho_loss,
        }

    def evaluate(
        self,
        anchor_activations: Mapping[str, mx.array],
    ) -> dict[str, Any]:
        """Evaluate losses and cross-backbone retrieval@1 on paired anchors."""
        batch = self._validate_batch(anchor_activations)
        _, loss_parts = self._compute_losses(self._bank, batch)
        mx.eval(*loss_parts.values())

        projected = {
            name: self._bank.adapters[name].project_to_egm(h)
            for name, h in batch.items()
        }
        mx.eval(*projected.values())
        mean_r1, pairwise_r1 = _compute_retrieval_metrics(projected)

        return {
            "loss": float(loss_parts["total"].item()),
            "info_nce_loss": float(loss_parts["info_nce"].item()),
            "cycle_loss": float(loss_parts["cycle"].item()),
            "ortho_loss": float(loss_parts["ortho"].item()),
            "cross_backbone_retrieval_at_1": mean_r1,
            "pairwise_retrieval_at_1": pairwise_r1,
        }

    def train(
        self,
        anchor_activations: Mapping[str, mx.array] | Sequence[Mapping[str, mx.array]],
        *,
        steps: int = 20,
        lr: float | None = None,
    ) -> BridgeTrainReport:
        """Jointly train all registered adapters over paired cross-modal anchors."""
        if len(self.backbone_dims) < 2:
            raise ValueError(
                f"Need at least 2 registered backbones to train a bridge, got {len(self.backbone_dims)}"
            )
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")

        if isinstance(anchor_activations, Mapping):
            batches = [self._validate_batch(anchor_activations)]
        else:
            batch_seq = list(anchor_activations)
            if not batch_seq:
                raise ValueError("anchor_activations sequence must not be empty")
            batches = [self._validate_batch(b) for b in batch_seq]

        eval_batch = batches[0]
        before_metrics = self.evaluate(eval_batch)

        base_lr = self.learning_rate if lr is None else float(lr)
        optimizer = optim.AdamW(
            learning_rate=base_lr,
            weight_decay=self.weight_decay,
        )

        def loss_only(bank: _AdapterBank, batch: Mapping[str, mx.array]) -> mx.array:
            total, _ = self._compute_losses(bank, batch)
            return total

        loss_and_grad = nn.value_and_grad(self._bank, loss_only)

        loss_history: list[float] = []
        for step in range(int(steps)):
            batch = batches[step % len(batches)]
            progress = float(step) / float(max(1, steps))
            step_lr = base_lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * progress)))
            optimizer.learning_rate = step_lr

            step_loss, grads = loss_and_grad(self._bank, batch)
            optimizer.update(self._bank, grads)
            mx.eval(self._bank.parameters(), optimizer.state, step_loss)
            loss_history.append(float(step_loss.item()))
            self.step_count += 1

        after_metrics = self.evaluate(eval_batch)
        sizes_mb = self.adapter_sizes_mb()

        return BridgeTrainReport(
            egm_dim=self.egm_dim,
            steps=int(steps),
            backbones=dict(self.backbone_dims),
            loss_before=before_metrics["loss"],
            loss_after=after_metrics["loss"],
            info_nce_before=before_metrics["info_nce_loss"],
            info_nce_after=after_metrics["info_nce_loss"],
            cycle_loss_before=before_metrics["cycle_loss"],
            cycle_loss_after=after_metrics["cycle_loss"],
            ortho_loss_before=before_metrics["ortho_loss"],
            ortho_loss_after=after_metrics["ortho_loss"],
            cross_backbone_retrieval_at_1=after_metrics["cross_backbone_retrieval_at_1"],
            pairwise_retrieval_at_1=after_metrics["pairwise_retrieval_at_1"],
            adapter_size_mb=sizes_mb,
            total_adapter_size_mb=sum(sizes_mb.values()),
            loss_history=loss_history,
        )

    def export_projector_capsule(
        self,
        backbone_name: str,
        out_dir: Path | str,
        *,
        export_dtype: str = "float32",
    ) -> Path:
        """Export ``projector.safetensors`` + ``capsule.json`` (``soma.capsule/0.1``).

        Writes atomically into ``out_dir`` with ``kind = "egm_port_projector"``,
        ``backbone_dim``, ``egm_dim``, and SHA-256 / BLAKE2b digests ready for
        hot-swapping into ``soma-runtime``.
        """
        if backbone_name not in self._bank.adapters:
            raise KeyError(f"Unknown backbone {backbone_name!r}")
        if export_dtype not in ("float32", "float16"):
            raise ValueError(
                f"Unsupported export_dtype {export_dtype!r}; expected 'float32' or 'float16'"
            )

        adapter = self._bank.adapters[backbone_name]
        mx.eval(adapter.parameters())

        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        np_dtype = np.float16 if export_dtype == "float16" else np.float32
        tensors: dict[str, np.ndarray] = {}
        for key, arr in tree_flatten(adapter.parameters()):
            np_arr = np.asarray(arr.astype(mx.float32)).astype(np_dtype)
            tensors[key] = np.ascontiguousarray(np_arr)

        weights_path = target_dir / "projector.safetensors"
        _atomic_save_safetensors(
            tensors,
            weights_path,
            metadata={
                "schema": CAPSULE_SCHEMA,
                "kind": CAPSULE_KIND,
                "backbone_name": backbone_name,
                "backbone_dim": str(adapter.backbone_dim),
                "egm_dim": str(adapter.egm_dim),
            },
        )

        digests = _file_digests(weights_path)
        weights_bytes = int(weights_path.stat().st_size)
        manifest: dict[str, Any] = {
            "schema": CAPSULE_SCHEMA,
            "kind": CAPSULE_KIND,
            "backbone_name": backbone_name,
            "backbone_dim": int(adapter.backbone_dim),
            "egm_dim": int(adapter.egm_dim),
            "use_mlp_residual": bool(adapter.use_mlp_residual),
            "bottleneck_dim": int(adapter.bottleneck_dim),
            "unit_norm": bool(adapter.unit_norm),
            "use_bias": bool(adapter.use_bias),
            "export_dtype": export_dtype,
            "train_steps": int(self.step_count),
            "weights_file": "projector.safetensors",
            "weights_bytes": weights_bytes,
            "weights_sha256": digests["sha256"],
            "adapter_size_mb": float(weights_bytes) / 1_000_000.0,
            "created_at": _utc_now_rfc3339(),
            "runtime": {
                "target": "soma-runtime",
                "port": "EgmPort",
                "hot_swap": True,
            },
            "artifacts": {
                "projector": {
                    "path": "projector.safetensors",
                    "bytes": weights_bytes,
                    **digests,
                }
            },
        }

        capsule_json_path = target_dir / "capsule.json"
        _atomic_write_bytes(
            capsule_json_path,
            (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        )
        return target_dir


def load_projector_capsule(
    capsule_dir: Path | str,
) -> tuple[EgmProjectorAdapter, dict[str, Any]]:
    """Verify SHA-256 digest and load an ``egm_port_projector`` capsule."""
    root = Path(capsule_dir)
    manifest_path = root / "capsule.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing capsule.json in {root}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != CAPSULE_SCHEMA:
        raise ValueError(
            f"Unexpected capsule schema {manifest.get('schema')!r}; expected {CAPSULE_SCHEMA!r}"
        )
    if manifest.get("kind") != CAPSULE_KIND:
        raise ValueError(
            f"Unexpected capsule kind {manifest.get('kind')!r}; expected {CAPSULE_KIND!r}"
        )

    weights_file = manifest.get("weights_file", "projector.safetensors")
    weights_path = root / weights_file
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing weights file {weights_path}")

    actual_digests = _file_digests(weights_path)
    expected_sha = manifest.get("weights_sha256") or (
        manifest.get("artifacts", {}).get("projector", {}).get("sha256")
    )
    if not expected_sha or actual_digests["sha256"] != expected_sha:
        raise ValueError(
            f"SHA-256 mismatch for {weights_path}: expected {expected_sha}, got {actual_digests['sha256']}"
        )

    adapter = EgmProjectorAdapter(
        backbone_dim=int(manifest["backbone_dim"]),
        egm_dim=int(manifest["egm_dim"]),
        use_mlp_residual=bool(manifest.get("use_mlp_residual", True)),
        bottleneck_dim=int(manifest["bottleneck_dim"])
        if manifest.get("bottleneck_dim") is not None
        else None,
        unit_norm=bool(manifest.get("unit_norm", True)),
        use_bias=bool(manifest.get("use_bias", False)),
    )

    loaded_np = load_safetensors(str(weights_path))
    nested: dict[str, Any] = {}
    for flat_key, arr in loaded_np.items():
        parts = flat_key.split(".")
        cursor = nested
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = mx.array(arr.astype(np.float32))

    adapter.update(nested)
    mx.eval(adapter.parameters())
    return adapter, manifest
