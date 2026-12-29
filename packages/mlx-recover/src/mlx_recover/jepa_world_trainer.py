"""Whole-Organism Joint LLM-JEPA World-Model Trainer for Tier 1.

Composes directly with ``SomaScratchModel.forward_with_h_mid`` from
``mlx_recover.scratch_arch`` to train the `.soma` Spine jointly on:
1. Autoregressive token prediction (``L_ar``)
2. Action-conditioned latent world-dynamics prediction (``L_jepa``)
3. Verifier outcome prediction (``L_outcome``)
4. SIGReg isotropic Gaussian anti-collapse regularization (``L_sigreg``)

Exports trained Tier 1 predictor weights as a ``soma.craft/0.2`` bundle
(``predictor.safetensors`` + ``craft.toml`` with BLAKE3 digests).
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import tomli_w
from mlx.utils import tree_flatten, tree_map
from safetensors.numpy import load_file as load_safetensors
from safetensors.numpy import save_file as save_safetensors

from .scratch_arch import SomaScratchModel

try:
    import blake3 as _blake3  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - fallback when blake3 is absent
    _blake3 = None

CRAFT_SCHEMA = "soma.craft/0.2"
CRAFT_KIND = "other"
_BLAKE3_HEX_RE = re.compile(r"^blake3:[0-9a-f]{64}$")
VALID_DOMAINS: frozenset[str] = frozenset(
    {"code_exec", "blender_3d", "os_action", "math"}
)


def _blake3_digest(data: bytes) -> str:
    if _blake3 is None:
        raise RuntimeError("the 'blake3' package is required to compute blake3: digests")
    return f"blake3:{_blake3.blake3(data).hexdigest()}"


def _utc_now_rfc3339() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


@dataclass
class WorldTransitionSample:
    """Single world-transition experience for joint LLM-JEPA training."""

    state_before_tokens: list[int]
    action_tokens: list[int]
    state_after_tokens: list[int]
    domain: str
    verifier_passed: bool
    reward: float = 0.0

    def __post_init__(self) -> None:
        if self.domain not in VALID_DOMAINS:
            raise ValueError(
                f"Invalid domain {self.domain!r}; expected one of {sorted(VALID_DOMAINS)}"
            )


def sigreg_loss(z: mx.array, eps: float = 1e-4) -> mx.array:
    """SIGReg isotropic Gaussian anti-collapse regularizer.

    Penalizes both per-dimension variance collapse (``mean(relu(1 - std))``)
    and off-diagonal / isotropic covariance deviation (``||Cov(z) - I||_F^2 / d``)
    so JEPA latent representations remain well-spread and non-constant.
    """
    z_f = z.astype(mx.float32)
    if z_f.ndim == 1:
        z_f = z_f[None, :]
    elif z_f.ndim > 2:
        z_f = z_f.reshape(-1, z_f.shape[-1])

    n, d = z_f.shape
    z_centered = z_f - mx.mean(z_f, axis=0, keepdims=True)
    var = mx.mean(z_centered * z_centered, axis=0)
    std = mx.sqrt(var + eps)
    var_loss = mx.mean(nn.relu(1.0 - std))

    denom = float(max(1, n - 1)) if n > 1 else 1.0
    cov = (z_centered.T @ z_centered) / denom
    diff = cov - mx.eye(d, dtype=mx.float32)
    cov_loss = mx.sum(diff * diff) / float(d)
    return var_loss + cov_loss


class LatentProjector(nn.Module):
    """Projects Spine mid-layer representations into the JEPA latent space."""

    def __init__(self, in_dim: int, latent_dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim or max(in_dim, latent_dim)
        self.in_norm = nn.RMSNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, latent_dim)
        # Scale projections so unit-RMS Spine taps start near unit-variance latents.
        self.fc1.weight = mx.random.normal((self.hidden_dim, in_dim)) * (
            (2.0 / float(in_dim)) ** 0.5
        )
        self.fc2.weight = mx.random.normal((latent_dim, self.hidden_dim)) * (
            (2.0 / float(self.hidden_dim)) ** 0.5
        )

    def __call__(self, h: mx.array) -> mx.array:
        x = nn.silu(self.fc1(self.in_norm(h)))
        return self.fc2(x)


class ActionConditionedJepaPredictor(nn.Module):
    """Maps ``(z_before, z_action) -> (z_pred_after, pass_logit)`` in latent space.

    Uses ``dim -> hidden -> dim`` MLP with normalization and a residual skip
    from ``z_before`` to ``z_pred_after``, plus a verifier outcome head.
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        use_rms_norm: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim or (2 * dim)
        self.use_rms_norm = use_rms_norm

        norm_cls = nn.RMSNorm if use_rms_norm else nn.LayerNorm
        self.in_norm = norm_cls(2 * dim)
        self.fc1 = nn.Linear(2 * dim, self.hidden_dim)
        self.mid_norm = norm_cls(self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, dim)
        self.outcome_head = nn.Linear(self.hidden_dim, 1)

    def __call__(
        self, z_before: mx.array, z_action: mx.array
    ) -> tuple[mx.array, mx.array]:
        x = mx.concatenate([z_before, z_action], axis=-1)
        h = self.fc1(self.in_norm(x))
        h = nn.silu(self.mid_norm(h))
        z_pred_after = z_before + self.fc2(h)
        pass_logit = self.outcome_head(h).squeeze(-1)
        return z_pred_after, pass_logit


class EmaTargetEncoder:
    """Stop-gradient EMA copy of the latent projection head (default ``tau = 0.99``)."""

    def __init__(self, online_encoder: LatentProjector, tau: float = 0.99) -> None:
        if not (0.0 <= tau <= 1.0):
            raise ValueError(f"tau must be in [0.0, 1.0], got {tau}")
        self.tau = float(tau)
        self.encoder = LatentProjector(
            in_dim=online_encoder.in_dim,
            latent_dim=online_encoder.latent_dim,
            hidden_dim=online_encoder.hidden_dim,
        )
        self.copy_from(online_encoder)
        self.updates = 0

    def copy_from(self, online_encoder: LatentProjector) -> None:
        """Initialize EMA parameters directly from ``online_encoder``."""
        cloned = tree_map(
            lambda p: mx.stop_gradient(mx.array(p)),
            online_encoder.parameters(),
        )
        self.encoder.update(cloned)
        mx.eval(self.encoder.parameters())

    def encode(self, h: mx.array) -> mx.array:
        """Encode Spine ``h_mid`` representations with stop-gradient."""
        return mx.stop_gradient(self.encoder(h))

    def __call__(self, h: mx.array) -> mx.array:
        return self.encode(h)

    def update(self, online_encoder: LatentProjector) -> float:
        """Apply one momentum EMA step ``theta_t = tau * theta_t + (1 - tau) * theta_o``."""
        tau = self.tau
        one_minus_tau = 1.0 - tau

        old_flat = dict(tree_flatten(self.encoder.parameters()))
        new_params = tree_map(
            lambda t_p, o_p: mx.stop_gradient(tau * t_p + one_minus_tau * o_p),
            self.encoder.parameters(),
            online_encoder.parameters(),
        )
        self.encoder.update(new_params)
        mx.eval(self.encoder.parameters())

        new_flat = dict(tree_flatten(self.encoder.parameters()))
        sq_diff = mx.array(0.0, dtype=mx.float32)
        total_elems = 0
        for name, new_p in new_flat.items():
            diff = (new_p - old_flat[name]).astype(mx.float32)
            sq_diff = sq_diff + mx.sum(diff * diff)
            total_elems += new_p.size
        rms_delta = mx.sqrt(sq_diff / float(max(1, total_elems)))
        mx.eval(rms_delta)

        self.updates += 1
        return float(rms_delta.item())


class _JointWorldTrainable(nn.Module):
    """Trainable joint container holding Spine, online projector, and JEPA predictor."""

    def __init__(
        self,
        spine: SomaScratchModel,
        online_encoder: LatentProjector,
        predictor: ActionConditionedJepaPredictor,
    ) -> None:
        super().__init__()
        self.spine = spine
        self.online_encoder = online_encoder
        self.predictor = predictor


def _pad_token_sequences(
    sequences: list[list[int]], pad_id: int = 0
) -> tuple[mx.array, mx.array]:
    """Right-pad integer token sequences to rectangular ``(B, T)`` with valid mask."""
    batch_size = len(sequences)
    max_len = max(1, max((len(seq) for seq in sequences), default=1))
    tokens = np.full((batch_size, max_len), pad_id, dtype=np.int32)
    mask = np.zeros((batch_size, max_len), dtype=np.float32)
    for row_idx, seq in enumerate(sequences):
        if seq:
            length = len(seq)
            tokens[row_idx, :length] = np.asarray(seq, dtype=np.int32)
            mask[row_idx, :length] = 1.0
    return mx.array(tokens), mx.array(mask)


def _mean_pool_masked(h_mid: mx.array, valid_mask: mx.array) -> mx.array:
    """Mean-pool ``h_mid`` (B, T, H) across valid positions indicated by ``valid_mask``."""
    mask_f = valid_mask[..., None].astype(h_mid.dtype)
    denom = mx.maximum(mx.sum(mask_f, axis=1), 1.0)
    return mx.sum(h_mid * mask_f, axis=1) / denom


def _clip_grads_global_norm(grads: Any, max_norm: float) -> Any:
    """Clip gradient tree by global L2 norm."""
    if max_norm <= 0.0:
        return grads
    flat = [g for _, g in tree_flatten(grads)]
    if not flat:
        return grads
    sq_sum = mx.array(0.0, dtype=mx.float32)
    for g in flat:
        gf = g.astype(mx.float32)
        sq_sum = sq_sum + mx.sum(gf * gf)
    total_norm = mx.sqrt(sq_sum)
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), max_norm / (total_norm + 1e-6))
    return tree_map(lambda g: g * scale.astype(g.dtype), grads)


class JointLlmJepaTrainer:
    """Joint trainer for `.soma` Spine AR + Tier 1 Action-Conditioned JEPA World Model."""

    def __init__(
        self,
        spine: SomaScratchModel,
        *,
        latent_dim: int | None = None,
        predictor_hidden_dim: int | None = None,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        ema_tau: float = 0.99,
        lambda_ar: float = 1.0,
        lambda_jepa: float = 1.0,
        lambda_outcome: float = 1.0,
        lambda_sigreg: float = 0.25,
        smooth_l1_beta: float = 1.0,
        max_grad_norm: float = 1.0,
        use_rms_norm: bool = False,
    ) -> None:
        self.spine = spine
        self.spine_dim = spine.config.hidden_size
        self.latent_dim = latent_dim or self.spine_dim
        self.predictor_hidden_dim = predictor_hidden_dim or (2 * self.latent_dim)

        self.online_encoder = LatentProjector(
            in_dim=self.spine_dim,
            latent_dim=self.latent_dim,
        )
        self.predictor = ActionConditionedJepaPredictor(
            dim=self.latent_dim,
            hidden_dim=self.predictor_hidden_dim,
            use_rms_norm=use_rms_norm,
        )
        self.ema_target_encoder = EmaTargetEncoder(self.online_encoder, tau=ema_tau)

        self.model = _JointWorldTrainable(
            spine=self.spine,
            online_encoder=self.online_encoder,
            predictor=self.predictor,
        )
        mx.eval(self.model.parameters())

        self.optimizer = optim.AdamW(learning_rate=lr, weight_decay=weight_decay)
        self.ema_tau = float(ema_tau)
        self.lambda_ar = float(lambda_ar)
        self.lambda_jepa = float(lambda_jepa)
        self.lambda_outcome = float(lambda_outcome)
        self.lambda_sigreg = float(lambda_sigreg)
        self.smooth_l1_beta = float(smooth_l1_beta)
        self.max_grad_norm = float(max_grad_norm)
        self.step_count = 0
        self.last_metrics: dict[str, float] = {}

    def _encode_spine_pooled(
        self, tokens: mx.array, valid_mask: mx.array
    ) -> mx.array:
        _, h_mid = self.model.spine.forward_with_h_mid(tokens)
        return _mean_pool_masked(h_mid, valid_mask)

    def train_step(self, batch: list[WorldTransitionSample]) -> dict[str, float]:
        """Run one joint optimization step across AR, JEPA, outcome BCE, and SIGReg."""
        if not batch:
            raise ValueError("batch must contain at least one WorldTransitionSample")

        before_seqs = [s.state_before_tokens for s in batch]
        action_seqs = [s.action_tokens for s in batch]
        after_seqs = [s.state_after_tokens for s in batch]
        traj_seqs = [
            s.state_before_tokens + s.action_tokens + s.state_after_tokens
            for s in batch
        ]

        before_toks, before_mask = _pad_token_sequences(before_seqs)
        action_toks, action_mask = _pad_token_sequences(action_seqs)
        after_toks, after_mask = _pad_token_sequences(after_seqs)
        traj_toks, traj_mask = _pad_token_sequences(traj_seqs)
        passed_targets = mx.array(
            [1.0 if s.verifier_passed else 0.0 for s in batch], dtype=mx.float32
        )

        # Target branch: stop-gradient through Spine + EMA encoder.
        _, h_after_seq = self.model.spine.forward_with_h_mid(after_toks)
        h_after_pooled = mx.stop_gradient(_mean_pool_masked(h_after_seq, after_mask))
        z_after_target = self.ema_target_encoder.encode(h_after_pooled)

        def loss_fn(model: _JointWorldTrainable) -> tuple[mx.array, dict[str, mx.array]]:
            # 1. Autoregressive token loss on Spine over full transition trajectory.
            if self.lambda_ar > 0.0 and traj_toks.shape[1] >= 2:
                logits_traj, _ = model.spine.forward_with_h_mid(traj_toks)
                shift_logits = logits_traj[:, :-1, :].astype(mx.float32)
                shift_labels = traj_toks[:, 1:]
                shift_mask = traj_mask[:, 1:].astype(mx.float32)
                ce = nn.losses.cross_entropy(
                    shift_logits, shift_labels, reduction="none"
                )
                l_ar = mx.sum(ce * shift_mask) / mx.maximum(mx.sum(shift_mask), 1.0)
            else:
                l_ar = mx.array(0.0, dtype=mx.float32)

            # 2. Online Spine h_mid taps + JEPA latent prediction.
            _, h_before_seq = model.spine.forward_with_h_mid(before_toks)
            _, h_action_seq = model.spine.forward_with_h_mid(action_toks)
            h_before = _mean_pool_masked(h_before_seq, before_mask)
            h_action = _mean_pool_masked(h_action_seq, action_mask)

            z_before = model.online_encoder(h_before)
            z_action = model.online_encoder(h_action)
            z_pred_after, pass_logit = model.predictor(z_before, z_action)

            l_jepa = nn.losses.smooth_l1_loss(
                z_pred_after.astype(mx.float32),
                z_after_target.astype(mx.float32),
                beta=self.smooth_l1_beta,
                reduction="mean",
            )

            # 3. Verifier outcome BCE loss.
            l_outcome = nn.losses.binary_cross_entropy(
                pass_logit.astype(mx.float32),
                passed_targets,
                with_logits=True,
                reduction="mean",
            )

            # 4. SIGReg isotropic Gaussian anti-collapse loss.
            l_sigreg = sigreg_loss(z_pred_after)

            total_loss = (
                self.lambda_ar * l_ar
                + self.lambda_jepa * l_jepa
                + self.lambda_outcome * l_outcome
                + self.lambda_sigreg * l_sigreg
            )

            # Diagnostics: cosine similarity, batch retrieval accuracy, latent std, outcome acc.
            z_p_norm = z_pred_after.astype(mx.float32) / (
                mx.linalg.norm(z_pred_after.astype(mx.float32), axis=-1, keepdims=True)
                + 1e-8
            )
            z_t_norm = z_after_target.astype(mx.float32) / (
                mx.linalg.norm(z_after_target.astype(mx.float32), axis=-1, keepdims=True)
                + 1e-8
            )
            sim_matrix = z_p_norm @ z_t_norm.T
            latent_cosine_sim = mx.mean(mx.diag(sim_matrix))
            top1_idx = mx.argmax(sim_matrix, axis=-1)
            latent_cosine_acc = mx.mean(
                (top1_idx == mx.arange(sim_matrix.shape[0])).astype(mx.float32)
            )
            latent_std = mx.mean(mx.std(z_pred_after.astype(mx.float32), axis=0))
            outcome_acc = mx.mean(
                ((pass_logit > 0.0).astype(mx.float32) == passed_targets).astype(
                    mx.float32
                )
            )

            aux = {
                "l_ar": l_ar,
                "l_jepa": l_jepa,
                "l_outcome": l_outcome,
                "l_sigreg": l_sigreg,
                "latent_cosine_sim": latent_cosine_sim,
                "latent_cosine_acc": latent_cosine_acc,
                "latent_std": latent_std,
                "outcome_acc": outcome_acc,
            }
            return total_loss, aux

        loss_and_grad_fn = nn.value_and_grad(self.model, loss_fn)
        (total_loss, aux), grads = loss_and_grad_fn(self.model)
        grads = _clip_grads_global_norm(grads, self.max_grad_norm)
        self.optimizer.update(self.model, grads)
        mx.eval(
            self.model.parameters(),
            self.optimizer.state,
            total_loss,
            *aux.values(),
        )

        # Momentum EMA update on target encoder after online step.
        ema_delta = self.ema_target_encoder.update(self.model.online_encoder)
        self.step_count += 1

        metrics: dict[str, float] = {
            "loss": float(total_loss.item()),
            "l_ar": float(aux["l_ar"].item()),
            "l_jepa": float(aux["l_jepa"].item()),
            "l_outcome": float(aux["l_outcome"].item()),
            "l_sigreg": float(aux["l_sigreg"].item()),
            "latent_cosine_sim": float(aux["latent_cosine_sim"].item()),
            "latent_cosine_acc": float(aux["latent_cosine_acc"].item()),
            "latent_std": float(aux["latent_std"].item()),
            "outcome_acc": float(aux["outcome_acc"].item()),
            "ema_delta": float(ema_delta),
            "ema_tau": float(self.ema_tau),
            "step": float(self.step_count),
        }
        self.last_metrics = metrics
        return metrics

    def export_tier1_predictor_craft(
        self, out_dir: Path, spine_hash: str, *, license: str = "Apache-2.0"
    ) -> Path:
        """Export trained Tier 1 predictor weights to ``predictor.safetensors`` + ``craft.toml``.

        Writes a contract-valid ``soma.craft/0.2`` bundle (``kind = "other"``,
        ``runtime = soma-tier1-jepa``) with BLAKE3 digests of the weights file.
        """
        if not spine_hash:
            raise ValueError("spine_hash must be non-empty")
        if not license:
            raise ValueError("license must be non-empty")

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        mx.eval(
            self.model.predictor.parameters(),
            self.model.online_encoder.parameters(),
            self.ema_target_encoder.encoder.parameters(),
        )

        tensors: dict[str, np.ndarray] = {}
        for prefix, mod in (
            ("predictor", self.model.predictor),
            ("online_encoder", self.model.online_encoder),
            ("ema_target_encoder", self.ema_target_encoder.encoder),
        ):
            for key, arr in tree_flatten(mod.parameters()):
                np_arr = np.asarray(arr.astype(mx.float32))
                tensors[f"{prefix}.{key}"] = np.ascontiguousarray(np_arr)

        weights_path = out_path / "predictor.safetensors"
        save_safetensors(tensors, str(weights_path))

        raw_bytes = weights_path.read_bytes()
        weights_blake3 = _blake3_digest(raw_bytes)

        craft_name = out_path.name[:-6] if out_path.name.endswith(".craft") else out_path.name
        if not craft_name:
            craft_name = "tier1-jepa-predictor"

        if _BLAKE3_HEX_RE.match(str(spine_hash)):
            base_hash = str(spine_hash)
        else:
            base_hash = _blake3_digest(str(spine_hash).encode("utf-8"))

        ext: dict[str, Any] = {
            "spine_hash": str(spine_hash),
            "weights_file": "predictor.safetensors",
            "predictor_blake3": weights_blake3,
            "spine_hidden_size": int(self.spine_dim),
            "latent_dim": int(self.latent_dim),
            "predictor_hidden_dim": int(self.predictor_hidden_dim),
            "ema_tau": float(self.ema_tau),
            "train_steps": int(self.step_count),
            "domains": sorted(VALID_DOMAINS),
        }
        if self.last_metrics:
            ext["metrics"] = {k: float(v) for k, v in self.last_metrics.items()}

        craft_doc: dict[str, Any] = {
            "schema": CRAFT_SCHEMA,
            "kind": CRAFT_KIND,
            "name": craft_name,
            "version": "0.1.0",
            "license": license,
            "created_at": _utc_now_rfc3339(),
            "base": {
                "model_id": f"spine:{spine_hash}",
                "hash": base_hash,
                "quantization": "none",
            },
            "runtime": {
                "id": "soma-tier1-jepa",
                "version": "1",
            },
            "files": [
                {
                    "path": "predictor.safetensors",
                    "size": len(raw_bytes),
                    "hash": weights_blake3,
                    "role": "weights",
                }
            ],
            "ext": {"jepa": ext},
        }

        craft_toml_path = out_path / "craft.toml"
        craft_toml_path.write_text(tomli_w.dumps(craft_doc), encoding="utf-8")
        return out_path


def verify_tier1_predictor_craft(
    craft_dir: Path, expected_spine_hash: str | None = None
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Verify ``craft.toml`` metadata and BLAKE3 digest, and load ``predictor.safetensors``."""
    bundle_dir = Path(craft_dir)
    craft_toml = bundle_dir / "craft.toml"
    if not craft_toml.is_file():
        raise FileNotFoundError(f"missing craft.toml in {bundle_dir}")

    doc = tomllib.loads(craft_toml.read_text(encoding="utf-8"))
    if doc.get("schema") != CRAFT_SCHEMA:
        raise ValueError(
            f"unexpected craft schema {doc.get('schema')!r}, expected {CRAFT_SCHEMA!r}"
        )
    if doc.get("kind") != CRAFT_KIND:
        raise ValueError(
            f"unexpected craft kind {doc.get('kind')!r}, expected {CRAFT_KIND!r}"
        )
    ext = doc.get("ext", {}).get("jepa") if isinstance(doc.get("ext"), dict) else None
    if not isinstance(ext, dict):
        raise ValueError("craft.toml is missing ext.jepa metadata")
    if expected_spine_hash is not None and ext.get("spine_hash") != expected_spine_hash:
        raise ValueError(
            f"spine_hash mismatch: expected {expected_spine_hash!r}, got {ext.get('spine_hash')!r}"
        )

    files = {f["path"]: f for f in doc.get("files", []) if isinstance(f, dict) and "path" in f}
    weights_rel = ext.get("weights_file", "predictor.safetensors")
    weights_path = bundle_dir / weights_rel
    if not weights_path.is_file():
        raise FileNotFoundError(f"missing weights file {weights_path}")
    declared = files.get(weights_rel)
    if declared is None:
        raise ValueError(f"{weights_rel!r} is not listed in craft.toml files")

    actual_blake3 = _blake3_digest(weights_path.read_bytes())
    expected_blake3 = ext.get("predictor_blake3") or declared.get("hash")
    if expected_blake3 != actual_blake3 or declared.get("hash") != actual_blake3:
        raise ValueError(
            f"BLAKE3 mismatch for {weights_rel}: manifest has {expected_blake3!r}, "
            f"actual is {actual_blake3!r}"
        )

    weights = load_safetensors(str(weights_path))
    return doc, weights
