"""Phase 6: Meta-EGM, Counterfactual Dreaming & MLX Settling Benchmark.

Provides:
  - `CounterfactualDreamer`: synthesizes boundary-probing counterfactual struct
    episodes with exact `.handbook` ABI ground truth and hard-negative layouts
    for `soma sleep` contrastive consolidation.
  - `MetaTopologySynthesizer`: discovers node/relation factor topologies from
    unseen relational domain observations, trains a compact typed factor-energy
    table + top-2 order-statistic bilinear/MLP energy model via contrastive
    energy margin loss, calibrates its decision threshold, and exports the
    synthesized organ as a verified `soma.craft/0.2` (`kind = "organ"`) GGUF
    bundle.
  - `benchmark_settling_backends`: benchmarks a vectorized energy-settling loop
    on NumPy and (when available) Apple Silicon MLX.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

from .handbook_clamp import HandbookClamp, StructClamps, clamp_struct_constraints
from .organ import (
    OrganRuntime,
    calibrate_energy_threshold,
    contrastive_energy_margin,
    contrastive_energy_margin_grad,
    export_organ_craft,
)
from .structs import N_PAD, REPRS, TYPES

_TYPE_NAMES: tuple[str, ...] = tuple(name for name, _, _ in TYPES)
_TYPE_ALIGN: dict[str, int] = {name: align for name, _, align in TYPES}


def _normalize_fields(fields: Sequence[str | int]) -> list[str]:
    out: list[str] = []
    for f in fields:
        if isinstance(f, (int, np.integer)):
            idx = int(f)
            if 0 <= idx < len(TYPES):
                out.append(TYPES[idx][0])
            else:
                raise KeyError(f"unknown field type id: {idx}")
        else:
            out.append(str(f))
    return out


def _normalize_repr(repr_name: str | int) -> str:
    if isinstance(repr_name, (int, np.integer)):
        idx = int(repr_name)
        if 0 <= idx < len(REPRS):
            return REPRS[idx]
        raise KeyError(f"unknown repr id: {idx}")
    return str(repr_name)


def _make_negative_layout(
    clamps: StructClamps,
    base_clamps: StructClamps,
    variant_index: int,
) -> dict[str, Any]:
    """Construct a hard-negative layout guaranteed to violate `clamps`."""
    pos_pads = list(clamps.exact_pads)
    pos_tail = int(clamps.exact_tail)
    pos_align = int(clamps.exact_align)

    neg_pads = list(pos_pads)
    neg_tail = pos_tail
    neg_align = pos_align

    # Strategy 1: If baseline layout has same field count and violates new clamps,
    # using the un-updated baseline layout is a natural hard negative.
    if (
        variant_index % 3 == 0
        and len(base_clamps.exact_pads) == len(pos_pads)
        and (
            list(base_clamps.exact_pads) != pos_pads
            or int(base_clamps.exact_tail) != pos_tail
            or int(base_clamps.exact_align) != pos_align
        )
    ):
        neg_pads = list(base_clamps.exact_pads)
        neg_tail = int(base_clamps.exact_tail)
        neg_align = int(base_clamps.exact_align)
    else:
        # Strategy 2: Corrupt a non-zero padding slot (simulating missed alignment),
        # or perturb a padding/tail/align slot if all pads are zero.
        nonzero_pad_idxs = [i for i, p in enumerate(pos_pads) if p > 0]
        if nonzero_pad_idxs and variant_index % 2 == 0:
            idx = nonzero_pad_idxs[variant_index % len(nonzero_pad_idxs)]
            neg_pads[idx] = 0
        elif pos_tail > 0 and variant_index % 2 == 1:
            neg_tail = 0
        elif len(neg_pads) > 0:
            idx = variant_index % len(neg_pads)
            neg_pads[idx] = (neg_pads[idx] + 1) % N_PAD
        else:
            neg_align = 2 if pos_align == 1 else 1

    neg_size = int(sum(clamps.sizes) + sum(neg_pads) + neg_tail)
    candidate = {
        "pads": neg_pads,
        "tail": neg_tail,
        "align": neg_align,
        "size": neg_size,
    }
    # Final safety net: guarantee violation_energy is +inf
    if math.isfinite(clamps.violation_energy(candidate)):
        candidate["align"] = 2 if pos_align == 1 else 1
    return candidate


class CounterfactualDreamer:
    """Synthesizes boundary-probing counterfactual struct episodes for consolidation."""

    def __init__(
        self,
        runtime_or_handbook: OrganRuntime | HandbookClamp | Mapping[str, Any] | Path | str | None = None,
        *,
        handbook: HandbookClamp | Mapping[str, Any] | Path | str | None = None,
        seed: int = 0,
    ) -> None:
        if isinstance(runtime_or_handbook, OrganRuntime):
            self.runtime: OrganRuntime | None = runtime_or_handbook
            self.handbook = HandbookClamp(handbook) if handbook is not None else HandbookClamp()
        elif runtime_or_handbook is not None:
            self.runtime = None
            self.handbook = (
                runtime_or_handbook
                if isinstance(runtime_or_handbook, HandbookClamp)
                else HandbookClamp(runtime_or_handbook)
            )
        else:
            self.runtime = None
            self.handbook = HandbookClamp(handbook)
        self.seed = int(seed)

    def dream_struct_boundaries(
        self,
        fields: Sequence[str | int],
        repr_name: str | int = "C",
        *,
        handbook: HandbookClamp | Mapping[str, Any] | Path | str | None = None,
        max_dreams: int = 8,
    ) -> list[dict[str, Any]]:
        """Generate counterfactual struct variants and contrastive ABI pairs.

        Perturbations include:
          - repr switches (`C` <-> `packed` <-> `packed(2)`)
          - adjacent field swaps exposing alignment padding boundaries
          - single-field type mutations altering alignment/size boundaries

        Returns a list of dicts:
          `{fields, repr, positive, negative, boundary_delta}`.
        """
        if max_dreams <= 0:
            return []

        hb = HandbookClamp(handbook) if handbook is not None else self.handbook
        base_fields = _normalize_fields(fields)
        base_repr = _normalize_repr(repr_name)
        base_clamps = clamp_struct_constraints(base_fields, base_repr, hb)
        base_pad_total = int(sum(base_clamps.exact_pads) + base_clamps.exact_tail)

        seen: set[tuple[tuple[str, ...], str]] = {(tuple(base_fields), base_repr)}
        buckets: dict[str, list[tuple[list[str], str, str]]] = {
            "repr_switch": [],
            "adjacent_swap": [],
            "field_mutation": [],
        }

        def _add(v_fields: list[str], v_repr: str, kind: str) -> None:
            key = (tuple(v_fields), v_repr)
            if key not in seen:
                seen.add(key)
                buckets[kind].append((v_fields, v_repr, kind))

        # 1. Repr switches: C <-> packed <-> packed(2)
        for r in REPRS:
            if r != base_repr:
                _add(list(base_fields), r, "repr_switch")

        # 2. Adjacent swaps
        for i in range(len(base_fields) - 1):
            if base_fields[i] != base_fields[i + 1]:
                swapped = list(base_fields)
                swapped[i], swapped[i + 1] = swapped[i + 1], swapped[i]
                _add(swapped, base_repr, "adjacent_swap")

        # 3. Field type mutations (preferring types with different alignment/size)
        rng = np.random.default_rng(self.seed + len(base_fields) * 31)
        if base_fields:
            candidate_types = list(_TYPE_NAMES)
            # Deterministic order with variety across positions
            indices = list(range(len(base_fields)))
            for idx in indices:
                cur = base_fields[idx]
                cur_align = _TYPE_ALIGN.get(cur, 1)
                # Prefer types with different alignment first to expose padding shifts
                alt_types = sorted(
                    [t for t in candidate_types if t != cur],
                    key=lambda t: (abs(_TYPE_ALIGN.get(t, 1) - cur_align) == 0, t),
                )
                # Pick up to 2 diverse mutations per field position
                picks = alt_types[:2] if len(alt_types) >= 2 else alt_types
                if len(alt_types) > 2:
                    extra = alt_types[int(rng.integers(2, len(alt_types)))]
                    picks = [alt_types[0], extra]
                for new_t in picks:
                    mutated = list(base_fields)
                    mutated[idx] = new_t
                    _add(mutated, base_repr, "field_mutation")

        # Score each candidate by boundary-shift magnitude so high-signal boundary
        # transitions are prioritized while preserving diversity across mutation kinds.
        def _evaluate(v_fields: list[str], v_repr: str, kind: str) -> tuple[int, dict[str, Any]]:
            clamps = clamp_struct_constraints(v_fields, v_repr, hb)
            pad_total = int(sum(clamps.exact_pads) + clamps.exact_tail)
            size_delta = int(clamps.exact_size - base_clamps.exact_size)
            pad_delta = int(pad_total - base_pad_total)
            align_delta = int(clamps.exact_align - base_clamps.exact_align)
            changed_pads = (
                int(sum(1 for a, b in zip(clamps.exact_pads, base_clamps.exact_pads) if a != b))
                if len(clamps.exact_pads) == len(base_clamps.exact_pads)
                else len(clamps.exact_pads)
            )
            positive = {
                "pads": list(clamps.exact_pads),
                "tail": int(clamps.exact_tail),
                "align": int(clamps.exact_align),
                "size": int(clamps.exact_size),
            }
            boundary_delta = {
                "mutation": kind,
                "size_delta": size_delta,
                "pad_bytes_delta": pad_delta,
                "align_delta": align_delta,
                "changed_pad_positions": changed_pads,
            }
            signal = abs(size_delta) + 2 * abs(pad_delta) + abs(align_delta) + changed_pads
            return signal, {
                "fields": v_fields,
                "repr": v_repr,
                "positive": positive,
                "clamps": clamps,
                "boundary_delta": boundary_delta,
            }

        ranked_buckets: dict[str, list[dict[str, Any]]] = {}
        for kind, items in buckets.items():
            scored = [_evaluate(vf, vr, k) for vf, vr, k in items]
            scored.sort(key=lambda pair: pair[0], reverse=True)
            ranked_buckets[kind] = [entry for _, entry in scored]

        # Interleave across mutation kinds (round-robin) so dreams are diverse
        selected: list[dict[str, Any]] = []
        order = ("repr_switch", "adjacent_swap", "field_mutation")
        cursors = {k: 0 for k in order}
        while len(selected) < max_dreams:
            progressed = False
            for kind in order:
                if len(selected) >= max_dreams:
                    break
                cur = cursors[kind]
                if cur < len(ranked_buckets[kind]):
                    selected.append(ranked_buckets[kind][cur])
                    cursors[kind] = cur + 1
                    progressed = True
            if not progressed:
                break

        dreams: list[dict[str, Any]] = []
        for idx, item in enumerate(selected):
            clamps: StructClamps = item["clamps"]
            positive = item["positive"]
            negative = _make_negative_layout(clamps, base_clamps, idx)
            record: dict[str, Any] = {
                "fields": item["fields"],
                "repr": item["repr"],
                "positive": positive,
                "negative": negative,
                "boundary_delta": item["boundary_delta"],
            }
            if self.runtime is not None:
                record["pos_energy"] = float(
                    self.runtime.score_candidate(
                        item["fields"], positive, repr_name=item["repr"], handbook=hb
                    )
                )
                record["neg_energy"] = float(
                    self.runtime.score_candidate(
                        item["fields"], negative, repr_name=item["repr"], handbook=hb
                    )
                )
            dreams.append(record)

        return dreams


# ------------------------------------------------ MetaTopologySynthesizer


def _softplus(x: np.ndarray) -> np.ndarray:
    """Numerically stable softplus: log(1 + exp(x))."""
    return np.logaddexp(0.0, x)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


class MetaTopologySynthesizer:
    """Synthesizes a typed relational factor-energy organ from unseen domain rules.

    Each relation factor combines:
      1. A compact typed factor-energy table `factor_table[r, s, d]`
      2. A per-relation bilinear interaction `u_s^T B_r u_d`
      3. A per-relation top-2 order-statistic MLP over `[u_s; u_d]`

    Trained with `contrastive_energy_margin` so valid relations settle near 0
    and invalid relations rise above `margin`, then threshold-calibrated via
    `calibrate_energy_threshold`.
    """

    def __init__(
        self,
        observations: Sequence[tuple[str, str, str, bool]] | None = None,
        *,
        embed_dim: int = 8,
        hidden_dim: int = 16,
        margin: float = 2.0,
        lr: float = 0.08,
        steps: int = 200,
        l2_reg: float = 1e-3,
        seed: int = 0,
    ) -> None:
        self.embed_dim = int(embed_dim)
        self.hidden_dim = max(2, int(hidden_dim))
        self.margin = float(margin)
        self.lr = float(lr)
        self.steps = int(steps)
        self.l2_reg = float(l2_reg)
        self.seed = int(seed)

        self.node_types: list[str] = []
        self.relation_types: list[str] = []
        self._node_to_id: dict[str, int] = {}
        self._rel_to_id: dict[str, int] = {}

        self.params: dict[str, np.ndarray] = {}
        self.calibration: dict[str, float] = {}
        self.edge_threshold: float = 0.5 * self.margin
        self.loss_history: list[float] = []

        if observations is not None:
            self.fit(observations)

    def _init_params(self, n_nodes: int, n_rels: int) -> None:
        rng = np.random.default_rng(self.seed)
        d = self.embed_dim
        h = self.hidden_dim
        self.params = {
            "factor_table": np.zeros((n_rels, n_nodes, n_nodes), dtype=np.float64),
            "node_emb": rng.normal(0.0, 0.25, size=(n_nodes, d)).astype(np.float64),
            "rel_bilinear": rng.normal(0.0, 0.25 / math.sqrt(d), size=(n_rels, d, d)).astype(np.float64),
            "rel_w1": rng.normal(0.0, 0.35 / math.sqrt(2 * d), size=(n_rels, 2 * d, h)).astype(np.float64),
            "rel_b1": np.zeros((n_rels, h), dtype=np.float64),
            "rel_w2": rng.normal(0.0, 0.35, size=(n_rels, h)).astype(np.float64),
            "rel_b2": np.zeros((n_rels,), dtype=np.float64),
        }

    def _forward_edges(
        self,
        src_ids: np.ndarray,
        rel_ids: np.ndarray,
        dst_ids: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Vectorized forward pass returning `(energies, cache)` for a batch of edges."""
        p = self.params
        u_s = p["node_emb"][src_ids]  # (B, D)
        u_d = p["node_emb"][dst_ids]  # (B, D)
        b_r = p["rel_bilinear"][rel_ids]  # (B, D, D)

        # 1. Typed factor table
        e_tab = p["factor_table"][rel_ids, src_ids, dst_ids]  # (B,)

        # 2. Per-relation bilinear interaction u_s^T B_r u_d
        bu_d = np.einsum("bij,bj->bi", b_r, u_d)  # (B, D)
        e_bi = np.einsum("bi,bi->b", u_s, bu_d)  # (B,)

        # 3. Per-relation top-2 order-statistic MLP
        z = np.concatenate([u_s, u_d], axis=-1)  # (B, 2D)
        w1 = p["rel_w1"][rel_ids]  # (B, 2D, H)
        b1 = p["rel_b1"][rel_ids]  # (B, H)
        pre_h = np.einsum("bi,bih->bh", z, w1) + b1  # (B, H)
        h = np.maximum(0.0, pre_h)  # (B, H)

        w2 = p["rel_w2"][rel_ids]  # (B, H)
        b2 = p["rel_b2"][rel_ids]  # (B,)
        v = h * w2  # (B, H)

        # Top-2 order-statistic pooling along hidden units
        top2_idx = np.argpartition(v, -2, axis=-1)[:, -2:]  # (B, 2)
        top2_mask = np.zeros_like(v)
        rows = np.arange(v.shape[0])[:, None]
        top2_mask[rows, top2_idx] = 0.5
        e_mlp = np.sum(v * top2_mask, axis=-1) + b2  # (B,)

        logits = e_tab + e_bi + e_mlp
        energies = _softplus(logits)

        cache = {
            "src_ids": src_ids,
            "rel_ids": rel_ids,
            "dst_ids": dst_ids,
            "u_s": u_s,
            "u_d": u_d,
            "b_r": b_r,
            "bu_d": bu_d,
            "z": z,
            "pre_h": pre_h,
            "h": h,
            "w1": w1,
            "w2": w2,
            "top2_mask": top2_mask,
            "logits": logits,
        }
        return energies, cache

    def _backward_edges(
        self,
        d_energies: np.ndarray,
        cache: dict[str, Any],
    ) -> dict[str, np.ndarray]:
        """Analytical gradients wrt all factor parameters."""
        p = self.params
        grads = {k: np.zeros_like(v) for k, v in p.items()}

        src_ids = cache["src_ids"]
        rel_ids = cache["rel_ids"]
        dst_ids = cache["dst_ids"]
        u_s = cache["u_s"]
        u_d = cache["u_d"]
        b_r = cache["b_r"]
        bu_d = cache["bu_d"]
        z = cache["z"]
        pre_h = cache["pre_h"]
        h = cache["h"]
        w1 = cache["w1"]
        w2 = cache["w2"]
        top2_mask = cache["top2_mask"]
        logits = cache["logits"]

        d_logits = d_energies * _sigmoid(logits)  # (B,)

        # 1. Table grad
        np.add.at(grads["factor_table"], (rel_ids, src_ids, dst_ids), d_logits)

        # 2. Bilinear grad
        d_u_s = d_logits[:, None] * bu_d  # (B, D)
        d_u_d = d_logits[:, None] * np.einsum("bij,bi->bj", b_r, u_s)  # (B, D)
        d_b_r = d_logits[:, None, None] * (u_s[:, :, None] * u_d[:, None, :])  # (B, D, D)
        np.add.at(grads["rel_bilinear"], rel_ids, d_b_r)

        # 3. Top-2 MLP grad
        np.add.at(grads["rel_b2"], rel_ids, d_logits)
        d_v = d_logits[:, None] * top2_mask  # (B, H)
        d_w2 = d_v * h  # (B, H)
        d_h = d_v * w2  # (B, H)
        np.add.at(grads["rel_w2"], rel_ids, d_w2)

        d_pre_h = d_h * (pre_h > 0.0).astype(np.float64)  # (B, H)
        np.add.at(grads["rel_b1"], rel_ids, d_pre_h)
        d_w1 = z[:, :, None] * d_pre_h[:, None, :]  # (B, 2D, H)
        np.add.at(grads["rel_w1"], rel_ids, d_w1)

        d_z = np.einsum("bih,bh->bi", w1, d_pre_h)  # (B, 2D)
        d = self.embed_dim
        d_u_s = d_u_s + d_z[:, :d]
        d_u_d = d_u_d + d_z[:, d:]

        np.add.at(grads["node_emb"], src_ids, d_u_s)
        np.add.at(grads["node_emb"], dst_ids, d_u_d)

        return grads

    def fit(self, observations: Sequence[tuple[str, str, str, bool]]) -> dict[str, float]:
        """Discover topology from `(src_type, relation, dst_type, is_valid)` tuples and train."""
        if not observations:
            raise ValueError("observations must be non-empty")

        nodes_set: set[str] = set()
        rels_set: set[str] = set()
        pos_list: list[tuple[str, str, str]] = []
        neg_list: list[tuple[str, str, str]] = []

        for src, rel, dst, is_valid in observations:
            s, r, d = str(src), str(rel), str(dst)
            nodes_set.add(s)
            nodes_set.add(d)
            rels_set.add(r)
            if bool(is_valid):
                pos_list.append((s, r, d))
            else:
                neg_list.append((s, r, d))

        if not pos_list or not neg_list:
            raise ValueError("observations must contain both valid (True) and invalid (False) tuples")

        self.node_types = sorted(nodes_set)
        self.relation_types = sorted(rels_set)
        self._node_to_id = {n: i for i, n in enumerate(self.node_types)}
        self._rel_to_id = {r: i for i, r in enumerate(self.relation_types)}

        self._init_params(len(self.node_types), len(self.relation_types))

        pos_s = np.array([self._node_to_id[s] for s, _, _ in pos_list], dtype=np.int64)
        pos_r = np.array([self._rel_to_id[r] for _, r, _ in pos_list], dtype=np.int64)
        pos_d = np.array([self._node_to_id[d] for _, _, d in pos_list], dtype=np.int64)

        neg_s = np.array([self._node_to_id[s] for s, _, _ in neg_list], dtype=np.int64)
        neg_r = np.array([self._rel_to_id[r] for _, r, _ in neg_list], dtype=np.int64)
        neg_d = np.array([self._node_to_id[d] for _, _, d in neg_list], dtype=np.int64)

        all_s = np.concatenate([pos_s, neg_s])
        all_r = np.concatenate([pos_r, neg_r])
        all_d = np.concatenate([pos_d, neg_d])
        n_pos = len(pos_list)

        # Adam state
        m_state = {k: np.zeros_like(v) for k, v in self.params.items()}
        v_state = {k: np.zeros_like(v) for k, v in self.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        self.loss_history = []
        for step in range(1, self.steps + 1):
            energies, cache = self._forward_edges(all_s, all_r, all_d)
            e_pos = energies[:n_pos]
            e_neg = energies[n_pos:]

            # Pairwise contrastive margin loss using egm.organ.contrastive_energy_margin_grad
            hinge_loss, d_pos_mat, d_neg_mat = contrastive_energy_margin_grad(
                e_pos[:, None],
                e_neg[None, :],
                margin=self.margin,
            )
            # Small positive anchoring so valid states settle near ~0
            anchor_weight = 0.15
            anchor_loss = anchor_weight * float(np.mean(e_pos))
            total_loss = hinge_loss + anchor_loss
            self.loss_history.append(total_loss)

            d_e_pos = np.sum(d_pos_mat, axis=1) + (anchor_weight / float(n_pos))
            d_e_neg = np.sum(d_neg_mat, axis=0)
            d_energies = np.concatenate([d_e_pos, d_e_neg])

            grads = self._backward_edges(d_energies, cache)

            for k in self.params:
                g = grads[k] + self.l2_reg * self.params[k]
                m_state[k] = beta1 * m_state[k] + (1.0 - beta1) * g
                v_state[k] = beta2 * v_state[k] + (1.0 - beta2) * (g * g)
                m_hat = m_state[k] / (1.0 - beta1**step)
                v_hat = v_state[k] / (1.0 - beta2**step)
                self.params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

        # Calibrate decision threshold using egm.organ.calibrate_energy_threshold
        final_energies, _ = self._forward_edges(all_s, all_r, all_d)
        e_pos_final = final_energies[:n_pos]
        e_neg_final = final_energies[n_pos:]
        self.calibration = calibrate_energy_threshold(e_pos_final, e_neg_final)
        self.calibration["contrastive_margin_loss"] = contrastive_energy_margin(
            e_pos_final[:, None], e_neg_final[None, :], margin=self.margin
        )
        self.edge_threshold = float(self.calibration["threshold"])
        return dict(self.calibration)

    def score_edge(self, src_type: str, relation: str, dst_type: str) -> float:
        """Return settled energy for a single typed relational edge."""
        if not self.params:
            raise RuntimeError("MetaTopologySynthesizer must be fit before scoring")
        s_id = self._node_to_id.get(str(src_type))
        r_id = self._rel_to_id.get(str(relation))
        d_id = self._node_to_id.get(str(dst_type))
        if s_id is None or r_id is None or d_id is None:
            return float(max(self.margin * 2.0, self.edge_threshold + 1.0))

        e, _ = self._forward_edges(
            np.array([s_id], dtype=np.int64),
            np.array([r_id], dtype=np.int64),
            np.array([d_id], dtype=np.int64),
        )
        return float(e[0])

    def score_graph(self, edges: Sequence[tuple[str, str, str]]) -> dict[str, Any]:
        """Score a relational graph and identify any violated edges.

        Returns `{total_energy, per_edge_energies, valid_prediction, violated_edges}`.
        """
        per_edge_energies = [self.score_edge(s, r, d) for s, r, d in edges]
        violated_edges = [
            (str(s), str(r), str(d))
            for (s, r, d), e in zip(edges, per_edge_energies)
            if e > self.edge_threshold
        ]
        total_energy = float(sum(per_edge_energies))
        return {
            "total_energy": total_energy,
            "per_edge_energies": per_edge_energies,
            "valid_prediction": len(violated_edges) == 0,
            "violated_edges": violated_edges,
        }

    def export_as_organ(
        self,
        out_dir: Path | str,
        *,
        name: str,
        version: str,
        base_model_id: str,
        base_hash: str,
        domains: Sequence[str] = ("systems",),
        keywords: Sequence[str] = (),
        trigger_vec: Sequence[float] | None = None,
        organ_name: str | None = None,
        verifier: str = "meta_topology",
        description: str = "",
    ) -> Path:
        """Export the synthesized factor topology & weights as a verified `soma.craft/0.2` organ."""
        if not self.params:
            raise RuntimeError("MetaTopologySynthesizer must be fit before exporting")

        model_weights = {k: np.asarray(v, dtype=np.float32) for k, v in self.params.items()}
        resolved_organ_name = organ_name or name.replace("-", "_")
        gguf_metadata: dict[str, Any] = {
            "egm.meta.node_types": json.dumps(self.node_types),
            "egm.meta.relation_types": json.dumps(self.relation_types),
            "egm.meta.edge_threshold": float(self.edge_threshold),
            "egm.meta.margin": float(self.margin),
            "egm.meta.embed_dim": int(self.embed_dim),
            "egm.meta.hidden_dim": int(self.hidden_dim),
            "egm.meta.auroc": float(self.calibration.get("auroc", 0.0)),
        }

        return export_organ_craft(
            model_weights,
            out_dir,
            name=name,
            version=version,
            base_model_id=base_model_id,
            base_hash=base_hash,
            organ_name=resolved_organ_name,
            verifier=verifier,
            domains=domains,
            keywords=keywords,
            trigger_vec=trigger_vec,
            description=description or f"Meta-EGM synthesized relational organ ({name})",
            gguf_metadata=gguf_metadata,
        )


# ---------------------------------------------- MLX vs NumPy settling benchmark


def benchmark_settling_backends(
    n_steps: int = 20,
    dim: int = 64,
    *,
    batch_size: int = 256,
    seed: int = 0,
) -> dict[str, Any]:
    """Benchmark a vectorized damped energy-settling loop on NumPy and MLX (if available).

    Returns `{numpy_ms, mlx_ms, speedup, mlx_available}`.
    """
    n_steps = max(1, int(n_steps))
    dim = max(1, int(dim))
    batch_size = max(1, int(batch_size))

    rng = np.random.default_rng(seed)
    m = rng.normal(0.0, 1.0 / math.sqrt(dim), size=(dim, dim)).astype(np.float32)
    a_np = (m.T @ m + np.float32(0.25) * np.eye(dim, dtype=np.float32)).astype(np.float32)
    b_np = rng.normal(0.0, 0.5, size=(batch_size, dim)).astype(np.float32)
    x0_np = rng.normal(0.0, 1.0, size=(batch_size, dim)).astype(np.float32)

    lr = np.float32(0.05)
    lam = np.float32(0.5)

    def _run_numpy(x_init: np.ndarray) -> np.ndarray:
        x = x_init.copy()
        for _ in range(n_steps):
            grad = x @ a_np - b_np - lam * np.maximum(np.float32(0.0), -x)
            x = x - lr * grad
        return x

    # Warmup + timed NumPy run
    _ = _run_numpy(x0_np)
    t0 = time.perf_counter()
    _ = _run_numpy(x0_np)
    numpy_ms = (time.perf_counter() - t0) * 1000.0

    mlx_available = False
    mlx_ms: float | None = None
    speedup: float | None = None

    try:
        import mlx.core as mx  # type: ignore[import-not-found]

        mlx_available = True
        a_mx = mx.array(a_np)
        b_mx = mx.array(b_np)
        x0_mx = mx.array(x0_np)
        mx.eval(a_mx, b_mx, x0_mx)

        def _run_mlx(x_init: Any) -> Any:
            x = x_init
            for _ in range(n_steps):
                grad = (x @ a_mx) - b_mx - lam * mx.maximum(0.0, -x)
                x = x - lr * grad
            mx.eval(x)
            return x

        # Warmup + timed MLX run
        _ = _run_mlx(x0_mx)
        t0 = time.perf_counter()
        _ = _run_mlx(x0_mx)
        mlx_ms = (time.perf_counter() - t0) * 1000.0
        speedup = float(numpy_ms / mlx_ms) if mlx_ms > 0.0 else None
    except ImportError:
        pass

    return {
        "numpy_ms": float(numpy_ms),
        "mlx_ms": float(mlx_ms) if mlx_ms is not None else None,
        "speedup": float(speedup) if speedup is not None else None,
        "mlx_available": mlx_available,
    }
