# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 12: Search-to-Weight Frontier RSI & SVD-Space Invariant LoRA Crossover.

Provides three frontier RSI primitives:
- :class:`SearchToWeightRSI`: Critic-guided beam search (System-2 slow deliberation)
  and Search-to-Weight Distillation into fast single-pass intuition
  (:class:`WorldModelCritic` + :class:`PlasticityStore`).
- :func:`merge_lora_svd_invariant`: Basis-invariant LoRA crossover that reconstructs
  each layer's low-rank weight delta ``ΔW = B @ A``, merges in ``ΔW``-space
  (Gram-Schmidt ``orthogonal``, ``ties``, or ``linear``), and re-factorizes via
  truncated SVD back into ``(lora_a, lora_b)``.
- :func:`attach_epigenetic_lineage`: Embeds winning :class:`EpigeneticScaffold`
  genes into a ``soma.craft/0.2`` document's ``[ext.epigenetics]`` table so merged
  crafts propagate both weights and meta-learning recipes across ``soma-hub``.
"""
from __future__ import annotations

import copy
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from .critic import WorldModelCritic
from .epigenetics import SCAFFOLD_SCHEMA, clamp_genes
from .plasticity import PlasticityStore
from .util import now

# Supported LoRA (A, B) tensor key suffix pairs.
_LORA_SUFFIX_PAIRS: tuple[tuple[str, str], ...] = (
    (".lora_a.weight", ".lora_b.weight"),
    (".lora_A.weight", ".lora_B.weight"),
    (".lora_a", ".lora_b"),
    (".lora_A", ".lora_B"),
)


# ------------------------------------------------------------------ Search-to-Weight RSI


class SearchToWeightRSI:
    """System-2 Critic-guided tree search + System-1 Search-to-Weight distillation."""

    def tree_search(
        self,
        prompt: str,
        *,
        propose_fn: Callable[[str, str, int], Iterable[str]],
        verifier_fn: Callable[[str], bool],
        critic: WorldModelCritic,
        beam_width: int = 3,
        max_depth: int = 3,
    ) -> dict[str, Any]:
        """Run Critic-guided beam search with early stop on deterministic verifier pass.

        At each depth ``step`` in ``1..max_depth``:
        1. Expands every prefix in the current beam via ``propose_fn(prompt, prefix, step)``.
        2. Scores every generated candidate with ``critic.predict(prompt, cand)``.
        3. Retains the top ``beam_width`` candidates by Critic score.
        4. Evaluates the deterministic ``verifier_fn(cand)`` on retained beam candidates
           in ranked order, returning immediately on the first verified pass.

        Returns a dict with keys:
        ``prompt``, ``solved``, ``best_candidate``, ``depth_found``,
        ``nodes_explored``, and ``trajectory``.
        """
        if beam_width < 1:
            raise ValueError(f"beam_width must be >= 1, got {beam_width}")
        if max_depth < 1:
            raise ValueError(f"max_depth must be >= 1, got {max_depth}")

        beam: list[str] = [""]
        trajectory: list[dict[str, Any]] = []
        nodes_explored = 0
        best_candidate = ""
        best_score = float("-inf")

        for depth in range(1, int(max_depth) + 1):
            level_nodes: list[dict[str, Any]] = []
            seen_at_depth: set[str] = set()

            for prefix in beam:
                raw_proposals = propose_fn(prompt, prefix, depth)
                if isinstance(raw_proposals, str):
                    proposals: list[str] = [raw_proposals]
                else:
                    proposals = list(raw_proposals)

                for cand in proposals:
                    cand_str = str(cand)
                    if cand_str in seen_at_depth:
                        continue
                    seen_at_depth.add(cand_str)

                    pred = critic.predict(prompt, cand_str)
                    nodes_explored += 1
                    node: dict[str, Any] = {
                        "prompt": prompt,
                        "depth": depth,
                        "parent": prefix,
                        "candidate": cand_str,
                        "pass_prob": float(pred.pass_prob),
                        "score": float(pred.score),
                        "epistemic_surprise": float(pred.epistemic_surprise),
                        "failure_mode": pred.failure_mode,
                        "verified": False,
                        "kept_in_beam": False,
                    }
                    level_nodes.append(node)

                    if pred.score > best_score:
                        best_score = float(pred.score)
                        best_candidate = cand_str

            if not level_nodes:
                break

            # Rank all generated branches at this depth by Critic score (best first).
            ranked = sorted(
                enumerate(level_nodes),
                key=lambda item: (-item[1]["score"], -item[1]["pass_prob"], item[0]),
            )
            kept = [node for _, node in ranked[:beam_width]]
            for node in kept:
                node["kept_in_beam"] = True

            # Record all explored nodes at this depth (both kept and pruned).
            trajectory.extend(level_nodes)

            # Check deterministic verifier on top-beam candidates; stop early on pass.
            for node in kept:
                if bool(verifier_fn(node["candidate"])):
                    node["verified"] = True
                    return {
                        "prompt": prompt,
                        "solved": True,
                        "best_candidate": node["candidate"],
                        "depth_found": depth,
                        "nodes_explored": nodes_explored,
                        "trajectory": trajectory,
                    }

            beam = [node["candidate"] for node in kept]

        return {
            "prompt": prompt,
            "solved": False,
            "best_candidate": best_candidate,
            "depth_found": None,
            "nodes_explored": nodes_explored,
            "trajectory": trajectory,
        }

    def distill_search_to_fast_policy(
        self,
        search_results: list[dict[str, Any]],
        critic: WorldModelCritic,
        plasticity: PlasticityStore,
        *,
        epochs: int = 30,
        lr: float = 0.08,
        seed: int = 0,
    ) -> dict[str, float | int]:
        """Distill slow tree-search outcomes into fast single-pass intuition.

        Extracts verified winning trajectories vs. pruned/failed losing branches from
        ``search_results``, calibrates ``critic`` via ``critic.calibrate(...)``, and
        writes verified winning patterns into ``plasticity.scratchpad`` via
        ``plasticity.scratchpad.update(...)``.
        """
        winners: list[dict[str, Any]] = []
        losers: list[dict[str, Any]] = []
        seen_pairs: set[tuple[str, str, bool]] = set()
        scratchpad_updates = 0

        for res in search_results:
            top_prompt = str(res.get("prompt") or "")
            trajectory = list(res.get("trajectory") or [])

            # Identify winning candidates for this search result so we never label
            # the same (prompt, candidate) as both positive and negative.
            winning_cands: set[str] = set()
            for node in trajectory:
                if node.get("verified"):
                    winning_cands.add(str(node.get("candidate") or ""))
            if res.get("solved") and res.get("best_candidate"):
                winning_cands.add(str(res["best_candidate"]))

            for node in trajectory:
                prompt = str(node.get("prompt") or top_prompt)
                cand = str(node.get("candidate") or "")
                if not cand:
                    continue
                is_win = bool(node.get("verified")) or (cand in winning_cands)
                key = (prompt, cand, is_win)
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)

                if is_win:
                    winners.append(
                        {
                            "prompt": prompt,
                            "candidate": cand,
                            "passed": True,
                            "failure_mode": "clean",
                        }
                    )
                else:
                    fm = str(node.get("failure_mode") or "")
                    if not fm or fm == "clean":
                        fm = "test_failed"
                    losers.append(
                        {
                            "prompt": prompt,
                            "candidate": cand,
                            "passed": False,
                            "failure_mode": fm,
                        }
                    )

            # Fallback if solved result had no trajectory entries for best_candidate.
            if res.get("solved") and res.get("best_candidate"):
                best_cand = str(res["best_candidate"])
                prompt = top_prompt
                if not prompt and trajectory:
                    prompt = str(trajectory[0].get("prompt") or "")
                key = (prompt, best_cand, True)
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    winners.append(
                        {
                            "prompt": prompt,
                            "candidate": best_cand,
                            "passed": True,
                            "failure_mode": "clean",
                        }
                    )

                # Update Titans-style fast-weight scratchpad with the distilled winning path.
                pred_before = critic.predict(prompt, best_cand)
                surprise = max(0.5, abs(1.0 - float(pred_before.pass_prob)))
                depth_found = res.get("depth_found")
                depth_tag = f" (depth {depth_found})" if depth_found is not None else ""
                lesson = f"Verified search solution{depth_tag}: {best_cand}"
                plasticity.scratchpad.update(prompt, lesson, surprise=surprise)
                scratchpad_updates += 1

        unique_examples = winners + losers
        if not unique_examples:
            return {
                "distilled_examples": 0,
                "loss_before": 0.0,
                "loss_after": 0.0,
                "accuracy": 0.0,
            }

        # Balance positive/negative weighting when tree search explores many losing
        # branches per single verified win so the fast critic sharply separates winners.
        train_examples = list(unique_examples)
        if winners and losers and len(losers) > len(winners):
            repeat = min(4, max(1, len(losers) // len(winners)))
            for _ in range(repeat - 1):
                train_examples.extend(winners)

        cal = critic.calibrate(train_examples, epochs=epochs, lr=lr, seed=seed)

        return {
            "distilled_examples": len(unique_examples),
            "loss_before": float(cal["loss_before"]),
            "loss_after": float(cal["loss_after"]),
            "accuracy": float(cal["accuracy"]),
        }


# ------------------------------------------------------------------ SVD-Space Invariant LoRA Crossover


def _split_lora_key(key: str) -> tuple[str, str, str] | None:
    """If ``key`` is a LoRA A or B tensor key, return ``(prefix, role, suffix_pair_id)``."""
    for idx, (suf_a, suf_b) in enumerate(_LORA_SUFFIX_PAIRS):
        if key.endswith(suf_a):
            return key[: -len(suf_a)], "a", str(idx)
        if key.endswith(suf_b):
            return key[: -len(suf_b)], "b", str(idx)
    return None


def _reconstruct_delta_w(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, str, int]:
    """Reconstruct basis-invariant ``ΔW`` from LoRA factors ``(a, b)``.

    Supports both:
    - Standard ``B @ A`` layout: ``A`` has shape ``(r, d_in)``, ``B`` has shape ``(d_out, r)``.
    - MLX ``A @ B`` layout: ``A`` has shape ``(d_in, r)``, ``B`` has shape ``(r, d_out)``.

    Returns ``(delta_w_f64, layout, rank)`` where ``layout`` is ``"ba"`` or ``"ab"``.
    """
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"LoRA factors must be 2D matrices, got {a.shape} and {b.shape}")

    a64 = a.astype(np.float64, copy=False)
    b64 = b.astype(np.float64, copy=False)

    ba_ok = b64.shape[1] == a64.shape[0]
    ab_ok = a64.shape[1] == b64.shape[0]

    if ba_ok and ab_ok:
        # Disambiguate by smaller inner rank dimension; default to standard B @ A.
        if a64.shape[1] < b64.shape[1]:
            return a64 @ b64, "ab", int(a64.shape[1])
        return b64 @ a64, "ba", int(a64.shape[0])
    if ba_ok:
        return b64 @ a64, "ba", int(a64.shape[0])
    if ab_ok:
        return a64 @ b64, "ab", int(a64.shape[1])

    raise ValueError(
        f"incompatible LoRA shapes for matrix product: A={a.shape}, B={b.shape}"
    )


def _factorize_delta_w(
    delta_w: np.ndarray,
    *,
    layout: str,
    target_rank: int,
    dtype_a: np.dtype,
    dtype_b: np.dtype,
) -> tuple[np.ndarray, np.ndarray]:
    """Re-factorize ``ΔW = U Σ V^T`` via truncated SVD into rank-``target_rank`` ``(A, B)``."""
    if target_rank < 1:
        raise ValueError(f"rank must be >= 1, got {target_rank}")

    u, s, vt = np.linalg.svd(delta_w, full_matrices=False)
    k = min(int(target_rank), int(s.shape[0]))

    u_k = u[:, :k]
    s_k = np.maximum(s[:k], 0.0)
    vt_k = vt[:k, :]
    sqrt_s = np.sqrt(s_k)

    # Balanced singular-value split: left = U_k @ diag(sqrt(S_k)), right = diag(sqrt(S_k)) @ Vt_k
    left = u_k * sqrt_s[None, :]
    right = sqrt_s[:, None] * vt_k

    # If target_rank exceeds min(m, n), pad with zeros to honor requested rank shape.
    if k < target_rank:
        pad = target_rank - k
        left = np.pad(left, ((0, 0), (0, pad)), mode="constant")
        right = np.pad(right, ((0, pad), (0, 0)), mode="constant")

    if layout == "ba":
        # ΔW = B @ A  =>  B = left (d_out, r), A = right (r, d_in)
        return right.astype(dtype_a), left.astype(dtype_b)
    # ΔW = A @ B  =>  A = left (d_in, r), B = right (r, d_out)
    return left.astype(dtype_a), right.astype(dtype_b)


def _trim_f64(arr: np.ndarray, density: float) -> np.ndarray:
    flat = arr.astype(np.float64, copy=False).ravel()
    n = flat.size
    if n == 0 or density <= 0.0:
        return np.zeros_like(arr, dtype=np.float64)
    if density >= 1.0:
        return arr.astype(np.float64).copy()
    k = max(1, min(n, int(round(density * n))))
    if k == n:
        return arr.astype(np.float64).copy()
    top_idx = np.argpartition(-np.abs(flat), k - 1)[:k]
    trimmed = np.zeros_like(flat, dtype=np.float64)
    trimmed[top_idx] = flat[top_idx]
    return trimmed.reshape(arr.shape)


def _merge_matrix_space(
    dw1: np.ndarray | None,
    dw2: np.ndarray | None,
    *,
    method: str,
    alpha: float,
    density: float,
) -> np.ndarray:
    """Merge two basis-invariant ``ΔW`` matrices in full matrix space."""
    if dw1 is None and dw2 is None:
        raise ValueError("at least one parent matrix must be provided")

    if method == "orthogonal":
        if dw1 is None:
            assert dw2 is not None
            return float(alpha) * dw2
        if dw2 is None:
            return dw1.copy()
        if dw1.shape != dw2.shape:
            raise ValueError(f"ΔW shape mismatch: {dw1.shape} != {dw2.shape}")
        denom = float(np.dot(dw1.ravel(), dw1.ravel()))
        if denom > 1e-12:
            proj = float(np.dot(dw2.ravel(), dw1.ravel())) / denom
            dw2_perp = dw2 - proj * dw1
        else:
            dw2_perp = dw2
        return dw1 + float(alpha) * dw2_perp

    if method == "ties":
        shape = dw1.shape if dw1 is not None else dw2.shape  # type: ignore[union-attr]
        if dw1 is not None and dw2 is not None and dw1.shape != dw2.shape:
            raise ValueError(f"ΔW shape mismatch: {dw1.shape} != {dw2.shape}")
        t1 = _trim_f64(dw1, density) if dw1 is not None else np.zeros(shape, dtype=np.float64)
        t2 = _trim_f64(dw2, density) if dw2 is not None else np.zeros(shape, dtype=np.float64)
        w1 = max(0.0, 1.0 - float(alpha))
        w2 = max(0.0, float(alpha))
        if w1 + w2 <= 0.0:
            w1 = w2 = 0.5
        signed_mass = w1 * t1 + w2 * t2
        elected_sign = np.sign(signed_mass)

        num = np.zeros(shape, dtype=np.float64)
        den = np.zeros(shape, dtype=np.float64)
        for w, t in ((w1, t1), (w2, t2)):
            agree = (t != 0.0) & (elected_sign != 0.0) & (np.sign(t) == elected_sign)
            num += np.where(agree, w * t, 0.0)
            den += np.where(agree, w, 0.0)
        return np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), 0.0)

    if method == "linear":
        if dw1 is None:
            assert dw2 is not None
            return float(alpha) * dw2
        if dw2 is None:
            return (1.0 - float(alpha)) * dw1
        if dw1.shape != dw2.shape:
            raise ValueError(f"ΔW shape mismatch: {dw1.shape} != {dw2.shape}")
        return (1.0 - float(alpha)) * dw1 + float(alpha) * dw2

    raise ValueError(
        f"unsupported SVD-space merge method: {method!r} (expected 'orthogonal', 'ties', or 'linear')"
    )


def merge_lora_svd_invariant(
    lora_a_weights: dict[str, np.ndarray],
    lora_b_weights: dict[str, np.ndarray],
    *,
    method: str = "orthogonal",
    rank: int | None = None,
    alpha: float = 0.5,
    density: float = 0.6,
) -> dict[str, np.ndarray]:
    """Basis-invariant LoRA crossover in reconstructed ``ΔW = B @ A`` matrix space.

    Pairs each layer's ``(.lora_a, .lora_b)`` tensors from ``lora_a_weights`` (Parent 1)
    and ``lora_b_weights`` (Parent 2), reconstructs ``ΔW_1 = B_1 A_1`` and
    ``ΔW_2 = B_2 A_2``, merges them in ``ΔW``-space using ``method`` (``"orthogonal"``
    Gram-Schmidt, ``"ties"``, or ``"linear"``), and re-factorizes
    ``ΔW_merged = U Σ V^T`` via truncated SVD back into ``(lora_a, lora_b)`` of rank ``r``.

    Rotating either parent's internal LoRA basis by any orthogonal matrix ``Q``
    (``A' = Q^T A``, ``B' = B Q``) leaves ``ΔW`` and therefore the merged ``ΔW_merged``
    mathematically invariant.
    """
    if method not in ("orthogonal", "ties", "linear"):
        raise ValueError(
            f"unsupported SVD-space merge method: {method!r} (expected 'orthogonal', 'ties', or 'linear')"
        )
    if rank is not None and int(rank) < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    if not (0.0 <= density <= 1.0):
        raise ValueError(f"density must be in [0.0, 1.0], got {density}")

    all_keys = sorted(set(lora_a_weights.keys()) | set(lora_b_weights.keys()))
    # Group LoRA pairs by (prefix, suffix_pair_id)
    pairs: dict[tuple[str, str], dict[str, str]] = {}
    unpaired_keys: list[str] = []

    for key in all_keys:
        parsed = _split_lora_key(key)
        if parsed is None:
            unpaired_keys.append(key)
            continue
        prefix, role, pair_id = parsed
        pairs.setdefault((prefix, pair_id), {})[role] = key

    out: dict[str, np.ndarray] = {}

    for (_prefix, _pair_id), roles in sorted(pairs.items()):
        if "a" not in roles or "b" not in roles:
            # Incomplete pair: fall back to direct tensor merge.
            unpaired_keys.extend(roles.values())
            continue

        key_a = roles["a"]
        key_b = roles["b"]

        has_p1 = key_a in lora_a_weights and key_b in lora_a_weights
        has_p2 = key_a in lora_b_weights and key_b in lora_b_weights

        if not has_p1 and not has_p2:
            unpaired_keys.extend([key_a, key_b])
            continue

        dw1: np.ndarray | None = None
        dw2: np.ndarray | None = None
        layout: str | None = None
        r1 = 0
        r2 = 0

        if has_p1:
            dw1, layout1, r1 = _reconstruct_delta_w(lora_a_weights[key_a], lora_a_weights[key_b])
            layout = layout1
            dtype_a = lora_a_weights[key_a].dtype
            dtype_b = lora_a_weights[key_b].dtype
        if has_p2:
            dw2, layout2, r2 = _reconstruct_delta_w(lora_b_weights[key_a], lora_b_weights[key_b])
            if layout is None:
                layout = layout2
                dtype_a = lora_b_weights[key_a].dtype
                dtype_b = lora_b_weights[key_b].dtype
            elif layout2 != layout:
                raise ValueError(
                    f"LoRA layout mismatch for {key_a!r}/{key_b!r}: parent1={layout}, parent2={layout2}"
                )

        assert layout is not None
        dw_merged = _merge_matrix_space(dw1, dw2, method=method, alpha=alpha, density=density)
        target_rank = int(rank) if rank is not None else max(r1, r2)

        a_merged, b_merged = _factorize_delta_w(
            dw_merged,
            layout=layout,
            target_rank=target_rank,
            dtype_a=dtype_a,
            dtype_b=dtype_b,
        )
        out[key_a] = a_merged
        out[key_b] = b_merged

    # Handle any non-LoRA or unpaired tensors in matrix/vector space directly.
    for key in sorted(set(unpaired_keys)):
        arr1 = lora_a_weights[key].astype(np.float64) if key in lora_a_weights else None
        arr2 = lora_b_weights[key].astype(np.float64) if key in lora_b_weights else None
        ref_dtype = (
            lora_a_weights[key].dtype if key in lora_a_weights else lora_b_weights[key].dtype
        )
        merged = _merge_matrix_space(arr1, arr2, method=method, alpha=alpha, density=density)
        out[key] = merged.astype(ref_dtype)

    return out


# ------------------------------------------------------------------ Epigenetic Lineage Attachment


def attach_epigenetic_lineage(
    craft_toml_dict: dict[str, Any],
    genes: dict[str, Any],
) -> dict[str, Any]:
    """Embed winning ``EpigeneticScaffold`` genes into ``craft["ext"]["epigenetics"]``.

    Returns a deep-copied ``soma.craft/0.2``-compatible dictionary so merged crafts
    carry both weights and meta-learning recipes across ``soma-hub``.
    """
    out = copy.deepcopy(craft_toml_dict)
    ext = out.get("ext")
    if not isinstance(ext, dict):
        ext = {}
        out["ext"] = ext

    # Support either a raw gene dictionary or a full scaffold.toml dict with a "genes" subtable.
    if isinstance(genes.get("genes"), dict):
        raw_genes = genes["genes"]
        meta_src = genes
    else:
        raw_genes = genes
        meta_src = {}

    clamped = clamp_genes(raw_genes)
    epi_block: dict[str, Any] = {
        "schema": str(meta_src.get("schema") or SCAFFOLD_SCHEMA),
        "genes": clamped,
        "attached_at": now(),
    }
    if "generation" in meta_src and meta_src["generation"] is not None:
        epi_block["generation"] = int(meta_src["generation"])
    if "epoch" in meta_src and meta_src["epoch"] is not None:
        epi_block["epoch"] = int(meta_src["epoch"])
    if "best_gain_per_minute" in meta_src and meta_src["best_gain_per_minute"] is not None:
        epi_block["best_gain_per_minute"] = float(meta_src["best_gain_per_minute"])

    ext["epigenetics"] = epi_block
    return out
