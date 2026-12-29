"""Wave 5: Post-Autoregressive Block-Diffusion + EGM Co-Decoder & Dual-Loop Verifier-Synthesizing RSI.

Provides:
  - `BlockDiffusionEgmDecoder`: parallel iterative block-diffusion + EGM
    co-decoding over discrete structured slots. Combines soft `.craft` prior
    logits, bidirectional relational factor energies, `.handbook` infinite-energy
    hard clamps (`E_hard = +inf`), and temperature-annealed entropy sharpening
    so late constraints propagate backward and revise early draft slots into a
    globally consistent discrete equilibrium.
  - `DualLoopVerifierSynthesizer`: autonomous verifier-synthesizing RSI loop
    that probes a `MetaTopologySynthesizer`'s highest-uncertainty / highest-energy
    blind spots, verifies synthesized frontier tasks against a deterministic
    domain oracle `rule_fn(edges) -> bool`, expands the verified training pool,
    and retrains across rounds without collapse.
"""
from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .handbook_clamp import HandbookClamp, clamp_struct_constraints
from .meta_egm import MetaTopologySynthesizer
from .organ import calibrate_energy_threshold
from .structs import N_TYPES, REPRS, TYPES

_INF = float("inf")
_LOG_EPS = 1e-12


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax supporting `-inf` masked entries."""
    z = np.asarray(logits, dtype=np.float64)
    finite = np.isfinite(z)
    if not np.any(finite):
        return np.full_like(z, 1.0 / float(z.shape[axis]), dtype=np.float64)
    z_safe = np.where(finite, z, -np.inf)
    m = np.max(z_safe, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    ex = np.where(finite, np.exp(np.clip(z_safe - m, -700.0, 0.0)), 0.0)
    denom = np.sum(ex, axis=axis, keepdims=True)
    return np.where(denom > 0.0, ex / np.where(denom > 0.0, denom, 1.0), 0.0)


def _neg_log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Convert logits to non-negative soft prior energies `-log softmax(logits)`."""
    z = np.asarray(logits, dtype=np.float64)
    m = np.max(z, axis=axis, keepdims=True)
    lse = m + np.log(np.sum(np.exp(z - m), axis=axis, keepdims=True))
    return -(z - lse)


def _softmin_add(a: float, b: float, tau: float) -> float:
    """Soft-min combination `-tau * log(exp(-a/tau) + exp(-b/tau))` handling `+inf`."""
    if not math.isfinite(a):
        return b
    if not math.isfinite(b):
        return a
    m = a if a < b else b
    if tau <= 1e-6:
        return m
    return m - tau * math.log1p(math.exp(-abs(a - b) / tau))


def _block_entropy(probs: np.ndarray) -> float:
    """Mean per-slot Shannon entropy `H(p)` in nats."""
    p = np.clip(np.asarray(probs, dtype=np.float64), _LOG_EPS, 1.0)
    h = -np.sum(np.where(probs > 0.0, probs * np.log(p), 0.0), axis=-1)
    return float(np.mean(h))


def _normalize_optional_slot_map(
    spec: Mapping[int, int] | Sequence[int | None] | None,
    n_slots: int,
) -> dict[int, int]:
    """Normalize an optional per-slot constraint list or dict into `{slot_idx: int}`."""
    if spec is None:
        return {}
    out: dict[int, int] = {}
    if isinstance(spec, Mapping):
        for k, v in spec.items():
            if v is not None and 0 <= int(k) < n_slots:
                out[int(k)] = int(v)
    else:
        for i, v in enumerate(spec):
            if i < n_slots and v is not None:
                out[i] = int(v)
    return out


class BlockDiffusionEgmDecoder:
    """Post-autoregressive parallel block-diffusion + EGM co-decoder.

    Models a discrete block of `L` slots initialized with noisy soft
    distributions `p^(0) in Delta^{L x V}` and runs `T` parallel iterative
    denoising steps combining:
      1. Soft `.craft` prior logits (`E_prior = -log softmax(init_logits)`)
      2. Bidirectional relational factor energies across all slots
      3. `.handbook` infinite-energy hard clamps (`E_hard = +inf`) that mask
         forbidden states and propagate backward from late constraints to early
         slots
      4. Temperature annealing `tau_t` and entropy sharpening `lambda_snap(t)`
         until the block snaps to a globally consistent discrete equilibrium.
    """

    def __init__(
        self,
        *,
        tau_start: float = 1.5,
        tau_end: float = 0.08,
        step_size: float = 0.65,
        rel_weight: float = 1.25,
        snap_weight: float = 0.35,
    ) -> None:
        self.tau_start = float(tau_start)
        self.tau_end = float(tau_end)
        self.step_size = float(step_size)
        self.rel_weight = float(rel_weight)
        self.snap_weight = float(snap_weight)

    def _temperature(self, step: int, total_steps: int) -> float:
        if total_steps <= 1:
            return self.tau_end
        frac = float(step) / float(total_steps - 1)
        # Geometric annealing from tau_start -> tau_end
        return float(self.tau_start * ((self.tau_end / self.tau_start) ** frac))

    def _snap_lambda(self, step: int, total_steps: int) -> float:
        if total_steps <= 1:
            return self.snap_weight
        frac = float(step) / float(total_steps - 1)
        return float(self.snap_weight * (frac**1.5))

    def decode_block(
        self,
        init_logits: np.ndarray | Sequence[Sequence[float]],
        *,
        pairwise_energy: np.ndarray | None = None,
        hard_mask: np.ndarray | None = None,
        steps: int = 16,
    ) -> dict[str, Any]:
        """Run general parallel block-diffusion + EGM co-decoding over an `(L, V)` block.

        Parameters
        ----------
        init_logits:
            Initial soft draft logits of shape `(L, V)`.
        pairwise_energy:
            Optional pairwise relational factor tensor of shape `(L, L, V, V)`
            where entry `[i, j, u, v]` is the energy between slot `i=u` and `j=v`.
        hard_mask:
            Optional boolean mask of shape `(L, V)` where `False` imposes an
            infinite-energy hard clamp (`+inf`).
        steps:
            Number of parallel denoising iterations.
        """
        logits_0 = np.asarray(init_logits, dtype=np.float64)
        if logits_0.ndim != 2:
            raise ValueError(f"init_logits must be 2D (L, V), got shape {logits_0.shape}")
        n_slots, vocab = logits_0.shape
        steps = max(1, int(steps))

        prior_e = _neg_log_softmax(logits_0, axis=-1)
        if hard_mask is not None:
            mask = np.asarray(hard_mask, dtype=bool)
            if mask.shape != (n_slots, vocab):
                raise ValueError(f"hard_mask shape {mask.shape} != {(n_slots, vocab)}")
        else:
            mask = np.ones((n_slots, vocab), dtype=bool)

        pair = None if pairwise_energy is None else np.asarray(pairwise_energy, dtype=np.float64)

        def _total_energy(p_cur: np.ndarray) -> float:
            e = float(np.sum(p_cur * prior_e))
            if pair is not None:
                # 0.5 * sum_{i,j,u,v} p[i,u] * p[j,v] * pair[i,j,u,v]
                e += 0.5 * float(np.einsum("iu,jv,ijuv->", p_cur, p_cur, pair))
            # Hard violation penalty for reporting on initial unmasked draft
            viol = float(np.sum(np.where(~mask, p_cur, 0.0)))
            return e + 25.0 * viol

        p_init = _softmax(logits_0, axis=-1)
        init_argmax = np.argmax(logits_0, axis=-1)
        initial_energy = _total_energy(p_init)

        # Start from high-entropy uniform distribution over allowed states (block-diffusion
        # noisy initialization) so hard clamps propagate before local minima can lock.
        mask_f = mask.astype(np.float64)
        mask_denom = np.maximum(np.sum(mask_f, axis=-1, keepdims=True), 1.0)
        p = mask_f / mask_denom
        z = np.where(mask, 0.0, -np.inf)
        history: list[dict[str, Any]] = []

        for t in range(steps):
            tau = self._temperature(t, steps)
            lam_snap = self._snap_lambda(t, steps)

            if pair is not None:
                # Bidirectional relational gradient across all slots simultaneously
                rel_grad = np.einsum("ijuv,jv->iu", pair, p)
            else:
                rel_grad = np.zeros_like(prior_e)

            snap_term = lam_snap * np.log(np.clip(p, _LOG_EPS, 1.0))
            target_z = -prior_e - self.rel_weight * rel_grad + snap_term
            target_z = np.where(mask, target_z, -np.inf)

            z = np.where(
                mask,
                (1.0 - self.step_size) * np.where(np.isfinite(z), z, target_z)
                + self.step_size * target_z,
                -np.inf,
            )
            p = _softmax(z / tau, axis=-1)
            history.append(
                {
                    "step": t,
                    "temperature": tau,
                    "energy": _total_energy(p),
                    "entropy": _block_entropy(p),
                }
            )

        decoded = np.argmax(np.where(mask, z, -np.inf), axis=-1)
        revised_slots = [int(i) for i in range(n_slots) if int(decoded[i]) != int(init_argmax[i])]
        p_final = np.zeros_like(p)
        p_final[np.arange(n_slots), decoded] = 1.0
        final_energy = _total_energy(p_final)

        return {
            "tokens": [int(x) for x in decoded],
            "probs": p,
            "initial_energy": float(initial_energy),
            "final_energy": float(final_energy),
            "revised_slots": revised_slots,
            "history": history,
        }

    # ------------------------------------------------- Struct ABI co-decoding

    def _struct_layout_violation_penalty(
        self,
        field_ids: Sequence[int],
        repr_name: str,
        observed_layout: Mapping[str, Any],
        hb: HandbookClamp,
    ) -> tuple[float, bool]:
        """Compute deterministic violation penalty and exact verifier validity."""
        clamps = clamp_struct_constraints(field_ids, repr_name, hb)
        offsets: list[int] = []
        off = 0
        for sz, pad in zip(clamps.sizes, clamps.exact_pads):
            offsets.append(off + pad)
            off += pad + sz

        penalty = 0.0
        valid = True

        if "align" in observed_layout and observed_layout["align"] is not None:
            target_align = int(observed_layout["align"])
            if clamps.exact_align != target_align:
                valid = False
                penalty += 12.0 * (1.0 + abs(clamps.exact_align - target_align))

        if "tail" in observed_layout and observed_layout["tail"] is not None:
            target_tail = int(observed_layout["tail"])
            if clamps.exact_tail != target_tail:
                valid = False
                penalty += 10.0 * (1.0 + abs(clamps.exact_tail - target_tail))

        if "size" in observed_layout and observed_layout["size"] is not None:
            target_size = int(observed_layout["size"])
            if clamps.exact_size != target_size:
                valid = False
                penalty += 8.0 * (1.0 + abs(clamps.exact_size - target_size))

        obs_offsets = _normalize_optional_slot_map(observed_layout.get("offsets"), len(field_ids))
        for idx, target_off in obs_offsets.items():
            if offsets[idx] != target_off:
                valid = False
                penalty += 10.0 * (1.0 + abs(offsets[idx] - target_off))

        obs_pads = _normalize_optional_slot_map(observed_layout.get("pads"), len(field_ids))
        for idx, target_pad in obs_pads.items():
            if clamps.exact_pads[idx] != target_pad:
                valid = False
                penalty += 10.0 * (1.0 + abs(clamps.exact_pads[idx] - target_pad))

        # Verify against handbook StructClamps itself
        hb_energy = clamps.violation_energy(
            {"pads": clamps.exact_pads, "tail": clamps.exact_tail, "align": clamps.exact_align}
        )
        if not math.isfinite(hb_energy):
            valid = False
            penalty += 50.0

        return float(penalty), valid

    def _bidirectional_struct_marginals(
        self,
        slot_energies: np.ndarray,
        slot_mask: np.ndarray,
        type_sizes: Sequence[int],
        type_eff_aligns: Sequence[int],
        min_align: int,
        observed_layout: Mapping[str, Any],
        tau: float,
    ) -> tuple[np.ndarray, list[int] | None]:
        """Exact bidirectional forward-backward soft-min propagation over struct ABI states.

        Late constraints (`tail`, `align`, `size`, late `offsets`/`pads`) enter at
        the terminal/late factors and propagate backward to early slots, masking
        impossible early types with `+inf` and returning bidirectional marginal
        energies of shape `(L, V)` alongside the exact MAP (Viterbi) assignment.
        """
        n_slots, vocab = slot_energies.shape
        obs_align = int(observed_layout["align"]) if observed_layout.get("align") is not None else None
        obs_tail = int(observed_layout["tail"]) if observed_layout.get("tail") is not None else None
        obs_size = int(observed_layout["size"]) if observed_layout.get("size") is not None else None
        obs_offsets = _normalize_optional_slot_map(observed_layout.get("offsets"), n_slots)
        obs_pads = _normalize_optional_slot_map(observed_layout.get("pads"), n_slots)

        exact_offset_mode = (obs_size is not None) or bool(obs_offsets)
        max_offset = obs_size if obs_size is not None else None

        # Forward pass: alpha[i] maps state (off_key, max_a) -> soft-min energy
        init_state = (0, max(1, int(min_align)))
        alpha: list[dict[tuple[int, int], float]] = [{init_state: 0.0}]
        # Also track hard Viterbi min-energy backpointers for tie-safe exact MAP
        vit_energy: list[dict[tuple[int, int], float]] = [{init_state: 0.0}]
        vit_back: list[dict[tuple[int, int], tuple[tuple[int, int], int]]] = [{}]

        # Cache valid transitions per slot for the backward pass
        transitions: list[list[tuple[tuple[int, int], int, tuple[int, int], float]]] = []

        for i in range(n_slots):
            cur_alpha = alpha[i]
            cur_vit = vit_energy[i]
            nxt_alpha: dict[tuple[int, int], float] = {}
            nxt_vit: dict[tuple[int, int], float] = {}
            nxt_back: dict[tuple[int, int], tuple[tuple[int, int], int]] = {}
            slot_trans: list[tuple[tuple[int, int], int, tuple[int, int], float]] = []

            req_off = obs_offsets.get(i)
            req_pad = obs_pads.get(i)

            for state, a_e in cur_alpha.items():
                off_i, max_a = state
                v_e = cur_vit[state]
                for v in range(vocab):
                    if not slot_mask[i, v]:
                        continue
                    local_e = float(slot_energies[i, v])
                    if not math.isfinite(local_e):
                        continue
                    sz = type_sizes[v]
                    ea = type_eff_aligns[v]
                    pad = (-off_i) % ea
                    if req_pad is not None and pad != req_pad:
                        continue
                    field_off = off_i + pad
                    if req_off is not None and field_off != req_off:
                        continue
                    nxt_off = field_off + sz
                    if max_offset is not None and nxt_off > max_offset:
                        continue
                    nxt_a = max(max_a, ea)
                    if obs_align is not None and nxt_a > obs_align:
                        continue

                    nxt_off_key = nxt_off if exact_offset_mode else (nxt_off % 8)
                    nxt_state = (nxt_off_key, nxt_a)
                    slot_trans.append((state, v, nxt_state, local_e))

                    cand_a = a_e + local_e
                    prev_a = nxt_alpha.get(nxt_state, _INF)
                    nxt_alpha[nxt_state] = _softmin_add(prev_a, cand_a, tau)

                    cand_v = v_e + local_e
                    if cand_v < nxt_vit.get(nxt_state, _INF):
                        nxt_vit[nxt_state] = cand_v
                        nxt_back[nxt_state] = (state, v)

            transitions.append(slot_trans)
            alpha.append(nxt_alpha)
            vit_energy.append(nxt_vit)
            vit_back.append(nxt_back)

        # Terminal constraints at slot L (late constraints: align, tail, size)
        beta: list[dict[tuple[int, int], float]] = [{} for _ in range(n_slots + 1)]
        best_term_state: tuple[int, int] | None = None
        best_term_e = _INF

        for state in alpha[n_slots]:
            off_end, max_a = state
            if obs_align is not None and max_a != obs_align:
                continue
            tail = (-off_end) % max_a
            if obs_tail is not None and tail != obs_tail:
                continue
            if obs_size is not None and (off_end + tail) != obs_size:
                continue
            beta[n_slots][state] = 0.0
            ve = vit_energy[n_slots].get(state, _INF)
            if ve < best_term_e:
                best_term_e = ve
                best_term_state = state

        # Backward pass: propagate late constraints from slot L -> slot 0
        for i in range(n_slots - 1, -1, -1):
            nxt_beta = beta[i + 1]
            cur_beta = beta[i]
            for state, _v, nxt_state, local_e in transitions[i]:
                b_nxt = nxt_beta.get(nxt_state, _INF)
                if not math.isfinite(b_nxt):
                    continue
                cand_b = local_e + b_nxt
                prev_b = cur_beta.get(state, _INF)
                cur_beta[state] = _softmin_add(prev_b, cand_b, tau)

        # Bidirectional marginal energy E_bidir(i, v) for all slots simultaneously
        # Exclude slot i's own local_e so it measures pure contextual/relational energy
        bidir_e = np.full((n_slots, vocab), np.inf, dtype=np.float64)
        for i in range(n_slots):
            cur_alpha = alpha[i]
            nxt_beta = beta[i + 1]
            for state, v, nxt_state, _local_e in transitions[i]:
                b_nxt = nxt_beta.get(nxt_state, _INF)
                if not math.isfinite(b_nxt):
                    continue
                ctx_e = cur_alpha[state] + b_nxt
                bidir_e[i, v] = _softmin_add(float(bidir_e[i, v]), ctx_e, tau)

        # Recover exact MAP sequence via Viterbi backpointers
        map_seq: list[int] | None = None
        if best_term_state is not None:
            seq = [0] * n_slots
            cur = best_term_state
            for i in range(n_slots, 0, -1):
                prev_state, v = vit_back[i][cur]
                seq[i - 1] = v
                cur = prev_state
            map_seq = seq

        return bidir_e, map_seq

    def co_decode_struct_block(
        self,
        init_logits: np.ndarray | Sequence[Sequence[float]],
        known_mask: np.ndarray | Sequence[bool] | None,
        observed_layout: Mapping[str, Any],
        *,
        handbook: HandbookClamp | Mapping[str, Any] | Path | str | None = None,
        steps: int = 16,
    ) -> dict[str, Any]:
        """Co-decode a struct field-type block under `.handbook` hard clamps and late layout constraints.

        Demonstrates true bidirectional revision: even when early field slots are
        initially wrong or masked in `init_logits`, late layout constraints
        (`observed_layout` tail/align/size/offsets) propagate backward during
        parallel denoising and revise the early slots to a globally valid solution.

        Returns
        -------
        dict with keys:
          `{fields, paddings, tail, align, initial_energy, final_energy,
            revised_slots, valid_under_verifier, history}`
        """
        logits_0 = np.asarray(init_logits, dtype=np.float64)
        if logits_0.ndim != 2 or logits_0.shape[1] != N_TYPES:
            raise ValueError(
                f"init_logits must have shape (L, {N_TYPES}), got {logits_0.shape}"
            )
        n_slots, vocab = logits_0.shape
        steps = max(1, int(steps))

        if known_mask is None:
            k_mask = np.zeros(n_slots, dtype=bool)
        else:
            k_mask = np.asarray(known_mask, dtype=bool).ravel()
            if k_mask.shape[0] != n_slots:
                raise ValueError(f"known_mask length {k_mask.shape[0]} != {n_slots}")

        hb = handbook if isinstance(handbook, HandbookClamp) else HandbookClamp(handbook)
        repr_raw = observed_layout.get("repr", "C")
        repr_name = (
            REPRS[int(repr_raw)]
            if isinstance(repr_raw, (int, np.integer))
            else str(repr_raw)
        )
        align_cap, min_align = hb.repr_constraints(repr_name)

        type_names = [t[0] for t in TYPES]
        type_sizes: list[int] = []
        type_eff_aligns: list[int] = []
        for idx in range(N_TYPES):
            sz, na = hb.type_info(idx)
            type_sizes.append(int(sz))
            type_eff_aligns.append(max(1, min(int(na), int(align_cap))))

        init_argmax = np.argmax(logits_0, axis=-1)
        prior_e = _neg_log_softmax(logits_0, axis=-1)

        # Build hard slot mask from known_mask and optional observed_layout["allowed_types"]
        slot_mask = np.ones((n_slots, vocab), dtype=bool)
        for i in range(n_slots):
            if k_mask[i]:
                slot_mask[i, :] = False
                slot_mask[i, int(init_argmax[i])] = True

        allowed_spec = observed_layout.get("allowed_types")
        if allowed_spec is not None:
            name_to_id = {name: i for i, name in enumerate(type_names)}
            for i in range(n_slots):
                entry = (
                    allowed_spec.get(i)
                    if isinstance(allowed_spec, Mapping)
                    else (allowed_spec[i] if i < len(allowed_spec) else None)
                )
                if entry is not None:
                    allowed_ids = {
                        int(x) if isinstance(x, (int, np.integer)) else name_to_id[str(x)]
                        for x in entry
                    }
                    for v in range(vocab):
                        if v not in allowed_ids:
                            slot_mask[i, v] = False

        # Compute initial draft energy (prior + layout violation penalty)
        init_viol_pen, _ = self._struct_layout_violation_penalty(
            [int(x) for x in init_argmax], repr_name, observed_layout, hb
        )
        initial_energy = float(
            sum(float(prior_e[i, int(init_argmax[i])]) for i in range(n_slots))
            + init_viol_pen
        )

        # Initialize parallel block distribution p^(0)
        z = np.where(slot_mask, -prior_e, -np.inf)
        p = _softmax(z / self.tau_start, axis=-1)
        history: list[dict[str, Any]] = []
        last_map_seq: list[int] | None = None

        for t in range(steps):
            tau = self._temperature(t, steps)
            lam_snap = self._snap_lambda(t, steps)

            # Current per-slot soft energy from block distribution p^(t)
            cur_slot_e = np.where(
                slot_mask,
                prior_e - 0.5 * np.log(np.clip(p, _LOG_EPS, 1.0)),
                np.inf,
            )

            bidir_e, map_seq = self._bidirectional_struct_marginals(
                cur_slot_e,
                slot_mask,
                type_sizes,
                type_eff_aligns,
                min_align,
                observed_layout,
                tau=tau,
            )
            if map_seq is not None:
                last_map_seq = map_seq

            # Center finite bidirectional energies per slot so relative gradients stay well-scaled
            rel_e = np.full_like(bidir_e, np.inf)
            feasible_mask = np.isfinite(bidir_e) & slot_mask
            for i in range(n_slots):
                fin = feasible_mask[i]
                if np.any(fin):
                    rel_e[i, fin] = bidir_e[i, fin] - float(np.min(bidir_e[i, fin]))

            # If a valid manifold exists, enforce infinite-energy hard clamp on infeasible states
            if np.all(np.any(feasible_mask, axis=-1)):
                eff_mask = feasible_mask
            else:
                eff_mask = slot_mask
                rel_e = np.where(slot_mask, 0.0, np.inf)

            snap_term = lam_snap * np.log(np.clip(p, _LOG_EPS, 1.0))
            target_z = np.where(
                eff_mask,
                -prior_e - self.rel_weight * rel_e + snap_term,
                -np.inf,
            )

            z = np.where(
                eff_mask,
                (1.0 - self.step_size) * np.where(np.isfinite(z), z, target_z)
                + self.step_size * target_z,
                -np.inf,
            )
            p = _softmax(z / tau, axis=-1)

            step_argmax = [int(x) for x in np.argmax(np.where(eff_mask, z, -np.inf), axis=-1)]
            step_viol, step_valid = self._struct_layout_violation_penalty(
                step_argmax, repr_name, observed_layout, hb
            )
            step_energy = float(
                sum(float(prior_e[i, step_argmax[i]]) for i in range(n_slots)) + step_viol
            )
            history.append(
                {
                    "step": t,
                    "temperature": tau,
                    "energy": step_energy,
                    "entropy": _block_entropy(p),
                    "valid_argmax": step_valid,
                }
            )

        # Extract final discrete equilibrium
        decoded_ids = [int(x) for x in np.argmax(z, axis=-1)]
        final_viol, valid_under_verifier = self._struct_layout_violation_penalty(
            decoded_ids, repr_name, observed_layout, hb
        )

        # Tie-breaker: if exact symmetry split parallel argmax across two valid modes,
        # snap to the exact MAP equilibrium from the converged bidirectional energies.
        if not valid_under_verifier and last_map_seq is not None:
            cand_viol, cand_valid = self._struct_layout_violation_penalty(
                last_map_seq, repr_name, observed_layout, hb
            )
            if cand_valid:
                decoded_ids = list(last_map_seq)
                final_viol = cand_viol
                valid_under_verifier = True

        clamps = clamp_struct_constraints(decoded_ids, repr_name, hb)
        fields = [type_names[i] for i in decoded_ids]
        final_energy = float(
            sum(float(prior_e[i, decoded_ids[i]]) for i in range(n_slots)) + final_viol
        )
        revised_slots = [
            int(i) for i in range(n_slots) if decoded_ids[i] != int(init_argmax[i])
        ]

        return {
            "fields": fields,
            "paddings": list(clamps.exact_pads),
            "tail": int(clamps.exact_tail),
            "align": int(clamps.exact_align),
            "initial_energy": float(initial_energy),
            "final_energy": float(final_energy),
            "revised_slots": revised_slots,
            "valid_under_verifier": bool(valid_under_verifier),
            "history": history,
        }


# -------------------------------------------- DualLoopVerifierSynthesizer


class DualLoopVerifierSynthesizer:
    """Autonomous Dual-Loop Verifier-Synthesizing Recursive Self-Improvement (RSI).

    Loop A (Synthesis): generates candidate relational graphs over a domain,
      scores them under the current `MetaTopologySynthesizer` energy model, and
      selects the highest-uncertainty / highest-energy blind-spot tasks.
    Loop B (Verification & Consolidation): evaluates synthesized frontier tasks
      against a deterministic ground-truth oracle `rule_fn(edges) -> bool`,
      adds the verified discoveries to the training pool, and retrains the
      energy organ while tracking held-out AUROC and accuracy across rounds.
    """

    def __init__(
        self,
        *,
        embed_dim: int = 8,
        hidden_dim: int = 16,
        margin: float = 2.0,
        lr: float = 0.08,
        steps: int = 200,
        l2_reg: float = 1e-3,
    ) -> None:
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.margin = float(margin)
        self.lr = float(lr)
        self.steps = int(steps)
        self.l2_reg = float(l2_reg)

    def _build_model(self, seed: int) -> MetaTopologySynthesizer:
        return MetaTopologySynthesizer(
            embed_dim=self.embed_dim,
            hidden_dim=self.hidden_dim,
            margin=self.margin,
            lr=self.lr,
            steps=self.steps,
            l2_reg=self.l2_reg,
            seed=seed,
        )

    def synthesize_frontier_tasks(
        self,
        model: MetaTopologySynthesizer,
        domain_nodes: Sequence[str],
        domain_rels: Sequence[str],
        *,
        n_tasks: int = 16,
        seed: int = 0,
        exclude_edges: set[tuple[str, str, str]] | None = None,
        include_multi_edge: bool = False,
    ) -> list[dict[str, Any]]:
        """Generate candidate relational graphs and select highest-uncertainty / blind-spot tasks.

        Returns a list of up to `n_tasks` dicts:
          `{edges, total_energy, uncertainty, blind_spot, acquisition_score, predicted_valid}`.
        """
        if n_tasks <= 0:
            return []

        nodes = [str(n) for n in domain_nodes]
        rels = [str(r) for r in domain_rels]
        excluded = exclude_edges or set()
        rng = np.random.default_rng(seed)

        # Enumerate candidate single-edge probes across the domain
        all_triples = [
            (s, r, d)
            for s, r, d in itertools.product(nodes, rels, nodes)
            if (s, r, d) not in excluded
        ]
        # Cap candidate pool for very large domains while keeping full coverage on typical ones
        max_pool = max(256, n_tasks * 16)
        if len(all_triples) > max_pool:
            pick_idx = rng.choice(len(all_triples), size=max_pool, replace=False)
            candidates: list[list[tuple[str, str, str]]] = [[all_triples[int(i)]] for i in pick_idx]
        else:
            candidates = [[t] for t in all_triples]

        if include_multi_edge and len(all_triples) >= 2:
            n_multi = min(n_tasks * 2, len(all_triples))
            for _ in range(n_multi):
                i1, i2 = rng.choice(len(all_triples), size=2, replace=False)
                candidates.append([all_triples[int(i1)], all_triples[int(i2)]])

        if not candidates:
            return []

        known_nodes = set(model.node_types)
        known_rels = set(model.relation_types)
        thr = float(model.edge_threshold)
        scale = max(0.5, float(model.margin))

        scored: list[dict[str, Any]] = []
        for edges in candidates:
            res = model.score_graph(edges)
            per_e = res["per_edge_energies"]
            total_e = float(res["total_energy"])

            # Uncertainty peaks at 1.0 when edge energy sits right on the decision threshold
            uncertainties = [math.exp(-abs(float(e) - thr) / scale) for e in per_e]
            uncertainty = float(max(uncertainties)) if uncertainties else 0.0

            # Epistemic blind-spot bonus for unseen nodes/relations
            unseen_symbol = any(
                (s not in known_nodes) or (d not in known_nodes) or (r not in known_rels)
                for s, r, d in edges
            )
            # High-energy anomaly signal (bounded in [0, 1))
            high_e_signal = float(math.tanh(max(0.0, max(per_e) - thr) / scale)) if per_e else 0.0

            # Small deterministic jitter to break exact ties across rounds
            tie_jitter = float(rng.uniform(0.0, 1e-4))
            acquisition_score = (
                (1.25 if unseen_symbol else 0.0)
                + 1.0 * uncertainty
                + 0.35 * high_e_signal
                + tie_jitter
            )

            scored.append(
                {
                    "edges": list(edges),
                    "total_energy": total_e,
                    "uncertainty": uncertainty,
                    "blind_spot": bool(unseen_symbol or uncertainty >= 0.5),
                    "acquisition_score": float(acquisition_score),
                    "predicted_valid": bool(res["valid_prediction"]),
                }
            )

        scored.sort(key=lambda item: item["acquisition_score"], reverse=True)

        # Diversity-aware greedy selection so each frontier batch spans distinct
        # (src, rel) and (rel, dst) blind spots rather than clumping on one node.
        selected: list[dict[str, Any]] = []
        sr_counts: dict[tuple[str, str], int] = {}
        rd_counts: dict[tuple[str, str], int] = {}
        remaining = list(scored)
        while remaining and len(selected) < n_tasks:
            best_idx = 0
            best_val = -_INF
            for idx, item in enumerate(remaining):
                e0 = item["edges"][0]
                pen = 0.20 * sr_counts.get((e0[0], e0[1]), 0) + 0.15 * rd_counts.get(
                    (e0[1], e0[2]), 0
                )
                val = item["acquisition_score"] - pen
                if val > best_val:
                    best_val = val
                    best_idx = idx
            pick = remaining.pop(best_idx)
            selected.append(pick)
            e0 = pick["edges"][0]
            sr_counts[(e0[0], e0[1])] = sr_counts.get((e0[0], e0[1]), 0) + 1
            rd_counts[(e0[1], e0[2])] = rd_counts.get((e0[1], e0[2]), 0) + 1

        return selected

    @staticmethod
    def _evaluate_model_graphs(
        model: MetaTopologySynthesizer,
        eval_graphs: Sequence[tuple[list[tuple[str, str, str]], bool]],
    ) -> dict[str, float]:
        """Compute held-out AUROC and accuracy for `model` on labeled relational graphs."""
        pos_e: list[float] = []
        neg_e: list[float] = []
        correct = 0
        for edges, is_valid in eval_graphs:
            res = model.score_graph(edges)
            # Use max per-edge energy as the violation score (a graph is valid iff
            # every edge has energy <= edge_threshold).
            score_e = float(max(res["per_edge_energies"])) if res["per_edge_energies"] else 0.0
            pred_valid = bool(res["valid_prediction"])
            if pred_valid == bool(is_valid):
                correct += 1
            if is_valid:
                pos_e.append(score_e)
            else:
                neg_e.append(score_e)

        acc = float(correct / len(eval_graphs)) if eval_graphs else 0.0
        if pos_e and neg_e:
            auroc = float(calibrate_energy_threshold(pos_e, neg_e)["auroc"])
        else:
            auroc = acc
        return {"accuracy": acc, "auroc": auroc}

    @staticmethod
    def _edges_in_graphs(
        graphs: Sequence[tuple[Sequence[tuple[str, str, str]], bool]],
    ) -> set[tuple[str, str, str]]:
        return {
            (str(s), str(r), str(d))
            for edges, _ in graphs
            for s, r, d in edges
        }

    @staticmethod
    def _build_heldout_graphs(
        nodes: Sequence[str],
        rels: Sequence[str],
        rule_fn: Callable[[Sequence[tuple[str, str, str]]], bool],
        rng: np.random.Generator,
        n_per_class: int = 20,
        exclude_edges: set[tuple[str, str, str]] | None = None,
    ) -> list[tuple[list[tuple[str, str, str]], bool]]:
        """Construct a balanced held-out set of compositional 2-3 edge relational graphs.

        `exclude_edges` is removed from the candidate edge universe so held-out
        evaluation edges cannot overlap training observations or frontier pools.
        """
        excluded = {
            (str(s), str(r), str(d)) for s, r, d in (exclude_edges or set())
        }
        all_triples = [
            (str(s), str(r), str(d))
            for s, r, d in itertools.product(nodes, rels, nodes)
            if (str(s), str(r), str(d)) not in excluded
        ]
        pos_edges = [t for t in all_triples if bool(rule_fn([t]))]
        neg_edges = [t for t in all_triples if not bool(rule_fn([t]))]

        graphs: list[tuple[list[tuple[str, str, str]], bool]] = []
        if len(pos_edges) >= 2 and len(neg_edges) >= 1:
            # Valid compositional graphs (2 or 3 valid edges)
            for i in range(n_per_class):
                k = 2 if (i % 2 == 0 or len(pos_edges) < 3) else 3
                idxs = rng.choice(len(pos_edges), size=min(k, len(pos_edges)), replace=False)
                g = [pos_edges[int(j)] for j in idxs]
                graphs.append((g, bool(rule_fn(g))))

            # Invalid compositional graphs (1-2 valid edges + 1 invalid edge)
            for i in range(n_per_class):
                k_pos = 1 if (i % 2 == 0 or len(pos_edges) < 2) else 2
                p_idxs = rng.choice(len(pos_edges), size=min(k_pos, len(pos_edges)), replace=False)
                n_idx = int(rng.integers(0, len(neg_edges)))
                g = [pos_edges[int(j)] for j in p_idxs] + [neg_edges[n_idx]]
                rng.shuffle(g)
                graphs.append((g, bool(rule_fn(g))))
        else:
            for t in all_triples[: 2 * n_per_class]:
                graphs.append(([t], bool(rule_fn([t]))))

        return graphs

    def run_dual_loop(
        self,
        initial_observations: Sequence[tuple[str, str, str, bool]],
        domain_nodes: Sequence[str],
        domain_rels: Sequence[str],
        rule_fn: Callable[[Sequence[tuple[str, str, str]]], bool],
        *,
        rounds: int = 3,
        tasks_per_round: int = 12,
        eval_graphs: Sequence[tuple[list[tuple[str, str, str]], bool]] | None = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Run Round 0 + `rounds` autonomous verifier-synthesizing RSI rounds.

        Round 0 trains a `MetaTopologySynthesizer` on `initial_observations`.
        Rounds 1..R synthesize frontier blind-spot tasks, verify them against
        `rule_fn`, add the verified discoveries to the training pool, and retrain,
        tracking held-out compositional graph AUROC and accuracy across rounds.
        """
        if not initial_observations:
            raise ValueError("initial_observations must be non-empty")

        nodes = [str(n) for n in domain_nodes]
        rels = [str(r) for r in domain_rels]
        rng = np.random.default_rng(seed)

        train_pool: list[tuple[str, str, str, bool]] = [
            (str(s), str(r), str(d), bool(v)) for s, r, d, v in initial_observations
        ]
        seen_edges: set[tuple[str, str, str]] = {(s, r, d) for s, r, d, _ in train_pool}
        initial_edges = set(seen_edges)
        initial_pool = list(train_pool)

        if eval_graphs is not None:
            eval_set = [
                ([(str(s), str(r), str(d)) for s, r, d in edges], bool(v))
                for edges, v in eval_graphs
            ]
            heldout_edges = self._edges_in_graphs(eval_set)
            overlap = seen_edges & heldout_edges
            if overlap:
                raise ValueError(
                    "eval_graphs overlap initial_observations on "
                    f"{len(overlap)} edge(s); held-out edges must be strictly disjoint"
                )
        else:
            eval_set = self._build_heldout_graphs(
                nodes,
                rels,
                rule_fn,
                rng,
                n_per_class=20,
                exclude_edges=initial_edges,
            )
            heldout_edges = self._edges_in_graphs(eval_set)
            # Defensive: the excluded constructor guarantees disjointness.
            if seen_edges & heldout_edges:
                raise RuntimeError("held-out split leaked initial observation edges")

        # Round 0: train on initial sparse observations
        model = self._build_model(seed=seed)
        train_cal = model.fit(train_pool)
        eval_metrics = self._evaluate_model_graphs(model, eval_set)

        round_logs: list[dict[str, Any]] = [
            {
                "round": 0,
                "train_size": len(train_pool),
                "new_discoveries": 0,
                "train_auroc": float(train_cal["auroc"]),
                "heldout_auroc": float(eval_metrics["auroc"]),
                "heldout_accuracy": float(eval_metrics["accuracy"]),
                "mean_frontier_uncertainty": 0.0,
            }
        ]
        discovered_observations: list[tuple[str, str, str, bool]] = []

        # Rounds 1..R: synthesize -> verify -> consolidate -> retrain
        for r_idx in range(1, max(0, int(rounds)) + 1):
            tasks = self.synthesize_frontier_tasks(
                model,
                nodes,
                rels,
                n_tasks=tasks_per_round,
                seed=seed + r_idx * 97,
                exclude_edges=seen_edges | heldout_edges,
            )
            mean_unc = (
                float(np.mean([t["uncertainty"] for t in tasks])) if tasks else 0.0
            )

            new_this_round: list[tuple[str, str, str, bool]] = []
            for task in tasks:
                edges = task["edges"]
                if len(edges) == 1:
                    s, rel, d = edges[0]
                    if (s, rel, d) not in seen_edges:
                        is_valid = bool(rule_fn(edges))
                        obs = (s, rel, d, is_valid)
                        train_pool.append(obs)
                        seen_edges.add((s, rel, d))
                        new_this_round.append(obs)
                else:
                    for s, rel, d in edges:
                        if (s, rel, d) not in seen_edges:
                            is_valid = bool(rule_fn([(s, rel, d)]))
                            obs = (s, rel, d, is_valid)
                            train_pool.append(obs)
                            seen_edges.add((s, rel, d))
                            new_this_round.append(obs)

            discovered_observations.extend(new_this_round)

            model = self._build_model(seed=seed)
            train_cal = model.fit(train_pool)
            eval_metrics = self._evaluate_model_graphs(model, eval_set)

            round_logs.append(
                {
                    "round": r_idx,
                    "train_size": len(train_pool),
                    "new_discoveries": len(new_this_round),
                    "train_auroc": float(train_cal["auroc"]),
                    "heldout_auroc": float(eval_metrics["auroc"]),
                    "heldout_accuracy": float(eval_metrics["accuracy"]),
                    "mean_frontier_uncertainty": mean_unc,
                }
            )

        init_auroc = float(round_logs[0]["heldout_auroc"])
        final_auroc = float(round_logs[-1]["heldout_auroc"])
        init_acc = float(round_logs[0]["heldout_accuracy"])
        final_acc = float(round_logs[-1]["heldout_accuracy"])

        # Verify the training/discovery pool stayed disjoint from held-out edges.
        train_eval_overlap = len(seen_edges & heldout_edges)
        if train_eval_overlap:
            leaked = sorted(seen_edges & heldout_edges)[:5]
            raise RuntimeError(
                f"training/frontier edges leaked into held-out set: {leaked}"
            )

        # Random-acquisition baseline: same edge budget sampled uniformly from
        # non-held-out, previously-unobserved domain edges.
        n_extra = max(0, len(train_pool) - len(initial_pool))
        all_domain = [
            (str(s), str(r), str(d)) for s, r, d in itertools.product(nodes, rels, nodes)
        ]
        random_pool = [
            t
            for t in all_domain
            if t not in initial_edges and t not in heldout_edges
        ]
        if n_extra > 0 and random_pool:
            base_rng = np.random.default_rng(seed + 104729)
            take = min(n_extra, len(random_pool))
            idx = base_rng.choice(len(random_pool), size=take, replace=False)
            random_obs = list(initial_pool) + [
                (*random_pool[int(i)], bool(rule_fn([random_pool[int(i)]])))
                for i in idx
            ]
            random_model = self._build_model(seed=seed)
            random_model.fit(random_obs)
            random_metrics = self._evaluate_model_graphs(random_model, eval_set)
            random_baseline = {
                "accuracy": float(random_metrics["accuracy"]),
                "auroc": float(random_metrics["auroc"]),
                "n_edges": int(take),
            }
        else:
            random_baseline = {
                "accuracy": float(init_acc),
                "auroc": float(init_auroc),
                "n_edges": 0,
            }

        eps = 1e-9
        chance_baseline = 0.5
        collapsed = bool(
            # Stuck at or below chance / regressed into chance.
            final_acc <= chance_baseline + eps
            or final_auroc <= chance_baseline + eps
            # Regressed or failed to improve at all over Round 0.
            or final_auroc + eps < init_auroc
            or final_acc + eps < init_acc
            or (
                final_acc <= init_acc + eps
                and final_auroc <= init_auroc + eps
            )
            # Frontier synthesis failed to beat random acquisition on both metrics.
            or (
                final_acc <= random_baseline["accuracy"] + eps
                and final_auroc <= random_baseline["auroc"] + eps
            )
        )

        return {
            "model": model,
            "rounds": round_logs,
            "initial_heldout_auroc": init_auroc,
            "final_heldout_auroc": final_auroc,
            "initial_heldout_accuracy": init_acc,
            "final_heldout_accuracy": final_acc,
            "random_acquisition_baseline": random_baseline,
            "total_observations": len(train_pool),
            "discovered_observations": discovered_observations,
            "heldout_edges": sorted(heldout_edges),
            "heldout_edge_count": len(heldout_edges),
            "train_eval_overlap": int(train_eval_overlap),
            "collapsed": collapsed,
        }
