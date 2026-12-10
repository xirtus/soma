# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 14: Orthogonal Fast-Weight Unlearning & Scientific Refutation Loop.

Provides two complementary mechanisms for keeping Soma's memory hierarchy
mathematically clean and empirically falsifiable:

1. :func:`orthogonal_unlearn`: Projects a crystallized key subspace out of a
   :class:`~soma.plasticity.FastWeightScratchpad`'s associative fast-weight
   matrix ``M`` and momentum matrix ``S`` via an orthonormal SVD basis ``Q``,
   driving residual energy ``||M @ Q||_F < 1e-6`` while preserving orthogonal
   mid-session lessons untouched.
2. :class:`ScientificRefutationEngine`: Closes the scientific method loop when
   a verifier observation contradicts an already-crystallized ``.handbook`` law.
   Raises epistemic tension in the relational graph, logs a refutation episode
   to ``surprise_replay.jsonl``, and emits a new BLAKE3-verified revised
   handbook ``<name>-rev<N>.handbook`` with the contradicted law demoted out of
   ``rules.json`` and recorded in ``refutations.json`` — leaving the original
   handbook untouched for 1 ms rollback.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import shutil
from typing import Any

import numpy as np

import soma_contract as sc

from .bundle import Bundle
from .crystallize import _canonical_value, _strip_rules_prefix
from .handbook import Handbook, handbook_ref
from .plasticity import FastWeightScratchpad, PlasticityStore
from .util import atomic_write, now

_SV_REL_TOL = 1e-10
_REFUTATION_ENERGY = 0.95


def _build_orthonormal_basis(
    scratchpad: FastWeightScratchpad, keys: list[str]
) -> np.ndarray:
    """Embed ``keys`` into unit vectors in R^d and return an orthonormal basis Q (d x r)."""
    cols: list[np.ndarray] = []
    for key in keys:
        if not isinstance(key, str) or not key.strip():
            continue
        vec = np.asarray(scratchpad.embed(key), dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            cols.append(vec / norm)

    if not cols:
        return np.zeros((scratchpad.dim, 0), dtype=np.float64)

    K = np.column_stack(cols)  # shape (d, m)
    U, s, _ = np.linalg.svd(K, full_matrices=False)
    if s.size == 0 or float(s[0]) <= 0.0:
        return np.zeros((scratchpad.dim, 0), dtype=np.float64)

    tol = _SV_REL_TOL * max(1.0, float(s[0]))
    rank = int(np.sum(s > tol))
    if rank == 0:
        return np.zeros((scratchpad.dim, 0), dtype=np.float64)
    return U[:, :rank]


def orthogonal_unlearn(
    scratchpad: FastWeightScratchpad, keys: list[str]
) -> dict[str, Any]:
    """Project the subspace spanned by ``keys`` out of ``scratchpad.M`` and ``scratchpad.S``.

    Builds an orthonormal basis ``Q`` for ``span({k_hat_i})`` via SVD and applies:
        ``M <- M - (M @ Q) @ Q.T``
        ``S <- S - (S @ Q) @ Q.T``

    Returns diagnostics including ``unlearned_dim``, ``before_subspace_norm``,
    ``after_subspace_norm`` (guaranteed ``< 1e-6``), and ``preserved_orthogonal_norm``.
    """
    Q = _build_orthonormal_basis(scratchpad, keys)
    unlearned_dim = int(Q.shape[1])

    if unlearned_dim == 0:
        return {
            "unlearned_dim": 0,
            "before_subspace_norm": 0.0,
            "after_subspace_norm": 0.0,
            "preserved_orthogonal_norm": float(np.linalg.norm(scratchpad.M, ord="fro")),
        }

    before_subspace_norm = float(np.linalg.norm(scratchpad.M @ Q, ord="fro"))

    scratchpad.M = scratchpad.M - (scratchpad.M @ Q) @ Q.T
    scratchpad.S = scratchpad.S - (scratchpad.S @ Q) @ Q.T

    after_subspace_norm = float(np.linalg.norm(scratchpad.M @ Q, ord="fro"))
    preserved_orthogonal_norm = float(np.linalg.norm(scratchpad.M, ord="fro"))

    return {
        "unlearned_dim": unlearned_dim,
        "before_subspace_norm": before_subspace_norm,
        "after_subspace_norm": after_subspace_norm,
        "preserved_orthogonal_norm": preserved_orthogonal_norm,
    }


def _lookup_dotted(root: dict[str, Any], dotted_key: str) -> tuple[bool, Any]:
    """Look up ``dotted_key`` inside nested dict ``root``. Returns ``(found, value)``."""
    parts = [p for p in dotted_key.split(".") if p]
    if not parts:
        return False, None
    cur: Any = root
    for part in parts:
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return False, None
    return True, cur


def _delete_dotted(root: dict[str, Any], dotted_key: str) -> bool:
    """Delete ``dotted_key`` from nested dict ``root``, pruning empty parent tables."""
    parts = [p for p in dotted_key.split(".") if p]
    if not parts:
        return False

    trail: list[tuple[dict[str, Any], str]] = []
    cur: Any = root
    for part in parts[:-1]:
        if isinstance(cur, dict) and part in cur:
            trail.append((cur, part))
            cur = cur[part]
        else:
            return False

    leaf = parts[-1]
    if not isinstance(cur, dict) or leaf not in cur:
        return False

    del cur[leaf]

    # Prune now-empty ancestor dicts
    for parent, key in reversed(trail):
        child = parent.get(key)
        if isinstance(child, dict) and not child:
            del parent[key]
        else:
            break
    return True


def _next_revision_number(handbooks_dir: Path, base_name: str) -> int:
    """Return the next positive integer revision ``N`` for ``<base_name>-rev<N>.handbook``."""
    pattern = re.compile(rf"^{re.escape(base_name)}-rev(\d+)\.handbook$")
    max_rev = 0
    if handbooks_dir.exists():
        for entry in handbooks_dir.iterdir():
            if not entry.is_dir():
                continue
            m = pattern.match(entry.name)
            if m:
                max_rev = max(max_rev, int(m.group(1)))
    return max_rev + 1


class ScientificRefutationEngine:
    """Falsifies and revises crystallized ``.handbook`` laws when reality changes."""

    def __init__(self, bundle: Bundle, plasticity: PlasticityStore) -> None:
        self.bundle = bundle
        self.plasticity = plasticity

    def check_and_refute(
        self,
        handbook_name: str,
        key: str,
        observed_value: Any,
        *,
        verifier: str,
        evidence: str = "",
    ) -> dict[str, Any]:
        """Compare a verifier observation against a crystallized handbook law.

        - If the crystallized value matches ``observed_value``, returns
          ``{"refuted": False, "status": "confirmed", ...}`` without modifying state.
        - If it contradicts ``observed_value``:
          1. Raises epistemic tension (``energy = 0.95``) in ``plasticity.graph``
             and logs a refutation episode in ``surprise_replay.jsonl``.
          2. Writes a new revised handbook ``<bundle>/handbooks/<name>-rev<N>.handbook/``
             with the contradicted key demoted out of ``rules.json`` and logged in
             ``refutations.json``, verifies its BLAKE3 ``tree_hash``, and leaves the
             original handbook untouched for 1 ms rollback.
        """
        base_name = (
            handbook_name[: -len(".handbook")]
            if handbook_name.endswith(".handbook")
            else handbook_name
        )
        handbooks_dir = self.bundle.root / "handbooks"
        hb_dir = handbooks_dir / f"{base_name}.handbook"
        rules_path = hb_dir / "rules.json"
        if not rules_path.is_file():
            raise FileNotFoundError(
                f"handbook rules not found at {rules_path}"
            )

        rel_key = _strip_rules_prefix(key.strip())
        if not rel_key:
            raise ValueError(f"invalid empty key: {key!r}")

        rules = json.loads(rules_path.read_text("utf-8"))
        found, old_value = _lookup_dotted(rules, rel_key)
        if not found:
            raise KeyError(
                f"key {rel_key!r} not found in handbook {base_name!r}"
            )

        if _canonical_value(old_value) == _canonical_value(observed_value):
            return {
                "refuted": False,
                "status": "confirmed",
                "handbook": base_name,
                "key": rel_key,
                "value": old_value,
            }

        ts = now()
        tension_node_id = f"law:{base_name}:{rel_key}"
        verifier_node_id = f"verifier:{verifier}"

        # 1. Raise epistemic tension in RelationalGraph & record surprise replay episode
        self.plasticity.graph.upsert_node(
            tension_node_id,
            "invariant",
            label=f"{base_name}:{rel_key}",
            energy=_REFUTATION_ENERGY,
            attrs={
                "handbook": base_name,
                "key": rel_key,
                "old_value": old_value,
                "observed_value": observed_value,
                "verifier": verifier,
                "evidence": evidence,
                "status": "refuted",
                "ts": ts,
            },
        )
        self.plasticity.graph.upsert_node(
            verifier_node_id,
            "entity",
            label=verifier,
            energy=0.0,
        )
        self.plasticity.graph.add_edge(
            tension_node_id, verifier_node_id, "violates", weight=1.0
        )
        self.plasticity.graph.propagate_tension(steps=1, damping=0.5)

        detail = (
            f"Refuted {base_name}.{rel_key}: crystallized={old_value!r} "
            f"contradicted by {verifier}={observed_value!r}"
            + (f" ({evidence})" if evidence else "")
        )
        self.plasticity.record_episode(
            f"Verify crystallized law {base_name}:{rel_key}",
            f"Expected {old_value!r}, verifier {verifier!r} observed {observed_value!r}",
            passed=False,
            surprise=_REFUTATION_ENERGY,
            failure_mode="law_refutation",
            category=f"refutation:{base_name}",
            detail=detail,
        )
        self.plasticity.save()

        # 2. Emit BLAKE3-verified revised handbook without touching the original
        next_rev = _next_revision_number(handbooks_dir, base_name)
        revised_name = f"{base_name}-rev{next_rev}"
        revised_dir = handbooks_dir / f"{revised_name}.handbook"
        revised_dir.mkdir(parents=True, exist_ok=False)

        # Copy auxiliary files (e.g. provenance.json, docs) from the original handbook
        for src_file in sorted(hb_dir.rglob("*")):
            if not src_file.is_file():
                continue
            rel_path = src_file.relative_to(hb_dir)
            if rel_path.as_posix() in ("rules.json", "refutations.json"):
                continue
            dst_file = revised_dir / rel_path
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)

        revised_rules = copy.deepcopy(rules)
        _delete_dotted(revised_rules, rel_key)
        atomic_write(
            revised_dir / "rules.json",
            json.dumps(revised_rules, indent=2, sort_keys=True, ensure_ascii=False)
            + "\n",
        )

        # Preserve prior refutations if revising an already-revised handbook
        existing_refutations: list[dict[str, Any]] = []
        prior_ref_path = hb_dir / "refutations.json"
        if prior_ref_path.is_file():
            loaded_refs = json.loads(prior_ref_path.read_text("utf-8"))
            if isinstance(loaded_refs, list):
                existing_refutations = list(loaded_refs)

        refutation_record = {
            "handbook": base_name,
            "key": rel_key,
            "old_value": old_value,
            "observed_value": observed_value,
            "verifier": verifier,
            "evidence": evidence,
            "ts": ts,
        }
        existing_refutations.append(refutation_record)
        atomic_write(
            revised_dir / "refutations.json",
            json.dumps(existing_refutations, indent=2, sort_keys=True, ensure_ascii=False)
            + "\n",
        )

        # Determine version string from provenance if available
        base_version = "0.1.0"
        prov_path = hb_dir / "provenance.json"
        if prov_path.is_file():
            try:
                prov = json.loads(prov_path.read_text("utf-8"))
                if isinstance(prov, dict) and isinstance(prov.get("version"), str):
                    base_version = prov["version"]
            except json.JSONDecodeError:
                pass
        revised_version = f"{base_version}-rev{next_rev}"

        # Compute BLAKE3 tree hash and verify loadability via Handbook
        tree_hash = sc.tree_hash(revised_dir)
        Handbook(revised_name, revised_dir, expect_hash=tree_hash)
        revised_ref = handbook_ref(
            revised_name, revised_version, revised_dir, self.bundle.root
        )

        counterfactual_seed = {
            "handbook": base_name,
            "revised_handbook": revised_name,
            "key": rel_key,
            "old_value": old_value,
            "observed_value": observed_value,
            "verifier": verifier,
            "evidence": evidence,
            "hypothesis": (
                f"Law {base_name}.{rel_key} shifted from {old_value!r} "
                f"to {observed_value!r} under {verifier}; re-verify dependent invariants."
            ),
            "tension_node_id": tension_node_id,
            "ts": ts,
        }

        return {
            "refuted": True,
            "status": "refuted",
            "handbook": base_name,
            "key": rel_key,
            "old_value": old_value,
            "observed_value": observed_value,
            "revised_handbook_ref": revised_ref,
            "tension_node_id": tension_node_id,
            "counterfactual_seed": counterfactual_seed,
        }
