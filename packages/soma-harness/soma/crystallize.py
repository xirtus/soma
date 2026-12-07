# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 9: Intuition-to-Law Crystallizer for Soma.

Distills repeatedly-verified, zero-contradiction empirical observations from
experience / verdicts / Tier-3 fast-weight scratchpads into permanent, exact
artifacts:

1. Exact ``.handbook`` directories (BLAKE3 tree-hashed, ready for atomic epoch
   flips) for invariant key-value facts with ``consistency == 1.0``.
2. Compact ``soma.craft/0.2`` (``kind = "organ"``) GGUF relational energy
   organs compiled via :class:`egm.meta_egm.MetaTopologySynthesizer` and pinned
   to the active bundle spine hash.
3. Fast-weight pruning that reclaims ephemeral :class:`FastWeightScratchpad`
   slots once their invariant keys have been crystallized into exact truth.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
from typing import Any, Sequence

import soma_contract as sc

from .bundle import Bundle, BundleError
from .handbook import Handbook, handbook_ref
from .plasticity import PlasticityStore
from .util import atomic_write, now


def _canonical_value(value: Any) -> str:
    """Deterministic canonical encoding so dicts/lists/bools/ints compare cleanly."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _strip_rules_prefix(key: str) -> str:
    return key[6:] if key.startswith("rules.") else key


def _insert_dotted(root: dict[str, Any], dotted_key: str, value: Any) -> None:
    """Insert ``value`` into nested ``root`` dict at ``dotted_key``."""
    parts = [p for p in dotted_key.split(".") if p]
    if not parts:
        raise ValueError(f"invalid empty dotted key: {dotted_key!r}")
    cur: dict[str, Any] = root
    for part in parts[:-1]:
        nxt = cur.get(part)
        if nxt is None:
            nxt = {}
            cur[part] = nxt
        elif not isinstance(nxt, dict):
            raise ValueError(
                f"key collision at segment {part!r} while inserting {dotted_key!r}"
            )
        cur = nxt
    leaf = parts[-1]
    if leaf in cur and isinstance(cur[leaf], dict):
        raise ValueError(
            f"key collision: {dotted_key!r} conflicts with existing nested table"
        )
    cur[leaf] = value


@dataclass(frozen=True)
class CrystallizedFact:
    """An invariant empirical fact with zero contradictions (``consistency == 1.0``)."""

    key: str
    value: Any
    support_count: int
    consistency: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError("CrystallizedFact.key must be a non-empty string")
        if int(self.support_count) < 1:
            raise ValueError(f"support_count must be >= 1, got {self.support_count}")
        if float(self.consistency) != 1.0:
            raise ValueError(
                f"CrystallizedFact requires zero contradictions (consistency == 1.0), got {self.consistency}"
            )


class IntuitionCrystallizer:
    """Promotes verified empirical invariants into exact handbooks and relational organs."""

    def __init__(self, bundle: Bundle, *, min_support: int = 3) -> None:
        if int(min_support) < 1:
            raise ValueError(f"min_support must be >= 1, got {min_support}")
        self.bundle = bundle
        self.min_support = int(min_support)

    def mine_invariant_facts(
        self, observations: list[dict[str, Any]]
    ) -> list[CrystallizedFact]:
        """Extract facts whose verified passing observations are 100% consistent.

        Each observation dict is expected to carry ``key``, ``value``, and
        ``passed`` (bool). Only ``passed=True`` observations are counted; a key
        is crystallized iff ``support_count >= self.min_support`` and every
        passing observation agrees on the exact same value (``consistency == 1.0``).
        """
        grouped: dict[str, list[tuple[str, Any]]] = defaultdict(list)

        for obs in observations:
            if not isinstance(obs, dict):
                continue
            if not bool(obs.get("passed", False)):
                continue
            raw_key = obs.get("key")
            if not isinstance(raw_key, str):
                continue
            key = raw_key.strip()
            if not key or "value" not in obs:
                continue
            val = obs["value"]
            grouped[key].append((_canonical_value(val), val))

        facts: list[CrystallizedFact] = []
        for key in sorted(grouped):
            entries = grouped[key]
            support = len(entries)
            if support < self.min_support:
                continue
            distinct = {canon for canon, _ in entries}
            if len(distinct) != 1:
                # Contradiction detected -> consistency < 1.0 -> strictly rejected.
                continue
            facts.append(
                CrystallizedFact(
                    key=key,
                    value=entries[0][1],
                    support_count=support,
                    consistency=1.0,
                )
            )
        return facts

    def crystallize_handbook(
        self,
        facts: list[CrystallizedFact],
        *,
        name: str = "crystallized",
        version: str = "0.1.0",
    ) -> dict[str, Any]:
        """Write a BLAKE3-verified ``<bundle>/handbooks/<name>.handbook/`` directory.

        Writes ``rules.json`` (nested dict from dotted keys) and
        ``provenance.json`` (support counts & timestamps), verifies loadability
        via :class:`soma.handbook.Handbook` with ``expect_hash``, and returns a
        ``handbook_ref`` dict ready for an atomic epoch flip.
        """
        if not facts:
            raise ValueError("cannot crystallize an empty fact list into a handbook")

        rules: dict[str, Any] = {}
        ts = now()
        provenance_facts: dict[str, dict[str, Any]] = {}

        for fact in facts:
            if float(fact.consistency) != 1.0:
                raise ValueError(
                    f"refusing to crystallize non-invariant fact {fact.key!r} "
                    f"(consistency={fact.consistency})"
                )
            rel_key = _strip_rules_prefix(fact.key)
            _insert_dotted(rules, rel_key, fact.value)
            provenance_facts[fact.key] = {
                "support_count": int(fact.support_count),
                "consistency": float(fact.consistency),
                "crystallized_at": ts,
            }

        provenance = {
            "handbook": name,
            "version": version,
            "crystallized_at": ts,
            "min_support": self.min_support,
            "fact_count": len(facts),
            "facts": provenance_facts,
        }

        hb_dir = self.bundle.root / "handbooks" / f"{name}.handbook"
        if hb_dir.exists():
            shutil.rmtree(hb_dir)
        hb_dir.mkdir(parents=True, exist_ok=True)

        atomic_write(
            hb_dir / "rules.json",
            json.dumps(rules, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        )
        atomic_write(
            hb_dir / "provenance.json",
            json.dumps(provenance, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        )

        tree_hash = sc.tree_hash(hb_dir)
        loaded = Handbook(name, hb_dir, expect_hash=tree_hash)

        # Verify exact round-trip lookup for every crystallized fact
        for fact in facts:
            lookup_key = f"rules.{_strip_rules_prefix(fact.key)}"
            got = loaded.get(lookup_key)
            if _canonical_value(got) != _canonical_value(fact.value):
                raise BundleError(
                    f"crystallized handbook verification failed for {lookup_key!r}: "
                    f"expected {fact.value!r}, got {got!r}"
                )

        return handbook_ref(name, version, hb_dir, self.bundle.root)

    def crystallize_organ(
        self,
        relational_observations: list[tuple[str, str, str, bool]],
        out_dir: Path | str,
        *,
        name: str,
        version: str = "0.1.0",
        domains: Sequence[str] = ("systems",),
        keywords: Sequence[str] = (),
        description: str = "",
        steps: int = 200,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Distill verified relational tuples into a verified ``soma.craft/0.2`` organ.

        Uses :class:`egm.meta_egm.MetaTopologySynthesizer`, pins the exported
        GGUF craft to ``bundle.active()["spine"]["hash"]``, and verifies it via
        ``soma_contract.verify_craft_dir``.
        """
        from egm.meta_egm import MetaTopologySynthesizer

        if not relational_observations:
            raise ValueError("relational_observations must be non-empty")

        # Reject contradictory (src, rel, dst) tuples observed with both True and False
        label_sets: dict[tuple[str, str, str], set[bool]] = defaultdict(set)
        for src, rel, dst, is_valid in relational_observations:
            label_sets[(str(src), str(rel), str(dst))].add(bool(is_valid))

        consistent_obs = [
            (str(src), str(rel), str(dst), bool(is_valid))
            for src, rel, dst, is_valid in relational_observations
            if len(label_sets[(str(src), str(rel), str(dst))]) == 1
        ]
        if not consistent_obs:
            raise ValueError("no consistent relational observations remain after contradiction filtering")

        synth = MetaTopologySynthesizer(steps=steps, seed=seed)
        calibration = synth.fit(consistent_obs)

        spine = self.bundle.active()["spine"]
        base_model_id = str(spine["model_id"])
        base_hash = str(spine["hash"])

        craft_dir = synth.export_as_organ(
            Path(out_dir),
            name=name,
            version=version,
            base_model_id=base_model_id,
            base_hash=base_hash,
            domains=domains,
            keywords=keywords,
            description=description or f"Crystallized relational organ ({name})",
        )

        doc = sc.verify_craft_dir(craft_dir, base_hash=base_hash)
        craft_hash = sc.content_hash(doc)

        return {
            "name": doc["name"],
            "version": doc["version"],
            "kind": doc["kind"],
            "hash": craft_hash,
            "base_hash": base_hash,
            "path": str(craft_dir),
            "craft": doc,
            "calibration": dict(calibration),
            "node_types": list(synth.node_types),
            "relation_types": list(synth.relation_types),
            "edge_threshold": float(synth.edge_threshold),
        }

    def prune_crystallized_fast_weights(
        self,
        plasticity: PlasticityStore,
        facts: list[CrystallizedFact],
    ) -> int:
        """Remove fast-weight notes whose invariant keys are now crystallized.

        Persists the updated :class:`PlasticityStore` and returns the count of
        pruned notes.
        """
        if not facts or not plasticity.scratchpad.notes:
            return 0

        key_variants: set[str] = set()
        for fact in facts:
            k = fact.key.strip().lower()
            if k:
                key_variants.add(k)
                stripped = _strip_rules_prefix(k)
                if stripped:
                    key_variants.add(stripped)

        patterns = [
            re.compile(rf"(?<![a-z0-9_.-]){re.escape(k)}(?![a-z0-9_.-])")
            for k in sorted(key_variants)
        ]

        def _is_crystallized(note: dict[str, Any]) -> bool:
            explicit = note.get("fact_key") or note.get("invariant_key")
            if isinstance(explicit, str) and explicit.strip().lower() in key_variants:
                return True
            haystack = (
                f"{note.get('context', '')}\n{note.get('lesson', '')}".lower()
            )
            return any(pat.search(haystack) is not None for pat in patterns)

        kept: list[dict[str, Any]] = []
        pruned = 0
        for note in plasticity.scratchpad.notes:
            if _is_crystallized(note):
                pruned += 1
            else:
                kept.append(note)

        plasticity.scratchpad.notes = kept
        plasticity.save()
        return pruned
