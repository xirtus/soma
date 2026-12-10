# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 15: Cross-Domain Bridge Crafts & Speculative Sovereign Craft Markets.

Provides two composable primitives over :class:`soma.swarm.SovereignSwarm`:

- :class:`BridgeCraftSynthesizer`:
  Detects unresolved cross-domain boundary tensions on a shared
  :class:`~soma.swarm.BlackboardGraph` and synthesizes a verified
  ``soma.craft/0.2`` (``kind = "organ"``) bridge craft via
  :class:`egm.meta_egm.MetaTopologySynthesizer`, pinned to the swarm's shared
  BLAKE3 ``spine_hash`` with a blended ``router_trigger.vec``, without mutating
  either specialist's sovereign bundle.

- :class:`SpeculativeCraftMarket`:
  Runs speculative craft proposals between specialists sharing one deduplicated
  BLAKE3 Spine. Each candidate is cryptographically verified and staged into
  the recipient's ``staging/`` directory, evaluated by the recipient's own
  independent local gate, and either recorded in the market ledger (ready for
  recipient epoch flip) or cleanly discarded so the recipient's live epoch and
  staging directory remain spotless.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import soma_contract as sc
from egm.meta_egm import MetaTopologySynthesizer

from .bundle import Bundle
from .swarm import BlackboardGraph, SovereignSwarm, embed_prompt

LocalEvalFn = Callable[[Bundle, Path], tuple[bool, float, float]]


def _normalize_domain(name: str) -> str:
    norm = str(name).strip().lower()
    if not norm:
        raise ValueError("domain name must be non-empty")
    return norm


def _normalize_vec(vec: Sequence[float]) -> list[float]:
    arr = [float(x) for x in vec]
    norm = math.sqrt(sum(x * x for x in arr))
    if norm > 0.0:
        return [x / norm for x in arr]
    return arr


def _domain_trigger_vec(swarm: SovereignSwarm, domain: str) -> list[float]:
    """Compute a normalized trigger vector for ``domain`` from matching swarm members."""
    matching: list[list[float]] = []
    for member in swarm.members.values():
        if (
            domain in member.domains or member.name.lower() == domain
        ) and len(member.trigger_vec) == swarm.dim:
            matching.append([float(x) for x in member.trigger_vec])

    if matching:
        avg = [
            sum(v[i] for v in matching) / len(matching)
            for i in range(swarm.dim)
        ]
        return _normalize_vec(avg)

    return _normalize_vec(embed_prompt(domain, dim=swarm.dim))


def _blend_trigger_vecs(vec_a: Sequence[float], vec_b: Sequence[float]) -> list[float]:
    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"trigger vector dimension mismatch: {len(vec_a)} != {len(vec_b)}"
        )
    blended = [0.5 * (float(a) + float(b)) for a, b in zip(vec_a, vec_b)]
    return _normalize_vec(blended)


class BridgeCraftSynthesizer:
    """Detects cross-domain blackboard tensions and synthesizes verified bridge organs."""

    def __init__(
        self,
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
        self.hidden_dim = int(hidden_dim)
        self.margin = float(margin)
        self.lr = float(lr)
        self.steps = int(steps)
        self.l2_reg = float(l2_reg)
        self.seed = int(seed)

    def detect_boundary_tensions(
        self,
        blackboard: BlackboardGraph,
        domain_by_node: Mapping[str, str],
        *,
        min_energy: float = 0.2,
    ) -> list[dict[str, Any]]:
        """Find cross-domain edges on ``blackboard`` where either endpoint has tension ``>= min_energy``.

        Returns a list of boundary tension records sorted from highest to lowest
        endpoint energy.
        """
        threshold = float(min_energy)
        tensions: list[dict[str, Any]] = []

        for edge in blackboard.edges:
            src = str(edge["src"])
            dst = str(edge["dst"])
            raw_src_dom = domain_by_node.get(src)
            raw_dst_dom = domain_by_node.get(dst)
            if not raw_src_dom or not raw_dst_dom:
                continue

            src_domain = str(raw_src_dom).strip().lower()
            dst_domain = str(raw_dst_dom).strip().lower()
            if not src_domain or not dst_domain or src_domain == dst_domain:
                continue

            src_node = blackboard.nodes.get(src)
            dst_node = blackboard.nodes.get(dst)
            src_energy = float(src_node["energy"]) if src_node is not None else 0.0
            dst_energy = float(dst_node["energy"]) if dst_node is not None else 0.0
            max_energy = max(src_energy, dst_energy)

            if max_energy < threshold:
                continue

            tensions.append(
                {
                    "src": src,
                    "dst": dst,
                    "rel": str(edge["rel"]),
                    "weight": float(edge.get("weight", 1.0)),
                    "src_domain": src_domain,
                    "dst_domain": dst_domain,
                    "domain_pair": tuple(sorted((src_domain, dst_domain))),
                    "src_energy": src_energy,
                    "dst_energy": dst_energy,
                    "max_energy": max_energy,
                    "combined_energy": src_energy + dst_energy,
                }
            )

        tensions.sort(
            key=lambda item: (
                -item["max_energy"],
                -item["combined_energy"],
                item["src"],
                item["dst"],
                item["rel"],
            )
        )
        return tensions

    def synthesize_bridge_organ(
        self,
        swarm: SovereignSwarm,
        domain_a: str,
        domain_b: str,
        boundary_observations: Sequence[tuple[str, str, str, bool]],
        out_dir: Path | str,
        *,
        version: str = "0.1.0",
    ) -> dict[str, Any]:
        """Train a :class:`MetaTopologySynthesizer` on coupled cross-domain invariants
        and export a verified ``soma.craft/0.2`` bridge organ pinned to ``swarm.spine_hash``.

        Never mutates any specialist bundle in ``swarm``.
        """
        norm_a = _normalize_domain(domain_a)
        norm_b = _normalize_domain(domain_b)
        if norm_a == norm_b:
            raise ValueError(f"bridge domains must be distinct, got {norm_a!r}")
        if not swarm.spine_hash:
            raise ValueError("swarm has no registered spine_hash")

        base_model_id = "soma/shared-spine"
        for member in swarm.members.values():
            spine = member.soma.bundle.active().get("spine", {})
            if spine.get("model_id"):
                base_model_id = str(spine["model_id"])
                break

        vec_a = _domain_trigger_vec(swarm, norm_a)
        vec_b = _domain_trigger_vec(swarm, norm_b)
        blended_trigger = _blend_trigger_vecs(vec_a, vec_b)

        synth = MetaTopologySynthesizer(
            embed_dim=self.embed_dim,
            hidden_dim=self.hidden_dim,
            margin=self.margin,
            lr=self.lr,
            steps=self.steps,
            l2_reg=self.l2_reg,
            seed=self.seed,
        )
        calibration = synth.fit(boundary_observations)

        craft_name = f"bridge-{norm_a}-{norm_b}"
        organ_name = craft_name.replace("-", "_")
        craft_path = synth.export_as_organ(
            Path(out_dir),
            name=craft_name,
            version=version,
            base_model_id=base_model_id,
            base_hash=swarm.spine_hash,
            domains=[norm_a, norm_b],
            keywords=[norm_a, norm_b, "bridge", craft_name],
            trigger_vec=blended_trigger,
            organ_name=organ_name,
            verifier="bridge_topology",
            description=f"Cross-domain bridge organ coupling {norm_a} <-> {norm_b}",
        )

        verified_doc = sc.verify_craft_dir(craft_path, base_hash=swarm.spine_hash)
        return {
            "name": craft_name,
            "version": str(version),
            "domains": [norm_a, norm_b],
            "craft_dir": craft_path,
            "craft_hash": sc.content_hash(verified_doc),
            "spine_hash": swarm.spine_hash,
            "trigger_vec": blended_trigger,
            "calibration": calibration,
            "synthesizer": synth,
            "manifest": verified_doc,
        }


class SpeculativeCraftMarket:
    """Speculative craft exchange over a :class:`SovereignSwarm` with sovereign local gates."""

    def __init__(self, swarm: SovereignSwarm) -> None:
        self.swarm: SovereignSwarm = swarm
        self.ledger: list[dict[str, Any]] = []

    def propose_and_evaluate(
        self,
        donor: str,
        recipient: str,
        craft_dir: Path | str,
        *,
        local_eval_fn: LocalEvalFn,
    ) -> dict[str, Any]:
        """Speculatively stage ``craft_dir`` from ``donor`` into ``recipient`` and run
        ``recipient``'s independent local gate.

        If ``passed`` is True and ``candidate_score > baseline_score``, the trade is
        recorded in :attr:`ledger` with the craft left staged for recipient epoch flip.
        Otherwise the staged craft is cleanly discarded so ``recipient``'s live epoch
        and ``staging/`` directory remain untouched.
        """
        staged_path = self.swarm.cross_pollinate(donor, recipient, Path(craft_dir))
        recipient_member = self.swarm.members[recipient]
        recipient_bundle = recipient_member.soma.bundle

        try:
            raw_passed, raw_baseline, raw_candidate = local_eval_fn(
                recipient_bundle, staged_path
            )
        except Exception:
            recipient_bundle.discard_staged(staged_path)
            raise

        passed = bool(raw_passed)
        baseline_score = float(raw_baseline)
        candidate_score = float(raw_candidate)
        accepted = bool(passed and candidate_score > baseline_score)

        if accepted:
            staged_doc = sc.load(staged_path / "craft.toml", "craft")
            trade_record: dict[str, Any] = {
                "accepted": True,
                "donor": donor,
                "recipient": recipient,
                "craft_name": staged_doc["name"],
                "craft_version": staged_doc["version"],
                "craft_hash": sc.content_hash(staged_doc),
                "spine_hash": self.swarm.spine_hash,
                "baseline_score": baseline_score,
                "candidate_score": candidate_score,
                "score_delta": candidate_score - baseline_score,
                "staged_path": staged_path,
            }
            self.ledger.append(trade_record)
            return {
                "accepted": True,
                "donor": donor,
                "recipient": recipient,
                "baseline_score": baseline_score,
                "candidate_score": candidate_score,
                "staged_path": staged_path,
            }

        recipient_bundle.discard_staged(staged_path)
        return {
            "accepted": False,
            "donor": donor,
            "recipient": recipient,
            "baseline_score": baseline_score,
            "candidate_score": candidate_score,
            "staged_path": None,
        }
