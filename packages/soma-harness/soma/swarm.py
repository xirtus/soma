# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 10: Multi-Organism Sovereign Swarm.

Coordinates multiple distinct specialist ``.soma`` bundles (e.g. ``abi.soma``,
``protocol.soma``, ``kernel.soma``) that share a single deduplicated BLAKE3
``spine.hash`` (zero-copy base-model weights in unified memory).

Key primitives:
- :class:`BlackboardGraph`: shared :class:`RelationalGraph` tracking coupled
  cross-domain entities, dependency edges, tension energy, and verified outputs.
- :class:`SpecialistMember`: a registered specialist organism with its domains,
  :class:`Soma` orchestrator, routing ``trigger_vec``, and optional ``solver_fn``.
- :class:`SovereignSwarm`: enforces Spine deduplication on registration, routes
  subtasks by domain affinity + ``embed_prompt`` cosine similarity, executes
  multi-round collaborative resolution over the shared blackboard, and supports
  cryptographically verified ``cross_pollinate`` staging between specialists.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import soma_contract as sc

from .bundle import Bundle, BundleError
from .crafts import MountedCraft, load_trigger_vec
from .orchestrator import Soma
from .plasticity import NODE_KINDS, RelationalGraph

try:
    from egm.organs_ecology import embed_prompt as _egm_embed_prompt
except ImportError:  # pragma: no cover - fallback when egm package is not on PYTHONPATH
    _egm_embed_prompt = None

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")


class SpineMismatchError(BundleError, ValueError):
    """Raised when a bundle or craft does not match the swarm's shared BLAKE3 spine hash."""


def embed_prompt(text: str, dim: int = 32) -> list[float]:
    """Embed a prompt into a normalized vector of length ``dim``.

    Delegates to :func:`egm.organs_ecology.embed_prompt` when available, with a
    deterministic SHA-256 feature-hashing fallback.
    """
    if _egm_embed_prompt is not None:
        return _egm_embed_prompt(text, dim=dim)

    dim = int(dim)
    if dim < 4:
        raise ValueError(f"dim must be >= 4, got {dim}")
    tokens = _WORD_RE.findall(text.lower())
    vec = [0.0] * dim
    if not tokens:
        return vec
    for tok in tokens:
        digest = hashlib.sha256(f"swarm:{tok}".encode("utf-8")).digest()
        val = int.from_bytes(digest[:8], "little")
        idx = val % dim
        sign = 1.0 if ((val >> 8) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 0.0:
        vec = [x / norm for x in vec]
    return vec


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (na * nb)


class BlackboardGraph(RelationalGraph):
    """Shared relational blackboard for coupled multi-domain swarm problem solving."""

    def total_tension(self) -> float:
        """Sum of unresolved tension energy across all nodes on the blackboard."""
        return float(sum(float(n["energy"]) for n in self.nodes.values()))

    def post_output(
        self,
        node_id: str,
        specialist: str,
        output: dict[str, Any],
        *,
        verified: bool = True,
        dampen: float = 0.5,
    ) -> dict[str, Any]:
        """Attach a specialist's output to ``node_id`` and resolve tension when verified."""
        if node_id not in self.nodes:
            self.upsert_node(node_id, "entity", energy=0.0 if verified else 1.0)
        node = self.nodes[node_id]
        node["attrs"]["specialist"] = specialist
        node["attrs"]["output"] = dict(output)
        node["attrs"]["verified"] = bool(verified)
        if verified:
            self.resolve_node(node_id, dampen=dampen)
        return node

    def is_resolved(self, node_id: str) -> bool:
        node = self.nodes.get(node_id)
        if node is None:
            return False
        return float(node["energy"]) == 0.0 and bool(node["attrs"].get("verified", False))

    def get_output(self, node_id: str) -> dict[str, Any] | None:
        node = self.nodes.get(node_id)
        if node is None:
            return None
        out = node["attrs"].get("output")
        return dict(out) if isinstance(out, dict) else None


SolverFn = Callable[["SpecialistMember", dict[str, Any], dict[str, Any]], dict[str, Any]]


@dataclass
class SpecialistMember:
    """A specialist ``.soma`` organism registered in a :class:`SovereignSwarm`."""

    name: str
    domains: list[str]
    soma: Soma
    trigger_vec: list[float]
    solver_fn: SolverFn | None = None


class SovereignSwarm:
    """Coordinates multiple sovereign ``.soma`` specialists sharing one BLAKE3 Spine."""

    def __init__(
        self,
        spine_hash: str | None = None,
        *,
        dim: int = 32,
        blackboard: BlackboardGraph | None = None,
    ) -> None:
        self.spine_hash: str | None = spine_hash
        self.dim: int = int(dim)
        self.members: dict[str, SpecialistMember] = {}
        self.blackboard: BlackboardGraph = blackboard if blackboard is not None else BlackboardGraph()

    # ------------------------------------------------------------ registration

    def register(
        self,
        name: str,
        bundle: Bundle | Soma | str | Path,
        domains: Sequence[str],
        *,
        trigger_vec: Sequence[float] | None = None,
        solver_fn: SolverFn | None = None,
        models: Any = None,
    ) -> SpecialistMember:
        """Register a specialist bundle after strictly verifying its BLAKE3 ``spine.hash``."""
        if not name or not name.strip():
            raise ValueError("specialist name must be non-empty")
        if isinstance(bundle, Soma):
            soma_obj = bundle
            b = bundle.bundle
        else:
            b = bundle if isinstance(bundle, Bundle) else Bundle(bundle)
            soma_obj = Soma(b, models=models)

        active = b.active()
        actual_hash = active["spine"]["hash"]
        if self.spine_hash is None:
            self.spine_hash = actual_hash
        elif actual_hash != self.spine_hash:
            raise SpineMismatchError(
                f"specialist {name!r} has spine hash {actual_hash}, "
                f"expected shared swarm spine hash {self.spine_hash}"
            )

        norm_domains = [d.strip().lower() for d in domains if d and d.strip()]
        vec = self._resolve_trigger_vec(name, norm_domains, soma_obj, trigger_vec)
        member = SpecialistMember(
            name=name,
            domains=norm_domains,
            soma=soma_obj,
            trigger_vec=vec,
            solver_fn=solver_fn,
        )
        self.members[name] = member
        return member

    def _resolve_trigger_vec(
        self,
        name: str,
        domains: list[str],
        soma_obj: Soma,
        explicit_vec: Sequence[float] | None,
    ) -> list[float]:
        if explicit_vec is not None:
            return [float(x) for x in explicit_vec]

        organ_vecs: list[list[float]] = []
        for organ in soma_obj.mounted_organs():
            tvec = load_trigger_vec(organ)
            if tvec is not None and len(tvec) == self.dim:
                organ_vecs.append(tvec)
        if organ_vecs:
            avg = [
                sum(v[i] for v in organ_vecs) / len(organ_vecs)
                for i in range(self.dim)
            ]
            norm = math.sqrt(sum(x * x for x in avg))
            return [x / norm for x in avg] if norm > 0.0 else avg

        return embed_prompt(" ".join([name, *domains]), dim=self.dim)

    # ------------------------------------------------------------ routing

    def route_subtask(
        self,
        prompt: str,
        domains: Sequence[str] = (),
    ) -> SpecialistMember:
        """Route a subtask using domain affinity + ``embed_prompt`` cosine similarity."""
        if not self.members:
            raise ValueError("no specialists registered in swarm")

        prompt_vec = embed_prompt(prompt, dim=self.dim)
        req_domains = {d.strip().lower() for d in domains if d and d.strip()}
        prompt_words = {w.lower() for w in _WORD_RE.findall(prompt)}

        best_member: SpecialistMember | None = None
        best_key: tuple[float, str] | None = None

        for member in self.members.values():
            member_doms = set(member.domains)
            score = 0.0

            # Explicit requested domain affinity
            if req_domains:
                overlap = req_domains & member_doms
                score += 2.0 * len(overlap)
                if member.name.lower() in req_domains:
                    score += 2.0

            # Implicit domain keyword affinity in prompt
            for d in member_doms:
                if d in prompt_words:
                    score += 0.5

            # Semantic cosine similarity against specialist trigger_vec
            cos = _cosine_similarity(prompt_vec, member.trigger_vec)
            score += 2.0 * cos

            # Higher score wins; deterministic alphabetical tie-breaker
            key = (-score, member.name)
            if best_key is None or key < best_key:
                best_key = key
                best_member = member

        assert best_member is not None
        return best_member

    # ------------------------------------------------------------ collaboration

    def solve_collaborative(
        self,
        subtasks: list[dict[str, Any]],
        *,
        max_rounds: int = 3,
    ) -> dict[str, Any]:
        """Solve a coupled multi-domain problem collaboratively over the shared blackboard.

        Each subtask dict specifies ``{id, domain, prompt, node_id, depends_on}``.
        """
        if not self.members:
            raise ValueError("no specialists registered in swarm")

        max_rounds = max(1, int(max_rounds))

        # Index subtask <-> node_id mappings
        id_to_node: dict[str, str] = {}
        node_to_id: dict[str, str] = {}
        normalized: list[dict[str, Any]] = []

        for st in subtasks:
            sid = str(st["id"])
            nid = str(st.get("node_id") or sid)
            raw_dom = st.get("domain", ())
            if isinstance(raw_dom, str):
                doms = [raw_dom] if raw_dom.strip() else []
            else:
                doms = [str(d) for d in raw_dom if str(d).strip()]
            deps = [str(d) for d in (st.get("depends_on") or ())]
            kind = str(st.get("kind") or "entity")
            if kind not in NODE_KINDS:
                kind = "entity"
            energy = float(st.get("energy", 1.0))

            id_to_node[sid] = nid
            node_to_id[nid] = sid
            normalized.append(
                {
                    **st,
                    "id": sid,
                    "node_id": nid,
                    "domains": doms,
                    "depends_on": deps,
                    "kind": kind,
                    "energy": energy,
                }
            )

        # 1. Populate shared BlackboardGraph with high-tension nodes & dependency edges
        for st in normalized:
            self.blackboard.upsert_node(
                st["node_id"],
                st["kind"],
                label=str(st.get("label") or st["id"]),
                energy=st["energy"],
                attrs={
                    "subtask_id": st["id"],
                    "domains": st["domains"],
                    "verified": False,
                },
            )

        for st in normalized:
            for dep in st["depends_on"]:
                dep_node = id_to_node.get(dep, dep)
                self.blackboard.add_edge(st["node_id"], dep_node, "depends_on", weight=1.0)

        self.blackboard.propagate_tension(steps=3, damping=0.5)
        initial_tension = self.blackboard.total_tension()

        solved_ids: set[str] = set()
        outputs: dict[str, dict[str, Any]] = {}
        contributions: dict[str, list[str]] = {}
        rounds_used = 0

        def _dep_satisfied(dep: str) -> bool:
            if dep in solved_ids:
                return True
            mapped_sid = node_to_id.get(dep)
            if mapped_sid is not None and mapped_sid in solved_ids:
                return True
            dep_node = id_to_node.get(dep, dep)
            return self.blackboard.is_resolved(dep_node)

        # 2. Collaborative resolution waves
        for round_idx in range(1, max_rounds + 1):
            pending = [st for st in normalized if st["id"] not in solved_ids]
            if not pending:
                break

            ready = [
                st for st in pending
                if all(_dep_satisfied(dep) for dep in st["depends_on"])
            ]
            if not ready:
                break

            rounds_used += 1
            for st in ready:
                member = self.route_subtask(st["prompt"], domains=st["domains"])
                member.soma.reload()

                handbook_facts = member.soma._handbook_facts(st["prompt"])
                mounted_organs = member.soma.mounted_organs()
                prompt_vec = embed_prompt(st["prompt"], dim=self.dim)
                routed_crafts = member.soma.router.select(
                    st["prompt"],
                    st["domains"],
                    prompt_vec=prompt_vec,
                )

                dep_outputs: dict[str, dict[str, Any]] = {}
                for dep in st["depends_on"]:
                    dep_sid = dep if dep in outputs else node_to_id.get(dep)
                    if dep_sid is not None and dep_sid in outputs:
                        dep_outputs[dep] = outputs[dep_sid]
                    else:
                        dep_node = id_to_node.get(dep, dep)
                        bb_out = self.blackboard.get_output(dep_node)
                        if bb_out is not None:
                            dep_outputs[dep] = bb_out

                context = {
                    "round": round_idx,
                    "handbook_facts": handbook_facts,
                    "mounted_organs": mounted_organs,
                    "routed_crafts": routed_crafts,
                    "dependency_outputs": dep_outputs,
                    "blackboard_context": self.blackboard.format_context(),
                    "blackboard": self.blackboard,
                }

                if member.solver_fn is not None:
                    result = dict(member.solver_fn(member, st, context))
                else:
                    result = self._default_solve(member, st, context)

                result.setdefault("specialist", member.name)
                result.setdefault("node_id", st["node_id"])
                result.setdefault("round", round_idx)
                result.setdefault("organs", [o.name for o in mounted_organs])
                result.setdefault("handbook_facts", handbook_facts)
                verified = bool(result.get("verified", True))
                result["verified"] = verified

                outputs[st["id"]] = result
                self.blackboard.post_output(
                    st["node_id"],
                    member.name,
                    result,
                    verified=verified,
                    dampen=0.5,
                )
                if verified:
                    solved_ids.add(st["id"])
                    contributions.setdefault(member.name, []).append(st["id"])

        final_tension = self.blackboard.total_tension()
        solved_all = len(solved_ids) == len(normalized) and final_tension == 0.0
        return {
            "solved_all": solved_all,
            "rounds_used": rounds_used,
            "initial_tension": initial_tension,
            "final_tension": final_tension,
            "contributions": contributions,
            "outputs": outputs,
        }

    def _default_solve(
        self,
        member: SpecialistMember,
        subtask: dict[str, Any],
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """Fallback specialist solver using Soma's model router (if configured) or organs + handbooks."""
        mounted_organs: list[MountedCraft] = context["mounted_organs"]
        handbook_facts: list[str] = context["handbook_facts"]
        dep_outputs: dict[str, dict[str, Any]] = context["dependency_outputs"]

        prompt = str(subtask["prompt"])
        if dep_outputs:
            dep_summary = "; ".join(
                f"{k}={v.get('summary', v.get('text', 'ok'))}"
                for k, v in dep_outputs.items()
            )
            enriched_prompt = f"{prompt}\n[Upstream verified outputs: {dep_summary}]"
        else:
            enriched_prompt = prompt

        if member.soma.models.candidates("chat"):
            reply = member.soma.respond(enriched_prompt, domains=subtask["domains"])
            return {
                "verified": True,
                "text": reply.text,
                "turn_id": reply.turn_id,
                "specialist": member.name,
                "organs": [o.name for o in mounted_organs],
                "handbook_facts": handbook_facts,
            }

        return {
            "verified": bool(mounted_organs or handbook_facts),
            "summary": (
                f"{member.name} resolved {subtask['id']} via "
                f"organs={[o.name for o in mounted_organs]} facts={len(handbook_facts)}"
            ),
            "specialist": member.name,
            "organs": [o.name for o in mounted_organs],
            "handbook_facts": handbook_facts,
        }

    # ------------------------------------------------------------ cross-pollination

    def cross_pollinate(
        self,
        donor_name: str,
        recipient_name: str,
        craft_dir: Path | str,
    ) -> Path:
        """Verify a donor's ``.craft`` against the shared ``spine_hash`` and stage it into the recipient.

        Preserves local-gate sovereignty: the craft is placed into ``<recipient>/staging/``
        and the recipient's live active epoch is untouched until its own local gate promotes it.
        """
        if donor_name not in self.members:
            raise KeyError(f"unknown donor specialist: {donor_name!r}")
        if recipient_name not in self.members:
            raise KeyError(f"unknown recipient specialist: {recipient_name!r}")
        if donor_name == recipient_name:
            raise ValueError("donor and recipient must be distinct specialists")

        donor = self.members[donor_name]
        recipient = self.members[recipient_name]

        donor_hash = donor.soma.bundle.active()["spine"]["hash"]
        recipient_hash = recipient.soma.bundle.active()["spine"]["hash"]
        if donor_hash != self.spine_hash or recipient_hash != self.spine_hash:
            raise SpineMismatchError(
                f"spine hash mismatch during cross-pollination "
                f"(swarm={self.spine_hash}, donor={donor_hash}, recipient={recipient_hash})"
            )

        src = Path(craft_dir)
        # Strictly verify donor's craft against the shared BLAKE3 spine hash
        doc = sc.verify_craft_dir(src, base_hash=self.spine_hash)

        # Stage safely into recipient's staging/ without modifying its active epoch
        staged_doc, staged_path = recipient.soma.bundle.stage_craft(src)
        recipient.soma.log.append(
            "note",
            {
                "event": "cross_pollinate",
                "donor": donor_name,
                "craft": staged_doc["name"],
                "version": staged_doc["version"],
                "hash": sc.content_hash(doc),
                "staged": str(staged_path),
            },
            epoch=recipient.soma.epoch["epoch"],
        )
        return staged_path
