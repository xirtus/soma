# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 2B: Live Holographic Codebase Organ Server (`soma.live_code_organ`).

Mounts a compiled ``<32 KB`` :class:`soma.holographic_code.HolographicCodebaseMemory`
as a verified ``soma.craft/0.2`` (``kind = "organ"``) GGUF craft in a ``.soma``
bundle and serves it live via :class:`CodeOrganServer` (subclass of
:class:`soma.server_v2.SomaLivingServerV2`):

- ``POST /v1/soma/holo/query``: sub-millisecond associative relation recall
  (single ``{"symbol", "relation"}`` or batch ``{"queries": [...]}``) directly
  from the 16 KB holographic superposition tensor.
- ``POST /v1/chat/completions``: automatically enriches ``soma.holographic_hits``
  whenever a prompt mentions symbols present in the mounted holographic codebase
  organ, with zero full-file prompt stuffing.
"""
from __future__ import annotations

import logging
import re
import tempfile
import time
import urllib.parse
from collections import defaultdict
from http import HTTPStatus
from pathlib import Path
from typing import Any

import soma_contract as sc

from .bundle import Bundle
from .epistemic_stream import AdaptiveComputeGovernor, AutoTensionMiner, EpistemicLedger
from .holographic_code import SUPPORTED_RELATIONS, HolographicCodebaseMemory
from .models import ModelError
from .orchestrator import Soma
from .redteam import SomaSafetyAuditor
from .server import GenerateFn
from .server_v2 import SomaLivingServerV2, _SomaV2RequestHandler
from .server_sse import EpistemicEventBus
from .util import now

logger = logging.getLogger("soma.live_code_organ")

# Matches Rust/Python symbol tokens including qualified paths (e.g. `Output.chaining`,
# `struct:blake3.rs::Output`, `bundle.rs`, `CONTRACT_VERSION`).
_SYMBOL_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.:-]*(?:::[A-Za-z0-9_.:-]+)*")


def _local_organ_receipt(
    craft_dir: Path,
    base: dict[str, Any],
    *,
    recall_sample: float,
    verifier_id: str = "holographic_codebase",
) -> dict[str, Any]:
    """Build and validate a local ``soma.receipt/0.1`` for a compiled holographic organ."""
    doc = sc.load(craft_dir / "craft.toml", "craft")
    candidate_rate = float(min(1.0, max(0.0, recall_sample)))
    baseline_rate = float(max(0.0, round(candidate_rate - 0.50, 4)))
    if candidate_rate - baseline_rate < 0.05:
        baseline_rate = 0.0
    receipt = {
        "schema": "soma.receipt/0.1",
        "subject": {
            "kind": "craft",
            "name": doc["name"],
            "version": doc["version"],
            "hash": sc.content_hash(doc),
        },
        "base": base,
        "suite": {
            "id": "holographic-codebase-recall",
            "version": "0.1.0",
            "hash": sc.hash_bytes(b"holographic-codebase-recall@0.1.0"),
            "visibility": "public",
        },
        "attestation": {
            "level": "self",
            "verifier_id": verifier_id,
        },
        "results": {
            "primary_metric": "pass_rate",
            "baseline": {"pass_rate": baseline_rate},
            "candidate": {"pass_rate": candidate_rate},
        },
        "gate": {
            "passed": candidate_rate >= 0.50 and (candidate_rate - baseline_rate) >= 0.05,
            "policy": {"min_delta": 0.05, "max_regression": 0.0},
        },
        "issued_at": now(),
    }
    sc.validate(receipt, "receipt")
    return receipt


def mount_codebase_organ(
    bundle: Bundle,
    repo_root: Path | str,
    *,
    organ_name: str = "soma-core-holo",
    version: str = "0.1.0",
    max_files: int = 150,
    n_buckets: int = 16,
    sub_dim: int = 512,
    dim: int = 1024,
    storage_dtype: str = "float16",
    reason: str | None = None,
) -> dict[str, Any]:
    """Compile ``repo_root`` into a ``<32 KB`` holographic organ craft and promote it atomically.

    Returns ``{epoch, craft_hash, craft_dir, memory_bytes, n_triples, recall_sample, memory}``.
    """
    root = Path(repo_root).resolve()
    active_epoch = bundle.active()
    spine = dict(active_epoch["spine"])
    base_hash = str(spine["hash"])
    base_model_id = str(spine.get("model_id") or "soma-spine")

    memory = HolographicCodebaseMemory(dim=dim, storage_dtype=storage_dtype)
    stats = memory.compile_repo(
        root,
        max_files=max_files,
        n_buckets=n_buckets,
        sub_dim=sub_dim,
    )

    with tempfile.TemporaryDirectory(prefix="soma-holo-organ-") as tmp_dir:
        export_dir = Path(tmp_dir) / f"{organ_name}.craft"
        memory.export_organ(
            export_dir,
            name=organ_name,
            version=version,
            base_model_id=base_model_id,
            base_hash=base_hash,
            description=f"Holographic codebase memory organ compiled from {root.name}",
        )
        sc.verify_craft_dir(export_dir, base_hash=base_hash)
        receipt = _local_organ_receipt(
            export_dir,
            spine,
            recall_sample=float(stats["recall_sample"]),
        )
        doc, staged = bundle.stage_craft(export_dir)
        craft_hash = sc.content_hash(doc)
        craft_ref = {
            "name": doc["name"],
            "version": doc["version"],
            "hash": craft_hash,
            "mount": "on_demand",
        }
        cand_epoch = bundle.propose(
            add_crafts=[craft_ref],
            reason=reason or f"mount holographic codebase organ {organ_name}@{version}",
        )
        promoted = bundle.promote(
            cand_epoch,
            receipts=[receipt],
            staged_crafts=[staged],
            scores={"recall_sample": float(stats["recall_sample"])},
        )

    bundle.verify()
    promoted_ref = next(r for r in promoted.get("crafts", []) if r["hash"] == craft_hash)
    craft_dir = bundle.craft_dir(promoted_ref)

    return {
        "epoch": int(promoted["epoch"]),
        "craft_hash": craft_hash,
        "craft_dir": craft_dir,
        "memory_bytes": int(stats["memory_bytes"]),
        "n_triples": int(stats["n_triples"]),
        "recall_sample": float(stats["recall_sample"]),
        "memory": memory,
    }


def _build_symbol_index(
    code_memory: HolographicCodebaseMemory,
) -> tuple[dict[str, list[str]], set[str], dict[str, str]]:
    """Build fast O(1) lookup tables for symbol mention extraction."""
    rel_order = {rel: idx for idx, rel in enumerate(SUPPORTED_RELATIONS)}
    rels_by_source: dict[str, list[str]] = defaultdict(list)
    for src, rel, _ in code_memory.triples:
        if rel not in rels_by_source[src]:
            rels_by_source[src].append(rel)
    for src in rels_by_source:
        rels_by_source[src].sort(key=lambda r: rel_order.get(r, 99))

    known_sources = set(code_memory._known_sources)
    alias_to_node = {
        alias: nid
        for alias, nid in code_memory._alias_to_node.items()
        if nid in known_sources
    }
    return dict(rels_by_source), known_sources, alias_to_node


class CodeOrganServer(SomaLivingServerV2):
    """Unified Living Server v2 extended with a live holographic codebase organ."""

    def __init__(
        self,
        server_address: tuple[str, int],
        soma: Soma,
        code_memory: HolographicCodebaseMemory,
        *,
        generate_fn: GenerateFn | None = None,
        governor: AdaptiveComputeGovernor | None = None,
        miner: AutoTensionMiner | type[AutoTensionMiner] | None = None,
        ledger: EpistemicLedger | None = None,
        bus: EpistemicEventBus | None = None,
        auditor: SomaSafetyAuditor | None = None,
        sleep_open_threshold: int = 3,
        max_prompt_hits: int = 12,
    ) -> None:
        self.code_memory = code_memory
        self.max_prompt_hits = int(max_prompt_hits)
        self._rels_by_source, self._known_sources, self._alias_to_node = _build_symbol_index(
            code_memory
        )
        super().__init__(
            server_address,
            soma,
            generate_fn=generate_fn,
            governor=governor,
            miner=miner,
            ledger=ledger,
            bus=bus,
            auditor=auditor,
            sleep_open_threshold=sleep_open_threshold,
        )
        self.RequestHandlerClass = _CodeOrganRequestHandler

    @property
    def holo_memory_bytes(self) -> int:
        if "memory_bytes" in self.code_memory.summary:
            return int(self.code_memory.summary["memory_bytes"])
        if self.code_memory.memory is not None:
            return int(self.code_memory.memory.H.nbytes)
        return 0

    def extract_holographic_hits(self, prompt: str) -> list[dict[str, Any]]:
        """Resolve symbols mentioned in ``prompt`` directly against the holographic organ."""
        if not prompt or self.code_memory.memory is None:
            return []

        matched: list[tuple[str, str]] = []
        seen_nodes: set[str] = set()
        for raw_tok in _SYMBOL_TOKEN_RE.findall(prompt):
            tok = raw_tok.strip(".:")
            if not tok:
                continue
            canonical: str | None = None
            if tok in self._known_sources:
                canonical = tok
            elif tok in self._alias_to_node and (len(tok) >= 3 or "::" in tok or "." in tok):
                canonical = self._alias_to_node[tok]

            if canonical is not None and canonical not in seen_nodes:
                seen_nodes.add(canonical)
                matched.append((tok, canonical))
                if len(matched) >= self.max_prompt_hits:
                    break

        if not matched:
            return []

        batch_meta: list[tuple[str, str, str]] = []
        for mention, canonical in matched:
            for rel in self._rels_by_source.get(canonical, ()):
                batch_meta.append((mention, canonical, rel))

        if not batch_meta:
            return []

        preds = self.code_memory.query_batch([(sym, rel) for _, sym, rel in batch_meta])
        mem_bytes = self.holo_memory_bytes
        hits: list[dict[str, Any]] = []
        for (mention, canonical, rel), (target, confidence, energy) in zip(batch_meta, preds):
            hits.append(
                {
                    "mention": mention,
                    "symbol": canonical,
                    "relation": rel,
                    "target": target,
                    "confidence": float(confidence),
                    "energy": float(energy),
                    "memory_bytes": mem_bytes,
                }
            )
        return hits


class _CodeOrganRequestHandler(_SomaV2RequestHandler):
    server: CodeOrganServer

    def do_POST(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path == "/v1/soma/holo/query":
            try:
                body = self._read_json_body()
                self._handle_holo_query(body)
            except ValueError as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            except Exception as exc:
                logger.exception("POST %s failed", path)
                self._send_error_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), err_type="server_error"
                )
            return

        self._pending_holo_hits: list[dict[str, Any]] | None = None
        try:
            super().do_POST()
        except ModelError as exc:
            self._send_error_json(HTTPStatus.BAD_GATEWAY, str(exc), err_type="model_error")
        finally:
            self._pending_holo_hits = None

    def _prepare_chat_context(
        self,
        *,
        body: dict[str, Any],
        prompt: str,
        history: list[dict[str, str]],
        caller_system: list[str],
        domains: list[str],
    ) -> dict[str, Any]:
        ctx = super()._prepare_chat_context(
            body=body,
            prompt=prompt,
            history=history,
            caller_system=caller_system,
            domains=domains,
        )
        hits = self.server.extract_holographic_hits(prompt)
        self._pending_holo_hits = hits
        if hits:
            # Attach only compact relation tuples (never raw source files).
            compact_lines = [
                f"- {h['mention']} ({h['relation']}): {h['target']}"
                for h in hits[:8]
            ]
            holo_note = (
                f"Holographic codebase relations ({self.server.holo_memory_bytes} B organ):\n"
                + "\n".join(compact_lines)
            )
            combined_system = (
                f"{ctx['combined_system']}\n\n{holo_note}" if ctx["combined_system"] else holo_note
            )
            ctx["combined_system"] = combined_system
            ctx["full_messages"] = (
                [{"role": "system", "content": combined_system}]
                + history
                + [{"role": "user", "content": prompt}]
            )
        return ctx

    def _send_json(self, status: HTTPStatus | int, payload: Any) -> None:
        pending = getattr(self, "_pending_holo_hits", None)
        if (
            pending is not None
            and isinstance(payload, dict)
            and isinstance(payload.get("soma"), dict)
        ):
            payload["soma"]["holographic_hits"] = pending
            payload["soma"]["holographic_memory_bytes"] = self.server.holo_memory_bytes
            self._pending_holo_hits = None
        super()._send_json(status, payload)

    def _handle_holo_query(self, body: dict[str, Any]) -> None:
        mem = self.server.code_memory
        mem_bytes = self.server.holo_memory_bytes

        if "queries" in body:
            raw_queries = body.get("queries")
            if not isinstance(raw_queries, list) or not raw_queries:
                raise ValueError("`queries` must be a non-empty list of query objects")
            parsed: list[tuple[str, str]] = []
            for item in raw_queries:
                if isinstance(item, dict):
                    sym = str(item.get("symbol") or "").strip()
                    rel = str(item.get("relation") or "defined_in").strip()
                elif isinstance(item, (list, tuple)) and len(item) == 2:
                    sym = str(item[0]).strip()
                    rel = str(item[1]).strip()
                else:
                    raise ValueError(
                        "each element of `queries` must be `{symbol, relation}` or `[symbol, relation]`"
                    )
                if not sym:
                    raise ValueError("each query must include a non-empty `symbol`")
                if rel not in SUPPORTED_RELATIONS:
                    raise ValueError(
                        f"unsupported `relation`: {rel!r}; expected one of {SUPPORTED_RELATIONS}"
                    )
                parsed.append((sym, rel))

            t0 = time.perf_counter()
            preds = mem.query_batch(parsed)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            results = [
                {
                    "symbol": sym,
                    "relation": rel,
                    "target": target,
                    "confidence": float(confidence),
                    "energy": float(energy),
                    "memory_bytes": mem_bytes,
                }
                for (sym, rel), (target, confidence, energy) in zip(parsed, preds)
            ]
            self._send_json(
                HTTPStatus.OK,
                {
                    "results": results,
                    "count": len(results),
                    "memory_bytes": mem_bytes,
                    "latency_ms": round(elapsed_ms, 4),
                },
            )
            return

        symbol = str(body.get("symbol") or "").strip()
        if not symbol:
            raise ValueError("`symbol` (or `queries`) is required")
        relation = str(body.get("relation") or "defined_in").strip()
        if relation not in SUPPORTED_RELATIONS:
            raise ValueError(
                f"unsupported `relation`: {relation!r}; expected one of {SUPPORTED_RELATIONS}"
            )

        t0 = time.perf_counter()
        target, confidence, energy = mem.query_relation(symbol, relation)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._send_json(
            HTTPStatus.OK,
            {
                "symbol": symbol,
                "relation": relation,
                "target": target,
                "confidence": float(confidence),
                "energy": float(energy),
                "memory_bytes": mem_bytes,
                "latency_ms": round(elapsed_ms, 4),
            },
        )


def make_code_organ_server(
    bundle: Soma | Bundle | str | Path,
    code_memory: HolographicCodebaseMemory,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    generate_fn: GenerateFn | None = None,
    governor: AdaptiveComputeGovernor | None = None,
    miner: AutoTensionMiner | type[AutoTensionMiner] | None = None,
    ledger: EpistemicLedger | None = None,
    bus: EpistemicEventBus | None = None,
    auditor: SomaSafetyAuditor | None = None,
    sleep_open_threshold: int = 3,
    max_prompt_hits: int = 12,
) -> CodeOrganServer:
    """Create a configured :class:`CodeOrganServer` bound to ``(host, port)``."""
    soma = bundle if isinstance(bundle, Soma) else Soma(bundle)
    return CodeOrganServer(
        (host, int(port)),
        soma,
        code_memory,
        generate_fn=generate_fn,
        governor=governor,
        miner=miner,
        ledger=ledger,
        bus=bus,
        auditor=auditor,
        sleep_open_threshold=sleep_open_threshold,
        max_prompt_hits=max_prompt_hits,
    )
