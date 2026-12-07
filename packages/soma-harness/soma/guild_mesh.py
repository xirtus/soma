# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 2C: Live Multi-Node Guild & Speculative Market Mesh.

Provides two composable primitives for live federated craft exchange over HTTP:

- :class:`LocalSignedHub`:
  A lightweight, real Ed25519-signed HTTP craft hub server backed by
  :class:`http.server.ThreadingHTTPServer`. Serves ``/v0/hub.json``,
  ``/v0/index.json``, ``/v0/revoked.json``, and verified craft payloads under
  ``/v0/crafts/<hex>/craft/...`` (and ``/v0/crafts/<name>@<ver>.craft/...``)
  using ``soma_contract`` canonical JSON + Ed25519 signatures.

- :class:`SovereignGuildMesh`:
  Connects a :class:`LocalSignedHub`, a :class:`~soma.swarm.SovereignSwarm`
  (multiple sovereign ``.soma`` peers sharing one deduplicated BLAKE3 Spine),
  a :class:`~soma.guild.GuildClient`, and a
  :class:`~soma.bridge_market.SpeculativeCraftMarket`. Supports end-to-end
  publish -> HTTP pull (with Ed25519 + BLAKE3 + revocation verification) ->
  speculative local verifier gate -> atomic epoch promotion or clean discard,
  as well as live hub revocation and mesh-wide revocation auditing.
"""
from __future__ import annotations

import functools
import json
import os
import shutil
import threading
from collections.abc import Sequence
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import soma_contract as sc

from .bridge_market import LocalEvalFn, SpeculativeCraftMarket
from .guild import CHANNELS, GuildClient, GuildError
from .swarm import SovereignSwarm, SpineMismatchError


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _generate_ed25519_keypair() -> tuple[str, str]:
    """Generate an Ed25519 keypair returning ``(private_key_hex, 'ed25519:<public_key_hex>')``."""
    priv = Ed25519PrivateKey.generate()
    priv_hex = priv.private_bytes(
        serialization.Encoding.Raw,
        serialization.PrivateFormat.Raw,
        serialization.NoEncryption(),
    ).hex()
    pub_hex = priv.public_key().public_bytes(
        serialization.Encoding.Raw,
        serialization.PublicFormat.Raw,
    ).hex()
    return priv_hex, f"ed25519:{pub_hex}"


def _atomic_write_json(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class _QuietStaticHandler(SimpleHTTPRequestHandler):
    """Static HTTP handler that silences per-request stderr noise."""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class LocalSignedHub:
    """Lightweight Ed25519-signed HTTP craft hub serving ``/v0/`` endpoints.

    Serves:
    - ``/v0/hub.json``
    - ``/v0/index.json`` (Ed25519-signed ``soma.hub_index/0.2-draft``)
    - ``/v0/revoked.json`` (Ed25519-signed ``soma.hub_revocations/0.2-draft``)
    - ``/v0/crafts/<blake3_hex>/craft/...`` (wire path expected by :class:`GuildClient`)
    - ``/v0/crafts/<name>@<version>.craft/...`` (human-readable mirror)
    """

    def __init__(
        self,
        root: Path | str,
        *,
        hub_id: str = "soma-local-signed-hub",
        host: str = "127.0.0.1",
        port: int = 0,
        auto_start: bool = True,
    ) -> None:
        self.root: Path = Path(root)
        self.public_dir: Path = self.root / "public"
        self.v0_dir: Path = self.public_dir / "v0"
        self.v0_dir.mkdir(parents=True, exist_ok=True)

        self.hub_id: str = hub_id
        self.host: str = host
        self._requested_port: int = int(port)
        self._priv_hex, self.pub_key = _generate_ed25519_keypair()
        self._lock = threading.Lock()

        self.entries: list[dict[str, Any]] = []
        self.revoked: list[dict[str, Any]] = []

        _atomic_write_json(
            self.v0_dir / "hub.json",
            {
                "hub": self.hub_id,
                "public_key": self.pub_key,
                "contract": "0.2",
            },
        )
        self._write_index_locked()
        self._write_revoked_locked()

        self._server: _ReusableThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = self._requested_port
        self.url: str = ""

        if auto_start:
            self.start()

    @property
    def public_key(self) -> str:
        """Pinned Ed25519 public key in ``ed25519:<hex>`` format."""
        return self.pub_key

    def start(self) -> str:
        """Start the background ``ThreadingHTTPServer`` and return its base URL."""
        if self._server is not None:
            return self.url
        handler = functools.partial(_QuietStaticHandler, directory=str(self.public_dir))
        self._server = _ReusableThreadingHTTPServer((self.host, self._requested_port), handler)
        self.port = int(self._server.server_port)
        self.url = f"http://{self.host}:{self.port}"
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name=f"soma-hub-{self.port}",
            daemon=True,
        )
        self._thread.start()
        return self.url

    def close(self) -> None:
        """Shut down the HTTP server cleanly."""
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> LocalSignedHub:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _write_index_locked(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": "soma.hub_index/0.2-draft",
            "hub": self.hub_id,
            "issued_at": _utc_now(),
            "crafts": list(self.entries),
        }
        signed = sc.sign(doc, self._priv_hex)
        _atomic_write_json(self.v0_dir / "index.json", signed)
        return signed

    def _write_revoked_locked(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": "soma.hub_revocations/0.2-draft",
            "hub": self.hub_id,
            "issued_at": _utc_now(),
            "revoked": list(self.revoked),
        }
        signed = sc.sign(doc, self._priv_hex)
        _atomic_write_json(self.v0_dir / "revoked.json", signed)
        return signed

    def publish_craft(
        self,
        craft_dir: Path | str,
        *,
        channel: str = "canary",
        receipts: Sequence[dict[str, Any] | Path] = (),
    ) -> str:
        """Verify ``craft_dir`` via ``soma_contract.verify_craft_dir``, copy into
        ``public/v0/crafts/``, and re-sign ``index.json``.

        Returns the verified ``blake3:<hex>`` craft content hash.
        """
        if channel not in CHANNELS:
            raise GuildError(
                f"unknown channel {channel!r} (expected one of {', '.join(CHANNELS)})"
            )

        src = Path(craft_dir)
        doc = sc.verify_craft_dir(src)
        craft_hash = sc.content_hash(doc)
        hex_id = craft_hash[7:]
        folder_name = f"{doc['name']}@{doc['version']}.craft"

        with self._lock:
            canonical_dst = self.v0_dir / "crafts" / hex_id / "craft"
            alias_dst = self.v0_dir / "crafts" / folder_name

            for dst in (canonical_dst, alias_dst):
                if dst.exists():
                    shutil.rmtree(dst)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src, dst)

            receipt_names: list[str] = []
            if receipts:
                for idx, item in enumerate(receipts):
                    if isinstance(item, Path):
                        receipt_doc = json.loads(item.read_text(encoding="utf-8"))
                        rname = item.name
                    else:
                        receipt_doc = dict(item)
                        rname = f"hub-receipt-{idx:02d}.json"

                    if not rname.endswith(".json") or "/" in rname:
                        raise GuildError(f"invalid receipt filename: {rname!r}")

                    if "signature" not in receipt_doc:
                        receipt_doc = sc.sign(receipt_doc, self._priv_hex)

                    for dst in (canonical_dst, alias_dst):
                        rdir = dst / "receipts"
                        rdir.mkdir(parents=True, exist_ok=True)
                        _atomic_write_json(rdir / rname, receipt_doc)

                    receipt_names.append(rname)

            entry: dict[str, Any] = {
                "hash": craft_hash,
                "name": doc["name"],
                "version": doc["version"],
                "kind": doc["kind"],
                "description": doc.get("description", ""),
                "license": doc["license"],
                "base": doc["base"],
                "domains": list(doc.get("router", {}).get("domains", [])),
                "keywords": list(doc.get("router", {}).get("keywords", [])),
                "status": "verified",
                "channel": channel,
                "channel_since": _utc_now(),
                "receipts": receipt_names,
            }
            self.entries = [e for e in self.entries if e.get("hash") != craft_hash]
            self.entries.append(entry)
            self._write_index_locked()

        return craft_hash

    def revoke_craft(self, craft_hash: str, reason: str = "revoked by hub") -> dict[str, Any]:
        """Append ``craft_hash`` to ``revoked.json`` and re-sign with the hub Ed25519 key."""
        if not isinstance(craft_hash, str) or not craft_hash.startswith("blake3:") or len(craft_hash) != 71:
            raise GuildError(f"invalid blake3 craft hash: {craft_hash!r}")

        with self._lock:
            self.revoked = [r for r in self.revoked if r.get("hash") != craft_hash]
            self.revoked.append(
                {
                    "hash": craft_hash,
                    "reason": str(reason),
                    "revoked_at": _utc_now(),
                }
            )
            return self._write_revoked_locked()


class SovereignGuildMesh:
    """Multi-node sovereign craft mesh connecting a signed HTTP hub, a shared-spine
    :class:`SovereignSwarm`, :class:`GuildClient`, and :class:`SpeculativeCraftMarket`.
    """

    def __init__(
        self,
        hub: LocalSignedHub,
        swarm: SovereignSwarm,
        *,
        client: GuildClient | None = None,
        market: SpeculativeCraftMarket | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.hub: LocalSignedHub = hub
        self.swarm: SovereignSwarm = swarm
        self.client: GuildClient = (
            client
            if client is not None
            else GuildClient(hub.url, trusted_keys=[hub.pub_key], timeout=timeout)
        )
        self.market: SpeculativeCraftMarket = (
            market if market is not None else SpeculativeCraftMarket(swarm)
        )
        self.sync_history: list[dict[str, Any]] = []

    def publish_and_sync(
        self,
        donor_name: str,
        craft_dir: Path | str,
        recipient_name: str,
        *,
        local_eval_fn: LocalEvalFn,
        channel: str = "canary",
        receipts: Sequence[dict[str, Any] | Path] = (),
        mount: str = "on_demand",
        promote_on_accept: bool = True,
    ) -> dict[str, Any]:
        """Execute a full federated publish -> HTTP pull -> local-gate sync between two peers.

        1. Donor publishes ``craft_dir`` to the signed HTTP hub.
        2. Recipient pulls the craft over HTTP via :class:`GuildClient` (verifying
           Ed25519 hub key, BLAKE3 content & file hashes, base spine hash, and
           revocation list).
        3. Runs :meth:`SpeculativeCraftMarket.propose_and_evaluate` with the
           recipient's independent ``local_eval_fn``:
           - On verified improvement: promotes into a new epoch on the recipient
             bundle (when ``promote_on_accept=True``) and reloads the recipient's
             :class:`~soma.orchestrator.Soma` runtime.
           - On regression or gate failure: discards all staged files cleanly so
             the recipient's live epoch and ``staging/`` directory remain spotless.
        """
        if donor_name not in self.swarm.members:
            raise KeyError(f"unknown donor peer: {donor_name!r}")
        if recipient_name not in self.swarm.members:
            raise KeyError(f"unknown recipient peer: {recipient_name!r}")
        if donor_name == recipient_name:
            raise ValueError("donor_name and recipient_name must be distinct")

        donor_member = self.swarm.members[donor_name]
        recipient_member = self.swarm.members[recipient_name]
        donor_bundle = donor_member.soma.bundle
        recipient_bundle = recipient_member.soma.bundle

        donor_spine = donor_bundle.active()["spine"]["hash"]
        recipient_spine = recipient_bundle.active()["spine"]["hash"]
        if donor_spine != self.swarm.spine_hash or recipient_spine != self.swarm.spine_hash:
            raise SpineMismatchError(
                f"spine mismatch in guild mesh "
                f"(swarm={self.swarm.spine_hash}, donor={donor_spine}, recipient={recipient_spine})"
            )

        # 1. Donor publishes verified craft to the Ed25519-signed HTTP hub.
        craft_hash = self.hub.publish_craft(
            Path(craft_dir),
            channel=channel,
            receipts=receipts,
        )

        # 2. Recipient pulls over HTTP via GuildClient (verifying Ed25519 + BLAKE3 + revocations).
        pulled_path = self.client.pull(craft_hash, recipient_bundle, channel=channel)

        # 3. Speculative market evaluation on the recipient's sovereign local gate.
        try:
            market_result = self.market.propose_and_evaluate(
                donor_name,
                recipient_name,
                pulled_path,
                local_eval_fn=local_eval_fn,
            )
        finally:
            # Always clean up the temporary staging/pulled copy so staging/ stays spotless.
            shutil.rmtree(pulled_path, ignore_errors=True)

        accepted = bool(market_result["accepted"])
        promoted = False
        promoted_epoch: dict[str, Any] | None = None
        staged_path: Path | None = market_result.get("staged_path")

        if accepted and promote_on_accept and staged_path is not None:
            staged_doc = sc.load(staged_path / "craft.toml", "craft")
            cand = recipient_bundle.propose(
                add_crafts=[
                    {
                        "name": staged_doc["name"],
                        "version": staged_doc["version"],
                        "hash": sc.content_hash(staged_doc),
                        "mount": mount,
                    }
                ],
                reason=f"guild mesh promote {staged_doc['name']}@{staged_doc['version']} from {donor_name}",
            )
            promoted_epoch = recipient_bundle.promote(
                cand,
                staged_crafts=[staged_path],
                require_receipt=False,
                scores={
                    "baseline": float(market_result["baseline_score"]),
                    "candidate": float(market_result["candidate_score"]),
                },
            )
            recipient_member.soma.reload()
            promoted = True

        result: dict[str, Any] = {
            "donor": donor_name,
            "recipient": recipient_name,
            "craft_hash": craft_hash,
            "channel": channel,
            "accepted": accepted,
            "promoted": promoted,
            "epoch": promoted_epoch["epoch"] if promoted_epoch is not None else recipient_bundle.active()["epoch"],
            "baseline_score": float(market_result["baseline_score"]),
            "candidate_score": float(market_result["candidate_score"]),
            "staged_path": None if (promoted or not accepted) else staged_path,
        }
        self.sync_history.append(result)
        return result

    def revoke_and_audit_mesh(
        self,
        craft_hash: str,
        reason: str = "revoked by guild mesh",
    ) -> dict[str, Any]:
        """Revoke ``craft_hash`` on the hub and audit every peer in the mesh."""
        revocation_doc = self.hub.revoke_craft(craft_hash, reason=reason)
        by_peer: dict[str, list[dict[str, Any]]] = {}
        for peer_name, member in self.swarm.members.items():
            by_peer[peer_name] = self.client.audit_bundle_revocations(member.soma.bundle)

        flagged_peers = [name for name, flagged in by_peer.items() if flagged]
        return {
            "revoked_hash": craft_hash,
            "reason": str(reason),
            "revocation_doc": revocation_doc,
            "flagged_peers": flagged_peers,
            "by_peer": by_peer,
        }
