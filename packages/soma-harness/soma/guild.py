# SPDX-License-Identifier: GPL-3.0-or-later
"""Federated Craft Guild client for soma-hub peers.

Pure-stdlib HTTP client (`urllib.request`) + `soma_contract` cryptographic verification.
Nothing from a hub is trusted because it came over the wire:
- Hub public keys MUST be pinned via `trusted_keys`.
- `index.json` and `revoked.json` must carry valid Ed25519 signatures from a pinned key.
- Pulled crafts are verified with `soma_contract.verify_craft_dir` against their
  content hash and the destination bundle's active base hash, and staged into
  `staging/pulled/` — never promoted automatically (local gate always has final veto).
"""
from __future__ import annotations

import json
import re
import shutil
import tomllib
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable

import soma_contract as sc

from .bundle import Bundle

CHANNELS: tuple[str, ...] = ("canary", "beta", "stable")
_SAFE_FOLDER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]*$")


class GuildError(RuntimeError):
    """Raised when a hub response fails transport, signature, policy, or integrity checks."""


def _channel_rank(channel: str) -> int:
    try:
        return CHANNELS.index(channel)
    except ValueError as e:
        raise GuildError(f"unknown channel {channel!r} (expected one of {', '.join(CHANNELS)})") from e


def _safe_rel_path(rel: str) -> None:
    if not rel or rel.startswith("/") or "\\" in rel:
        raise GuildError(f"unsafe relative path: {rel!r}")
    parts = rel.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise GuildError(f"unsafe relative path: {rel!r}")


def _hex_of_hash(h: str) -> str:
    if not isinstance(h, str) or not h.startswith("blake3:") or len(h) != 71:
        raise GuildError(f"invalid blake3 hash: {h!r}")
    hex_part = h[7:]
    try:
        bytes.fromhex(hex_part)
    except ValueError as e:
        raise GuildError(f"invalid blake3 hash: {h!r}") from e
    return hex_part


class GuildClient:
    """Read-only client for a `soma-hub` peer (either `/v0/` server or static `public/` mirror)."""

    def __init__(self, hub_url: str, *, trusted_keys: Iterable[str], timeout: float = 30.0):
        if not hub_url or not hub_url.strip():
            raise GuildError("hub_url must be non-empty")
        self.hub_url = hub_url.rstrip("/")
        self.trusted_keys: list[str] = list(trusted_keys)
        self.timeout = timeout

    # ---------------------------------------------------------------- transport

    def _candidate_urls(self, rel: str) -> list[str]:
        rel = rel.lstrip("/")
        if self.hub_url.endswith("/v0"):
            return [f"{self.hub_url}/{rel}"]
        return [f"{self.hub_url}/v0/{rel}", f"{self.hub_url}/{rel}"]

    def _get_bytes(self, rel: str) -> bytes:
        last_err: Exception | None = None
        urls = self._candidate_urls(rel)
        for i, url in enumerate(urls):
            req = urllib.request.Request(url, headers={"Accept": "*/*"}, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return resp.read()
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code == 404 and i + 1 < len(urls):
                    continue
                raise GuildError(f"GET {url} failed with HTTP {e.code}") from e
            except urllib.error.URLError as e:
                raise GuildError(f"GET {url} failed: {e.reason}") from e
        raise GuildError(f"GET {rel} failed: {last_err}")

    def _get_json(self, rel: str) -> dict:
        raw = self._get_bytes(rel)
        try:
            doc = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise GuildError(f"{rel}: invalid JSON: {e}") from e
        if not isinstance(doc, dict):
            raise GuildError(f"{rel}: expected JSON object")
        return doc

    # ---------------------------------------------------------------- verification

    def _require_trusted_keys(self) -> None:
        if not self.trusted_keys:
            raise GuildError("no trusted hub keys pinned; pass trusted_keys=['ed25519:...']")

    def _verify_signed_doc(self, doc: dict, *, schema_prefix: str, label: str) -> dict:
        self._require_trusted_keys()
        schema = doc.get("schema", "")
        if not isinstance(schema, str) or not schema.startswith(schema_prefix):
            raise GuildError(f"{label}: unexpected schema {schema!r} (expected prefix {schema_prefix!r})")
        try:
            sc.verify_signature(doc, trusted_keys=self.trusted_keys)
        except sc.ContractError as e:
            raise GuildError(f"{label}: signature verification failed: {e}") from e
        return doc

    # ---------------------------------------------------------------- public API

    def fetch_hub_info(self) -> dict:
        """Fetch hub metadata (`GET /v0/hub.json` or `/hub.json`)."""
        return self._get_json("hub.json")

    def fetch_index(self) -> dict:
        """Fetch and cryptographically verify `index.json` against pinned `trusted_keys`."""
        self._require_trusted_keys()
        doc = self._get_json("index.json")
        return self._verify_signed_doc(doc, schema_prefix="soma.hub_index/", label="index.json")

    def _fetch_revocation_map(self) -> dict[str, str]:
        self._require_trusted_keys()
        doc = self._get_json("revoked.json")
        self._verify_signed_doc(doc, schema_prefix="soma.hub_revocations/", label="revoked.json")
        out: dict[str, str] = {}
        for entry in doc.get("revoked", []):
            if isinstance(entry, dict) and isinstance(entry.get("hash"), str):
                out[entry["hash"]] = str(entry.get("reason", ""))
        return out

    def fetch_revocations(self) -> set[str]:
        """Fetch and cryptographically verify `revoked.json`; returns the set of revoked craft hashes."""
        return set(self._fetch_revocation_map().keys())

    def search(self, query: str = "", *, channel: str = "canary", domain: str = "") -> list[dict]:
        """Search verified crafts from the hub's signed index, filtered by channel, domain, and query."""
        min_rank = _channel_rank(channel)
        idx = self.fetch_index()
        q = query.strip().lower()
        dom = domain.strip().lower()
        hits: list[dict] = []
        for entry in idx.get("crafts", []):
            if not isinstance(entry, dict):
                continue
            if entry.get("status") != "verified":
                continue
            ch = entry.get("channel", "")
            if ch not in CHANNELS or _channel_rank(ch) < min_rank:
                continue
            if dom:
                domains = [str(d).lower() for d in entry.get("domains", [])]
                if dom not in domains:
                    continue
            if q:
                haystack = " ".join(
                    [
                        str(entry.get("name", "")),
                        str(entry.get("description", "")),
                        str(entry.get("hash", "")),
                        " ".join(str(x) for x in entry.get("domains", [])),
                        " ".join(str(x) for x in entry.get("keywords", [])),
                    ]
                ).lower()
                if q not in haystack:
                    continue
            hits.append(entry)
        return hits

    def _resolve_entry(self, idx: dict, craft_name: str) -> dict:
        crafts = [e for e in idx.get("crafts", []) if isinstance(e, dict)]
        if craft_name.startswith("blake3:"):
            for e in crafts:
                if e.get("hash") == craft_name:
                    return e
            raise GuildError(f"craft {craft_name} not found on hub")
        if "@" in craft_name:
            name, ver = craft_name.split("@", 1)
        else:
            name, ver = craft_name, ""
        hits = [
            e
            for e in crafts
            if e.get("name") == name
            and (not ver or e.get("version") == ver)
            and e.get("status") == "verified"
        ]
        if not hits:
            raise GuildError(f"no verified craft matching {craft_name!r} on hub")
        hits.sort(key=lambda e: str(e.get("channel_since", "")))
        return hits[-1]

    def pull(self, craft_name: str, dest_bundle: Bundle, *, channel: str = "canary") -> Path:
        """Download, verify, and stage a craft into `dest_bundle.root / 'staging/pulled/'`.

        Never promotes automatically — the bundle's local gate always retains final veto.
        Fails closed and cleans up any partial staging directory on error.
        """
        min_rank = _channel_rank(channel)
        idx = self.fetch_index()
        revocations = self._fetch_revocation_map()
        entry = self._resolve_entry(idx, craft_name)

        craft_hash = str(entry.get("hash", ""))
        hex_id = _hex_of_hash(craft_hash)

        if craft_hash in revocations:
            reason = revocations[craft_hash] or "revoked by hub"
            raise GuildError(f"craft {craft_hash} is revoked: {reason}")

        if entry.get("status") != "verified":
            raise GuildError(f"craft {craft_hash} is not verified (status={entry.get('status')!r})")

        entry_channel = str(entry.get("channel", ""))
        if entry_channel not in CHANNELS or _channel_rank(entry_channel) < min_rank:
            raise GuildError(
                f"craft {craft_hash} is in channel {entry_channel!r}; requested {channel!r} or higher"
            )

        base_hash = dest_bundle.active()["spine"]["hash"]
        prefix = f"crafts/{hex_id}/craft"
        toml_bytes = self._get_bytes(f"{prefix}/craft.toml")
        try:
            doc = tomllib.loads(toml_bytes.decode("utf-8"))
            sc.validate(doc, "craft")
        except (UnicodeDecodeError, tomllib.TOMLDecodeError, sc.ContractError) as e:
            raise GuildError(f"invalid craft.toml from hub: {e}") from e

        if sc.content_hash(doc) != craft_hash:
            raise GuildError(
                f"craft.toml content hash {sc.content_hash(doc)} does not match index hash {craft_hash}"
            )
        if doc["base"]["hash"] != base_hash:
            raise GuildError(
                f"craft is built for base {doc['base']['hash']}, not bundle base {base_hash}"
            )

        folder = f"{doc['name']}@{doc['version']}.craft"
        if not _SAFE_FOLDER_RE.match(folder):
            raise GuildError(f"unsafe craft folder name: {folder!r}")

        pulled_dir = dest_bundle.root / "staging" / "pulled"
        pulled_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir = pulled_dir / f".{folder}.partial"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True)

        try:
            (tmp_dir / "craft.toml").write_bytes(toml_bytes)
            for f in doc.get("files", []):
                rel = f["path"]
                _safe_rel_path(rel)
                target = tmp_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(self._get_bytes(f"{prefix}/{rel}"))

            # Optional hub receipts listed in the index must also be signed by a trusted key
            # and match this exact craft + base.
            receipt_names = entry.get("receipts", [])
            if receipt_names:
                rdir = tmp_dir / "receipts"
                rdir.mkdir(exist_ok=True)
                for rname in receipt_names:
                    if not isinstance(rname, str) or "/" in rname or not rname.endswith(".json"):
                        raise GuildError(f"invalid receipt filename: {rname!r}")
                    receipt = self._get_json(f"{prefix}/receipts/{rname}")
                    try:
                        sc.verify_signature(receipt, trusted_keys=self.trusted_keys)
                        sc.check_receipt_matches(receipt, subject_hash=craft_hash, base_hash=base_hash)
                    except sc.ContractError as e:
                        raise GuildError(f"receipt {rname} failed verification: {e}") from e
                    if receipt.get("attestation", {}).get("level") != "hub":
                        raise GuildError(f"receipt {rname} is not a hub receipt")
                    if not receipt.get("gate", {}).get("passed"):
                        raise GuildError(f"receipt {rname} gate did not pass")
                    (rdir / rname).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

            # Full contract verification (craft hash, base hash, every file size/hash, no unsafe suffixes, author sig).
            try:
                sc.verify_craft_dir(tmp_dir, expect_hash=craft_hash, base_hash=base_hash)
            except sc.ContractError as e:
                raise GuildError(f"craft verification failed: {e}") from e

            dest = pulled_dir / folder
            if dest.exists():
                shutil.rmtree(dest)
            tmp_dir.rename(dest)
            return dest
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    def audit_bundle_revocations(self, bundle: Bundle) -> list[dict]:
        """Check if any craft in `bundle.active()` has been revoked by the hub."""
        revocations = self._fetch_revocation_map()
        active = bundle.active()
        flagged: list[dict] = []
        for ref in active.get("crafts", []):
            h = ref.get("hash", "")
            if h in revocations:
                flagged.append(
                    {
                        "name": ref.get("name", ""),
                        "version": ref.get("version", ""),
                        "hash": h,
                        "reason": revocations[h],
                    }
                )
        return flagged
