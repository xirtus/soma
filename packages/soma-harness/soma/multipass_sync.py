# SPDX-License-Identifier: GPL-3.0-or-later
"""Leeloo Multipass E2EE Multi-Machine Bootstrapper.

Enables a brand-new Mac (e.g., M5 Ultra or laptop) to pair with a user's
Leeloo Multipass Passport server via short-code device pairing (``mpd_...``
scoped bearer token), pull an E2EE-encrypted credential and config bundle
(``e2ee-aes-256-gcm``), decrypt it strictly client-side with PBKDF2-SHA256 +
AES-256-GCM, and materialize local Tailor, Vegavis, Anthropic, and Soma
configuration files with ``0600`` permissions.

Wire compatibility targets ``leeloo-multipass/src/lib/media-sync.ts`` and
``leeloo-multipass/src/routes/media-sync.ts``:
- ``POST /v1/media-sync/pair/start``
- ``POST /v1/media-sync/pair/poll``
- ``GET  /v1/media-sync``
- ``PUT  /v1/media-sync``
"""
from __future__ import annotations

import argparse
import base64
import getpass
import hashlib
import json
import os
import re
import shlex
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .util import atomic_write

MEDIA_SYNC_MAX_BYTES = 512 * 1024
MEDIA_SYNC_E2EE_AAD = "leeloo-multipass:media-sync:v1"
MEDIA_SYNC_V2_KEYSLOT_AAD = "leeloo-multipass:keyslot:v2"
MEDIA_SYNC_V2_E2EE_AAD = "leeloo-multipass:media-sync:v2"

DEFAULT_PBKDF2_ITERATIONS = 210_000
MIN_PBKDF2_ITERATIONS = 100_000
MAX_PBKDF2_ITERATIONS = 1_000_000
MAX_CIPHERTEXT_BYTES = 384 * 1024

_B64URL_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")

_SCOPE_MAP = {
    "read": "media_sync:read",
    "read_only": "media_sync:read",
    "readonly": "media_sync:read",
    "media_sync:read": "media_sync:read",
    "read_write": "media_sync:readwrite",
    "readwrite": "media_sync:readwrite",
    "media_sync:readwrite": "media_sync:readwrite",
}

_TAILOR_PROVIDER_KEYS = ("claude", "codex", "gemini", "antigravity", "deepseek")


class MultipassSyncError(RuntimeError):
    """Base error for Leeloo Multipass vault sync and bootstrap operations."""


class MultipassCryptoError(MultipassSyncError):
    """Raised when E2EE envelope validation or AES-256-GCM decryption fails."""


class MultipassAuthError(MultipassSyncError):
    """Raised on missing, invalid, expired, or revoked ``mpd_...`` tokens."""


class MultipassConflictError(MultipassSyncError):
    """Raised on optimistic vault revision mismatch (HTTP 409)."""


class MultipassAPIError(MultipassSyncError):
    """Raised when the Leeloo Multipass server returns an HTTP or transport error."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(
    encoded: Any,
    *,
    field: str,
    min_bytes: int = 0,
    max_bytes: int | None = None,
) -> bytes:
    if not isinstance(encoded, str) or not encoded or not _B64URL_RE.match(encoded):
        raise MultipassCryptoError(f"Invalid base64url encoding for '{field}'")
    padded = encoded + "=" * (-len(encoded) % 4)
    try:
        raw = base64.urlsafe_b64decode(padded.encode("ascii"))
    except Exception as exc:
        raise MultipassCryptoError(f"Failed to decode base64url field '{field}'") from exc
    if len(raw) < min_bytes or (max_bytes is not None and len(raw) > max_bytes):
        raise MultipassCryptoError(
            f"Decoded byte length for '{field}' ({len(raw)}) out of allowed bounds"
        )
    return raw


def _derive_pbkdf2_key(passphrase: str, salt: bytes, iterations: int) -> bytes:
    if not isinstance(passphrase, str) or not passphrase:
        raise MultipassCryptoError("Passphrase must be a non-empty string")
    if (
        isinstance(iterations, bool)
        or not isinstance(iterations, int)
        or iterations < MIN_PBKDF2_ITERATIONS
        or iterations > MAX_PBKDF2_ITERATIONS
    ):
        raise MultipassCryptoError(
            f"PBKDF2 iterations must be between {MIN_PBKDF2_ITERATIONS} and {MAX_PBKDF2_ITERATIONS}"
        )
    return hashlib.pbkdf2_hmac(
        "sha256",
        passphrase.encode("utf-8"),
        salt,
        iterations,
        dklen=32,
    )


def encrypt_e2ee_envelope(
    plaintext_obj: dict,
    passphrase: str,
    *,
    aad: str = MEDIA_SYNC_E2EE_AAD,
    iterations: int = DEFAULT_PBKDF2_ITERATIONS,
) -> dict:
    """Encrypt ``plaintext_obj`` client-side into a Leeloo Multipass v1 E2EE envelope.

    Uses PBKDF2-SHA256 (default 210,000 iterations) with a 16-byte random salt
    to derive a 256-bit key, and AES-256-GCM with a 12-byte random IV and
    domain-separated AAD (default ``leeloo-multipass:media-sync:v1``).
    """
    if not isinstance(plaintext_obj, dict):
        raise MultipassCryptoError("Vault payload must be a JSON object (dict)")
    if aad is not None and not isinstance(aad, str):
        raise MultipassCryptoError("AAD must be a string or None")

    salt = os.urandom(16)
    iv = os.urandom(12)
    key = _derive_pbkdf2_key(passphrase, salt, iterations)

    plaintext_bytes = json.dumps(
        plaintext_obj, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    aad_bytes = aad.encode("utf-8") if aad else None
    ciphertext = AESGCM(key).encrypt(iv, plaintext_bytes, aad_bytes)

    if len(ciphertext) > MAX_CIPHERTEXT_BYTES:
        raise MultipassCryptoError(
            f"Encrypted payload exceeds {MAX_CIPHERTEXT_BYTES} byte envelope limit"
        )

    envelope: dict[str, Any] = {
        "kdf": {
            "algorithm": "PBKDF2-SHA256",
            "iterations": iterations,
            "salt": _b64url_encode(salt),
        },
        "cipher": "AES-256-GCM",
        "iv": _b64url_encode(iv),
        "ciphertext": _b64url_encode(ciphertext),
    }
    if aad:
        envelope["aad"] = aad
    return envelope


def _decrypt_v1_envelope(
    envelope: dict[str, Any],
    passphrase: str,
    *,
    expected_aad: str | None = None,
) -> dict[str, Any]:
    if envelope.get("cipher") != "AES-256-GCM":
        raise MultipassCryptoError("Unsupported E2EE cipher; expected 'AES-256-GCM'")

    kdf = envelope.get("kdf")
    if not isinstance(kdf, dict) or kdf.get("algorithm") != "PBKDF2-SHA256":
        raise MultipassCryptoError("Unsupported E2EE KDF; expected 'PBKDF2-SHA256'")

    salt = _b64url_decode(kdf.get("salt"), field="kdf.salt", min_bytes=16, max_bytes=64)
    iv = _b64url_decode(envelope.get("iv"), field="iv", min_bytes=12, max_bytes=12)
    ciphertext = _b64url_decode(
        envelope.get("ciphertext"),
        field="ciphertext",
        min_bytes=18,
        max_bytes=MAX_CIPHERTEXT_BYTES,
    )

    aad = envelope.get("aad")
    if expected_aad is not None and aad != expected_aad:
        raise MultipassCryptoError("E2EE envelope AAD mismatch")
    if aad is not None and not isinstance(aad, str):
        raise MultipassCryptoError("E2EE envelope AAD must be a string")
    aad_bytes = aad.encode("utf-8") if aad is not None else None

    key = _derive_pbkdf2_key(passphrase, salt, kdf.get("iterations"))
    try:
        plaintext_bytes = AESGCM(key).decrypt(iv, ciphertext, aad_bytes)
    except InvalidTag as exc:
        raise MultipassCryptoError(
            "E2EE decryption failed: wrong passphrase, tampered ciphertext, or AAD mismatch"
        ) from exc

    try:
        decoded = json.loads(plaintext_bytes.decode("utf-8"))
    except Exception as exc:
        raise MultipassCryptoError("Decrypted E2EE payload is not valid UTF-8 JSON") from exc
    if not isinstance(decoded, dict):
        raise MultipassCryptoError("Decrypted E2EE payload must be a JSON object")
    return decoded


def _decrypt_v2_document(document: dict[str, Any], passphrase: str) -> dict[str, Any]:
    if document.get("mode") != "e2ee-aes-256-gcm":
        raise MultipassCryptoError("Unsupported v2 vault mode; expected 'e2ee-aes-256-gcm'")
    key_slots = document.get("keySlots")
    envelope = document.get("envelope")
    if not isinstance(key_slots, list) or not key_slots:
        raise MultipassCryptoError("v2 E2EE document missing keySlots")
    if not isinstance(envelope, dict) or envelope.get("cipher") != "AES-256-GCM":
        raise MultipassCryptoError("v2 E2EE document missing valid AES-256-GCM envelope")

    vmk: bytes | None = None
    for slot in key_slots:
        if not isinstance(slot, dict) or slot.get("type") != "pbkdf2-sha256":
            continue
        kdf = slot.get("kdf")
        if not isinstance(kdf, dict) or kdf.get("algorithm") != "PBKDF2-SHA256":
            continue
        salt = _b64url_decode(kdf.get("salt"), field="slot.kdf.salt", min_bytes=16, max_bytes=64)
        slot_iv = _b64url_decode(slot.get("iv"), field="slot.iv", min_bytes=12, max_bytes=12)
        wrapped_vmk = _b64url_decode(
            slot.get("wrappedVmk"), field="slot.wrappedVmk", min_bytes=48, max_bytes=48
        )
        slot_aad = slot.get("aad", MEDIA_SYNC_V2_KEYSLOT_AAD)
        if not isinstance(slot_aad, str):
            continue
        kek = _derive_pbkdf2_key(passphrase, salt, kdf.get("iterations"))
        try:
            vmk = AESGCM(kek).decrypt(slot_iv, wrapped_vmk, slot_aad.encode("utf-8"))
            break
        except InvalidTag:
            continue

    if vmk is None:
        raise MultipassCryptoError("Unable to unwrap v2 vault master key with passphrase")

    hkdf_salt = _b64url_decode(
        envelope.get("hkdfSalt"), field="envelope.hkdfSalt", min_bytes=16, max_bytes=64
    )
    iv = _b64url_decode(envelope.get("iv"), field="envelope.iv", min_bytes=12, max_bytes=12)
    ciphertext = _b64url_decode(
        envelope.get("ciphertext"),
        field="envelope.ciphertext",
        min_bytes=18,
        max_bytes=MAX_CIPHERTEXT_BYTES,
    )
    aad = envelope.get("aad")
    if aad != MEDIA_SYNC_V2_E2EE_AAD:
        raise MultipassCryptoError("Invalid v2 envelope AAD")

    payload_key = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=hkdf_salt,
        info=aad.encode("utf-8"),
    ).derive(vmk)
    try:
        plaintext_bytes = AESGCM(payload_key).decrypt(iv, ciphertext, aad.encode("utf-8"))
    except InvalidTag as exc:
        raise MultipassCryptoError(
            "v2 E2EE decryption failed: tampered ciphertext or AAD mismatch"
        ) from exc

    try:
        decoded = json.loads(plaintext_bytes.decode("utf-8"))
    except Exception as exc:
        raise MultipassCryptoError("Decrypted v2 payload is not valid UTF-8 JSON") from exc
    if not isinstance(decoded, dict):
        raise MultipassCryptoError("Decrypted v2 payload must be a JSON object")
    return decoded


def decrypt_e2ee_envelope(
    envelope: dict,
    passphrase: str,
    *,
    expected_aad: str | None = None,
) -> dict:
    """Decrypt a Leeloo Multipass ``e2ee-aes-256-gcm`` envelope (or vault document).

    Accepts either:
    - A v1 envelope dict (``{"kdf": ..., "cipher": "AES-256-GCM", "iv": ..., "ciphertext": ...}``)
    - A full v1 document (``{"schemaVersion": 1, "mode": "e2ee-aes-256-gcm", "envelope": ...}``)
    - A full v2 document (``{"schemaVersion": 2, "mode": "e2ee-aes-256-gcm", "keySlots": ..., "envelope": ...}``)
    """
    if not isinstance(envelope, dict):
        raise MultipassCryptoError("Envelope must be a dict")
    if not isinstance(passphrase, str) or not passphrase:
        raise MultipassCryptoError("Passphrase must be a non-empty string")

    if "schemaVersion" in envelope and "envelope" in envelope:
        version = envelope.get("schemaVersion")
        if envelope.get("mode") != "e2ee-aes-256-gcm":
            raise MultipassCryptoError(
                f"Refusing non-E2EE vault document mode: {envelope.get('mode')!r}"
            )
        if version == 2:
            return _decrypt_v2_document(envelope, passphrase)
        if version == 1:
            inner = envelope.get("envelope")
            if not isinstance(inner, dict):
                raise MultipassCryptoError("v1 document missing envelope object")
            return _decrypt_v1_envelope(inner, passphrase, expected_aad=expected_aad)
        raise MultipassCryptoError(f"Unsupported vault schemaVersion: {version!r}")

    return _decrypt_v1_envelope(envelope, passphrase, expected_aad=expected_aad)


class MultipassVaultClient:
    """Pure-stdlib ``urllib.request`` client for Leeloo Multipass ``/v1/media-sync``."""

    def __init__(
        self,
        base_url: str,
        *,
        device_token: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        cleaned = base_url.strip().rstrip("/")
        parsed = urllib.parse.urlparse(cleaned)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Invalid Leeloo Multipass base_url: {base_url!r}")
        self.base_url = cleaned
        self.device_token = device_token
        self.timeout = float(timeout)

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        auth_bearer: str | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers: dict[str, str] = {
            "Accept": "application/json",
            "Cache-Control": "no-store",
        }
        data: bytes | None = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if auth_bearer:
            headers["Authorization"] = f"Bearer {auth_bearer}"

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            raw_err = exc.read().decode("utf-8", errors="replace")
            err_code = ""
            err_msg = f"HTTP {exc.code} from {path}"
            try:
                parsed_err = json.loads(raw_err)
                if isinstance(parsed_err, dict):
                    err_code = str(parsed_err.get("error") or "")
                    if parsed_err.get("message"):
                        err_msg = str(parsed_err["message"])
            except Exception:
                pass
            if exc.code in (401, 403):
                raise MultipassAuthError(err_msg) from exc
            if exc.code == 409:
                raise MultipassConflictError(err_msg) from exc
            raise MultipassAPIError(
                err_msg, status_code=exc.code, error_code=err_code
            ) from exc
        except urllib.error.URLError as exc:
            raise MultipassAPIError(f"Request to {path} failed: {exc.reason}") from exc

    def pair_start(self, device_name: str, *, scope: str = "read_write") -> dict:
        """Initiate short-code device pairing via ``POST /v1/media-sync/pair/start``."""
        clean_name = device_name.strip()
        if not clean_name or len(clean_name) > 80 or _CONTROL_CHAR_RE.search(clean_name):
            raise ValueError("device_name must be 1..80 printable characters")
        normalized_scope = _SCOPE_MAP.get(scope)
        if not normalized_scope:
            raise ValueError(f"Unsupported pairing scope: {scope!r}")

        resp = self._request_json(
            "POST",
            "/v1/media-sync/pair/start",
            body={"deviceName": clean_name, "requestedScope": normalized_scope},
        )
        out = dict(resp)
        pair_code = out.get("userCode") or out.get("pair_code")
        if pair_code:
            out.setdefault("pair_code", pair_code)
            out.setdefault("userCode", pair_code)

        if "poll_token" not in out and out.get("pairingId") and out.get("pollSecret"):
            out["poll_token"] = f"{out['pairingId']}:{out['pollSecret']}"
        return out

    def pair_poll(self, poll_token: str, *, poll_secret: str | None = None) -> dict:
        """Poll pairing status via ``POST /v1/media-sync/pair/poll``."""
        if not isinstance(poll_token, str) or not poll_token:
            raise ValueError("poll_token must be a non-empty string")
        if poll_secret is not None:
            pairing_id = poll_token
            secret = poll_secret
        elif ":" in poll_token:
            pairing_id, secret = poll_token.split(":", 1)
        else:
            pairing_id = poll_token
            secret = poll_token

        resp = self._request_json(
            "POST",
            "/v1/media-sync/pair/poll",
            body={"pairingId": pairing_id, "pollSecret": secret},
        )
        out = dict(resp)
        token = out.get("deviceToken") or out.get("device_token")
        if token:
            out.setdefault("deviceToken", token)
            out.setdefault("device_token", token)
            if out.get("status") == "approved":
                self.device_token = str(token)
        return out

    def pair_wait(
        self,
        poll_token: str,
        *,
        timeout_seconds: float = 300.0,
        poll_interval: float = 3.0,
    ) -> dict:
        """Poll ``pair_poll`` until approved or ``timeout_seconds`` elapses."""
        deadline = time.monotonic() + timeout_seconds
        while True:
            res = self.pair_poll(poll_token)
            if res.get("status") == "approved":
                return res
            if time.monotonic() >= deadline:
                raise MultipassSyncError("Timed out waiting for pairing code approval")
            time.sleep(max(0.25, poll_interval))

    def _require_device_token(self) -> str:
        if not self.device_token or not self.device_token.startswith("mpd_"):
            raise MultipassAuthError(
                "A paired device_token ('mpd_...') is required for vault operations"
            )
        return self.device_token

    def pull_vault(self, passphrase: str) -> tuple[dict, int]:
        """Fetch ``GET /v1/media-sync`` and decrypt the E2EE vault locally."""
        token = self._require_device_token()
        resp = self._request_json("GET", "/v1/media-sync", auth_bearer=token)
        revision = int(resp.get("revision") or 0)
        if not resp.get("exists") or resp.get("document") is None:
            return ({}, revision)

        doc = resp["document"]
        if not isinstance(doc, dict):
            raise MultipassCryptoError("Server returned malformed vault document")
        if doc.get("mode") != "e2ee-aes-256-gcm":
            raise MultipassCryptoError(
                f"Refusing non-E2EE vault mode {doc.get('mode')!r}; expected 'e2ee-aes-256-gcm'"
            )
        payload = decrypt_e2ee_envelope(doc, passphrase)
        return (payload, revision)

    def push_vault(
        self,
        payload: dict,
        passphrase: str,
        *,
        expected_revision: int | None = None,
        aad: str = MEDIA_SYNC_E2EE_AAD,
        iterations: int = DEFAULT_PBKDF2_ITERATIONS,
    ) -> dict:
        """Encrypt ``payload`` locally and store via ``PUT /v1/media-sync``."""
        token = self._require_device_token()
        envelope = encrypt_e2ee_envelope(
            payload, passphrase, aad=aad, iterations=iterations
        )
        document: dict[str, Any] = {
            "schemaVersion": 1,
            "mode": "e2ee-aes-256-gcm",
            "envelope": envelope,
        }
        serialized_len = len(
            json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        )
        if serialized_len > MEDIA_SYNC_MAX_BYTES:
            raise MultipassCryptoError(
                f"Encrypted vault document ({serialized_len} bytes) exceeds {MEDIA_SYNC_MAX_BYTES} byte limit"
            )

        body: dict[str, Any] = {"document": document}
        if expected_revision is not None:
            if isinstance(expected_revision, bool) or not isinstance(expected_revision, int) or expected_revision < 0:
                raise ValueError("expected_revision must be a non-negative integer")
            body["expectedRevision"] = expected_revision

        return self._request_json(
            "PUT", "/v1/media-sync", body=body, auth_bearer=token
        )


def _clean_secret_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped or "\n" in stripped or "\r" in stripped or "\x00" in stripped:
        return None
    return stripped


def _extract_nested_str(payload: dict[str, Any], *paths: tuple[str, ...]) -> str | None:
    for path in paths:
        cur: Any = payload
        for key in path:
            if not isinstance(cur, dict) or key not in cur:
                cur = None
                break
            cur = cur[key]
        cleaned = _clean_secret_str(cur)
        if cleaned is not None:
            return cleaned
    return None


def _write_private_file(path: Path, content: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, content)
    os.chmod(path, 0o600)


def bootstrap_machine_from_vault(
    vault_payload: dict,
    *,
    tailor_creds_path: Path,
    env_out_path: Path | None = None,
) -> dict:
    """Materialize decrypted provider credentials onto the local machine.

    Writes Tailor ``credentials.json`` (mode ``0600``) and optionally a POSIX/zsh
    environment snippet (mode ``0600``) exporting ``ANTHROPIC_API_KEY``,
    ``VEGAVIS_API_KEY``, ``SOMA_HUB_URL``, and ``SOMA_MONTHLY_CAP_USD``.
    Never prints, logs, or returns secret values.
    """
    if not isinstance(vault_payload, dict):
        raise ValueError("vault_payload must be a dict")

    tailor_creds_path = Path(tailor_creds_path)
    tailor_section = vault_payload.get("tailor")
    if isinstance(tailor_section, dict) and isinstance(tailor_section.get("credentials"), dict):
        synced_tailor: dict[str, Any] = dict(tailor_section["credentials"])
    elif isinstance(tailor_section, dict):
        synced_tailor = dict(tailor_section)
    else:
        synced_tailor = {}

    anthropic_key = _extract_nested_str(
        vault_payload,
        ("anthropic", "api_key"),
        ("anthropic_api_key",),
        ("ANTHROPIC_API_KEY",),
        ("tailor", "claude", "api_key"),
        ("tailor", "credentials", "claude", "api_key"),
    )
    vegavis_key = _extract_nested_str(
        vault_payload,
        ("vegavis", "api_key"),
        ("vegavis_api_key",),
        ("VEGAVIS_API_KEY",),
    )
    soma_hub_url = _extract_nested_str(
        vault_payload,
        ("soma", "hub_url"),
        ("soma_hub_url",),
        ("SOMA_HUB_URL",),
    )

    raw_cap: Any = None
    if isinstance(vault_payload.get("soma"), dict) and "monthly_cap_usd" in vault_payload["soma"]:
        raw_cap = vault_payload["soma"]["monthly_cap_usd"]
    elif "soma_monthly_cap_usd" in vault_payload:
        raw_cap = vault_payload["soma_monthly_cap_usd"]
    elif "SOMA_MONTHLY_CAP_USD" in vault_payload:
        raw_cap = vault_payload["SOMA_MONTHLY_CAP_USD"]

    soma_monthly_cap_str: str | None = None
    if raw_cap is not None and not isinstance(raw_cap, bool):
        try:
            cap_val = float(raw_cap)
        except (TypeError, ValueError):
            cap_val = -1.0
        if cap_val >= 0:
            soma_monthly_cap_str = f"{cap_val:.2f}"

    # Start from existing Tailor credentials if present so unrelated local providers survive.
    creds_doc: dict[str, Any] = {}
    if tailor_creds_path.exists():
        try:
            existing = json.loads(tailor_creds_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                creds_doc.update(existing)
        except Exception:
            pass

    for key, val in synced_tailor.items():
        if isinstance(val, dict) and isinstance(creds_doc.get(key), dict):
            merged = dict(creds_doc[key])
            merged.update(val)
            creds_doc[key] = merged
        else:
            creds_doc[key] = val

    if anthropic_key:
        claude_block = dict(creds_doc.get("claude")) if isinstance(creds_doc.get("claude"), dict) else {}
        if not claude_block.get("api_key"):
            claude_block["api_key"] = anthropic_key
        creds_doc["claude"] = claude_block

    _write_private_file(
        tailor_creds_path,
        json.dumps(creds_doc, ensure_ascii=False, indent=2) + "\n",
    )

    env_exports: list[tuple[str, str]] = []
    if anthropic_key:
        env_exports.append(("ANTHROPIC_API_KEY", anthropic_key))
    if vegavis_key:
        env_exports.append(("VEGAVIS_API_KEY", vegavis_key))
    if soma_hub_url:
        env_exports.append(("SOMA_HUB_URL", soma_hub_url))
    if soma_monthly_cap_str:
        env_exports.append(("SOMA_MONTHLY_CAP_USD", soma_monthly_cap_str))

    if env_out_path is not None:
        env_out_path = Path(env_out_path)
        lines = [
            "# Generated by soma.multipass_sync (0600). Do not commit.",
        ]
        for var_name, var_val in env_exports:
            lines.append(f"export {var_name}={shlex.quote(var_val)}")
        _write_private_file(env_out_path, "\n".join(lines) + "\n")

    providers_configured: list[str] = []
    for p in _TAILOR_PROVIDER_KEYS:
        block = creds_doc.get(p)
        if isinstance(block, dict) and (block.get("api_key") or block.get("oauth")):
            providers_configured.append(p)
    if vegavis_key:
        providers_configured.append("vegavis")
    if soma_hub_url or soma_monthly_cap_str:
        providers_configured.append("soma")

    return {
        "tailor_creds_path": str(tailor_creds_path),
        "env_out_path": str(env_out_path) if env_out_path is not None else None,
        "providers_configured": providers_configured,
        "env_vars_written": [k for k, _ in env_exports],
    }


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m soma.multipass_sync",
        description="Pair with Leeloo Multipass and bootstrap E2EE Soma/Tailor/Vegavis config.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_boot = sub.add_parser(
        "bootstrap",
        help="Pair a new Mac via short code, pull E2EE vault, and materialize credentials.",
    )
    p_boot.add_argument("--server", required=True, help="Leeloo Multipass base URL")
    p_boot.add_argument(
        "--device-name",
        default=socket.gethostname(),
        help="Human-readable name for this Mac (default: hostname)",
    )
    p_boot.add_argument(
        "--device-token",
        default=os.environ.get("MULTIPASS_DEVICE_TOKEN"),
        help="Existing mpd_... token (skips interactive pairing if provided)",
    )
    p_boot.add_argument(
        "--tailor-creds",
        type=Path,
        default=Path.home() / ".config" / "tailor" / "credentials.json",
        help="Destination Tailor credentials.json path",
    )
    p_boot.add_argument(
        "--env-out",
        type=Path,
        default=Path.home() / ".soma" / "multipass.env",
        help="Destination shell env file (mode 0600)",
    )
    p_boot.add_argument(
        "--token-out",
        type=Path,
        default=None,
        help="Optional path to persist the mpd_... device token (mode 0600)",
    )

    p_push = sub.add_parser(
        "push",
        help="Encrypt a local JSON bundle client-side and upload to /v1/media-sync.",
    )
    p_push.add_argument("--server", required=True, help="Leeloo Multipass base URL")
    p_push.add_argument(
        "--device-token",
        default=os.environ.get("MULTIPASS_DEVICE_TOKEN"),
        help="Paired mpd_... device token (or MULTIPASS_DEVICE_TOKEN env var)",
    )
    p_push.add_argument(
        "--bundle",
        type=Path,
        required=True,
        help="Path to local JSON credential/config bundle to encrypt and upload",
    )
    p_push.add_argument(
        "--expected-revision",
        type=int,
        default=None,
        help="Optional optimistic revision number",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)
    client = MultipassVaultClient(args.server, device_token=args.device_token)

    if args.command == "bootstrap":
        if not client.device_token:
            started = client.pair_start(args.device_name, scope="read")
            print(f"Pair code: {started.get('pair_code')}")
            if started.get("verificationUrl"):
                print(f"Approve at: {started['verificationUrl']}")
            client.pair_wait(started["poll_token"])
            print("Device paired successfully.")
            if args.token_out and client.device_token:
                _write_private_file(args.token_out, client.device_token + "\n")

        passphrase = os.environ.get("MULTIPASS_VAULT_PASSPHRASE") or getpass.getpass(
            "Multipass E2EE vault passphrase: "
        )
        payload, revision = client.pull_vault(passphrase)
        summary = bootstrap_machine_from_vault(
            payload,
            tailor_creds_path=args.tailor_creds,
            env_out_path=args.env_out,
        )
        print(
            json.dumps(
                {"revision": revision, **summary},
                indent=2,
            )
        )
        return 0

    if args.command == "push":
        payload = json.loads(args.bundle.read_text(encoding="utf-8"))
        passphrase = os.environ.get("MULTIPASS_VAULT_PASSPHRASE") or getpass.getpass(
            "Multipass E2EE vault passphrase: "
        )
        res = client.push_vault(
            payload, passphrase, expected_revision=args.expected_revision
        )
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
