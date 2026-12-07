# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import stat
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from soma.multipass_sync import (
    ANTHROPIC_CONSOLE_KEYS_URL,
    MEDIA_SYNC_E2EE_AAD,
    MEDIA_SYNC_V2_E2EE_AAD,
    MEDIA_SYNC_V2_KEYSLOT_AAD,
    MultipassAuthError,
    MultipassConflictError,
    MultipassCryptoError,
    MultipassVaultClient,
    bootstrap_machine_from_vault,
    decrypt_e2ee_envelope,
    encode_qr_matrix,
    encrypt_e2ee_envelope,
    main as multipass_main,
    open_browser_url,
    render_qr_terminal,
    resolve_verification_url,
)

_B64URL_UNPADDED_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(val: str) -> bytes:
    return base64.urlsafe_b64decode((val + "=" * (-len(val) % 4)).encode("ascii"))


def test_e2ee_envelope_roundtrip_and_wire_schema() -> None:
    payload = {
        "anthropic": {"api_key": "sk-ant-secret-key-roundtrip"},
        "vegavis": {"api_key": "vgv-secret-key-roundtrip"},
        "soma": {"hub_url": "https://hub.soma.local:8443", "monthly_cap_usd": 200.0},
    }
    passphrase = "correct horse battery staple multipass"
    env = encrypt_e2ee_envelope(payload, passphrase, iterations=120_000)

    assert set(env.keys()) == {"kdf", "cipher", "iv", "aad", "ciphertext"}
    assert env["kdf"]["algorithm"] == "PBKDF2-SHA256"
    assert env["kdf"]["iterations"] == 120_000
    assert _B64URL_UNPADDED_RE.match(env["kdf"]["salt"])
    assert len(_b64url_decode(env["kdf"]["salt"])) == 16
    assert env["cipher"] == "AES-256-GCM"
    assert _B64URL_UNPADDED_RE.match(env["iv"])
    assert len(_b64url_decode(env["iv"])) == 12
    assert env["aad"] == MEDIA_SYNC_E2EE_AAD
    assert _B64URL_UNPADDED_RE.match(env["ciphertext"])
    assert len(_b64url_decode(env["ciphertext"])) >= 18

    wire = json.dumps(env)
    assert "sk-ant-secret-key-roundtrip" not in wire
    assert "vgv-secret-key-roundtrip" not in wire

    decrypted = decrypt_e2ee_envelope(env, passphrase)
    assert decrypted == payload


def test_e2ee_wrong_passphrase_rejected() -> None:
    env = encrypt_e2ee_envelope({"anthropic": {"api_key": "sk-ant-123"}}, "alpha-passphrase")
    with pytest.raises(MultipassCryptoError):
        decrypt_e2ee_envelope(env, "wrong-passphrase")


def test_e2ee_tampered_ciphertext_rejected() -> None:
    passphrase = "supreme-being-multipass"
    env = encrypt_e2ee_envelope({"anthropic": {"api_key": "sk-ant-456"}}, passphrase)

    ct_bytes = bytearray(_b64url_decode(env["ciphertext"]))
    ct_bytes[0] ^= 0x01
    tampered_ct = dict(env, ciphertext=_b64url_encode(bytes(ct_bytes)))
    with pytest.raises(MultipassCryptoError):
        decrypt_e2ee_envelope(tampered_ct, passphrase)

    # Also flip a bit in the trailing 16-byte GCM authentication tag.
    tag_bytes = bytearray(_b64url_decode(env["ciphertext"]))
    tag_bytes[-1] ^= 0x80
    tampered_tag = dict(env, ciphertext=_b64url_encode(bytes(tag_bytes)))
    with pytest.raises(MultipassCryptoError):
        decrypt_e2ee_envelope(tampered_tag, passphrase)


def test_e2ee_aad_verification() -> None:
    passphrase = "korben-dallas-passphrase"
    env = encrypt_e2ee_envelope(
        {"soma": {"hub_url": "https://soma.internal"}},
        passphrase,
        aad=MEDIA_SYNC_E2EE_AAD,
    )

    # Swapping AAD breaks GCM tag verification.
    wrong_aad_env = dict(env, aad="leeloo-multipass:media-sync:v2")
    with pytest.raises(MultipassCryptoError):
        decrypt_e2ee_envelope(wrong_aad_env, passphrase)

    # Stripping AAD also breaks GCM tag verification.
    stripped_aad_env = {k: v for k, v in env.items() if k != "aad"}
    with pytest.raises(MultipassCryptoError):
        decrypt_e2ee_envelope(stripped_aad_env, passphrase)

    # Explicit expected_aad enforcement rejects mismatched AAD before/after check.
    with pytest.raises(MultipassCryptoError):
        decrypt_e2ee_envelope(env, passphrase, expected_aad="custom:other:aad")

    assert decrypt_e2ee_envelope(env, passphrase, expected_aad=MEDIA_SYNC_E2EE_AAD) == {
        "soma": {"hub_url": "https://soma.internal"}
    }


def test_e2ee_v2_document_decryption() -> None:
    passphrase = "multipass-v2-passphrase"
    vmk = os.urandom(32)
    slot_salt = os.urandom(16)
    slot_iv = os.urandom(12)
    kek = hashlib.pbkdf2_hmac("sha256", passphrase.encode("utf-8"), slot_salt, 100_000, dklen=32)
    wrapped_vmk = AESGCM(kek).encrypt(slot_iv, vmk, MEDIA_SYNC_V2_KEYSLOT_AAD.encode("utf-8"))

    hkdf_salt = os.urandom(16)
    doc_iv = os.urandom(12)
    payload_key = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=hkdf_salt,
        info=MEDIA_SYNC_V2_E2EE_AAD.encode("utf-8"),
    ).derive(vmk)
    payload = {"anthropic": {"api_key": "sk-ant-v2-key"}, "soma": {"monthly_cap_usd": 200.0}}
    ciphertext = AESGCM(payload_key).encrypt(
        doc_iv,
        json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        MEDIA_SYNC_V2_E2EE_AAD.encode("utf-8"),
    )

    v2_doc = {
        "schemaVersion": 2,
        "mode": "e2ee-aes-256-gcm",
        "keySlots": [
            {
                "slotId": "primary",
                "type": "pbkdf2-sha256",
                "kdf": {
                    "algorithm": "PBKDF2-SHA256",
                    "iterations": 100_000,
                    "salt": _b64url_encode(slot_salt),
                },
                "iv": _b64url_encode(slot_iv),
                "aad": MEDIA_SYNC_V2_KEYSLOT_AAD,
                "wrappedVmk": _b64url_encode(wrapped_vmk),
            }
        ],
        "envelope": {
            "hkdfSalt": _b64url_encode(hkdf_salt),
            "cipher": "AES-256-GCM",
            "iv": _b64url_encode(doc_iv),
            "aad": MEDIA_SYNC_V2_E2EE_AAD,
            "ciphertext": _b64url_encode(ciphertext),
        },
    }
    assert decrypt_e2ee_envelope(v2_doc, passphrase) == payload
    with pytest.raises(MultipassCryptoError):
        decrypt_e2ee_envelope(v2_doc, "wrong-v2-passphrase")


class _MockMultipassState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.pairings: dict[str, dict[str, Any]] = {}
        self.codes: dict[str, str] = {}
        self.tokens: dict[str, dict[str, Any]] = {}
        self.vault: dict[str, Any] | None = None
        self.revision: int = 0
        self.raw_put_bodies: list[str] = []

    def approve_code(self, user_code: str, *, scope_override: str | None = None) -> dict[str, Any]:
        with self.lock:
            pairing_id = self.codes.pop(user_code)
            pending = self.pairings[pairing_id]
            scope = scope_override or pending["requestedScope"]
            token = "mpd_" + _b64url_encode(secrets.token_bytes(32))
            self.tokens[token] = {
                "deviceId": "dev-" + secrets.token_hex(4),
                "deviceName": pending["deviceName"],
                "scope": scope,
            }
            pending["approved"] = {
                "status": "approved",
                "deviceId": self.tokens[token]["deviceId"],
                "deviceName": pending["deviceName"],
                "deviceToken": token,
                "scope": scope,
                "expiresAt": "2027-03-07T00:00:00.000Z",
            }
            return dict(pending["approved"])


def _start_mock_multipass_server() -> tuple[ThreadingHTTPServer, _MockMultipassState, str]:
    state = _MockMultipassState()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length).decode("utf-8") if length else "{}"
            return json.loads(raw)

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _auth_device(self) -> dict[str, Any] | None:
            auth = self.headers.get("Authorization") or ""
            if not auth.startswith("Bearer mpd_"):
                self._send_json(
                    401,
                    {"error": "invalid_device_token", "message": "Missing or invalid mpd_ token"},
                )
                return None
            token = auth.split(" ", 1)[1].strip()
            with state.lock:
                dev = state.tokens.get(token)
            if not dev:
                self._send_json(
                    401,
                    {"error": "invalid_device_token", "message": "Unknown mpd_ device token"},
                )
                return None
            return dev

        def do_POST(self) -> None:  # noqa: N802
            body = self._read_json()
            if self.path == "/v1/media-sync/pair/start":
                pairing_id = _b64url_encode(secrets.token_bytes(24))
                poll_secret = _b64url_encode(secrets.token_bytes(24))
                code = f"ABCD-{secrets.randbelow(9000) + 1000}"
                scope = body.get("requestedScope", "media_sync:readwrite")
                with state.lock:
                    state.pairings[pairing_id] = {
                        "pairingId": pairing_id,
                        "pollSecret": poll_secret,
                        "userCode": code,
                        "deviceName": body["deviceName"],
                        "requestedScope": scope,
                        "approved": None,
                    }
                    state.codes[code] = pairing_id
                self._send_json(
                    200,
                    {
                        "pairingId": pairing_id,
                        "pollSecret": poll_secret,
                        "userCode": code,
                        "verificationUrl": f"https://passport.example/v1/networks/ui?pair={code}",
                        "requestedScope": scope,
                        "expiresIn": 600,
                        "intervalSeconds": 3,
                    },
                )
                return

            if self.path == "/v1/media-sync/pair/poll":
                pid = body.get("pairingId")
                secret = body.get("pollSecret")
                with state.lock:
                    pending = state.pairings.get(pid or "")
                    if not pending:
                        self._send_json(400, {"error": "pairing_expired", "message": "Expired"})
                        return
                    if pending["pollSecret"] != secret:
                        self._send_json(403, {"error": "pairing_secret_mismatch", "message": "Forbidden"})
                        return
                    if not pending["approved"]:
                        self._send_json(200, {"status": "pending", "expiresIn": 599})
                        return
                    approved = state.pairings.pop(pid)["approved"]
                self._send_json(200, approved)
                return

            self._send_json(404, {"error": "not_found", "message": "Unknown endpoint"})

        def do_GET(self) -> None:  # noqa: N802
            if self.path != "/v1/media-sync":
                self._send_json(404, {"error": "not_found", "message": "Unknown endpoint"})
                return
            dev = self._auth_device()
            if not dev:
                return
            with state.lock:
                if state.vault is None:
                    self._send_json(
                        200,
                        {"exists": False, "revision": 0, "updatedAt": None, "document": None},
                    )
                else:
                    self._send_json(
                        200,
                        {
                            "exists": True,
                            "revision": state.revision,
                            "updatedAt": "2026-12-07T13:35:00.000Z",
                            "document": state.vault,
                        },
                    )

        def do_PUT(self) -> None:  # noqa: N802
            if self.path != "/v1/media-sync":
                self._send_json(404, {"error": "not_found", "message": "Unknown endpoint"})
                return
            dev = self._auth_device()
            if not dev:
                return
            if dev["scope"] != "media_sync:readwrite":
                self._send_json(
                    403,
                    {"error": "insufficient_scope", "message": "Read-only paired device cannot write"},
                )
                return

            length = int(self.headers.get("Content-Length") or 0)
            raw_body = self.rfile.read(length).decode("utf-8")
            body = json.loads(raw_body)
            doc = body["document"]
            expected_rev = body.get("expectedRevision")

            with state.lock:
                state.raw_put_bodies.append(raw_body)
                if expected_rev == 0 and state.vault is not None:
                    self._send_json(409, {"error": "vault_revision_conflict", "message": "Already exists"})
                    return
                if expected_rev is not None and expected_rev > 0 and state.revision != expected_rev:
                    self._send_json(409, {"error": "vault_revision_conflict", "message": "Revision mismatch"})
                    return
                state.revision += 1
                state.vault = doc
                rev = state.revision

            self._send_json(
                200,
                {
                    "ok": True,
                    "revision": rev,
                    "updatedAt": "2026-12-07T13:35:05.000Z",
                    "mode": doc["mode"],
                },
            )

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, state, f"http://127.0.0.1:{port}"


def test_full_pair_push_pull_and_bootstrap_machine(tmp_path: Path) -> None:
    server, state, base_url = _start_mock_multipass_server()
    try:
        passphrase = "m5-ultra-zero-knowledge-vault-passphrase"
        vault_bundle = {
            "anthropic": {"api_key": "sk-ant-api03-supersecret-claude-key"},
            "vegavis": {"api_key": "vgv-supersecret-vegavis-key"},
            "tailor": {
                "codex": {"api_key": "sk-codex-supersecret-key"},
                "proxy": {
                    "enabled": True,
                    "base_url": "http://127.0.0.1:8317",
                    "api_key": "proxy-local-secret",
                },
            },
            "soma": {
                "hub_url": "https://soma-hub.lan:9443",
                "monthly_cap_usd": 200.0,
            },
        }

        # 1. Primary workstation pairs with read_write scope and pushes E2EE vault.
        writer = MultipassVaultClient(base_url)
        with pytest.raises(MultipassAuthError):
            writer.pull_vault(passphrase)

        start = writer.pair_start("Mac-Studio-Primary", scope="read_write")
        assert start["pair_code"]
        assert start["poll_token"]
        assert start["requestedScope"] == "media_sync:readwrite"

        pending_poll = writer.pair_poll(start["poll_token"])
        assert pending_poll["status"] == "pending"

        state.approve_code(start["pair_code"])
        approved = writer.pair_poll(start["poll_token"])
        assert approved["status"] == "approved"
        assert approved["device_token"].startswith("mpd_")
        assert writer.device_token == approved["device_token"]

        # Empty vault before first push returns ({}, 0).
        empty_payload, rev0 = writer.pull_vault(passphrase)
        assert empty_payload == {}
        assert rev0 == 0

        # Push initial bundle with optimistic expected_revision=0.
        put1 = writer.push_vault(vault_bundle, passphrase, expected_revision=0)
        assert put1["ok"] is True
        assert put1["revision"] == 1
        assert put1["mode"] == "e2ee-aes-256-gcm"

        # Server must NEVER see any plaintext secret values.
        wire_put = state.raw_put_bodies[-1]
        assert "sk-ant-api03-supersecret-claude-key" not in wire_put
        assert "vgv-supersecret-vegavis-key" not in wire_put
        assert "sk-codex-supersecret-key" not in wire_put
        assert "soma-hub.lan" not in wire_put

        # Stale expected_revision=0 triggers MultipassConflictError (HTTP 409).
        with pytest.raises(MultipassConflictError):
            writer.push_vault(vault_bundle, passphrase, expected_revision=0)

        # Updating with expected_revision=1 advances to revision 2.
        updated_bundle = dict(vault_bundle)
        updated_bundle["soma"] = {
            "hub_url": "https://soma-hub.lan:9443",
            "monthly_cap_usd": 175.0,
        }
        put2 = writer.push_vault(updated_bundle, passphrase, expected_revision=1)
        assert put2["revision"] == 2

        # 2. Brand-new M5 Ultra pairs with read-only scope, pulls, and bootstraps locally.
        m5_client = MultipassVaultClient(base_url)
        m5_start = m5_client.pair_start("Mac-M5-Ultra", scope="read")
        assert m5_start["requestedScope"] == "media_sync:read"
        state.approve_code(m5_start["pair_code"])
        m5_approved = m5_client.pair_poll(m5_start["poll_token"])
        assert m5_approved["status"] == "approved"
        assert m5_client.device_token and m5_client.device_token.startswith("mpd_")

        # Read-only device cannot overwrite vault.
        with pytest.raises(MultipassAuthError):
            m5_client.push_vault(updated_bundle, passphrase, expected_revision=2)

        pulled_payload, pulled_rev = m5_client.pull_vault(passphrase)
        assert pulled_rev == 2
        assert pulled_payload == updated_bundle

        # Wrong passphrase on pull_vault is rejected locally.
        with pytest.raises(MultipassCryptoError):
            m5_client.pull_vault("wrong-passphrase-on-m5")

        # Materialize Tailor credentials.json and env snippet with strict 0600 permissions.
        tailor_creds = tmp_path / ".config" / "tailor" / "credentials.json"
        env_file = tmp_path / ".soma" / "multipass.env"
        summary = bootstrap_machine_from_vault(
            pulled_payload,
            tailor_creds_path=tailor_creds,
            env_out_path=env_file,
        )

        # Returned summary must never expose raw secrets.
        summary_json = json.dumps(summary)
        assert "sk-ant-api03-supersecret-claude-key" not in summary_json
        assert "vgv-supersecret-vegavis-key" not in summary_json
        assert "sk-codex-supersecret-key" not in summary_json
        assert "proxy-local-secret" not in summary_json

        assert summary["env_vars_written"] == [
            "ANTHROPIC_API_KEY",
            "VEGAVIS_API_KEY",
            "SOMA_HUB_URL",
            "SOMA_MONTHLY_CAP_USD",
        ]
        assert set(summary["providers_configured"]) >= {"claude", "codex", "vegavis", "soma"}

        # Check 0600 file modes on Unix.
        if os.name == "posix":
            assert stat.S_IMODE(tailor_creds.stat().st_mode) == 0o600
            assert stat.S_IMODE(env_file.stat().st_mode) == 0o600

        creds_data = json.loads(tailor_creds.read_text(encoding="utf-8"))
        assert creds_data["claude"]["api_key"] == "sk-ant-api03-supersecret-claude-key"
        assert creds_data["codex"]["api_key"] == "sk-codex-supersecret-key"
        assert creds_data["proxy"]["enabled"] is True
        assert creds_data["proxy"]["base_url"] == "http://127.0.0.1:8317"

        env_text = env_file.read_text(encoding="utf-8")
        assert "export ANTHROPIC_API_KEY=sk-ant-api03-supersecret-claude-key" in env_text
        assert "export VEGAVIS_API_KEY=vgv-supersecret-vegavis-key" in env_text
        assert "export SOMA_HUB_URL=https://soma-hub.lan:9443" in env_text
        assert "export SOMA_MONTHLY_CAP_USD=175.00" in env_text
    finally:
        server.shutdown()
        server.server_close()


def _decode_terminal_qr_to_dark_grid(rendered: str) -> list[list[bool]]:
    """Decode default (invert=False) half-block QR output into a boolean dark-module grid."""
    lines = rendered.splitlines()
    grid: list[list[bool]] = []
    for line in lines:
        top_row: list[bool] = []
        bot_row: list[bool] = []
        for ch in line:
            if ch == "█":
                top_row.append(False)
                bot_row.append(False)
            elif ch == "▀":
                top_row.append(False)
                bot_row.append(True)
            elif ch == "▄":
                top_row.append(True)
                bot_row.append(False)
            elif ch == " ":
                top_row.append(True)
                bot_row.append(True)
            else:
                raise AssertionError(f"Unexpected character in QR output: {ch!r}")
        grid.append(top_row)
        grid.append(bot_row)
    return grid


def _assert_finder_at(grid: list[list[bool]], r0: int, c0: int) -> None:
    for dr in range(7):
        for dc in range(7):
            expected_dark = (
                dr in (0, 6)
                or dc in (0, 6)
                or (2 <= dr <= 4 and 2 <= dc <= 4)
            )
            assert grid[r0 + dr][c0 + dc] is expected_dark, f"Finder mismatch at ({r0+dr},{c0+dc})"


def test_render_qr_terminal_deterministic_and_valid_finder_dimensions() -> None:
    url = "https://multipass.example/pair?code=ABCD-1234"
    out1 = render_qr_terminal(url)
    out2 = render_qr_terminal(url)

    assert out1
    assert out1 == out2
    assert set(out1) <= {"▀", "▄", "█", " ", "\n"}

    lines = out1.splitlines()
    widths = {len(line) for line in lines}
    assert len(widths) == 1
    width = next(iter(widths))

    matrix = encode_qr_matrix(url)
    n = len(matrix)
    # Version 4 (43-byte URL at ECC M) => 33x33 modules; with quiet_zone=4 => 41x41 => 21 lines.
    assert n == 33
    assert width == n + 8 == 41
    assert len(lines) == (n + 8 + 1) // 2 == 21

    grid = _decode_terminal_qr_to_dark_grid(out1)
    # 4-module quiet zone around all sides; 7x7 finder patterns at TL, TR, BL.
    _assert_finder_at(grid, 4, 4)
    _assert_finder_at(grid, 4, 4 + n - 7)
    _assert_finder_at(grid, 4 + n - 7, 4)
    # Top quiet zone must be all light modules.
    for r in range(4):
        assert all(not cell for cell in grid[r])

    # Version 1..10 scaling check (up to 271 bytes with ECC M->L fallback).
    long_url = "https://multipass.example/v1/networks/ui?pair=ABCD-1234&pad=" + ("x" * 180)
    long_mat = encode_qr_matrix(long_url)
    assert 21 <= len(long_mat) <= 57
    assert len(long_mat) == len(long_mat[0])


def test_browser_popup_helper_and_no_browser_flag(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mock_open = MagicMock(return_value=True)
    monkeypatch.setattr("soma.multipass_sync.webbrowser.open", mock_open)

    approval_url = "https://multipass.example/v1/networks/ui?pair=ABCD-1234"
    assert open_browser_url(approval_url, enabled=True) is True
    assert open_browser_url(ANTHROPIC_CONSOLE_KEYS_URL, enabled=True) is True
    assert mock_open.call_count == 2
    mock_open.assert_any_call(approval_url)
    mock_open.assert_any_call(ANTHROPIC_CONSOLE_KEYS_URL)

    # Disabled (--no-browser) never calls webbrowser.open.
    mock_open.reset_mock()
    assert open_browser_url(approval_url, enabled=False) is False
    mock_open.assert_not_called()

    # Headless/SSH errors from webbrowser.open are swallowed cleanly.
    def _boom(_url: str) -> bool:
        raise RuntimeError("No DISPLAY available")

    monkeypatch.setattr("soma.multipass_sync.webbrowser.open", _boom)
    assert open_browser_url(approval_url, enabled=True) is False

    # resolve_verification_url handles explicit field and fallback construction.
    assert (
        resolve_verification_url(
            "https://multipass.example",
            {"verificationUrl": "https://multipass.example/v1/networks/ui?pair=WXYZ-9999"},
        )
        == "https://multipass.example/v1/networks/ui?pair=WXYZ-9999"
    )
    assert (
        resolve_verification_url(
            "https://multipass.example/",
            {"pair_code": "WXYZ-9999"},
        )
        == "https://multipass.example/v1/networks/ui?pair=WXYZ-9999"
    )

    # pair_wait respects show_qr / open_browser and --no-browser / --no-qr via CLI bootstrap.
    server, state, base_url = _start_mock_multipass_server()
    try:
        # Seed vault first.
        writer = MultipassVaultClient(base_url)
        s0 = writer.pair_start("Seeder", scope="read_write")
        state.approve_code(s0["pair_code"])
        writer.pair_poll(s0["poll_token"])
        writer.push_vault(
            {"anthropic": {"api_key": "sk-ant-seeded-secret"}},
            "vault-pass-123",
            expected_revision=0,
        )

        # CLI bootstrap with --no-browser --no-qr must not call webbrowser.open or emit QR blocks.
        monkeypatch.setattr("soma.multipass_sync.webbrowser.open", mock_open)
        mock_open.reset_mock()

        def _delayed_approve() -> None:
            import time

            time.sleep(0.05)
            with state.lock:
                codes = list(state.codes.keys())
            for c in codes:
                state.approve_code(c)

        t = threading.Thread(target=_delayed_approve, daemon=True)
        t.start()
        monkeypatch.setenv("MULTIPASS_VAULT_PASSPHRASE", "vault-pass-123")
        rc = multipass_main(
            [
                "bootstrap",
                "--server",
                base_url,
                "--device-name",
                "Headless-Mac",
                "--tailor-creds",
                str(Path("/tmp") / f"tailor-nobrowser-{os.getpid()}.json"),
                "--env-out",
                str(Path("/tmp") / f"multipass-nobrowser-{os.getpid()}.env"),
                "--no-browser",
                "--no-qr",
                "--poll-interval",
                "0.05",
            ]
        )
        t.join(timeout=2.0)
        assert rc == 0
        mock_open.assert_not_called()
        out = capsys.readouterr().out
        assert "Approve at:" in out
        assert "█" not in out
        assert "sk-ant-seeded-secret" not in out
    finally:
        for p in (
            Path("/tmp") / f"tailor-nobrowser-{os.getpid()}.json",
            Path("/tmp") / f"multipass-nobrowser-{os.getpid()}.env",
        ):
            if p.exists():
                p.unlink()
        server.shutdown()
        server.server_close()


def test_setup_wizard_e2e_seeds_vault_and_materializes_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server, state, base_url = _start_mock_multipass_server()
    try:
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("MULTIPASS_VAULT_PASSPHRASE", raising=False)
        monkeypatch.delenv("MULTIPASS_DEVICE_TOKEN", raising=False)

        secret_api_key = "sk-ant-api03-setup-wizard-secret-xyz"
        secret_passphrase = "correct-horse-setup-passphrase"
        opened_urls: list[str] = []

        def _fake_browser_open(url: str) -> bool:
            opened_urls.append(url)
            parsed = urllib.parse.urlparse(url)
            pair_vals = urllib.parse.parse_qs(parsed.query).get("pair")
            if pair_vals:
                state.approve_code(pair_vals[0])
            return True

        prompts = iter([secret_api_key, secret_passphrase])
        monkeypatch.setattr("soma.multipass_sync.webbrowser.open", _fake_browser_open)
        monkeypatch.setattr("soma.multipass_sync.getpass.getpass", lambda _p="": next(prompts))

        tailor_creds = tmp_path / ".config" / "tailor" / "credentials.json"
        env_out = tmp_path / ".soma" / "multipass.env"
        token_out = tmp_path / ".soma" / "multipass_device_token"

        rc = multipass_main(
            [
                "setup",
                "--server",
                base_url,
                "--device-name",
                "Brand-New-M5",
                "--tailor-creds",
                str(tailor_creds),
                "--env-out",
                str(env_out),
                "--token-out",
                str(token_out),
                "--poll-interval",
                "0.02",
            ]
        )
        assert rc == 0

        # Opened Anthropic Console keys page first, then Leeloo Multipass approval URL.
        assert len(opened_urls) == 2
        assert opened_urls[0] == ANTHROPIC_CONSOLE_KEYS_URL
        assert "/v1/networks/ui?pair=" in opened_urls[1]

        # Output includes QR code, short code, and approval URL, but NEVER any secret.
        stdout = capsys.readouterr().out
        assert "Pair code:" in stdout
        assert "Approve at:" in stdout
        assert "█" in stdout
        assert secret_api_key not in stdout
        assert secret_passphrase not in stdout
        assert "mpd_" not in stdout

        # Vault on server was seeded as E2EE ciphertext with no plaintext secret.
        assert state.revision == 1
        assert state.vault is not None
        assert secret_api_key not in state.raw_put_bodies[-1]
        decrypted = decrypt_e2ee_envelope(state.vault, secret_passphrase)
        assert decrypted["anthropic"]["api_key"] == secret_api_key

        # Local files materialized with 0600 permissions.
        if os.name == "posix":
            assert stat.S_IMODE(tailor_creds.stat().st_mode) == 0o600
            assert stat.S_IMODE(env_out.stat().st_mode) == 0o600
            assert stat.S_IMODE(token_out.stat().st_mode) == 0o600

        creds_doc = json.loads(tailor_creds.read_text(encoding="utf-8"))
        assert creds_doc["claude"]["api_key"] == secret_api_key
        assert f"export ANTHROPIC_API_KEY={secret_api_key}" in env_out.read_text(encoding="utf-8")

        # Re-running setup when key already exists in tailor_creds skips Anthropic Console & key prompt.
        opened_urls.clear()
        prompts2 = iter([secret_passphrase])
        monkeypatch.setattr("soma.multipass_sync.getpass.getpass", lambda _p="": next(prompts2))
        rc2 = multipass_main(
            [
                "setup",
                "--server",
                base_url,
                "--device-name",
                "Brand-New-M5-ReRun",
                "--tailor-creds",
                str(tailor_creds),
                "--env-out",
                str(env_out),
                "--poll-interval",
                "0.02",
            ]
        )
        assert rc2 == 0
        assert len(opened_urls) == 1
        assert "/v1/networks/ui?pair=" in opened_urls[0]
        assert ANTHROPIC_CONSOLE_KEYS_URL not in opened_urls
        assert state.revision == 2
        capsys.readouterr()

        # Verify push CLI also accepts --no-browser and --no-qr.
        bundle_path = tmp_path / "bundle.json"
        bundle_path.write_text(json.dumps({"anthropic": {"api_key": "sk-ant-pushed"}}), encoding="utf-8")
        opened_urls.clear()
        monkeypatch.setenv("MULTIPASS_VAULT_PASSPHRASE", secret_passphrase)
        saved_token = token_out.read_text(encoding="utf-8").strip()
        rc3 = multipass_main(
            [
                "push",
                "--server",
                base_url,
                "--device-token",
                saved_token,
                "--bundle",
                str(bundle_path),
                "--expected-revision",
                "2",
                "--no-browser",
                "--no-qr",
            ]
        )
        assert rc3 == 0
        assert state.revision == 3
        assert opened_urls == []
    finally:
        server.shutdown()
        server.server_close()
