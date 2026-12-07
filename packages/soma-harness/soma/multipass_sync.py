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
import webbrowser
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

ANTHROPIC_CONSOLE_KEYS_URL = "https://console.anthropic.com/settings/keys"
LEELOO_PAIR_UI_PATH = "/v1/networks/ui"

# Pure-Python ISO/IEC 18004 QR Code (Model 2, Byte mode, Versions 1..10, ECC L/M)
# Tuple: (total_codewords, ec_cw_per_block, g1_blocks, g1_data_cw, g2_blocks, g2_data_cw)
_QR_VERSION_SPECS: dict[tuple[int, str], tuple[int, int, int, int, int, int]] = {
    (1, "L"): (26, 7, 1, 19, 0, 0),
    (1, "M"): (26, 10, 1, 16, 0, 0),
    (2, "L"): (44, 10, 1, 34, 0, 0),
    (2, "M"): (44, 16, 1, 28, 0, 0),
    (3, "L"): (70, 15, 1, 55, 0, 0),
    (3, "M"): (70, 26, 1, 44, 0, 0),
    (4, "L"): (100, 20, 1, 80, 0, 0),
    (4, "M"): (100, 18, 2, 32, 0, 0),
    (5, "L"): (134, 26, 1, 108, 0, 0),
    (5, "M"): (134, 24, 2, 43, 0, 0),
    (6, "L"): (172, 18, 2, 68, 0, 0),
    (6, "M"): (172, 16, 4, 27, 0, 0),
    (7, "L"): (196, 20, 2, 78, 0, 0),
    (7, "M"): (196, 18, 4, 31, 0, 0),
    (8, "L"): (242, 24, 2, 97, 0, 0),
    (8, "M"): (242, 22, 2, 38, 2, 39),
    (9, "L"): (292, 30, 2, 116, 0, 0),
    (9, "M"): (292, 22, 3, 36, 2, 37),
    (10, "L"): (346, 18, 2, 68, 2, 69),
    (10, "M"): (346, 26, 4, 43, 1, 44),
}

_QR_ALIGNMENT_POSITIONS: dict[int, tuple[int, ...]] = {
    1: (),
    2: (6, 18),
    3: (6, 22),
    4: (6, 26),
    5: (6, 30),
    6: (6, 34),
    7: (6, 22, 38),
    8: (6, 24, 42),
    9: (6, 26, 46),
    10: (6, 28, 50),
}

_QR_ECC_FORMAT_BITS = {"L": 1, "M": 0}


def _init_gf256() -> tuple[list[int], list[int]]:
    exp_tbl = [0] * 512
    log_tbl = [0] * 256
    val = 1
    for i in range(255):
        exp_tbl[i] = val
        log_tbl[val] = i
        val <<= 1
        if val & 0x100:
            val ^= 0x11D
    for i in range(255, 512):
        exp_tbl[i] = exp_tbl[i - 255]
    return exp_tbl, log_tbl


_GF_EXP, _GF_LOG = _init_gf256()


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_remainder(data: list[int], ec_len: int) -> list[int]:
    gen = [1]
    for i in range(ec_len):
        root = _GF_EXP[i]
        nxt = [0] * (len(gen) + 1)
        for j, coef in enumerate(gen):
            nxt[j] ^= coef
            nxt[j + 1] ^= _gf_mul(coef, root)
        gen = nxt

    msg = list(data) + [0] * ec_len
    for i in range(len(data)):
        coef = msg[i]
        if coef != 0:
            for j in range(1, len(gen)):
                msg[i + j] ^= _gf_mul(gen[j], coef)
    return msg[len(data) :]


def _qr_format_bits(ecc: str, mask_id: int) -> int:
    data = (_QR_ECC_FORMAT_BITS[ecc] << 3) | mask_id
    rem = data << 10
    while rem.bit_length() >= 11:
        rem ^= 0x537 << (rem.bit_length() - 11)
    return ((data << 10) | rem) ^ 0x5412


def _qr_version_bits(version: int) -> int:
    rem = version << 12
    while rem.bit_length() >= 13:
        rem ^= 0x1F25 << (rem.bit_length() - 13)
    return (version << 12) | rem


def _qr_mask_bit(mask_id: int, r: int, c: int) -> bool:
    if mask_id == 0:
        return (r + c) % 2 == 0
    if mask_id == 1:
        return r % 2 == 0
    if mask_id == 2:
        return c % 3 == 0
    if mask_id == 3:
        return (r + c) % 3 == 0
    if mask_id == 4:
        return ((r // 2) + (c // 3)) % 2 == 0
    if mask_id == 5:
        return (r * c) % 2 + (r * c) % 3 == 0
    if mask_id == 6:
        return ((r * c) % 2 + (r * c) % 3) % 2 == 0
    return ((r + c) % 2 + (r * c) % 3) % 2 == 0


def _qr_penalty_score(mat: list[list[bool]]) -> int:
    n = len(mat)
    score = 0

    # N1: 5+ consecutive same-color modules in rows and columns
    for r in range(n):
        run_len = 1
        for c in range(1, n):
            if mat[r][c] == mat[r][c - 1]:
                run_len += 1
            else:
                if run_len >= 5:
                    score += 3 + (run_len - 5)
                run_len = 1
        if run_len >= 5:
            score += 3 + (run_len - 5)

    for c in range(n):
        run_len = 1
        for r in range(1, n):
            if mat[r][c] == mat[r - 1][c]:
                run_len += 1
            else:
                if run_len >= 5:
                    score += 3 + (run_len - 5)
                run_len = 1
        if run_len >= 5:
            score += 3 + (run_len - 5)

    # N2: 2x2 same-color blocks
    for r in range(n - 1):
        for c in range(n - 1):
            v = mat[r][c]
            if mat[r][c + 1] == v and mat[r + 1][c] == v and mat[r + 1][c + 1] == v:
                score += 3

    # N3: finder-like 1:1:3:1:1 patterns with 4-module light margin
    pat_a = (True, False, True, True, True, False, True, False, False, False, False)
    pat_b = (False, False, False, False, True, False, True, True, True, False, True)
    for r in range(n):
        row = mat[r]
        for c in range(n - 10):
            seg = tuple(row[c : c + 11])
            if seg == pat_a or seg == pat_b:
                score += 40
    for c in range(n):
        col = [mat[r][c] for r in range(n)]
        for r in range(n - 10):
            seg = tuple(col[r : r + 11])
            if seg == pat_a or seg == pat_b:
                score += 40

    # N4: dark module balance relative to 50%
    dark = sum(1 for r in range(n) for c in range(n) if mat[r][c])
    percent = (dark * 100) / (n * n)
    prev_step = int(abs(percent - 50.0) // 5.0)
    score += prev_step * 10
    return score


def encode_qr_matrix(data: str | bytes, *, ecc: str = "M") -> list[list[bool]]:
    """Encode ``data`` into a standard QR code boolean matrix (versions 1..10, byte mode).

    Returns an ``N x N`` list of booleans where ``True`` is a dark module and
    ``False`` is a light module. Pure-Python with zero external dependencies.
    """
    if ecc not in _QR_ECC_FORMAT_BITS:
        raise ValueError(f"Unsupported QR ECC level {ecc!r}; expected 'L' or 'M'")
    payload = data.encode("utf-8") if isinstance(data, str) else bytes(data)

    # Select lowest version 1..10 at requested ECC (falling back from M to L if needed).
    selected: tuple[int, str, tuple[int, int, int, int, int, int]] | None = None
    ecc_candidates = (ecc, "L") if ecc == "M" else (ecc,)
    for cand_ecc in ecc_candidates:
        for version in range(1, 11):
            spec = _QR_VERSION_SPECS[(version, cand_ecc)]
            total_data_cw = spec[2] * spec[3] + spec[4] * spec[5]
            count_bits = 8 if version <= 9 else 16
            header_bits = 4 + count_bits
            if header_bits + len(payload) * 8 <= total_data_cw * 8:
                selected = (version, cand_ecc, spec)
                break
        if selected is not None:
            break

    if selected is None:
        raise ValueError(
            f"QR payload ({len(payload)} bytes) exceeds version 10 capacity (271 bytes)"
        )

    version, active_ecc, (total_cw, ec_cw, g1_blocks, g1_data_cw, g2_blocks, g2_data_cw) = selected
    total_data_cw = g1_blocks * g1_data_cw + g2_blocks * g2_data_cw
    count_bits = 8 if version <= 9 else 16

    # Build byte-mode bit stream: mode=0100, length, data bytes, terminator, byte pad, 0xEC/0x11
    bits: list[int] = [0, 1, 0, 0]
    for shift in range(count_bits - 1, -1, -1):
        bits.append((len(payload) >> shift) & 1)
    for byte in payload:
        for shift in range(7, -1, -1):
            bits.append((byte >> shift) & 1)

    max_data_bits = total_data_cw * 8
    terminator_len = min(4, max_data_bits - len(bits))
    bits.extend([0] * terminator_len)
    while len(bits) % 8 != 0:
        bits.append(0)

    data_cw: list[int] = []
    for i in range(0, len(bits), 8):
        val = 0
        for b in bits[i : i + 8]:
            val = (val << 1) | b
        data_cw.append(val)

    pad_bytes = (0xEC, 0x11)
    pad_idx = 0
    while len(data_cw) < total_data_cw:
        data_cw.append(pad_bytes[pad_idx % 2])
        pad_idx += 1

    # Split into RS blocks and compute EC codewords
    data_blocks: list[list[int]] = []
    ec_blocks: list[list[int]] = []
    offset = 0
    for _ in range(g1_blocks):
        blk = data_cw[offset : offset + g1_data_cw]
        offset += g1_data_cw
        data_blocks.append(blk)
        ec_blocks.append(_rs_remainder(blk, ec_cw))
    for _ in range(g2_blocks):
        blk = data_cw[offset : offset + g2_data_cw]
        offset += g2_data_cw
        data_blocks.append(blk)
        ec_blocks.append(_rs_remainder(blk, ec_cw))

    # Interleave data then EC codewords
    final_cw: list[int] = []
    max_data_len = max(len(b) for b in data_blocks)
    for col_idx in range(max_data_len):
        for blk in data_blocks:
            if col_idx < len(blk):
                final_cw.append(blk[col_idx])
    for col_idx in range(ec_cw):
        for blk in ec_blocks:
            final_cw.append(blk[col_idx])

    stream_bits: list[int] = []
    for cw in final_cw:
        for shift in range(7, -1, -1):
            stream_bits.append((cw >> shift) & 1)

    # Construct N x N matrix with function patterns
    n = 17 + 4 * version
    base = [[False] * n for _ in range(n)]
    reserved = [[False] * n for _ in range(n)]

    def place_finder(r0: int, c0: int) -> None:
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                rr, cc = r0 + dr, c0 + dc
                if not (0 <= rr < n and 0 <= cc < n):
                    continue
                reserved[rr][cc] = True
                if 0 <= dr <= 6 and 0 <= dc <= 6:
                    is_dark = (
                        dr in (0, 6)
                        or dc in (0, 6)
                        or (2 <= dr <= 4 and 2 <= dc <= 4)
                    )
                    base[rr][cc] = is_dark
                else:
                    base[rr][cc] = False

    place_finder(0, 0)
    place_finder(0, n - 7)
    place_finder(n - 7, 0)

    # Timing patterns
    for i in range(8, n - 8):
        dark = i % 2 == 0
        base[6][i] = dark
        reserved[6][i] = True
        base[i][6] = dark
        reserved[i][6] = True

    # Dark module
    base[4 * version + 9][8] = True
    reserved[4 * version + 9][8] = True

    # Reserve format info modules
    for i in range(9):
        reserved[8][i] = True
        reserved[i][8] = True
    for i in range(8):
        reserved[8][n - 1 - i] = True
        reserved[n - 1 - i][8] = True

    # Alignment patterns
    align_pos = _QR_ALIGNMENT_POSITIONS[version]
    for r in align_pos:
        for c in align_pos:
            if (r < 9 and c < 9) or (r < 9 and c > n - 10) or (r > n - 10 and c < 9):
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    reserved[r + dr][c + dc] = True
                    base[r + dr][c + dc] = max(abs(dr), abs(dc)) != 1

    # Version info for versions >= 7
    if version >= 7:
        vbits = _qr_version_bits(version)
        for i in range(18):
            bit = bool((vbits >> i) & 1)
            r_bl, c_bl = n - 11 + (i % 3), i // 3
            r_tr, c_tr = i // 3, n - 11 + (i % 3)
            base[r_bl][c_bl] = bit
            reserved[r_bl][c_bl] = True
            base[r_tr][c_tr] = bit
            reserved[r_tr][c_tr] = True

    # Place data + EC bits in zig-zag order
    bit_idx = 0
    col = n - 1
    going_up = True
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(n - 1, -1, -1) if going_up else range(n)
        for row in rows:
            for dc in (0, 1):
                c = col - dc
                if not reserved[row][c]:
                    if bit_idx < len(stream_bits):
                        base[row][c] = bool(stream_bits[bit_idx])
                        bit_idx += 1
                    else:
                        base[row][c] = False
        going_up = not going_up
        col -= 2

    # Evaluate all 8 masks and choose lowest penalty
    best_mat: list[list[bool]] | None = None
    best_score = 1 << 60
    for mask_id in range(8):
        cand = [row[:] for row in base]
        for r in range(n):
            for c in range(n):
                if not reserved[r][c] and _qr_mask_bit(mask_id, r, c):
                    cand[r][c] = not cand[r][c]

        fmt = _qr_format_bits(active_ecc, mask_id)
        for i in range(6):
            bit = bool((fmt >> (14 - i)) & 1)
            cand[8][i] = bit
            cand[n - 1 - i][8] = bit
        cand[8][7] = bool((fmt >> 8) & 1)
        cand[n - 7][8] = bool((fmt >> 8) & 1)
        cand[8][8] = bool((fmt >> 7) & 1)
        cand[8][n - 8] = bool((fmt >> 7) & 1)
        cand[7][8] = bool((fmt >> 6) & 1)
        cand[8][n - 7] = bool((fmt >> 6) & 1)
        for i in range(6):
            bit = bool((fmt >> (5 - i)) & 1)
            cand[5 - i][8] = bit
            cand[8][n - 6 + i] = bit

        score = _qr_penalty_score(cand)
        if score < best_score:
            best_score = score
            best_mat = cand

    assert best_mat is not None
    return best_mat


def render_qr_terminal(
    url: str,
    *,
    ecc: str = "M",
    quiet_zone: int = 4,
    invert: bool = False,
) -> str:
    """Render ``url`` as a scannable Unicode half-block QR code for terminal display.

    Uses ``▀``, ``▄``, ``█``, and `` `` to pack two module rows per terminal line.
    By default (``invert=False``), light modules render as ``█`` and dark modules as
    `` `` so dark-mode terminals display a crisp black-on-white QR code framed by a
    bright quiet zone. Set ``invert=True`` for light-background terminals.
    """
    if quiet_zone < 0:
        raise ValueError("quiet_zone must be non-negative")
    matrix = encode_qr_matrix(url, ecc=ecc)
    n = len(matrix)
    padded_width = n + 2 * quiet_zone

    padded: list[list[bool]] = []
    for _ in range(quiet_zone):
        padded.append([False] * padded_width)
    for row in matrix:
        padded.append([False] * quiet_zone + row + [False] * quiet_zone)
    for _ in range(quiet_zone):
        padded.append([False] * padded_width)

    lines: list[str] = []
    for r in range(0, len(padded), 2):
        top_row = padded[r]
        bot_row = padded[r + 1] if r + 1 < len(padded) else [False] * padded_width
        chars: list[str] = []
        for c in range(padded_width):
            top_on = top_row[c] if invert else not top_row[c]
            bot_on = bot_row[c] if invert else not bot_row[c]
            if top_on and bot_on:
                chars.append("█")
            elif top_on and not bot_on:
                chars.append("▀")
            elif not top_on and bot_on:
                chars.append("▄")
            else:
                chars.append(" ")
        lines.append("".join(chars))
    return "\n".join(lines)


def open_browser_url(url: str, *, enabled: bool = True) -> bool:
    """Best-effort browser launch via ``webbrowser.open``; never crashes on headless hosts."""
    if not enabled or not url:
        return False
    try:
        return bool(webbrowser.open(url))
    except Exception:
        return False


def resolve_verification_url(server: str, pair_resp: dict[str, Any]) -> str | None:
    """Extract or construct the Leeloo Multipass pairing approval URL."""
    for key in ("verificationUrl", "approveUrl", "verification_url", "approve_url"):
        val = pair_resp.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    code = pair_resp.get("userCode") or pair_resp.get("pair_code")
    if isinstance(code, str) and code.strip():
        base = server.strip().rstrip("/")
        return f"{base}{LEELOO_PAIR_UI_PATH}?pair={urllib.parse.quote(code.strip())}"
    return None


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
        self._pending_pairings: dict[str, dict[str, Any]] = {}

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

        verification_url = resolve_verification_url(self.base_url, out)
        if verification_url:
            out.setdefault("verificationUrl", verification_url)

        poll_token = out.get("poll_token")
        if isinstance(poll_token, str) and poll_token:
            self._pending_pairings[poll_token] = {
                "pair_code": pair_code,
                "verificationUrl": verification_url,
                "intervalSeconds": out.get("intervalSeconds"),
            }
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
        poll_interval: float | None = None,
        show_qr: bool = True,
        open_browser: bool = True,
        verification_url: str | None = None,
        pair_code: str | None = None,
    ) -> dict:
        """Display QR/URL, open browser if enabled, and poll until approved or timed out."""
        pending_meta = self._pending_pairings.pop(poll_token, {})
        resolved_code = pair_code or pending_meta.get("pair_code")
        resolved_url = verification_url or pending_meta.get("verificationUrl")
        if not resolved_url and resolved_code:
            resolved_url = resolve_verification_url(
                self.base_url, {"pair_code": resolved_code}
            )

        if resolved_code:
            print(f"Pair code: {resolved_code}")
        if resolved_url:
            print(f"Approve at: {resolved_url}")
            if show_qr:
                print(render_qr_terminal(resolved_url))
            if open_browser:
                open_browser_url(resolved_url, enabled=True)

        interval = (
            float(poll_interval)
            if poll_interval is not None
            else float(pending_meta.get("intervalSeconds") or 3.0)
        )
        deadline = time.monotonic() + timeout_seconds
        while True:
            res = self.pair_poll(poll_token)
            if res.get("status") == "approved":
                return res
            if time.monotonic() >= deadline:
                raise MultipassSyncError("Timed out waiting for pairing code approval")
            time.sleep(max(0.01, interval))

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


def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _find_existing_anthropic_key(tailor_creds_path: Path) -> str | None:
    env_key = _clean_secret_str(os.environ.get("ANTHROPIC_API_KEY"))
    if env_key:
        return env_key
    creds = _read_json_dict(tailor_creds_path)
    return _extract_nested_str(
        creds,
        ("claude", "api_key"),
        ("anthropic", "api_key"),
    )


def _merge_vault_payloads(existing: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(existing)
    for key, val in updates.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_vault_payloads(merged[key], val)
        else:
            merged[key] = val
    return merged


def _build_setup_bundle(anthropic_key: str, tailor_creds_path: Path) -> dict[str, Any]:
    bundle: dict[str, Any] = {
        "anthropic": {"api_key": anthropic_key},
    }
    existing_tailor = _read_json_dict(tailor_creds_path)
    if existing_tailor:
        claude_block = (
            dict(existing_tailor.get("claude"))
            if isinstance(existing_tailor.get("claude"), dict)
            else {}
        )
        claude_block["api_key"] = anthropic_key
        existing_tailor["claude"] = claude_block
        bundle["tailor"] = existing_tailor

    vegavis_key = _clean_secret_str(os.environ.get("VEGAVIS_API_KEY"))
    if vegavis_key:
        bundle["vegavis"] = {"api_key": vegavis_key}

    soma_cfg: dict[str, Any] = {}
    soma_hub_url = _clean_secret_str(os.environ.get("SOMA_HUB_URL"))
    if soma_hub_url:
        soma_cfg["hub_url"] = soma_hub_url
    raw_cap = _clean_secret_str(os.environ.get("SOMA_MONTHLY_CAP_USD"))
    if raw_cap is not None:
        try:
            cap_val = float(raw_cap)
        except ValueError:
            cap_val = -1.0
        if cap_val >= 0:
            soma_cfg["monthly_cap_usd"] = cap_val
    if soma_cfg:
        bundle["soma"] = soma_cfg
    return bundle


def _add_common_pairing_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument("--server", required=True, help="Leeloo Multipass base URL")
    subparser.add_argument(
        "--device-name",
        default=socket.gethostname(),
        help="Human-readable name for this Mac (default: hostname)",
    )
    subparser.add_argument(
        "--device-token",
        default=os.environ.get("MULTIPASS_DEVICE_TOKEN"),
        help="Existing mpd_... token (skips interactive pairing if provided)",
    )
    subparser.add_argument(
        "--token-out",
        type=Path,
        default=None,
        help="Optional path to persist the mpd_... device token (mode 0600)",
    )
    subparser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open verification/console URLs in the browser",
    )
    subparser.add_argument(
        "--no-qr",
        action="store_true",
        help="Do not print the pairing QR code in the terminal",
    )
    subparser.add_argument(
        "--poll-interval",
        type=float,
        default=None,
        help="Optional pairing poll interval in seconds",
    )


def _pair_client_if_needed(
    client: MultipassVaultClient,
    *,
    device_name: str,
    scope: str,
    show_qr: bool,
    open_browser: bool,
    token_out: Path | None,
    poll_interval: float | None = None,
) -> None:
    if client.device_token:
        return
    started = client.pair_start(device_name, scope=scope)
    client.pair_wait(
        started["poll_token"],
        poll_interval=poll_interval,
        show_qr=show_qr,
        open_browser=open_browser,
    )
    print("Device paired successfully.")
    if token_out and client.device_token:
        _write_private_file(token_out, client.device_token + "\n")


def _read_passphrase() -> str:
    return os.environ.get("MULTIPASS_VAULT_PASSPHRASE") or getpass.getpass(
        "Multipass E2EE vault passphrase: "
    )


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m soma.multipass_sync",
        description="Pair with Leeloo Multipass and bootstrap E2EE Soma/Tailor/Vegavis config.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_setup = sub.add_parser(
        "setup",
        help="One-step onboarding: obtain Anthropic key if needed, pair via QR/browser, seed E2EE vault, and materialize local config.",
    )
    _add_common_pairing_args(p_setup)
    p_setup.add_argument(
        "--tailor-creds",
        type=Path,
        default=Path.home() / ".config" / "tailor" / "credentials.json",
        help="Destination Tailor credentials.json path",
    )
    p_setup.add_argument(
        "--env-out",
        type=Path,
        default=Path.home() / ".soma" / "multipass.env",
        help="Destination shell env file (mode 0600)",
    )

    p_boot = sub.add_parser(
        "bootstrap",
        help="Pair a new Mac via QR/browser/short code, pull E2EE vault, and materialize credentials.",
    )
    _add_common_pairing_args(p_boot)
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

    p_push = sub.add_parser(
        "push",
        help="Encrypt a local JSON bundle client-side and upload to /v1/media-sync.",
    )
    _add_common_pairing_args(p_push)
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
    show_qr = not getattr(args, "no_qr", False)
    open_browser = not getattr(args, "no_browser", False)
    poll_interval = getattr(args, "poll_interval", None)

    if args.command == "setup":
        anthropic_key = _find_existing_anthropic_key(args.tailor_creds)
        if not anthropic_key:
            open_browser_url(ANTHROPIC_CONSOLE_KEYS_URL, enabled=open_browser)
            print(
                f"Paste your Anthropic API key from {ANTHROPIC_CONSOLE_KEYS_URL}:"
            )
            anthropic_key = _clean_secret_str(getpass.getpass("ANTHROPIC_API_KEY: "))
            if not anthropic_key:
                raise MultipassSyncError(
                    "A non-empty Anthropic API key is required for setup"
                )

        bundle = _build_setup_bundle(anthropic_key, args.tailor_creds)
        _pair_client_if_needed(
            client,
            device_name=args.device_name,
            scope="read_write",
            show_qr=show_qr,
            open_browser=open_browser,
            token_out=args.token_out,
            poll_interval=poll_interval,
        )
        passphrase = _read_passphrase()
        existing_payload, current_rev = client.pull_vault(passphrase)
        merged_bundle = (
            _merge_vault_payloads(existing_payload, bundle)
            if existing_payload
            else bundle
        )
        push_res = client.push_vault(
            merged_bundle, passphrase, expected_revision=current_rev
        )
        summary = bootstrap_machine_from_vault(
            merged_bundle,
            tailor_creds_path=args.tailor_creds,
            env_out_path=args.env_out,
        )
        print(
            json.dumps(
                {"revision": push_res.get("revision", current_rev + 1), **summary},
                indent=2,
            )
        )
        return 0

    if args.command == "bootstrap":
        _pair_client_if_needed(
            client,
            device_name=args.device_name,
            scope="read",
            show_qr=show_qr,
            open_browser=open_browser,
            token_out=args.token_out,
            poll_interval=poll_interval,
        )
        passphrase = _read_passphrase()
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
        _pair_client_if_needed(
            client,
            device_name=args.device_name,
            scope="read_write",
            show_qr=show_qr,
            open_browser=open_browser,
            token_out=args.token_out,
            poll_interval=poll_interval,
        )
        payload = json.loads(args.bundle.read_text(encoding="utf-8"))
        passphrase = _read_passphrase()
        res = client.push_vault(
            payload, passphrase, expected_revision=args.expected_revision
        )
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
