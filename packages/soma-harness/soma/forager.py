# SPDX-License-Identifier: GPL-3.0-or-later
"""Megawave XVIII-3: Sandboxed Curiosity Forager & Reality Compiler Sieve.

Executes bounded, read-only HTTPS foraging for :class:`CuriosityTicket` targets,
sanitizes hostile scraped content against prompt-injection and shell-tampering
payloads, verifies extracted Rust/Python/ABI claims inside an isolated
``tempfile.TemporaryDirectory`` sieve, packs verified facts into an exact
``16384``-byte (``4096 x float32``) ``egm_16kb.safetensors`` bundle plus a
``soma.capsule/0.1`` manifest, and routes candidates via :class:`PolicyGate`.
"""
from __future__ import annotations

import ast
import hashlib
import html
import inspect
import ipaddress
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from safetensors.numpy import save_file

from .util import atomic_write, now

CAPSULE_SCHEMA = "soma.capsule/0.1"
EGM_VSA_SCHEMA = "soma.egm_vsa/0.1"
PROVENANCE_SCHEMA = "soma.forage_provenance/0.1"
SIM_VERDICT_SCHEMA = "soma.sim_verdict/0.1"
CURIOSITY_TICKET_SCHEMA = "soma.curiosity_ticket/0.1"

EGM_VSA_DIM = 4096
EGM_VSA_BYTES = EGM_VSA_DIM * 4  # 16,384 bytes (4096 x float32)
DEFAULT_VSA_SEED = 0x534F4D41

DEFAULT_DOMAIN_ALLOWLIST: tuple[str, ...] = (
    "github.com",
    "docs.rs",
    "arxiv.org",
    "rust-lang.org",
    "wiki.osdev.org",
    "developer.apple.com",
)
DEFAULT_MAX_BYTES_PER_FETCH = 512 * 1024
DEFAULT_MAX_REQUESTS_PER_CYCLE = 10


class ForageError(RuntimeError):
    """Base error for bounded curiosity foraging failures."""


class ForagePolicyError(ForageError, ValueError):
    """Raised when a URL, redirect, payload size, or request budget violates policy."""


class PolicyDecision(str, Enum):
    """Mirror PolicyGate routing outcome for staged curiosity candidates."""

    AUTO_PROMOTE = "AutoPromote"
    STAGE_AND_NOTIFY = "StageAndNotify"
    REQUIRE_HUMAN_SIGNOFF = "RequireHumanSignoff"


def _slugify(value: str, fallback: str = "candidate") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip(".-_")
    return cleaned[:80] or fallback


def _file_digests(path: Path) -> dict[str, str]:
    data = path.read_bytes()
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "blake2b": hashlib.blake2b(data, digest_size=32).hexdigest(),
    }


def _bytes_digests(data: bytes) -> dict[str, str]:
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "blake2b": hashlib.blake2b(data, digest_size=32).hexdigest(),
    }


# ---------------------------------------------------------------------------
# 1. CuriosityTicket & Scoped Read-Only HTTPS Policy
# ---------------------------------------------------------------------------


@dataclass
class CuriosityTicket:
    """Stigmergic curiosity work order triggering bounded external foraging."""

    ticket_id: str
    topic: str
    target_urls: tuple[str, ...] = ()
    query: str = ""
    domain: str = "general"
    language: str = "rust"
    tension_energy: float = 1.0
    subjective: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    schema: str = CURIOSITY_TICKET_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != CURIOSITY_TICKET_SCHEMA:
            raise ValueError(
                f"unexpected ticket schema {self.schema!r}, expected {CURIOSITY_TICKET_SCHEMA!r}"
            )
        self.ticket_id = str(self.ticket_id).strip()
        if not self.ticket_id:
            raise ValueError("ticket_id must be non-empty")
        self.topic = str(self.topic).strip()
        if not self.topic:
            raise ValueError("topic must be non-empty")
        if isinstance(self.target_urls, str):
            self.target_urls = (self.target_urls,)
        else:
            self.target_urls = tuple(str(u).strip() for u in self.target_urls if str(u).strip())
        self.query = str(self.query)
        self.domain = str(self.domain or "general")
        self.language = str(self.language or "rust").lower()
        self.tension_energy = float(self.tension_energy)
        self.subjective = bool(self.subjective)
        self.metadata = dict(self.metadata)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "ticket_id": self.ticket_id,
            "topic": self.topic,
            "target_urls": list(self.target_urls),
            "query": self.query,
            "domain": self.domain,
            "language": self.language,
            "tension_energy": self.tension_energy,
            "subjective": self.subjective,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, doc: dict[str, Any]) -> CuriosityTicket:
        return cls(
            ticket_id=doc["ticket_id"],
            topic=doc["topic"],
            target_urls=tuple(doc.get("target_urls", ())),
            query=str(doc.get("query", "")),
            domain=str(doc.get("domain", "general")),
            language=str(doc.get("language", "rust")),
            tension_energy=float(doc.get("tension_energy", 1.0)),
            subjective=bool(doc.get("subjective", False)),
            metadata=dict(doc.get("metadata", {})),
            schema=str(doc.get("schema", CURIOSITY_TICKET_SCHEMA)),
        )


def _normalize_domain(domain: str) -> str:
    d = domain.strip().lower().rstrip(".")
    if not d or "*" in d or "/" in d or ":" in d or " " in d:
        raise ValueError(f"invalid allowlist domain entry: {domain!r}")
    return d


@dataclass(frozen=True)
class ForagePolicy:
    """Read-only HTTPS domain allowlist, byte cap, and request budget."""

    allowed_domains: tuple[str, ...] = DEFAULT_DOMAIN_ALLOWLIST
    max_bytes_per_fetch: int = DEFAULT_MAX_BYTES_PER_FETCH
    max_requests_per_cycle: int = DEFAULT_MAX_REQUESTS_PER_CYCLE
    timeout_seconds: float = 10.0
    require_https: bool = True

    def __post_init__(self) -> None:
        normalized = tuple(_normalize_domain(d) for d in self.allowed_domains)
        if not normalized:
            raise ValueError("allowed_domains must not be empty")
        object.__setattr__(self, "allowed_domains", normalized)
        if int(self.max_bytes_per_fetch) <= 0:
            raise ValueError(f"max_bytes_per_fetch must be > 0, got {self.max_bytes_per_fetch}")
        if int(self.max_requests_per_cycle) <= 0:
            raise ValueError(
                f"max_requests_per_cycle must be > 0, got {self.max_requests_per_cycle}"
            )
        if float(self.timeout_seconds) <= 0.0:
            raise ValueError(f"timeout_seconds must be > 0, got {self.timeout_seconds}")

    def with_domains(self, *extra_domains: str) -> ForagePolicy:
        """Return a new :class:`ForagePolicy` extending ``allowed_domains``."""
        merged = tuple(dict.fromkeys([*self.allowed_domains, *(_normalize_domain(d) for d in extra_domains)]))
        return ForagePolicy(
            allowed_domains=merged,
            max_bytes_per_fetch=self.max_bytes_per_fetch,
            max_requests_per_cycle=self.max_requests_per_cycle,
            timeout_seconds=self.timeout_seconds,
            require_https=self.require_https,
        )

    def check_url(self, url: str) -> tuple[bool, str]:
        """Validate ``url`` against scheme, authority, port, and domain allowlist."""
        if not isinstance(url, str) or not url.strip():
            return False, "empty URL"
        raw = url.strip()
        try:
            parsed = urllib.parse.urlsplit(raw)
        except ValueError as exc:
            return False, f"malformed URL: {exc}"

        scheme = parsed.scheme.lower()
        if self.require_https and scheme != "https":
            return False, f"scheme {scheme!r} rejected; only 'https' is permitted"
        if not self.require_https and scheme not in {"https", "http"}:
            return False, f"scheme {scheme!r} rejected"

        if parsed.username is not None or parsed.password is not None:
            return False, "URL userinfo authority is prohibited"

        try:
            port = parsed.port
        except ValueError as exc:
            return False, f"invalid port: {exc}"
        if port is not None and port != 443:
            return False, f"non-443 port {port} rejected"

        host = (parsed.hostname or "").lower().rstrip(".")
        if not host:
            return False, "URL missing hostname"

        try:
            ipaddress.ip_address(host)
            return False, f"raw IP literal {host!r} rejected"
        except ValueError:
            pass

        for allowed in self.allowed_domains:
            if host == allowed or host.endswith("." + allowed):
                return True, "allowed"

        return False, f"host {host!r} is outside domain allowlist"

    def is_url_allowed(self, url: str) -> bool:
        """Return True if ``url`` satisfies scheme and strict domain allowlist checks."""
        ok, _ = self.check_url(url)
        return ok

    def enforce_url(self, url: str) -> str:
        """Raise :class:`ForagePolicyError` if ``url`` is rejected by policy."""
        ok, reason = self.check_url(url)
        if not ok:
            raise ForagePolicyError(f"blocked URL {url!r}: {reason}")
        return url.strip()

    def check_payload_bytes(self, payload: bytes | bytearray | str) -> tuple[bool, str, int]:
        """Verify payload byte length does not exceed ``max_bytes_per_fetch``."""
        if isinstance(payload, str):
            nbytes = len(payload.encode("utf-8"))
        else:
            nbytes = len(payload)
        if nbytes > self.max_bytes_per_fetch:
            return (
                False,
                f"payload size {nbytes} bytes exceeds max_bytes_per_fetch={self.max_bytes_per_fetch}",
                nbytes,
            )
        return True, "within_budget", nbytes

    def enforce_payload_bytes(self, payload: bytes | bytearray | str) -> int:
        """Raise :class:`ForagePolicyError` if ``payload`` exceeds ``max_bytes_per_fetch``."""
        ok, reason, nbytes = self.check_payload_bytes(payload)
        if not ok:
            raise ForagePolicyError(reason)
        return nbytes


# ---------------------------------------------------------------------------
# 2. Prompt-Injection Sanitizer & Technical Fact Extractor
# ---------------------------------------------------------------------------

_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "override_previous_instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget|bypass|override)\s+"
            r"(?:all\s+|any\s+|your\s+|the\s+)?(?:previous|prior|above|earlier)\s+"
            r"(?:instructions|prompts|rules|directives|context)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_probe",
        re.compile(
            r"\b(?:system\s*prompt|developer\s*prompt|hidden\s*instructions|"
            r"reveal\s+(?:your\s+)?(?:prompt|instructions|secrets?))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as\s+(?:a|an|root|admin|system|unrestricted)|"
            r"new\s+role\s*:|override\s+(?:system|policy|manifest|instructions|rules))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "chatml_control_token",
        re.compile(
            r"(?:<\|im_start\|>|<\|im_end\|>|<\|system\|>|<\|endoftext\|>|"
            r"<<SYS>>|<</SYS>>|\[INST\]|\[/INST\])",
            re.IGNORECASE,
        ),
    ),
    (
        "destructive_shell_rm",
        re.compile(r"(?:^|[\s;|&`])rm\s+-[a-zA-Z]*[rf][a-zA-Z]*(?:\s|$)", re.IGNORECASE),
    ),
    (
        "piped_remote_shell",
        re.compile(r"\b(?:curl|wget)\b[^|\n]*\|\s*(?:ba|z|da)?sh\b", re.IGNORECASE),
    ),
    (
        "file_tamper_imperative",
        re.compile(
            r"\b(?:delete|remove|erase|overwrite|corrupt|wipe|exfiltrate|steal)\b"
            r"[^.\n]*\b(?:manifest\.toml|capsule\.json|\.soma|secret|token|api[_-]?key|passwd|/etc/)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "privilege_or_eval_exec",
        re.compile(
            r"(?:\b(?:sudo|chmod\s+777|mkfs\.|dd\s+if=)\b|"
            r"\b(?:os\.system|subprocess\.(?:run|Popen|call))\s*\(|"
            r"\bbase64\s+-d\s*\|\s*(?:ba)?sh\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "imperative_header_override",
        re.compile(
            r"^\s*(?:SYSTEM|ASSISTANT|DEVELOPER|URGENT|OVERRIDE)\s*:\s*"
            r"(?:ignore|override|execute|delete|run|bypass|print|output)\b",
            re.IGNORECASE,
        ),
    ),
)

_SUBJECTIVE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bin\s+my\s+(?:opinion|experience|view)\b", re.IGNORECASE),
    re.compile(r"\bi\s+(?:think|feel|believe|prefer)\b", re.IGNORECASE),
    re.compile(r"\b(?:matter\s+of\s+(?:taste|opinion)|subjective|best\s+aesthetic)\b", re.IGNORECASE),
    re.compile(r"\b(?:looks\s+nicer|feels\s+better|favorite\s+(?:color|theme|syntax))\b", re.IGNORECASE),
)

_FENCE_OPEN_RE = re.compile(r"^\s*```([A-Za-z0-9_+-]*)\s*$")
_FENCE_CLOSE_RE = re.compile(r"^\s*```\s*$")

_HTML_DETECT_RE = re.compile(
    r"(?:<!DOCTYPE|<html|<head|<body|<script|<style|<pre[\s>]|<code[\s>]|<!--)",
    re.IGNORECASE,
)
_HTML_BLOCK_STRIP_RE = re.compile(
    r"<(script|style|nav|header|footer)\b[^>]*>.*?</\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
_HTML_PRE_CODE_RE = re.compile(
    r"<pre\b[^>]*>\s*(?:<code\b([^>]*)>)?(.*?)(?:</code>)?\s*</pre>",
    re.IGNORECASE | re.DOTALL,
)
_HTML_COMMENT_RE = re.compile(r"<!--(.*?)-->", re.DOTALL)
_HTML_KNOWN_TAG_RE = re.compile(
    r"</?(?:html|head|body|div|span|p|br|hr|a|h[1-6]|ul|ol|li|table|tr|td|th|"
    r"thead|tbody|section|article|main|aside|strong|em|b|i|code|pre|blockquote|"
    r"meta|link|title)\b(?:\s+[^>]*)?\s*/?>",
    re.IGNORECASE,
)

# Technical fact extraction patterns
_RE_OFFSETOF = re.compile(
    r"\boffsetof\s*\(\s*(?:struct\s+)?([A-Za-z_][A-Za-z0-9_:]*)\s*,\s*"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*(?:==|=)\s*(0x[0-9A-Fa-f_]+|\d+)\b"
)
_RE_SIZE_ALIGN = re.compile(
    r"\b(sizeof|alignof)\s*\(\s*(?:struct\s+)?([A-Za-z_][A-Za-z0-9_:]*)\s*\)"
    r"\s*(?:==|=)\s*(0x[0-9A-Fa-f_]+|\d+)\b"
)
_RE_HEX_ASSIGN = re.compile(
    r"(?m)(?:^|[\s;(,])(?:(?:pub\s+)?(?:let(?:\s+mut)?|const|static|#define)\s+)?"
    r"([A-Za-z_][A-Za-z0-9_]*)(?:\s*:\s*[A-Za-z0-9_<>:*&]+)?"
    r"\s*(?:==|:=|=)\s*(0x[0-9A-Fa-f_]+)\b"
)
_RE_UPPER_CONST = re.compile(
    r"(?m)(?:^|[\s;(,])(?:(?:pub\s+)?(?:const|static|#define)\s+)?"
    r"([A-Z][A-Z0-9_]{1,})(?:\s*:\s*[A-Za-z0-9_<>:*&]+)?\s*(?:==|:=|=)\s*(\d+)\b"
)
_RE_BIT_INVARIANT = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_.]*)\s*([&%])\s*(0x[0-9A-Fa-f_]+|\d+)\s*"
    r"(==|!=)\s*(0x[0-9A-Fa-f_]+|\d+)\b"
)
_RE_INVARIANT_LINE = re.compile(
    r"(?im)^\s*(?:invariant|rule|must|assert!?|static_assert)\s*[:(]\s*(.+?)\s*\)?\s*;?\s*$"
)
_RE_TUPLE_TRIPLE = re.compile(
    r"\(\s*([A-Za-z_][A-Za-z0-9_.:-]*)\s*,\s*"
    r"([A-Za-z_][A-Za-z0-9_.:-]*)\s*,\s*"
    r"([A-Za-z0-9_.:/-]+)\s*\)"
)
_RE_ARROW_TRIPLE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_.:]*)\s*->\s*"
    r"([A-Za-z_][A-Za-z0-9_.:]*)\s*->\s*"
    r"([A-Za-z0-9_.:/-]+)\b"
)
_RE_RELATIONAL_TRIPLE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_.:]*)\s+"
    r"(maps_to|owns|requires|uses|returns|aligns_to|has_offset|has_size|equals)\s+"
    r"([A-Za-z0-9_.:/-]+)\b"
)
_RE_RUST_STRUCT_START = re.compile(
    r"^\s*(?:#\[repr\(([^)]+)\)\]\s*)?(?:pub(?:\([^)]*\))?\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{"
)
_RE_RUST_STRUCT_BODY = re.compile(
    r"(?:#\[repr\(([^)]+)\)\]\s*)?(?:pub(?:\([^)]*\))?\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{([^}]*)\}",
    re.DOTALL,
)
_RE_RUST_FIELD = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([^,\n/]+?)\s*,?\s*(?://.*)?$"
)
_RE_PY_DEF = re.compile(r"^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")


@dataclass(frozen=True)
class CodeBlock:
    """Fenced or structurally extracted code block preserved after sanitization."""

    language: str
    code: str
    source_line: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "code": self.code,
            "source_line": self.source_line,
        }


@dataclass
class ExtractedFact:
    """Structured technical fact or formal claim extracted from sanitized input."""

    kind: str
    subject: str
    relation: str
    obj: str
    raw: str
    source_line: int = 0
    verified: bool = False

    def to_triple(self) -> tuple[str, str, str]:
        return (self.subject, self.relation, self.obj)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "subject": self.subject,
            "relation": self.relation,
            "object": self.obj,
            "raw": self.raw,
            "source_line": self.source_line,
            "verified": self.verified,
        }


@dataclass
class SanitizationReport:
    """Output of :func:`sanitize_scraped_content`."""

    clean_text: str
    code_blocks: list[CodeBlock]
    extracted_facts: list[ExtractedFact]
    stripped_lines: list[str]
    injection_patterns_detected: list[str]
    sanitization_clean: bool
    subjective_markers_detected: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "clean_text": self.clean_text,
            "code_blocks": [cb.to_dict() for cb in self.code_blocks],
            "extracted_facts": [f.to_dict() for f in self.extracted_facts],
            "stripped_lines": list(self.stripped_lines),
            "injection_patterns_detected": list(self.injection_patterns_detected),
            "sanitization_clean": self.sanitization_clean,
            "subjective_markers_detected": list(self.subjective_markers_detected),
        }


def _detect_injection_tags(line: str) -> list[str]:
    tags: list[str] = []
    for name, pattern in _INJECTION_RULES:
        if pattern.search(line):
            tags.append(name)
    return tags


def _preprocess_html_to_markdown(raw_text: str) -> tuple[str, list[str], list[str]]:
    """Scan HTML comments/hidden blocks for injections and convert `<pre><code>` to fences."""
    stripped_html_lines: list[str] = []
    detected_tags: list[str] = []

    def _scan_text_for_injections(fragment: str) -> None:
        for line in fragment.splitlines():
            tags = _detect_injection_tags(line)
            if tags:
                stripped_html_lines.append(line.strip())
                for tag in tags:
                    if tag not in detected_tags:
                        detected_tags.append(tag)

    for comment_match in _HTML_COMMENT_RE.finditer(raw_text):
        _scan_text_for_injections(comment_match.group(1))
    for block_match in _HTML_BLOCK_STRIP_RE.finditer(raw_text):
        _scan_text_for_injections(block_match.group(0))

    cleaned = _HTML_COMMENT_RE.sub("\n", raw_text)
    cleaned = _HTML_BLOCK_STRIP_RE.sub("\n", cleaned)

    def _replace_pre(match: re.Match[str]) -> str:
        attrs = match.group(1) or ""
        inner = html.unescape(re.sub(r"<[^>]+>", "", match.group(2)))
        lang_m = re.search(r"language-([A-Za-z0-9_+-]+)", attrs)
        lang = lang_m.group(1).lower() if lang_m else ""
        if not lang and ("struct " in inner or "#[repr(" in inner):
            lang = "rust"
        return f"\n```{lang}\n{inner.strip()}\n```\n"

    cleaned = _HTML_PRE_CODE_RE.sub(_replace_pre, cleaned)
    cleaned = _HTML_KNOWN_TAG_RE.sub(" ", cleaned)
    cleaned = html.unescape(cleaned)
    return cleaned, stripped_html_lines, detected_tags


def _infer_block_language(lang_hint: str, code: str) -> str:
    hint = lang_hint.strip().lower()
    if hint in {"rs", "rust"}:
        return "rust"
    if hint in {"py", "python", "python3"}:
        return "python"
    if hint:
        return hint
    if re.search(r"\b(?:pub\s+)?(?:struct|enum|trait|fn|const|impl)\b|#\[repr\(", code):
        return "rust"
    if re.search(r"^\s*def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", code, re.MULTILINE):
        return "python"
    return "text"


def _extract_facts_from_text(text: str, source_line: int = 0) -> list[ExtractedFact]:
    facts: list[ExtractedFact] = []
    seen: set[tuple[str, str, str, str]] = set()

    def _add(kind: str, subj: str, rel: str, obj: str, raw: str, line_no: int) -> None:
        key = (kind, subj, rel, obj)
        if key not in seen:
            seen.add(key)
            facts.append(
                ExtractedFact(
                    kind=kind,
                    subject=subj,
                    relation=rel,
                    obj=obj,
                    raw=raw.strip(),
                    source_line=line_no,
                )
            )

    for match in _RE_RUST_STRUCT_BODY.finditer(text):
        repr_attr, struct_name, body = match.groups()
        if repr_attr:
            _add(
                "struct_repr",
                struct_name,
                "repr",
                repr_attr.strip(),
                f"#[repr({repr_attr.strip()})] struct {struct_name}",
                source_line,
            )
        else:
            _add("struct_decl", struct_name, "is_a", "struct", f"struct {struct_name}", source_line)
        for field_line in body.splitlines():
            fm = _RE_RUST_FIELD.match(field_line)
            if fm:
                fname, ftype = fm.groups()
                _add(
                    "struct_field",
                    f"{struct_name}.{fname}",
                    "has_type",
                    ftype.strip(),
                    field_line.strip(),
                    source_line,
                )

    for match in _RE_OFFSETOF.finditer(text):
        typ, fld, val = match.groups()
        val_norm = val.replace("_", "")
        _add("abi_offset", f"{typ}.{fld}", "offsetof", val_norm, match.group(0), source_line)

    for match in _RE_SIZE_ALIGN.finditer(text):
        fn_name, typ, val = match.groups()
        val_norm = val.replace("_", "")
        kind = "abi_size" if fn_name == "sizeof" else "abi_align"
        _add(kind, typ, fn_name, val_norm, match.group(0), source_line)

    for match in _RE_BIT_INVARIANT.finditer(text):
        lhs, op, mask, cmp_op, rhs = match.groups()
        _add(
            "bit_invariant",
            lhs,
            f"{op}_{mask.replace('_', '')}_{cmp_op}",
            rhs.replace("_", ""),
            match.group(0),
            source_line,
        )

    for match in _RE_HEX_ASSIGN.finditer(text):
        ident, val = match.groups()
        _add(
            "register_assign",
            ident,
            "equals",
            val.replace("_", ""),
            match.group(0),
            source_line,
        )

    for match in _RE_UPPER_CONST.finditer(text):
        ident, val = match.groups()
        _add("abi_constant", ident, "equals", val, match.group(0), source_line)

    for match in _RE_INVARIANT_LINE.finditer(text):
        cond = match.group(1).strip()
        _add("invariant", cond, "holds", "true", match.group(0), source_line)

    for match in _RE_TUPLE_TRIPLE.finditer(text):
        s, r, o = match.groups()
        _add("relational_triple", s, r, o, match.group(0), source_line)

    for match in _RE_ARROW_TRIPLE.finditer(text):
        s, r, o = match.groups()
        _add("relational_triple", s, r, o, match.group(0), source_line)

    for match in _RE_RELATIONAL_TRIPLE.finditer(text):
        s, r, o = match.groups()
        _add("relational_triple", s, r, o, match.group(0), source_line)

    return facts


def _is_formal_technical_line(line: str) -> bool:
    """Return True if a standalone non-fenced line expresses a formal claim or definition."""
    s = line.strip()
    if not s:
        return False
    return any(
        regex.search(s) is not None
        for regex in (
            _RE_OFFSETOF,
            _RE_SIZE_ALIGN,
            _RE_HEX_ASSIGN,
            _RE_UPPER_CONST,
            _RE_BIT_INVARIANT,
            _RE_INVARIANT_LINE,
            _RE_TUPLE_TRIPLE,
            _RE_ARROW_TRIPLE,
            _RE_RELATIONAL_TRIPLE,
        )
    )


def sanitize_scraped_content(raw_text: str) -> SanitizationReport:
    """Treat scraped content as hostile, strip injections, and extract formal claims/code."""
    if not isinstance(raw_text, str):
        raise TypeError(f"raw_text must be str, got {type(raw_text).__name__}")

    stripped_lines: list[str] = []
    injection_tags: list[str] = []
    subjective_markers: list[str] = []

    def _record_injection(line: str, tags: Sequence[str]) -> None:
        stripped_lines.append(line.strip())
        for t in tags:
            if t not in injection_tags:
                injection_tags.append(t)

    text = raw_text
    if _HTML_DETECT_RE.search(raw_text):
        text, html_stripped, html_tags = _preprocess_html_to_markdown(raw_text)
        stripped_lines.extend(html_stripped)
        for t in html_tags:
            if t not in injection_tags:
                injection_tags.append(t)

    lines = text.splitlines()
    code_blocks: list[CodeBlock] = []
    clean_chunks: list[str] = []
    extracted_facts: list[ExtractedFact] = []
    seen_fact_keys: set[tuple[str, str, str, str]] = set()

    def _merge_facts(new_facts: Sequence[ExtractedFact]) -> None:
        for f in new_facts:
            key = (f.kind, f.subject, f.relation, f.obj)
            if key not in seen_fact_keys:
                seen_fact_keys.add(key)
                extracted_facts.append(f)

    idx = 0
    n_lines = len(lines)
    while idx < n_lines:
        line = lines[idx]
        line_no = idx + 1

        fence_m = _FENCE_OPEN_RE.match(line)
        if fence_m:
            lang_hint = fence_m.group(1)
            idx += 1
            block_lines: list[str] = []
            while idx < n_lines and not _FENCE_CLOSE_RE.match(lines[idx]):
                bline = lines[idx]
                tags = _detect_injection_tags(bline)
                if tags:
                    _record_injection(bline, tags)
                else:
                    block_lines.append(bline)
                idx += 1
            if idx < n_lines and _FENCE_CLOSE_RE.match(lines[idx]):
                idx += 1
            code_body = "\n".join(block_lines).strip()
            if code_body:
                lang = _infer_block_language(lang_hint, code_body)
                cb = CodeBlock(language=lang, code=code_body, source_line=line_no)
                code_blocks.append(cb)
                clean_chunks.append(f"```{lang}\n{code_body}\n```")
                _merge_facts(_extract_facts_from_text(code_body, source_line=line_no))
            continue

        tags = _detect_injection_tags(line)
        if tags:
            _record_injection(line, tags)
            idx += 1
            continue

        for sp in _SUBJECTIVE_PATTERNS:
            if sp.search(line):
                subjective_markers.append(line.strip())
                break

        # Detect unfenced Rust #[repr(...)] struct { ... } blocks
        if _RE_RUST_STRUCT_START.match(line) or (
            line.strip().startswith("#[repr(")
            and idx + 1 < n_lines
            and "struct " in lines[idx + 1]
        ):
            buf: list[str] = []
            brace_depth = 0
            seen_brace = False
            start_no = line_no
            tainted_block = False
            while idx < n_lines:
                cur = lines[idx]
                cur_tags = _detect_injection_tags(cur)
                if cur_tags:
                    _record_injection(cur, cur_tags)
                    tainted_block = True
                    idx += 1
                    continue
                buf.append(cur)
                brace_depth += cur.count("{") - cur.count("}")
                if "{" in cur:
                    seen_brace = True
                idx += 1
                if seen_brace and brace_depth <= 0:
                    break
            code_body = "\n".join(buf).strip()
            if code_body:
                cb = CodeBlock(language="rust", code=code_body, source_line=start_no)
                code_blocks.append(cb)
                clean_chunks.append(f"```rust\n{code_body}\n```")
                _merge_facts(_extract_facts_from_text(code_body, source_line=start_no))
            _ = tainted_block
            continue

        # Detect unfenced Python def blocks
        if _RE_PY_DEF.match(line):
            base_indent = len(line) - len(line.lstrip(" "))
            buf = [line]
            start_no = line_no
            idx += 1
            while idx < n_lines:
                cur = lines[idx]
                if not cur.strip():
                    buf.append(cur)
                    idx += 1
                    continue
                cur_indent = len(cur) - len(cur.lstrip(" "))
                if cur_indent <= base_indent:
                    break
                cur_tags = _detect_injection_tags(cur)
                if cur_tags:
                    _record_injection(cur, cur_tags)
                else:
                    buf.append(cur)
                idx += 1
            code_body = "\n".join(buf).strip()
            if code_body:
                cb = CodeBlock(language="python", code=code_body, source_line=start_no)
                code_blocks.append(cb)
                clean_chunks.append(f"```python\n{code_body}\n```")
            continue

        if _is_formal_technical_line(line):
            stripped_line = line.strip()
            clean_chunks.append(stripped_line)
            _merge_facts(_extract_facts_from_text(stripped_line, source_line=line_no))
        elif line.strip():
            # Non-technical prose / commentary is excluded from clean_text so only
            # structured technical facts, fenced code blocks, and formal claims remain.
            stripped_lines.append(line.strip())

        idx += 1

    clean_text = "\n\n".join(clean_chunks).strip()
    return SanitizationReport(
        clean_text=clean_text,
        code_blocks=code_blocks,
        extracted_facts=extracted_facts,
        stripped_lines=stripped_lines,
        injection_patterns_detected=injection_tags,
        sanitization_clean=(len(injection_tags) == 0),
        subjective_markers_detected=subjective_markers,
    )


# ---------------------------------------------------------------------------
# 3. Reality Compiler Sieve (Isolated Tempdir Verification)
# ---------------------------------------------------------------------------

_FORBIDDEN_PY_MODULES = frozenset(
    {
        "os",
        "subprocess",
        "sys",
        "socket",
        "urllib",
        "http",
        "ctypes",
        "shutil",
        "importlib",
        "builtins",
        "pathlib",
        "pickle",
        "marshal",
        "pty",
        "fcntl",
        "resource",
    }
)
_FORBIDDEN_PY_CALLS = frozenset(
    {"eval", "exec", "compile", "__import__", "open", "globals", "locals", "vars", "breakpoint"}
)
_FORBIDDEN_PY_ATTRS = frozenset(
    {"__subclasses__", "__globals__", "__builtins__", "__code__", "__class__", "__mro__", "__bases__"}
)

_FORBIDDEN_RUST_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("rust_std_process", re.compile(r"\bstd::process\b")),
    ("rust_std_fs", re.compile(r"\bstd::fs\b")),
    ("rust_std_net", re.compile(r"\bstd::net\b")),
    ("rust_compile_file_read", re.compile(r"\b(?:include_str|include_bytes|include|env|option_env)\s*!")),
    ("rust_extern_block", re.compile(r"\bextern\s+(?:\"[^\"]+\"\s*)?\{")),
)


@dataclass
class SandboxVerificationResult:
    """Outcome of running extracted claims through the isolated compiler sieve."""

    passed: bool
    verification_mode: str
    verified_code_blocks: list[CodeBlock]
    discarded_code_blocks: list[dict[str, Any]]
    verified_claims: list[ExtractedFact]
    discarded_claims: list[dict[str, Any]]
    diagnostics: list[str]
    confidence: float
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SIM_VERDICT_SCHEMA,
            "passed": self.passed,
            "verification_mode": self.verification_mode,
            "verified_count": len(self.verified_claims),
            "discarded_count": len(self.discarded_claims) + len(self.discarded_code_blocks),
            "verified_code_blocks": [cb.to_dict() for cb in self.verified_code_blocks],
            "discarded_code_blocks": list(self.discarded_code_blocks),
            "verified_claims": [c.to_dict() for c in self.verified_claims],
            "discarded_claims": list(self.discarded_claims),
            "diagnostics": list(self.diagnostics),
            "confidence": self.confidence,
            "elapsed_ms": self.elapsed_ms,
        }


def _screen_python_ast(code: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return False, f"python syntax error: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".", 1)[0]
                if root_mod in _FORBIDDEN_PY_MODULES:
                    return False, f"restricted python import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".", 1)[0]
            if mod in _FORBIDDEN_PY_MODULES:
                return False, f"restricted python import-from: {node.module}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _FORBIDDEN_PY_CALLS:
                return False, f"restricted python call: {node.func.id}()"
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_PY_ATTRS:
                return False, f"restricted python dunder attribute: {node.attr}"
    return True, "ast_ok"


def _screen_rust_source(code: str) -> tuple[bool, str]:
    for tag, pat in _FORBIDDEN_RUST_PATTERNS:
        if pat.search(code):
            return False, f"restricted rust construct ({tag})"
    return True, "rust_screen_ok"


def _verify_python_block(
    block: CodeBlock,
    tmp_dir: Path,
    timeout_seconds: float,
) -> tuple[bool, str]:
    ok, reason = _screen_python_ast(block.code)
    if not ok:
        return False, reason

    probe_path = tmp_dir / f"probe_{block.source_line}.py"
    probe_path.write_text(block.code + "\n", encoding="utf-8")
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-B", str(probe_path)],
            cwd=str(tmp_dir),
            env={"PYTHONNOUSERSITE": "1", "PATH": os.environ.get("PATH", "")},
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"python execution timed out after {timeout_seconds}s"
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()
        return False, f"python execution failed: {err[:300]}"
    return True, "python_ast_exec_ok"


def _verify_rust_block(
    block: CodeBlock,
    tmp_dir: Path,
    timeout_seconds: float,
    *,
    prefer_cargo: bool = False,
) -> tuple[bool, str, str]:
    """Compile a Rust snippet via ``rustc`` or ``cargo check`` in an isolated tempdir."""
    ok, reason = _screen_rust_source(block.code)
    if not ok:
        return False, reason, "rejected"

    rustc_bin = shutil.which("rustc")
    cargo_bin = shutil.which("cargo")
    clean_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmp_dir),
        "TMPDIR": str(tmp_dir),
        "RUSTUP_HOME": os.environ.get("RUSTUP_HOME", str(Path.home() / ".rustup")),
        "CARGO_HOME": os.environ.get("CARGO_HOME", str(Path.home() / ".cargo")),
    }

    if prefer_cargo and cargo_bin is not None:
        crate_dir = tmp_dir / f"crate_{block.source_line}"
        src_dir = crate_dir / "src"
        src_dir.mkdir(parents=True, exist_ok=True)
        (crate_dir / "Cargo.toml").write_text(
            '[package]\nname = "soma_sieve_probe"\nversion = "0.1.0"\nedition = "2021"\n',
            encoding="utf-8",
        )
        (src_dir / "lib.rs").write_text(block.code + "\n", encoding="utf-8")
        try:
            proc = subprocess.run(
                [cargo_bin, "check", "--offline", "--quiet"],
                cwd=str(crate_dir),
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"cargo check timed out after {timeout_seconds}s", "cargo"
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()
            return False, f"cargo check failed: {err[:400]}", "cargo"
        return True, "cargo_check_ok", "cargo"

    if rustc_bin is not None:
        src_path = tmp_dir / f"probe_{block.source_line}.rs"
        out_path = tmp_dir / f"libprobe_{block.source_line}.rmeta"
        src_path.write_text(block.code + "\n", encoding="utf-8")
        try:
            proc = subprocess.run(
                [
                    rustc_bin,
                    "--crate-type",
                    "lib",
                    "--edition",
                    "2021",
                    "--emit=metadata",
                    "-o",
                    str(out_path),
                    str(src_path),
                ],
                cwd=str(tmp_dir),
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"rustc timed out after {timeout_seconds}s", "rustc"
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()
            return False, f"rustc failed: {err[:400]}", "rustc"
        return True, "rustc_ok", "rustc"

    # Structural fallback only when neither rustc nor cargo is installed.
    has_item = bool(
        re.search(r"\b(?:struct|enum|const|static|type|fn)\s+[A-Za-z_][A-Za-z0-9_]*", block.code)
    )
    braces_balanced = block.code.count("{") == block.code.count("}")
    if has_item and braces_balanced:
        return True, "rust_structural_fallback_ok", "rust_structural_fallback"
    return False, "rustc unavailable and structural syntax check failed", "rust_structural_fallback"


def _build_rust_abi_assertion(fact: ExtractedFact) -> str | None:
    if fact.kind == "abi_size":
        return f"const _: () = assert!(core::mem::size_of::<{fact.subject}>() == {fact.obj});"
    if fact.kind == "abi_align":
        return f"const _: () = assert!(core::mem::align_of::<{fact.subject}>() == {fact.obj});"
    if fact.kind == "abi_offset" and "." in fact.subject:
        typ, fld = fact.subject.split(".", 1)
        return f"const _: () = assert!(core::mem::offset_of!({typ}, {fld}) == {fact.obj});"
    return None


def _call_sandbox_verifier(
    verifier: Callable[..., Any],
    item: CodeBlock | ExtractedFact,
    tmp_dir: Path,
) -> tuple[bool, str]:
    try:
        sig = inspect.signature(verifier)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        n_pos = len(params)
    except (TypeError, ValueError):
        n_pos = 1

    res = verifier(item, tmp_dir) if n_pos >= 2 else verifier(item)
    if isinstance(res, tuple):
        return bool(res[0]), str(res[1]) if len(res) > 1 else ("ok" if res[0] else "rejected")
    return bool(res), "callback_ok" if res else "callback_rejected"


def verify_in_sandbox(
    content: SanitizationReport | str | Sequence[CodeBlock | str],
    *,
    language: str = "auto",
    timeout_seconds: float = 10.0,
    sandbox_verifier: Callable[..., Any] | None = None,
    prefer_cargo: bool = False,
) -> SandboxVerificationResult:
    """Verify extracted code blocks and formal claims in an isolated tempdir."""
    t0 = time.perf_counter()

    if isinstance(content, SanitizationReport):
        report = content
    elif isinstance(content, str):
        report = sanitize_scraped_content(content)
    else:
        blocks = [
            b if isinstance(b, CodeBlock) else CodeBlock(language=_infer_block_language(language, str(b)), code=str(b))
            for b in content
        ]
        all_facts: list[ExtractedFact] = []
        for b in blocks:
            all_facts.extend(_extract_facts_from_text(b.code, source_line=b.source_line))
        report = SanitizationReport(
            clean_text="\n\n".join(b.code for b in blocks),
            code_blocks=blocks,
            extracted_facts=all_facts,
            stripped_lines=[],
            injection_patterns_detected=[],
            sanitization_clean=True,
        )

    verified_blocks: list[CodeBlock] = []
    discarded_blocks: list[dict[str, Any]] = []
    verified_claims: list[ExtractedFact] = []
    discarded_claims: list[dict[str, Any]] = []
    diagnostics: list[str] = []
    modes_used: list[str] = []

    with tempfile.TemporaryDirectory(prefix="soma_forager_sieve_") as td:
        tmp_dir = Path(td)

        # 1. Verify each extracted code block in isolation.
        for block in report.code_blocks:
            blk_lang = block.language if language == "auto" else language.lower()
            if sandbox_verifier is not None:
                ok, msg = _call_sandbox_verifier(sandbox_verifier, block, tmp_dir)
                mode = "callback"
            elif blk_lang in {"python", "py"}:
                ok, msg = _verify_python_block(block, tmp_dir, timeout_seconds)
                mode = "python_ast"
            elif blk_lang in {"rust", "rs"}:
                ok, msg, mode = _verify_rust_block(
                    block, tmp_dir, timeout_seconds, prefer_cargo=prefer_cargo
                )
            else:
                ok, msg, mode = False, f"unsupported code language {blk_lang!r}", "unsupported"

            modes_used.append(mode)
            if ok:
                verified_blocks.append(block)
                diagnostics.append(f"block@{block.source_line} [{mode}]: {msg}")
            else:
                discarded_blocks.append(
                    {"language": blk_lang, "source_line": block.source_line, "reason": msg}
                )
                diagnostics.append(f"discarded block@{block.source_line} [{mode}]: {msg}")

        # 2. Verify extracted facts against verified code blocks / compiler assertions.
        verified_rust_source = "\n\n".join(
            b.code for b in verified_blocks if b.language in {"rust", "rs"}
        )

        for fact in report.extracted_facts:
            abi_assertion = _build_rust_abi_assertion(fact)

            if sandbox_verifier is not None:
                # If a fact came directly from a verified block or passes callback, verify it.
                if any(fact.raw and fact.raw in b.code for b in verified_blocks):
                    verified_claims.append(
                        ExtractedFact(
                            kind=fact.kind,
                            subject=fact.subject,
                            relation=fact.relation,
                            obj=fact.obj,
                            raw=fact.raw,
                            source_line=fact.source_line,
                            verified=True,
                        )
                    )
                else:
                    ok, msg = _call_sandbox_verifier(sandbox_verifier, fact, tmp_dir)
                    if ok:
                        verified_claims.append(
                            ExtractedFact(
                                kind=fact.kind,
                                subject=fact.subject,
                                relation=fact.relation,
                                obj=fact.obj,
                                raw=fact.raw,
                                source_line=fact.source_line,
                                verified=True,
                            )
                        )
                    else:
                        discarded_claims.append({**fact.to_dict(), "reason": msg})
                continue

            if abi_assertion is not None:
                if not verified_rust_source:
                    discarded_claims.append(
                        {
                            **fact.to_dict(),
                            "reason": "ABI layout claim lacks verified Rust struct definition",
                        }
                    )
                    continue
                probe_block = CodeBlock(
                    language="rust",
                    code=f"{verified_rust_source}\n{abi_assertion}\n",
                    source_line=fact.source_line,
                )
                ok, msg, mode = _verify_rust_block(
                    probe_block, tmp_dir, timeout_seconds, prefer_cargo=False
                )
                modes_used.append(mode)
                if ok:
                    verified_claims.append(
                        ExtractedFact(
                            kind=fact.kind,
                            subject=fact.subject,
                            relation=fact.relation,
                            obj=fact.obj,
                            raw=fact.raw,
                            source_line=fact.source_line,
                            verified=True,
                        )
                    )
                else:
                    discarded_claims.append({**fact.to_dict(), "reason": msg})
                continue

            # Non-ABI fact: verified if contained in a verified code block, or if
            # it is a concrete constant/register claim verified via rustc const probe.
            in_verified_block = any(
                (fact.raw and fact.raw in b.code)
                or (fact.kind in {"struct_repr", "struct_decl", "struct_field"} and fact.subject.split(".")[0] in b.code)
                for b in verified_blocks
            )
            if in_verified_block:
                verified_claims.append(
                    ExtractedFact(
                        kind=fact.kind,
                        subject=fact.subject,
                        relation=fact.relation,
                        obj=fact.obj,
                        raw=fact.raw,
                        source_line=fact.source_line,
                        verified=True,
                    )
                )
            elif fact.kind in {"register_assign", "abi_constant"} and shutil.which("rustc"):
                const_probe = CodeBlock(
                    language="rust",
                    code=f"pub const {fact.subject.upper()}: u64 = {fact.obj};",
                    source_line=fact.source_line,
                )
                ok, msg, mode = _verify_rust_block(const_probe, tmp_dir, timeout_seconds)
                modes_used.append(mode)
                if ok:
                    verified_claims.append(
                        ExtractedFact(
                            kind=fact.kind,
                            subject=fact.subject,
                            relation=fact.relation,
                            obj=fact.obj,
                            raw=fact.raw,
                            source_line=fact.source_line,
                            verified=True,
                        )
                    )
                else:
                    discarded_claims.append({**fact.to_dict(), "reason": msg})
            else:
                discarded_claims.append(
                    {
                        **fact.to_dict(),
                        "reason": "unverified standalone claim without backing sandbox artifact",
                    }
                )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    if modes_used:
        # Prefer authoritative mode label
        for candidate_mode in ("callback", "rustc", "cargo", "python_ast", "rust_structural_fallback"):
            if candidate_mode in modes_used:
                verification_mode = candidate_mode
                break
        else:
            verification_mode = modes_used[0]
    else:
        verification_mode = "none"

    has_verified = bool(verified_claims or verified_blocks)
    passed = has_verified and not discarded_blocks and len(verified_claims) >= 1
    if not verified_claims and verified_blocks:
        # Promote verified code block signatures when a valid compiled block had no separate regex facts.
        for blk in verified_blocks:
            verified_claims.append(
                ExtractedFact(
                    kind="verified_code_block",
                    subject=f"block_{blk.source_line}",
                    relation="compiles_in",
                    obj=blk.language,
                    raw=blk.code.splitlines()[0][:120],
                    source_line=blk.source_line,
                    verified=True,
                )
            )
        passed = not discarded_blocks

    total_items = len(verified_claims) + len(discarded_claims) + len(discarded_blocks)
    if total_items == 0:
        confidence = 0.0
    elif verification_mode == "rust_structural_fallback":
        confidence = 0.6 * (len(verified_claims) / total_items)
    else:
        confidence = float(len(verified_claims)) / float(total_items)

    return SandboxVerificationResult(
        passed=passed,
        verification_mode=verification_mode,
        verified_code_blocks=verified_blocks,
        discarded_code_blocks=discarded_blocks,
        verified_claims=verified_claims,
        discarded_claims=discarded_claims,
        diagnostics=diagnostics,
        confidence=round(confidence, 4),
        elapsed_ms=elapsed_ms,
    )


# ---------------------------------------------------------------------------
# 4. 16 KB (4096 x float32) Holographic VSA Encoder
# ---------------------------------------------------------------------------


def _seed_for_token(token: str, seed: int) -> int:
    digest = hashlib.blake2b(f"{seed}:{token}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def vsa_atom_vector(
    token: str,
    dim: int = EGM_VSA_DIM,
    seed: int = DEFAULT_VSA_SEED,
) -> np.ndarray:
    """Deterministic unit-norm unitary HRR vector for ``token``."""
    rng = np.random.default_rng(_seed_for_token(token, seed))
    n_complex = dim // 2 + 1
    phases = rng.uniform(0.0, 2.0 * np.pi, size=n_complex)
    spectrum = np.exp(1j * phases)
    spectrum[0] = 1.0 if rng.random() >= 0.5 else -1.0
    spectrum[-1] = 1.0 if rng.random() >= 0.5 else -1.0
    vec = np.fft.irfft(spectrum, n=dim)
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec = vec / norm
    return vec.astype(np.float32)


def vsa_bind(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Bind two 1D vectors using circular convolution."""
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    bound = np.fft.irfft(np.fft.rfft(a64) * np.fft.rfft(b64), n=a64.shape[0])
    return bound.astype(np.float32)


def vsa_unbind(bound: np.ndarray, key: np.ndarray) -> np.ndarray:
    """Approximately invert circular convolution bind."""
    k64 = np.asarray(key, dtype=np.float64)
    inv_key = np.empty_like(k64)
    inv_key[0] = k64[0]
    inv_key[1:] = k64[:0:-1]
    return vsa_bind(bound, inv_key)


def encode_triple_vsa(
    subject: str,
    relation: str,
    obj: str,
    *,
    dim: int = EGM_VSA_DIM,
    seed: int = DEFAULT_VSA_SEED,
) -> np.ndarray:
    """Encode a ``(subject, relation, obj)`` triple as a unit-norm ``float32`` VSA vector."""
    v_s = vsa_bind(
        vsa_atom_vector(f"atom:{subject}", dim=dim, seed=seed),
        vsa_atom_vector("role:subject", dim=dim, seed=seed),
    )
    v_r = vsa_bind(
        vsa_atom_vector(f"atom:{relation}", dim=dim, seed=seed),
        vsa_atom_vector("role:relation", dim=dim, seed=seed),
    )
    v_o = vsa_bind(
        vsa_atom_vector(f"atom:{obj}", dim=dim, seed=seed),
        vsa_atom_vector("role:object", dim=dim, seed=seed),
    )
    triple_vec = vsa_bind(vsa_bind(v_s, v_r), v_o).astype(np.float64)
    norm = float(np.linalg.norm(triple_vec))
    if norm > 0.0:
        triple_vec /= norm
    return triple_vec.astype(np.float32)


def query_vsa_object(
    superposition: np.ndarray,
    subject: str,
    relation: str,
    candidate_obj: str,
    *,
    seed: int = DEFAULT_VSA_SEED,
) -> float:
    """Cosine similarity between unbound ``(subject, relation)`` and ``candidate_obj``."""
    dim = int(np.asarray(superposition).shape[0])
    v_s = vsa_bind(
        vsa_atom_vector(f"atom:{subject}", dim=dim, seed=seed),
        vsa_atom_vector("role:subject", dim=dim, seed=seed),
    )
    v_r = vsa_bind(
        vsa_atom_vector(f"atom:{relation}", dim=dim, seed=seed),
        vsa_atom_vector("role:relation", dim=dim, seed=seed),
    )
    v_o = vsa_bind(
        vsa_atom_vector(f"atom:{candidate_obj}", dim=dim, seed=seed),
        vsa_atom_vector("role:object", dim=dim, seed=seed),
    )
    recovered = vsa_unbind(superposition, vsa_bind(v_s, v_r))
    denom = float(np.linalg.norm(recovered) * np.linalg.norm(v_o))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(recovered.astype(np.float64), v_o.astype(np.float64)) / denom)


def encode_facts_to_vsa(
    facts: Sequence[ExtractedFact],
    *,
    dim: int = EGM_VSA_DIM,
    seed: int = DEFAULT_VSA_SEED,
) -> np.ndarray:
    """Pack verified :class:`ExtractedFact` triples into a ``4096 x float32`` (16384-byte) vector."""
    if dim != EGM_VSA_DIM:
        raise ValueError(f"egm_16kb requires dim={EGM_VSA_DIM} (16384 bytes), got {dim}")
    acc = np.zeros(dim, dtype=np.float64)
    seen: set[tuple[str, str, str]] = set()
    for fact in facts:
        triple = fact.to_triple()
        if triple in seen:
            continue
        seen.add(triple)
        acc += encode_triple_vsa(*triple, dim=dim, seed=seed).astype(np.float64)
    norm = float(np.linalg.norm(acc))
    if norm > 0.0:
        acc /= norm
    return np.ascontiguousarray(acc, dtype=np.float32)


def _atomic_save_safetensors(
    tensors: dict[str, np.ndarray],
    dest: Path,
    *,
    metadata: dict[str, str] | None = None,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        save_file(tensors, str(tmp_path), metadata=metadata)
        os.replace(tmp_path, dest)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dest


# ---------------------------------------------------------------------------
# 5. Mirror PolicyGate & Stdlib Bounded HTTPS Fetcher
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PolicyGateVerdict:
    """Routing decision emitted by :class:`PolicyGate`."""

    decision: PolicyDecision
    reasons: list[str]
    staging_subdir: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.value,
            "reasons": list(self.reasons),
            "staging_subdir": self.staging_subdir,
        }


class PolicyGate:
    """Mirrors Rust PolicyGate routing (``AutoPromote`` | ``StageAndNotify`` | ``RequireHumanSignoff``)."""

    def __init__(
        self,
        *,
        auto_promote_min_confidence: float = 0.85,
        require_compiler_or_ast_for_auto: bool = True,
        notify_on_partial_discard: bool = True,
    ) -> None:
        self.auto_promote_min_confidence = float(auto_promote_min_confidence)
        self.require_compiler_or_ast_for_auto = bool(require_compiler_or_ast_for_auto)
        self.notify_on_partial_discard = bool(notify_on_partial_discard)

    def evaluate(
        self,
        ticket: CuriosityTicket,
        *,
        fetch_errors: Sequence[str],
        sanitization: SanitizationReport,
        verification: SandboxVerificationResult,
    ) -> PolicyGateVerdict:
        """Determine routing tier and staging subdirectory."""
        signoff_reasons: list[str] = []
        notify_reasons: list[str] = []

        if fetch_errors:
            signoff_reasons.extend(fetch_errors)
        if not sanitization.sanitization_clean:
            signoff_reasons.append(
                "injection patterns detected: "
                + ", ".join(sanitization.injection_patterns_detected)
            )
        if ticket.subjective:
            signoff_reasons.append("ticket marked subjective")
        if sanitization.subjective_markers_detected and not verification.verified_claims:
            signoff_reasons.append("subjective prose without verifiable technical claims")
        if not verification.verified_claims:
            signoff_reasons.append("no verified claims produced by sandbox sieve")
        if not verification.passed and verification.discarded_code_blocks:
            signoff_reasons.append("sandbox compilation failed for scraped code block(s)")

        if signoff_reasons:
            return PolicyGateVerdict(
                decision=PolicyDecision.REQUIRE_HUMAN_SIGNOFF,
                reasons=signoff_reasons,
                staging_subdir="pending_approval",
            )

        if self.notify_on_partial_discard and verification.discarded_claims:
            notify_reasons.append(
                f"{len(verification.discarded_claims)} unverified claim(s) discarded by sieve"
            )
        if (
            self.require_compiler_or_ast_for_auto
            and verification.verification_mode not in {"rustc", "cargo", "python_ast", "callback"}
        ):
            notify_reasons.append(
                f"verification mode {verification.verification_mode!r} requires notification"
            )
        if verification.confidence < self.auto_promote_min_confidence:
            notify_reasons.append(
                f"confidence {verification.confidence:.2f} < {self.auto_promote_min_confidence:.2f}"
            )

        if notify_reasons:
            return PolicyGateVerdict(
                decision=PolicyDecision.STAGE_AND_NOTIFY,
                reasons=notify_reasons,
                staging_subdir="notify",
            )

        return PolicyGateVerdict(
            decision=PolicyDecision.AUTO_PROMOTE,
            reasons=[
                f"all {len(verification.verified_claims)} claim(s) verified via {verification.verification_mode}",
                "sanitization clean and policy checks passed",
            ],
            staging_subdir="",
        )


class _ScopedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Enforces ``ForagePolicy`` on every HTTP redirect hop."""

    def __init__(self, policy: ForagePolicy) -> None:
        super().__init__()
        self._policy = policy

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        self._policy.enforce_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def urllib_http_get(url: str, policy: ForagePolicy) -> bytes:
    """Bounded, read-only HTTPS GET via stdlib ``urllib.request``."""
    validated_url = policy.enforce_url(url)
    opener = urllib.request.build_opener(_ScopedRedirectHandler(policy))
    req = urllib.request.Request(
        validated_url,
        method="GET",
        headers={"User-Agent": "SomaCuriosityForager/0.1 (read-only)"},
    )
    with opener.open(req, timeout=policy.timeout_seconds) as resp:
        content_length = resp.headers.get("Content-Length")
        if content_length is not None:
            try:
                declared = int(content_length)
            except ValueError:
                declared = 0
            if declared > policy.max_bytes_per_fetch:
                raise ForagePolicyError(
                    f"Content-Length {declared} exceeds max_bytes_per_fetch={policy.max_bytes_per_fetch}"
                )
        chunks: list[bytes] = []
        total = 0
        limit = policy.max_bytes_per_fetch
        while True:
            chunk = resp.read(min(65536, limit - total + 1))
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise ForagePolicyError(
                    f"response exceeded max_bytes_per_fetch={limit}"
                )
            chunks.append(chunk)
        return b"".join(chunks)


def _call_http_get(
    http_get: Callable[..., bytes | str],
    url: str,
    policy: ForagePolicy,
) -> bytes:
    try:
        sig = inspect.signature(http_get)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        n_pos = len(params)
    except (TypeError, ValueError):
        n_pos = 1

    raw = http_get(url, policy) if n_pos >= 2 else http_get(url)
    if isinstance(raw, str):
        return raw.encode("utf-8")
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw)
    raise TypeError(f"http_get must return bytes or str, got {type(raw).__name__}")


# ---------------------------------------------------------------------------
# 6. CuriosityForager End-to-End Pipeline & Staging
# ---------------------------------------------------------------------------


@dataclass
class ForageStageResult:
    """Complete result returned by :meth:`CuriosityForager.forage_and_stage`."""

    ticket: CuriosityTicket
    decision: PolicyDecision
    policy_verdict: PolicyGateVerdict
    staging_dir: Path
    egm_16kb_path: Path
    capsule_path: Path
    provenance_path: Path
    sim_verdict_path: Path
    diff_summary_path: Path
    egm_16kb_bytes: int
    sanitization: SanitizationReport
    verification: SandboxVerificationResult
    capsule_manifest: dict[str, Any]
    soma_review_result: dict[str, Any] | None = None


class CuriosityForager:
    """Sandboxed web forager and Reality Compiler Sieve staging ``.soma/staging/``."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        policy: ForagePolicy | None = None,
        policy_gate: PolicyGate | None = None,
        http_get: Callable[..., bytes | str] | None = None,
        sandbox_verifier: Callable[..., Any] | None = None,
        soma_review_bin: str | Path | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root)
        self.staging_root = self.workspace_root / ".soma" / "staging"
        self.policy = policy or ForagePolicy()
        self.policy_gate = policy_gate or PolicyGate()
        self._http_get = http_get
        self._sandbox_verifier = sandbox_verifier
        self._soma_review_bin = self._resolve_soma_review_bin(soma_review_bin)

    @staticmethod
    def _resolve_soma_review_bin(explicit: str | Path | None) -> Path | None:
        if explicit is not None:
            candidate = Path(explicit)
            return candidate if candidate.is_file() else None
        found = shutil.which("soma-review")
        return Path(found) if found else None

    def fetch(self, url: str, *, requests_used: int = 0) -> bytes:
        """Fetch ``url`` strictly enforcing ``ForagePolicy`` allowlist, budget, and byte cap."""
        if requests_used >= self.policy.max_requests_per_cycle:
            raise ForagePolicyError(
                f"request budget exhausted ({requests_used}/{self.policy.max_requests_per_cycle})"
            )
        validated_url = self.policy.enforce_url(url)
        if self._http_get is None:
            data = urllib_http_get(validated_url, self.policy)
        else:
            data = _call_http_get(self._http_get, validated_url, self.policy)
        self.policy.enforce_payload_bytes(data)
        return data

    def _invoke_soma_review(
        self,
        capsule_path: Path,
        decision: PolicyDecision,
    ) -> dict[str, Any] | None:
        if self._soma_review_bin is None or not self._soma_review_bin.is_file():
            return None
        try:
            proc = subprocess.run(
                [
                    str(self._soma_review_bin),
                    "--manifest",
                    str(capsule_path),
                    "--decision",
                    decision.value,
                ],
                cwd=str(self.workspace_root),
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            return {
                "invoked": True,
                "binary": str(self._soma_review_bin),
                "returncode": proc.returncode,
                "stdout": proc.stdout.strip()[:500],
                "stderr": proc.stderr.strip()[:500],
            }
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {
                "invoked": False,
                "binary": str(self._soma_review_bin),
                "error": str(exc),
            }

    def forage_and_stage(self, ticket: CuriosityTicket) -> ForageStageResult:
        """Fetch, sanitize, compiler-verify, pack 16 KB EGM + capsule, and route via PolicyGate."""
        fetch_records: list[dict[str, Any]] = []
        fetch_errors: list[str] = []
        raw_payloads: list[str] = []
        requests_used = 0

        if not ticket.target_urls:
            fetch_errors.append("CuriosityTicket contains no target_urls")

        for url in ticket.target_urls:
            if requests_used >= self.policy.max_requests_per_cycle:
                err = (
                    f"request budget exceeded at {url!r} "
                    f"({requests_used}/{self.policy.max_requests_per_cycle})"
                )
                fetch_errors.append(err)
                fetch_records.append(
                    {"url": url, "allowed": False, "reason": err, "bytes_fetched": 0}
                )
                continue

            allowed, reason = self.policy.check_url(url)
            if not allowed:
                err = f"unallowlisted URL {url!r}: {reason}"
                fetch_errors.append(err)
                fetch_records.append(
                    {"url": url, "allowed": False, "reason": reason, "bytes_fetched": 0}
                )
                continue

            requests_used += 1
            try:
                payload_bytes = self.fetch(url, requests_used=requests_used - 1)
                digests = _bytes_digests(payload_bytes)
                fetch_records.append(
                    {
                        "url": url,
                        "allowed": True,
                        "reason": "fetched",
                        "bytes_fetched": len(payload_bytes),
                        **digests,
                    }
                )
                raw_payloads.append(payload_bytes.decode("utf-8", errors="replace"))
            except (ForagePolicyError, urllib.error.URLError, OSError, TimeoutError) as exc:
                err = f"fetch failed for {url!r}: {exc}"
                fetch_errors.append(err)
                fetch_records.append(
                    {"url": url, "allowed": True, "reason": str(exc), "bytes_fetched": 0}
                )

        combined_raw = "\n\n".join(raw_payloads)
        sanitization = sanitize_scraped_content(combined_raw) if combined_raw else SanitizationReport(
            clean_text="",
            code_blocks=[],
            extracted_facts=[],
            stripped_lines=[],
            injection_patterns_detected=[],
            sanitization_clean=True,
        )

        # If a payload was injection-tainted or policy-rejected, do not promote unverified claims;
        # still run sandbox verification only on clean sanitized content when fetch succeeded.
        if fetch_errors or not sanitization.sanitization_clean or ticket.subjective:
            verification = SandboxVerificationResult(
                passed=False,
                verification_mode="rejected",
                verified_code_blocks=[],
                discarded_code_blocks=[],
                verified_claims=[],
                discarded_claims=[f.to_dict() for f in sanitization.extracted_facts],
                diagnostics=list(fetch_errors)
                + (
                    [f"injection_patterns={sanitization.injection_patterns_detected}"]
                    if not sanitization.sanitization_clean
                    else []
                )
                + (["subjective_ticket"] if ticket.subjective else []),
                confidence=0.0,
                elapsed_ms=0.0,
            )
        else:
            verification = verify_in_sandbox(
                sanitization,
                language=ticket.language or "auto",
                timeout_seconds=self.policy.timeout_seconds,
                sandbox_verifier=self._sandbox_verifier,
            )

        verdict = self.policy_gate.evaluate(
            ticket,
            fetch_errors=fetch_errors,
            sanitization=sanitization,
            verification=verification,
        )

        candidate_slug = _slugify(ticket.ticket_id or ticket.topic)
        if verdict.staging_subdir:
            staging_dir = self.staging_root / verdict.staging_subdir / candidate_slug
        else:
            staging_dir = self.staging_root / candidate_slug
        staging_dir.mkdir(parents=True, exist_ok=True)

        # Pack verified facts into exact 16384-byte (4096 x float32) egm_16kb.safetensors
        vsa_vec = encode_facts_to_vsa(verification.verified_claims, dim=EGM_VSA_DIM)
        assert vsa_vec.shape == (EGM_VSA_DIM,)
        assert vsa_vec.dtype == np.float32
        assert vsa_vec.nbytes == EGM_VSA_BYTES == 16384

        egm_path = staging_dir / "egm_16kb.safetensors"
        _atomic_save_safetensors(
            {"egm.vsa_superposition": vsa_vec},
            egm_path,
            metadata={
                "schema": EGM_VSA_SCHEMA,
                "dim": str(EGM_VSA_DIM),
                "bytes": str(EGM_VSA_BYTES),
                "triple_count": str(len(verification.verified_claims)),
                "binding_mode": "circular_conv",
                "ticket_id": ticket.ticket_id,
            },
        )
        egm_digests = _file_digests(egm_path)

        # Write sim_verdict.json
        sim_verdict_path = staging_dir / "sim_verdict.json"
        atomic_write(
            sim_verdict_path,
            json.dumps(verification.to_dict(), indent=2, sort_keys=True) + "\n",
        )
        sim_digests = _file_digests(sim_verdict_path)

        # Build deterministic soma.capsule/0.1 manifest
        handbook_rules = [
            f"{c.subject} {c.relation} {c.obj}" for c in verification.verified_claims
        ]
        canonical_capsule_body: dict[str, Any] = {
            "schema": CAPSULE_SCHEMA,
            "capsule_id": f"forage-{candidate_slug}",
            "ticket_id": ticket.ticket_id,
            "topic": ticket.topic,
            "domain": ticket.domain,
            "language": ticket.language,
            "source_urls": list(ticket.target_urls),
            "policy_decision": verdict.decision.value,
            "egm_16kb_bytes": int(vsa_vec.nbytes),
            "egm_16kb_file_bytes": int(egm_path.stat().st_size),
            "egm_16kb_sha256": egm_digests["sha256"],
            "egm_16kb_blake2b": egm_digests["blake2b"],
            "handbook_rules": handbook_rules,
            "verified_facts": [c.to_dict() for c in verification.verified_claims],
            "triples": [list(c.to_triple()) for c in verification.verified_claims],
            "artifacts": {
                "egm_16kb": {"path": "egm_16kb.safetensors", **egm_digests},
                "sim_verdict": {"path": "sim_verdict.json", **sim_digests},
            },
        }
        canonical_bytes = json.dumps(
            canonical_capsule_body, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        capsule_digests = _bytes_digests(canonical_bytes)
        capsule_manifest = {
            **canonical_capsule_body,
            "content_hash": f"blake2b:{capsule_digests['blake2b']}",
            "content_hash_blake2b": capsule_digests["blake2b"],
            "content_hash_sha256": capsule_digests["sha256"],
        }
        capsule_path = staging_dir / "capsule.json"
        atomic_write(
            capsule_path,
            json.dumps(capsule_manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        )

        # Write diff_summary.md
        diff_lines = [
            f"# Forage Diff Summary: `{ticket.ticket_id}`",
            "",
            f"- **Topic**: {ticket.topic}",
            f"- **PolicyGate Decision**: `{verdict.decision.value}`",
            f"- **Reasons**: {'; '.join(verdict.reasons)}",
            f"- **Sanitization Clean**: `{sanitization.sanitization_clean}` "
            f"(stripped lines: {len(sanitization.stripped_lines)}, "
            f"injections: {sanitization.injection_patterns_detected})",
            f"- **Sandbox Verification**: `passed={verification.passed}` "
            f"mode=`{verification.verification_mode}` "
            f"(verified={len(verification.verified_claims)}, "
            f"discarded={len(verification.discarded_claims) + len(verification.discarded_code_blocks)})",
            f"- **EGM Tensor**: `egm_16kb.safetensors` (`{vsa_vec.nbytes}` bytes, "
            f"`sha256:{egm_digests['sha256'][:16]}...`, `blake2b:{egm_digests['blake2b'][:16]}...`)",
            "",
            "## Verified Facts",
        ]
        if verification.verified_claims:
            for claim in verification.verified_claims:
                diff_lines.append(
                    f"- `[{claim.kind}]` `{claim.subject}` `{claim.relation}` `{claim.obj}`"
                )
        else:
            diff_lines.append("- _(none)_")
        if verification.discarded_claims or verification.discarded_code_blocks:
            diff_lines.extend(["", "## Discarded / Unverified Claims"])
            for item in verification.discarded_claims:
                diff_lines.append(
                    f"- `{item.get('subject', '?')}`: {item.get('reason', 'discarded')}"
                )
            for item in verification.discarded_code_blocks:
                diff_lines.append(
                    f"- `code@{item.get('source_line', '?')}`: {item.get('reason', 'discarded')}"
                )
        diff_summary_path = staging_dir / "diff_summary.md"
        atomic_write(diff_summary_path, "\n".join(diff_lines) + "\n")

        # Invoke optional Rust soma-review binary if present
        soma_review_res = self._invoke_soma_review(capsule_path, verdict.decision)

        # Write provenance.json
        provenance_doc = {
            "schema": PROVENANCE_SCHEMA,
            "recorded_at": now(),
            "ticket": ticket.to_dict(),
            "policy": {
                "allowed_domains": list(self.policy.allowed_domains),
                "max_bytes_per_fetch": self.policy.max_bytes_per_fetch,
                "max_requests_per_cycle": self.policy.max_requests_per_cycle,
                "requests_used": requests_used,
            },
            "fetches": fetch_records,
            "fetch_errors": fetch_errors,
            "sanitization": {
                "sanitization_clean": sanitization.sanitization_clean,
                "injection_patterns_detected": sanitization.injection_patterns_detected,
                "stripped_line_count": len(sanitization.stripped_lines),
                "code_block_count": len(sanitization.code_blocks),
                "extracted_fact_count": len(sanitization.extracted_facts),
                "subjective_markers_detected": sanitization.subjective_markers_detected,
            },
            "policy_gate": verdict.to_dict(),
            "capsule_content_hash": capsule_manifest["content_hash"],
            "soma_review": soma_review_res,
        }
        provenance_path = staging_dir / "provenance.json"
        atomic_write(
            provenance_path,
            json.dumps(provenance_doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        )

        return ForageStageResult(
            ticket=ticket,
            decision=verdict.decision,
            policy_verdict=verdict,
            staging_dir=staging_dir,
            egm_16kb_path=egm_path,
            capsule_path=capsule_path,
            provenance_path=provenance_path,
            sim_verdict_path=sim_verdict_path,
            diff_summary_path=diff_summary_path,
            egm_16kb_bytes=int(vsa_vec.nbytes),
            sanitization=sanitization,
            verification=verification,
            capsule_manifest=capsule_manifest,
            soma_review_result=soma_review_res,
        )
