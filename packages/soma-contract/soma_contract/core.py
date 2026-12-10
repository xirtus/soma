# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import math
import tomllib
from decimal import Decimal
from importlib import resources
from pathlib import Path
from typing import Any, Iterable

import blake3
import jsonschema

CONTRACT_VERSION = "0.2"  # the newest frozen version, which writers use; the reader reads every version in VERSIONS
# Every version this reader speaks, with its document kinds. A draft version is read only when the caller
# asks for it (allow_draft=True): its field names may still change. 0.2 was frozen on 2026-12-06.
VERSIONS = {
    "0.1": ("manifest", "epoch", "craft", "receipt", "eval_report"),
    "0.2": ("manifest", "epoch", "craft", "receipt", "eval_report", "base"),
    "0.3": ("manifest", "epoch", "craft", "receipt", "eval_report", "base", "egm", "weights"),
}
# 0.3 (weights inside .soma, docs/soma-weights-v0.3-proposal.md) is a draft.
DRAFT_VERSIONS: frozenset[str] = frozenset({"0.3"})
KINDS = VERSIONS[CONTRACT_VERSION]
_SIG_DOMAIN = b"soma-sig-v0.1:"


class ContractError(ValueError):
    """A document or bundle does not satisfy the contract."""


# ---------------------------------------------------------------- canonical JSON

def _num(x: float) -> str:
    """ECMAScript Number-to-String, as RFC 8785 requires."""
    if not math.isfinite(x):
        raise ContractError("NaN and Infinity are not allowed")
    if x == 0:
        return "0"
    sign = "-" if x < 0 else ""
    d = Decimal(repr(abs(x)))
    digits = "".join(map(str, d.as_tuple().digits)).rstrip("0") or "0"
    n = len(d.as_tuple().digits) + d.as_tuple().exponent  # position of the decimal point
    k = len(digits)
    if k <= n <= 21:
        return sign + digits + "0" * (n - k)
    if 0 < n <= 21:
        return sign + digits[:n] + "." + digits[n:]
    if -6 < n <= 0:
        return sign + "0." + "0" * (-n) + digits
    e = n - 1
    mant = digits[0] + ("." + digits[1:] if k > 1 else "")
    return f"{sign}{mant}e{'+' if e >= 0 else '-'}{abs(e)}"


def _canon(v: Any) -> str:
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return _num(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(_canon(i) for i in v) + "]"
    if isinstance(v, dict):
        for k in v:
            if not isinstance(k, str):
                raise ContractError("object keys must be strings")
        keys = sorted(v, key=lambda s: s.encode("utf-16-be"))
        return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + _canon(v[k]) for k in keys) + "}"
    raise ContractError(f"type {type(v).__name__} is not allowed (use strings for timestamps)")


def canonical_json(doc: Any) -> bytes:
    """RFC 8785 (JCS) canonical JSON, UTF-8 encoded."""
    return _canon(doc).encode("utf-8")


# ---------------------------------------------------------------- hashing

def hash_bytes(b: bytes) -> str:
    return "blake3:" + blake3.blake3(b).hexdigest()


def hash_file(path: str | Path) -> str:
    h = blake3.blake3(max_threads=blake3.blake3.AUTO)
    p = Path(path)
    if p.stat().st_size == 0:
        return "blake3:" + h.hexdigest()
    h.update_mmap(p)
    return "blake3:" + h.hexdigest()


def content_hash(doc: dict) -> str:
    """Hash of a contract document: canonical JSON of the document without its top-level `signature`."""
    return hash_bytes(canonical_json({k: v for k, v in doc.items() if k != "signature"}))


def list_files(root: str | Path, exclude: Iterable[str] = ()) -> list[dict]:
    """File entries {path,size,hash} for every regular file under root, sorted by path.

    Skips dotfiles and dot-directories, and any top-level name in `exclude`.
    Symlinks are rejected: a bundle must be self-contained.
    """
    root = Path(root)
    ex = set(exclude)
    out = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if any(part.startswith(".") for part in rel.parts) or rel.parts[0] in ex:
            continue
        if p.is_symlink():
            raise ContractError(f"symlink not allowed: {rel}")
        if p.is_file():
            out.append({"path": rel.as_posix(), "size": p.stat().st_size, "hash": hash_file(p)})
    out.sort(key=lambda e: e["path"].encode("utf-8"))
    return out


def tree_hash(root: str | Path) -> str:
    """Hash of a directory (handbooks, any folder): canonical JSON of its sorted file entries.
    For a base model folder use base_hash, which leaves out base.toml and weights.toml."""
    root = Path(root)
    if root.is_file():
        return hash_file(root)
    entries = list_files(root)
    if not entries:
        raise ContractError(f"no files under {root}")
    return hash_bytes(canonical_json(entries))


# Documents that sit beside a base model's weights and describe them (A2, and weights.toml in the 0.3 draft).
# base.toml states the folder's hash, so it cannot be part of that hash.
BASE_SIDE_DOCUMENTS = ("base.toml", "weights.toml")


def base_hash(root: str | Path) -> str:
    """`[base].hash` of a base model folder: its tree hash without the side documents at its top level
    (base.toml, weights.toml). Equal to tree_hash for a folder that has neither."""
    root = Path(root)
    if root.is_file():
        return hash_file(root)
    entries = list_files(root, exclude=BASE_SIDE_DOCUMENTS)
    if not entries:
        raise ContractError(f"no files under {root}")
    return hash_bytes(canonical_json(entries))


# ---------------------------------------------------------------- load / validate

def _schema(kind: str, version: str = CONTRACT_VERSION) -> dict:
    sub = "" if version == "0.1" else f"v{version}/"
    return json.loads(resources.files("soma_contract").joinpath(f"schemas/{sub}{kind}.schema.json").read_text())


def version_of(doc: dict, allow_draft: bool = False) -> tuple[str, str]:
    """(kind, version) of a document, if this reader speaks that version."""
    s = doc.get("schema", "") if isinstance(doc, dict) else ""
    if not isinstance(s, str) or not s.startswith("soma.") or "/" not in s:
        raise ContractError(f"missing or malformed schema field: {s!r}")
    kind, ver = s[5:].split("/", 1)
    if ver not in VERSIONS:
        raise ContractError(f"unsupported contract version {ver} (this reader speaks {', '.join(VERSIONS)})")
    if ver in DRAFT_VERSIONS and not allow_draft:
        raise ContractError(f"unsupported contract version {ver}: it is a draft, read only with allow_draft")
    if kind not in VERSIONS[ver]:
        raise ContractError(f"unknown document kind: {kind}")
    return kind, ver


def kind_of(doc: dict, allow_draft: bool = False) -> str:
    return version_of(doc, allow_draft)[0]


def check(doc: dict, allow_draft: bool = False) -> tuple[str, list[tuple[str, str, str]]]:
    """Every way a document breaks the contract, as (rule, path, message); rule is 'schema' for a schema
    error, else a rule id from CONTRACT.md (v0.2). Rules run only once the schema passes. Raises
    ContractError if the version or kind is not one this reader speaks."""
    kind, ver = version_of(doc, allow_draft)
    v = jsonschema.Draft202012Validator(_schema(kind, ver))
    errs = sorted(v.iter_errors(doc), key=lambda e: list(map(str, e.absolute_path)))
    issues = [("schema", "/".join(map(str, e.absolute_path)), e.message) for e in errs]
    if not issues and ver != "0.1":
        from .rules import rule_errors

        issues = rule_errors(doc, kind)
    return kind, issues


def validate(doc: dict, kind: str | None = None, allow_draft: bool = False) -> str:
    """Validate against the schema of the document's version, and the rules of v0.2. Returns the kind."""
    actual, issues = check(doc, allow_draft)
    if kind and kind != actual:
        raise ContractError(f"expected a {kind} document, got {actual}")
    if issues:
        msg = "; ".join(f"{p or '<root>'}: {m}" if r == "schema" else f"[{r}] {p}: {m}" for r, p, m in issues[:8])
        raise ContractError(f"invalid {actual}: {msg}")
    return actual


def load(path: str | Path, kind: str | None = None, allow_draft: bool = False) -> dict:
    """Read a .toml or .json contract document and validate it."""
    p = Path(path)
    try:
        doc = tomllib.loads(p.read_text("utf-8")) if p.suffix == ".toml" else json.loads(p.read_text("utf-8"))
    except (tomllib.TOMLDecodeError, json.JSONDecodeError) as e:
        raise ContractError(f"{p}: {e}") from e
    validate(doc, kind, allow_draft)
    return doc


# ---------------------------------------------------------------- crafts

CRAFT_EXCLUDE = ("craft.toml", "receipts")


def build_craft_files(craft_dir: str | Path) -> list[dict]:
    """The `files` array for a craft directory (everything except craft.toml and receipts/)."""
    return list_files(craft_dir, exclude=CRAFT_EXCLUDE)


def craft_hash(craft_dir: str | Path, allow_draft: bool = False) -> str:
    return content_hash(load(Path(craft_dir) / "craft.toml", "craft", allow_draft))


_UNSAFE_SUFFIXES = (".pkl", ".pickle", ".pt", ".pth", ".bin", ".ckpt", ".py", ".pyc", ".so", ".dylib", ".sh", ".joblib")


def verify_craft_dir(craft_dir: str | Path, expect_hash: str | None = None, base_hash: str | None = None,
                     allow_draft: bool = False) -> dict:
    """Check a craft directory is exactly what its craft.toml says. Returns the parsed craft.toml."""
    d = Path(craft_dir)
    doc = load(d / "craft.toml", "craft", allow_draft)
    if expect_hash and content_hash(doc) != expect_hash:
        raise ContractError(f"{d.name}: craft hash {content_hash(doc)} != expected {expect_hash}")
    if base_hash and doc["base"]["hash"] != base_hash:
        raise ContractError(f"{d.name}: built for base {doc['base']['hash']}, not {base_hash}")
    declared = {f["path"]: f for f in doc["files"]}
    if len(declared) != len(doc["files"]):
        raise ContractError(f"{d.name}: duplicate file paths")
    for path in declared:
        if path.lower().endswith(_UNSAFE_SUFFIXES):
            raise ContractError(f"{d.name}: {path}: executable or pickle-capable formats are not allowed in a craft")
    actual = {f["path"]: f for f in build_craft_files(d)}
    if missing := sorted(set(declared) - set(actual)):
        raise ContractError(f"{d.name}: missing files: {missing}")
    if extra := sorted(set(actual) - set(declared)):
        raise ContractError(f"{d.name}: undeclared files: {extra}")
    for path, f in declared.items():
        a = actual[path]
        if a["size"] != f["size"] or a["hash"] != f["hash"]:
            raise ContractError(f"{d.name}: {path}: content does not match craft.toml")
    if "signature" in doc:
        verify_signature(doc)
    return doc


# ---------------------------------------------------------------- signatures

def _sig_message(doc: dict) -> bytes:
    return _SIG_DOMAIN + doc["schema"].encode() + b":" + bytes.fromhex(content_hash(doc)[7:])


def sign(doc: dict, private_key_hex: str) -> dict:
    """Return a copy of doc with an Ed25519 `signature` table. Needs the `cryptography` package."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives import serialization as s

    key = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(private_key_hex))
    pub = key.public_key().public_bytes(s.Encoding.Raw, s.PublicFormat.Raw).hex()
    out = {k: v for k, v in doc.items() if k != "signature"}
    out["signature"] = {"alg": "ed25519", "public_key": "ed25519:" + pub, "value": key.sign(_sig_message(out)).hex()}
    return out


def verify_signature(doc: dict, trusted_keys: Iterable[str] | None = None) -> str:
    """Verify doc's signature; returns the signer's public key. Raises ContractError otherwise."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    sig = doc.get("signature")
    if not sig:
        raise ContractError("document is not signed")
    if trusted_keys is not None and sig["public_key"] not in set(trusted_keys):
        raise ContractError(f"signer {sig['public_key']} is not trusted")
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(sig["public_key"][8:])).verify(
            bytes.fromhex(sig["value"]), _sig_message(doc)
        )
    except (InvalidSignature, ValueError) as e:
        raise ContractError("bad signature") from e
    return sig["public_key"]


# ---------------------------------------------------------------- receipts

def evaluate_gate(baseline: dict, candidate: dict, primary_metric: str, min_delta: float, max_regression: float) -> tuple[bool, list[str]]:
    """The v0.1 gate rule. Returns (passed, reasons for failure)."""
    reasons = []
    if primary_metric not in baseline or primary_metric not in candidate:
        return False, [f"primary metric {primary_metric!r} missing from results"]
    eps = 1e-12
    delta = candidate[primary_metric] - baseline[primary_metric]
    if delta + eps < min_delta:
        reasons.append(f"{primary_metric}: gained {delta:+.4f}, needs {min_delta:+.4f}")
    for m, b in sorted(baseline.items()):
        if m == primary_metric:
            continue
        if m not in candidate:
            reasons.append(f"{m}: missing from candidate")
        elif b - candidate[m] > max_regression + eps:
            reasons.append(f"{m}: dropped {b - candidate[m]:.4f}, limit {max_regression:.4f}")
    return not reasons, reasons


def build_receipt(*, subject: dict, base: dict, baseline_report: dict, candidate_report: dict, primary_metric: str,
                  min_delta: float, max_regression: float, verifier_id: str, level: str = "self", issued_at: str,
                  reproduce: dict | None = None) -> dict:
    """Compose a receipt from a baseline and a candidate eval report of the same suite."""
    for r in (baseline_report, candidate_report):
        validate(r, "eval_report")
    if baseline_report["suite"] != candidate_report["suite"]:
        raise ContractError("baseline and candidate reports are from different suites")
    b, c = baseline_report["metrics"], candidate_report["metrics"]
    passed, reasons = evaluate_gate(b, c, primary_metric, min_delta, max_regression)
    receipt = {
        "schema": "soma.receipt/0.1",
        "subject": subject,
        "base": base,
        "suite": candidate_report["suite"],
        "attestation": {"level": level, "verifier_id": verifier_id, "sandbox": candidate_report["environment"]["sandbox"]},
        "results": {"primary_metric": primary_metric, "baseline": b, "candidate": c,
                    "baseline_report": content_hash(baseline_report), "candidate_report": content_hash(candidate_report)},
        "gate": {"passed": passed, "policy": {"min_delta": min_delta, "max_regression": max_regression}},
        "issued_at": issued_at,
    }
    if reasons:
        receipt["gate"]["reasons"] = reasons
    if reproduce:
        receipt["reproduce"] = reproduce
    validate(receipt, "receipt")
    return receipt


def check_receipt_matches(receipt: dict, *, subject_hash: str, base_hash: str, allow_draft: bool = False) -> None:
    """A receipt only counts for the exact subject and base it names, and its gate must be self-consistent."""
    validate(receipt, "receipt", allow_draft)
    if receipt["subject"]["hash"] != subject_hash:
        raise ContractError("receipt is for a different subject")
    if receipt["base"]["hash"] != base_hash:
        raise ContractError("receipt was measured on a different base")
    r, g = receipt["results"], receipt["gate"]
    ok, _ = evaluate_gate(r["baseline"], r["candidate"], r["primary_metric"], g["policy"]["min_delta"], g["policy"]["max_regression"])
    if g["passed"] and not ok:
        raise ContractError("receipt says the gate passed but its own numbers do not satisfy its policy")
