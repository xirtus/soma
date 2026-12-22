#!/usr/bin/env python3
"""Tier-1 Causal Failure Wiki (Python MVP for SOMA rounds 31+).

The wiki is an append-only memory of *failed* experiments and the structural
knob regions they closed.  It is deliberately independent of
``.soma/manifest.toml``: rolling back the skill manifest must never roll back a
failure lesson (hard invariant #6).

Layout (root: ``.soma/failure_wiki``)::

    manifest.toml                 monotonic epoch + BLAKE3 root of all records
    incidents/<incident_id>.toml  immutable; id = BLAKE3(candidate_hash ||
                                  task_id || step_hash)
    patterns/<pattern_id>.toml    immutable; id = BLAKE3(task_cluster ||
                                  root_cause_tag || step_sig)

Records are written with temp-file + ``os.replace`` so a reader sees either the
old manifest or a complete new one (the 1 ms atomic-rename property).  Any
attempt to change an already-written record raises :class:`WikiImmutableError`.
The manifest ``epoch`` only ever moves forward.

``verify_proposal_citations`` is the pre-eval gate: a proposal must name the
current ``wiki_root``, cite every pattern relevant to its ``task_cluster``
(plus any specific cited task ids), and must not re-enter a dead
``(mechanism, adapter_set, alpha_band)`` region.  The dead-region rule is
structural: prose cannot unlock a closed region; only a different mechanism
does.

Run ``python3 failure_wiki.py verify --wiki DIR --proposal FILE`` or
``python3 failure_wiki.py show --wiki DIR`` from the command line.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:  # ``blake3`` is installed in the soma venvs; never silently substitute another hash.
    import blake3 as _blake3
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "failure_wiki needs the BLAKE3 Python package (pip install blake3); "
        "do not substitute a non-BLAKE3 hash for content addressing"
    ) from exc


MANIFEST_SCHEMA = "soma.failure_wiki.manifest/0.1"
INCIDENT_SCHEMA = "soma.failure_wiki.incident/0.1"
PATTERN_SCHEMA = "soma.failure_wiki.pattern/0.1"
ROOT_RULE = "soma.failure_wiki.root/1"


class WikiError(Exception):
    """Base class for wiki gate failures."""


class WikiIntegrityError(WikiError):
    """The on-disk wiki does not match its manifest / id recipes."""


class WikiImmutableError(WikiError):
    """Attempt to rewrite an existing incident or pattern."""


def b3_bytes(data: bytes) -> str:
    return "blake3:" + _blake3.blake3(data).hexdigest()


def b3_text(text: str) -> str:
    return b3_bytes(text.encode("utf-8"))


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def b3_json(obj: Any) -> str:
    return b3_text(canonical_json(obj))


def incident_id_for(candidate_hash: str, task_id: str, step_hash: str) -> str:
    """BLAKE3(candidate_hash || 0x00 || task_id || 0x00 || step_hash)."""
    payload = f"{candidate_hash}\x00{task_id}\x00{step_hash}".encode("utf-8")
    return b3_bytes(payload)


def pattern_id_for(task_cluster: str, root_cause_tag: str, step_sig: str) -> str:
    """BLAKE3(task_cluster || 0x00 || root_cause_tag || 0x00 || step_sig)."""
    payload = f"{task_cluster}\x00{root_cause_tag}\x00{step_sig}".encode("utf-8")
    return b3_bytes(payload)


def adapter_set_key(adapter_set: Sequence[str]) -> str:
    """Canonical order-independent adapter-set key (shared with the Rust mirror)."""
    return "|".join(sorted(adapter_set))


def make_knob_fingerprint(
    mechanism: str,
    adapter_set: Sequence[str],
    alpha_band: Sequence[float],
) -> Dict[str, Any]:
    """Build the structural (mechanism, adapter_set, alpha_band) fingerprint."""
    if len(alpha_band) != 2:
        raise ValueError("alpha_band must be [lo, hi]")
    lo, hi = float(alpha_band[0]), float(alpha_band[1])
    if lo > hi:
        raise ValueError("alpha_band lo must be <= hi")
    fp = {
        "mechanism": str(mechanism),
        "adapter_set": sorted(str(a) for a in adapter_set),
        "adapter_set_key": adapter_set_key([str(a) for a in adapter_set]),
        "alpha_band": [lo, hi],
    }
    fp["fingerprint"] = b3_json(
        {
            "mechanism": fp["mechanism"],
            "adapter_set_key": fp["adapter_set_key"],
            "alpha_band": fp["alpha_band"],
        }
    )
    return fp


def alpha_bands_overlap(a: Sequence[float], b: Sequence[float]) -> bool:
    return float(a[0]) <= float(b[1]) and float(b[0]) <= float(a[1])


def knob_fingerprint_matches(
    proposal_fp: Mapping[str, Any], dead_fp: Mapping[str, Any]
) -> bool:
    """True iff the proposal re-enters the exact dead (mechanism, set, band).

    Mechanism must be identical (so a changed mechanism is never blocked),
    the adapter set must be identical, and the alpha intervals must overlap.
    """
    if proposal_fp.get("mechanism") != dead_fp.get("mechanism"):
        return False
    p_key = proposal_fp.get("adapter_set_key")
    d_key = dead_fp.get("adapter_set_key")
    if p_key is None:
        p_key = adapter_set_key(list(proposal_fp.get("adapter_set", [])))
    if d_key is None:
        d_key = adapter_set_key(list(dead_fp.get("adapter_set", [])))
    if p_key != d_key:
        return False
    return alpha_bands_overlap(proposal_fp["alpha_band"], dead_fp["alpha_band"])


# ---------------------------------------------------------------------------
# Minimal TOML writer (stdlib has tomllib reader only).  Values used by the
# wiki are scalars, arrays, and inline tables of the same.
# ---------------------------------------------------------------------------

_BARE_KEY_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")


def _toml_key(key: str) -> str:
    if key and all(c in _BARE_KEY_CHARS for c in key):
        return key
    return json.dumps(key, ensure_ascii=False)


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("TOML cannot encode non-finite floats")
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    if isinstance(value, Mapping):
        return (
            "{ "
            + ", ".join(f"{_toml_key(str(k))} = {_toml_value(v)}" for k, v in value.items())
            + " }"
        )
    raise TypeError(f"unsupported TOML value type: {type(value)!r}")


def dumps_toml(doc: Mapping[str, Any]) -> str:
    lines = [f"{_toml_key(str(k))} = {_toml_value(v)}" for k, v in doc.items()]
    return "\n".join(lines) + "\n"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _load_toml(path: Path) -> Dict[str, Any]:
    import tomllib

    with open(path, "rb") as fh:
        return tomllib.load(fh)


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _record_filename(record_id: str) -> str:
    """Portable file name for a ``blake3:<hex>`` identifier (no colon on macOS)."""
    return record_id.replace(":", "_") + ".toml"


def compute_wiki_root(wiki_dir: Path) -> str:
    """Root = BLAKE3 over sorted ``kind:filename:file-b3`` rows."""
    wiki_dir = Path(wiki_dir)
    rows: List[str] = []
    for kind in ("incidents", "patterns"):
        d = wiki_dir / kind
        if d.is_dir():
            for p in sorted(d.glob("*.toml")):
                rows.append(f"{kind}:{p.name}:{b3_bytes(p.read_bytes())}")
    rows.sort()
    h = _blake3.blake3()
    for row in rows:
        h.update(row.encode("utf-8"))
        h.update(b"\n")
    return "blake3:" + h.hexdigest()


def _manifest_path(wiki_dir: Path) -> Path:
    return Path(wiki_dir) / "manifest.toml"


def read_manifest(wiki_dir: Path) -> Dict[str, Any]:
    p = _manifest_path(Path(wiki_dir))
    if not p.exists():
        raise WikiIntegrityError(f"missing manifest: {p}")
    return _load_toml(p)


def _bump_manifest(
    wiki_dir: Path,
    *,
    now: Optional[str] = None,
) -> Dict[str, Any]:
    wiki_dir = Path(wiki_dir)
    old: Optional[Dict[str, Any]] = None
    mp = _manifest_path(wiki_dir)
    if mp.exists():
        old = _load_toml(mp)
        if old.get("schema") != MANIFEST_SCHEMA:
            raise WikiIntegrityError(f"bad manifest schema: {old.get('schema')!r}")
    old_epoch = int(old.get("epoch", 0)) if old else 0
    old_root = str(old.get("root", "")) if old else ""
    root = compute_wiki_root(wiki_dir)
    incidents = sorted((wiki_dir / "incidents").glob("*.toml")) if (wiki_dir / "incidents").is_dir() else []
    patterns = sorted((wiki_dir / "patterns").glob("*.toml")) if (wiki_dir / "patterns").is_dir() else []
    doc = {
        "schema": MANIFEST_SCHEMA,
        "epoch": old_epoch + 1,
        "root": root,
        "previous_root": old_root,
        "root_rule": ROOT_RULE,
        "incident_count": len(incidents),
        "pattern_count": len(patterns),
        "updated_at": now or _utc_now(),
    }
    _atomic_write(mp, dumps_toml(doc))
    return doc


def init_wiki(wiki_dir: Path, *, now: Optional[str] = None) -> Dict[str, Any]:
    wiki_dir = Path(wiki_dir)
    (wiki_dir / "incidents").mkdir(parents=True, exist_ok=True)
    (wiki_dir / "patterns").mkdir(parents=True, exist_ok=True)
    if _manifest_path(wiki_dir).exists():
        return read_manifest(wiki_dir)
    return _bump_manifest(wiki_dir, now=now)


_INCIDENT_REQUIRED = (
    "candidate",
    "candidate_hash",
    "task_id",
    "step_hash",
    "task_cluster",
    "root_cause_tag",
    "step_sig",
    "mechanism",
    "adapter_set",
    "alpha_band",
)


def append_incident(
    wiki_dir: Path,
    incident: Mapping[str, Any],
    *,
    now: Optional[str] = None,
) -> Tuple[str, bool]:
    """Append one immutable incident.  Returns (incident_id, created)."""
    wiki_dir = Path(wiki_dir)
    init_wiki(wiki_dir, now=now)
    missing = [k for k in _INCIDENT_REQUIRED if k not in incident]
    if missing:
        raise WikiError(f"incident missing required fields: {missing}")
    doc = dict(incident)
    doc.setdefault("schema", INCIDENT_SCHEMA)
    if doc["schema"] != INCIDENT_SCHEMA:
        raise WikiError(f"bad incident schema: {doc['schema']!r}")
    doc["incident_id"] = incident_id_for(
        str(doc["candidate_hash"]), str(doc["task_id"]), str(doc["step_hash"])
    )
    fp = make_knob_fingerprint(
        doc["mechanism"], doc["adapter_set"], doc["alpha_band"]
    )
    doc["knob_fingerprint"] = fp
    # drop the shorthand fields from disk only after they were validated into fp
    doc.pop("mechanism", None)
    doc.pop("adapter_set", None)
    doc.pop("alpha_band", None)
    doc.setdefault("created_at", now or _utc_now())
    path = wiki_dir / "incidents" / _record_filename(str(doc["incident_id"]))
    text = dumps_toml(doc)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise WikiImmutableError(
                f"incident {doc['incident_id']} already exists with different content; "
                "failure lessons are immutable"
            )
        return str(doc["incident_id"]), False
    _atomic_write(path, text)
    _bump_manifest(wiki_dir, now=now)
    return str(doc["incident_id"]), True


def append_pattern(
    wiki_dir: Path,
    *,
    task_cluster: str,
    root_cause_tag: str,
    step_sig: str,
    incident_ids: Sequence[str],
    summary: str = "",
    severity: str = "high",
    dead: bool = True,
    now: Optional[str] = None,
) -> Tuple[str, bool]:
    wiki_dir = Path(wiki_dir)
    init_wiki(wiki_dir, now=now)
    pid = pattern_id_for(task_cluster, root_cause_tag, step_sig)
    doc = {
        "schema": PATTERN_SCHEMA,
        "pattern_id": pid,
        "task_cluster": task_cluster,
        "root_cause_tag": root_cause_tag,
        "step_sig": step_sig,
        "incident_ids": sorted(set(incident_ids)),
        "dead": bool(dead),
        "severity": severity,
        "summary": summary,
        "created_at": now or _utc_now(),
    }
    path = wiki_dir / "patterns" / _record_filename(pid)
    text = dumps_toml(doc)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise WikiImmutableError(
                f"pattern {pid} already exists with different content; "
                "append a new pattern instead"
            )
        return pid, False
    _atomic_write(path, text)
    _bump_manifest(wiki_dir, now=now)
    return pid, True


def load_wiki(wiki_dir: Path) -> Dict[str, Any]:
    """Load all records (does not verify the root; use verify_wiki for that)."""
    wiki_dir = Path(wiki_dir)
    manifest = read_manifest(wiki_dir)
    incidents = [_load_toml(p) for p in sorted((wiki_dir / "incidents").glob("*.toml"))]
    patterns = [_load_toml(p) for p in sorted((wiki_dir / "patterns").glob("*.toml"))]
    return {"manifest": manifest, "incidents": incidents, "patterns": patterns}


def verify_wiki(wiki_dir: Path) -> Dict[str, Any]:
    """Recompute root + every id; return a receipt-shaped report."""
    wiki_dir = Path(wiki_dir)
    errors: List[str] = []
    try:
        snap = load_wiki(wiki_dir)
    except Exception as exc:  # noqa: BLE001 - report, never crash the eval launcher
        return {"ok": False, "errors": [f"{type(exc).__name__}: {exc}"], "root": None}
    manifest = snap["manifest"]
    if manifest.get("schema") != MANIFEST_SCHEMA:
        errors.append(f"manifest schema {manifest.get('schema')!r}")
    root = compute_wiki_root(wiki_dir)
    if manifest.get("root") != root:
        errors.append(f"manifest root {manifest.get('root')} != recomputed {root}")
    if int(manifest.get("incident_count", -1)) != len(snap["incidents"]):
        errors.append("manifest incident_count mismatch")
    if int(manifest.get("pattern_count", -1)) != len(snap["patterns"]):
        errors.append("manifest pattern_count mismatch")
    incident_ids = set()
    for inc in snap["incidents"]:
        iid = incident_id_for(str(inc.get("candidate_hash")), str(inc.get("task_id")), str(inc.get("step_hash")))
        if inc.get("incident_id") != iid:
            errors.append(f"incident id recipe mismatch: {inc.get('incident_id')} != {iid}")
        # filename is the full blake3:... value with ':' replaced by '_' for portability
        fname = str(inc.get("incident_id", "")).replace(":", "_") + ".toml"
        if not (wiki_dir / "incidents" / fname).exists():
            errors.append(f"incident filename mismatch: {fname}")
        incident_ids.add(str(inc.get("incident_id")))
    for pat in snap["patterns"]:
        pid = pattern_id_for(str(pat.get("task_cluster")), str(pat.get("root_cause_tag")), str(pat.get("step_sig")))
        if pat.get("pattern_id") != pid:
            errors.append(f"pattern id recipe mismatch: {pat.get('pattern_id')} != {pid}")
        for iid in pat.get("incident_ids", []):
            if iid not in incident_ids:
                errors.append(f"pattern {pat.get('pattern_id')} cites missing incident {iid}")
    return {
        "ok": not errors,
        "errors": errors,
        "root": root,
        "epoch": manifest.get("epoch"),
        "incident_count": len(snap["incidents"]),
        "pattern_count": len(snap["patterns"]),
    }


def _proposal_task_ids(proposal: Mapping[str, Any]) -> set:
    ids = proposal.get("task_ids") or []
    if isinstance(ids, (str, int)):
        ids = [ids]
    return {str(x) for x in ids}


def relevant_pattern_ids(proposal: Mapping[str, Any], snapshot: Mapping[str, Any]) -> List[str]:
    """A pattern is relevant to a proposal when its task_cluster matches, or
    when one of its incidents' task_id is named by the proposal."""
    cluster = proposal.get("task_cluster")
    task_ids = _proposal_task_ids(proposal)
    by_id = {str(i.get("incident_id")): i for i in snapshot["incidents"]}
    out: List[str] = []
    for pat in snapshot["patterns"]:
        hit = cluster is not None and pat.get("task_cluster") == cluster
        if not hit and task_ids:
            hit = any(
                str(by_id.get(iid, {}).get("task_id", "")) in task_ids
                for iid in pat.get("incident_ids", [])
            )
        if hit:
            out.append(str(pat.get("pattern_id")))
    return sorted(out)


def verify_proposal_citations(proposal: Mapping[str, Any], wiki_dir: Path) -> Dict[str, Any]:
    """The pre-eval citation gate.

    A proposal is the JSON object a wave is launched from::

        {
          "wave": 353,
          "candidate": "...",
          "task_cluster": "cascade448",
          "task_ids": [12, 45],
          "wiki_root": "blake3:<current manifest root>",
          "cited_pattern_ids": ["blake3:<pattern>", ...],
          "knob_fingerprint": {"mechanism": "...", "adapter_set": [...],
                                "alpha_band": [lo, hi]}
        }

    Rejections are explicit and machine-readable.  This function never writes.
    """
    wiki_dir = Path(wiki_dir)
    verdict: Dict[str, Any] = {
        "ok": False,
        "wiki_dir": str(wiki_dir),
        "wiki_root": None,
        "epoch": None,
        "cited_pattern_ids": [],
        "relevant_pattern_ids": [],
        "missing_relevant": [],
        "unknown_citations": [],
        "dead_region_hits": [],
        "reasons": [],
    }
    integrity = verify_wiki(wiki_dir)
    if not integrity.get("ok"):
        verdict["reasons"].append("wiki_integrity_failed")
        verdict["integrity"] = integrity
        return verdict
    snap = load_wiki(wiki_dir)
    manifest = snap["manifest"]
    verdict["wiki_root"] = manifest["root"]
    verdict["epoch"] = manifest["epoch"]

    supplied_root = proposal.get("wiki_root")
    if supplied_root != manifest["root"]:
        verdict["reasons"].append("wiki_root_mismatch")

    cited = list(proposal.get("cited_pattern_ids") or [])
    cited_set = {str(x) for x in cited}
    verdict["cited_pattern_ids"] = sorted(cited_set)
    all_ids = {str(p["pattern_id"]) for p in snap["patterns"]}
    verdict["unknown_citations"] = sorted(cited_set - all_ids)
    if verdict["unknown_citations"]:
        verdict["reasons"].append("unknown_pattern_citations")

    relevant = relevant_pattern_ids(proposal, snap)
    verdict["relevant_pattern_ids"] = relevant
    missing = [pid for pid in relevant if pid not in cited_set]
    verdict["missing_relevant"] = missing
    if missing:
        verdict["reasons"].append("missing_relevant_pattern_citations")

    fp = proposal.get("knob_fingerprint")
    if not isinstance(fp, Mapping) or "mechanism" not in fp or "alpha_band" not in fp:
        verdict["reasons"].append("missing_knob_fingerprint")
    else:
        try:
            fp_norm = make_knob_fingerprint(
                str(fp["mechanism"]),
                list(fp.get("adapter_set") or []),
                list(fp["alpha_band"]),
            )
        except Exception as exc:  # noqa: BLE001
            verdict["reasons"].append(f"invalid_knob_fingerprint:{exc}")
            fp_norm = None
        if fp_norm is not None:
            by_id = {str(i["incident_id"]): i for i in snap["incidents"]}
            for pat in snap["patterns"]:
                if not pat.get("dead", False):
                    continue
                for iid in pat.get("incident_ids", []):
                    inc = by_id.get(iid)
                    if inc is None:
                        continue
                    dead_fp = inc.get("knob_fingerprint") or {}
                    if knob_fingerprint_matches(fp_norm, dead_fp):
                        verdict["dead_region_hits"].append(
                            {
                                "pattern_id": pat["pattern_id"],
                                "incident_id": iid,
                                "fingerprint": dead_fp.get("fingerprint"),
                            }
                        )
            if verdict["dead_region_hits"]:
                verdict["reasons"].append("dead_mechanism_adapter_alpha_region")

    verdict["ok"] = not verdict["reasons"]
    return verdict


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="SOMA Tier-1 causal failure wiki")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pshow = sub.add_parser("show", help="show manifest and integrity status")
    pshow.add_argument("--wiki", default=".soma/failure_wiki")
    pver = sub.add_parser("verify", help="verify a wave proposal's citations")
    pver.add_argument("--wiki", default=".soma/failure_wiki")
    pver.add_argument("--proposal", required=True)
    pver.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.cmd == "show":
        report = verify_wiki(args.wiki)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report.get("ok") else 1
    if args.cmd == "verify":
        proposal = json.loads(Path(args.proposal).read_text(encoding="utf-8"))
        verdict = verify_proposal_citations(proposal, args.wiki)
        print(json.dumps(verdict, indent=2, sort_keys=True))
        return 0 if verdict.get("ok") else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
