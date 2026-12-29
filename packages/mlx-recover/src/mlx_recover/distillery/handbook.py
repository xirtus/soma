"""Stream A: build a .handbook of exact facts, each carrying the evidence that let it in.

Two origins for a candidate fact:
  source           the teacher structures text we hand it (repo files, datasheets, tool output)
  teacher_proposed the teacher answers from its own weights

Neither is trusted. A fact is sealed only at the level its checks earned:
  verified    its quote is verbatim in a hashed source file and contains the value, or a
              per-entry command (compile, probe) exited 0
  consistent  the teacher gave the same answer across independent samples. Models can be
              consistently wrong, so this is excluded unless the caller opts in.
  unverified  everything else. Never sealed; written beside the handbook for a human to look at.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

LEVELS = ("unverified", "consistent", "verified")
KEY_RE = re.compile(r"^[a-z0-9_]+(\.[a-z0-9_]+)*$")

EXTRACT_SYSTEM = (
    "You extract exact reference facts from the text you are given. Use only that text. "
    'Reply with a JSON array of objects {"key": dotted.lower_snake.path, "value": string|number|bool, '
    '"quote": the exact contiguous span of the text that states the value}. '
    "Skip anything the text does not state outright. No prose."
)
PROPOSE_SYSTEM = (
    'Answer with one JSON object {"value": string|number|bool}. Give only the exact value asked for. '
    'If you are not certain, reply {"value": null}.'
)


@dataclass
class Entry:
    key: str
    value: object
    origin: str  # "source" | "teacher_proposed"
    quote: str = ""
    source: str = ""  # path of the source file, relative to how it was passed in
    checks: list[dict] = field(default_factory=list)
    level: str = "unverified"

    def add_check(self, kind: str, passed: bool, detail: str = "") -> None:
        self.checks.append({"kind": kind, "passed": passed, "detail": detail})


def _norm(s: str) -> str:
    """Case, whitespace and markdown emphasis marks do not count as differences."""
    return re.sub(r"\s+", " ", re.sub(r"[`*]", "", s)).strip().lower()


def _norm_quote(s: str) -> str:
    return _norm(s).rstrip(". …").strip()


def parse_json(text: str):
    """Teacher output to JSON, tolerating a code fence. Returns None if it is not JSON."""
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    try:
        return json.loads(m.group(1) if m else text)
    except (json.JSONDecodeError, TypeError):
        return None


def parse_objects(text: str) -> list[dict]:
    """Every complete JSON object in the text, in order. Survives a reply cut off mid-array."""
    out, dec, i = [], json.JSONDecoder(), text.find("{")
    while i != -1:
        try:
            obj, end = dec.raw_decode(text, i)
            if isinstance(obj, dict):
                out.append(obj)
            i = text.find("{", end)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)
    return out


def slug_key(key: str) -> str:
    """'Hash format' -> 'hash_format'. Small teachers write prose keys; dots still separate levels."""
    parts = [re.sub(r"[^a-z0-9]+", "_", p.lower()).strip("_") for p in str(key).split(".")]
    return ".".join(p for p in parts if p)


def parse_value(text: str):
    """A proposed value: the JSON object asked for, or failing that a short bare answer like `%rdi`."""
    for obj in parse_objects(text):
        if "value" in obj:
            return obj["value"]
    bare = text.strip().strip("`\"'").strip()
    if bare and "\n" not in bare and len(bare) <= 64 and bare.lower() not in ("null", "none"):
        return bare
    return None


def check_source_match(entry: Entry, source_text: str) -> bool:
    """The quote must be in the source verbatim (whitespace and case aside) and must contain the value.

    This is what stops a teacher from citing a real file for a number it made up. It proves where
    the value came from, not that the key describes it: a careless teacher can still attach a real
    quote to a misleading key. Use `--check-entry` where a wrong label would matter.
    """
    quote = _norm_quote(entry.quote)
    raw_value = "" if entry.value is None else str(entry.value)
    value = _norm(raw_value)
    ok = bool(quote) and bool(value) and quote in _norm(source_text) and value in quote
    entry.add_check("source_match", ok, "" if ok else "quote not found in source, or value not in quote")
    return ok


def check_command(entry: Entry, command: str, timeout: float = 120.0) -> bool:
    """Run a per-entry verifier. `{entry}` is the path of a JSON file holding the entry; exit 0 passes."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"key": entry.key, "value": entry.value}, f)
    argv = [a.replace("{entry}", f.name) for a in shlex.split(command)]
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        ok, detail = proc.returncode == 0, (proc.stderr or proc.stdout).strip()[-300:]
    except (OSError, subprocess.TimeoutExpired) as e:
        ok, detail = False, repr(e)
    finally:
        Path(f.name).unlink(missing_ok=True)
    entry.add_check("command", ok, detail)
    return ok


def extract_from_source(teacher, path: str, text: str, chunk_chars: int = 2000) -> list[Entry]:
    """Ask the teacher to structure a source file. Every candidate is then checked against that file."""
    entries = []
    for start in range(0, len(text), chunk_chars):
        for row in parse_objects(teacher.ask(text[start : start + chunk_chars], system=EXTRACT_SYSTEM)):
            key = slug_key(row.get("key", ""))
            if not KEY_RE.match(key):
                continue
            value = row.get("value")
            if isinstance(value, (dict, list)) or value is None:
                continue
            if isinstance(value, str) and not value.strip():
                continue
            e = Entry(key=key, value=value, origin="source", quote=str(row.get("quote", "")), source=path)
            if check_source_match(e, text):
                e.level = "verified"
            entries.append(e)
    return entries


def propose_from_teacher(teacher, key: str, question: str, samples: int = 5, min_agree: float = 0.8) -> Entry:
    """Mine the teacher's own knowledge: ask the same question several times and keep a stable answer."""
    answers = []
    for i in range(samples):
        value = parse_value(teacher.ask(question, system=PROPOSE_SYSTEM, temperature=0.8, seed=i))
        if value is None or isinstance(value, (dict, list)):
            continue
        if isinstance(value, str) and not value.strip():
            continue
        answers.append(value)
    e = Entry(key=key, value=None, origin="teacher_proposed", quote=question)
    if not answers:
        e.add_check("consistency", False, "teacher declined or gave no parseable answer")
        return e
    (norm, count), by_norm = Counter(_norm(str(a)) for a in answers).most_common(1)[0], {}
    for a in answers:
        by_norm.setdefault(_norm(str(a)), a)
    e.value = by_norm[norm]
    ok = count / samples >= min_agree
    e.add_check("consistency", ok, f"{count}/{samples} samples agree")
    if ok:
        e.level = "consistent"
    return e


def _nest(flat: dict[str, object]) -> dict:
    out: dict = {}
    for key in sorted(flat):
        cur = out
        *parents, leaf = key.split(".")
        for p in parents:
            cur = cur.setdefault(p, {})
            if not isinstance(cur, dict):
                raise ValueError(f"key {key!r} nests under a key that already holds a value")
        if isinstance(cur.get(leaf), dict):
            raise ValueError(f"key {key!r} holds a value but other keys nest under it")
        cur[leaf] = flat[key]
    return out


def resolve(entries: Iterable[Entry], min_level: str = "verified") -> tuple[list[Entry], list[Entry]]:
    """(sealed, rejected). One entry per key: the best-supported wins; equally supported disagreement rejects both."""
    floor = LEVELS.index(min_level)
    by_key: dict[str, list[Entry]] = {}
    for e in entries:
        by_key.setdefault(e.key, []).append(e)
    sealed, rejected = [], []
    for key, group in by_key.items():
        group.sort(key=lambda e: -LEVELS.index(e.level))
        best = [e for e in group if e.level == group[0].level]
        values = {_norm(str(e.value)) for e in best}
        if LEVELS.index(group[0].level) < floor:
            rejected += group
        elif len(values) > 1:
            for e in best:
                e.add_check("conflict", False, f"{len(values)} different values at level {e.level}")
                e.level = "unverified"
            rejected += group
        else:
            sealed.append(best[0])
            rejected += [e for e in group[1:] if _norm(str(e.value)) not in values]
    return sealed, rejected


def seal(
    out: str | Path,
    name: str,
    version: str,
    license: str,
    entries: Iterable[Entry],
    sources: Optional[dict[str, str]] = None,
    teacher: Optional[dict] = None,
    min_level: str = "verified",
    verify: Optional[str] = None,
) -> dict:
    """Write `<out>` as a handbook directory the Soma harness can mount, and return its summary.

    `sources` maps source path -> content hash. `verify` is a whole-handbook command (`{handbook}`
    is the directory); output is staged first so a nesting or verification failure preserves any
    existing handbook at `<out>`.
    """
    import shutil
    import tempfile

    import soma_contract as sc
    import tomli_w

    out = Path(out)
    sealed, rejected = resolve(entries, min_level)
    if not sealed:
        raise ValueError(f"no entries reached level {min_level!r}; nothing to seal")
    nested_facts = _nest({e.key: e.value for e in sealed})
    evidence = {e.key: {k: v for k, v in asdict(e).items() if k not in ("key", "value")} for e in sealed}
    levels = Counter(e.level for e in sealed)
    meta = {
        "schema": "fnords.handbook/0.1",
        "name": name,
        "version": version,
        "license": license,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "min_level": min_level,
        "entries": len(sealed),
        "levels": dict(levels),
        "teacher": teacher or {},
        "tool": "fnords distillery",
        "sources": [{"path": p, "hash": h} for p, h in sorted((sources or {}).items())],
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.", suffix=".tmp", dir=str(out.parent)))
    try:
        (staging / "facts.json").write_text(json.dumps(nested_facts, indent=1, sort_keys=True))
        (staging / "evidence.json").write_text(json.dumps(evidence, indent=1, sort_keys=True))
        (staging / "handbook.toml").write_text(tomli_w.dumps(meta))

        if verify:
            argv = [a.replace("{handbook}", str(staging)) for a in shlex.split(verify)]
            proc = subprocess.run(argv, capture_output=True, text=True)
            if proc.returncode != 0:
                raise ValueError(
                    f"handbook verify command failed ({proc.returncode}): "
                    f"{(proc.stderr or proc.stdout)[-400:]}"
                )

        if out.exists():
            shutil.rmtree(out)
        staging.replace(out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    # Rejected candidates live outside the handbook directory, so they are never hashed or mounted.
    side = out.with_name(out.name + ".rejected.json")
    side.write_text(json.dumps([asdict(e) for e in rejected], indent=1))
    return {
        "handbook": str(out),
        "hash": sc.tree_hash(out),
        "sealed": len(sealed),
        "levels": dict(levels),
        "rejected": len(rejected),
        "rejected_file": str(side),
    }
