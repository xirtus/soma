"""Build calibration text from files already on disk. Pure Python.

Calibration should look like what the model will be asked to do. For a coding model that means
your own repositories: this walks them, drops generated and vendored files, cuts on line
boundaries, and takes chunks round-robin across files so one large repo cannot dominate.
Nothing leaves the machine.

`build_code` is the `code` source: Rust documents in the eval runner's prompt format from the
data/ harvester (data/calib_docs.py: generated tasks with their answers, plus the starting files of
public tasks the gate does not score), optionally mixed with repo text. A recipe picks a source with
`data.calib` (see recipe.CalibConfig); the Rust port (crates/fnords-rs/src/calib.rs) writes the same bytes.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

CODE = {".rs", ".c", ".h", ".cpp", ".hpp", ".py", ".go", ".ts", ".js", ".zig", ".s", ".asm", ".sh", ".swift", ".java"}
PROSE = {".md", ".txt", ".rst"}
CONFIG = {".toml", ".yaml", ".yml", ".ld", ".cmake", ".mk"}
SKIP_DIRS = {"node_modules", "target", "build", "dist", "venv", "__pycache__", "runs", "vendor", "third_party", "site-packages"}
SKIP_NAMES = {"Cargo.lock", "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "uv.lock", "poetry.lock"}
# Eval answers and dataset candidate staging must never leak into calibration
# unless the caller explicitly opts in.
DEFAULT_SKIP_GLOBS: tuple[str, ...] = ("evals/tasks/*", "data/candidates/*")


def _usable(f: Path, root: Path, max_bytes: int) -> bool:
    parts = f.relative_to(root).parts
    if any(p.startswith(".") or p in SKIP_DIRS or p.endswith(".egg-info") for p in parts[:-1]):
        return False
    if f.name.startswith(".") or f.name in SKIP_NAMES or f.suffix.lower() not in CODE | PROSE | CONFIG:
        return False
    return 0 < f.stat().st_size <= max_bytes


def _chunks(text: str, chunk_chars: int):
    """Cut on line boundaries. Files with very long lines (minified, data) are skipped."""
    lines = text.splitlines(keepends=True)
    if not lines or max(map(len, lines)) > 1000:
        return
    buf, size = [], 0
    for line in lines:
        buf.append(line)
        size += len(line)
        if size >= chunk_chars:
            yield "".join(buf)
            buf, size = [], 0
    if size >= chunk_chars // 4:
        yield "".join(buf)


def _repo_docs(
    sources: list[str],
    max_file_bytes: int,
    skip: list[str],
    include_eval_sources: bool = False,
):
    """(kind, text) per usable file under `sources`, in a fixed order. `skip`: fnmatch globs on the
    path relative to its source root, e.g. ``evals/tasks/*``. Eval and candidate
    paths are excluded by default unless ``include_eval_sources`` is set."""
    effective_skip = list(skip)
    if not include_eval_sources:
        for glob in DEFAULT_SKIP_GLOBS:
            for pattern in (glob, f"*/{glob}"):
                if pattern not in effective_skip:
                    effective_skip.append(pattern)
    for src in sources:
        root = Path(src)
        if not root.is_dir():
            raise SystemExit(f"calib: {src} is not a directory")
        for f in sorted(p for p in root.rglob("*") if p.is_file()):
            if not _usable(f, root, max_file_bytes):
                continue
            rel = f.relative_to(root).as_posix()
            if any(fnmatch.fnmatchcase(rel, g) for g in effective_skip):
                continue
            ext = f.suffix.lower()
            yield ("code" if ext in CODE else "prose" if ext in PROSE else "config"), f.read_text("utf-8", errors="replace")


def _chunk_docs(docs, chunk_chars: int, seen: set, kinds: Counter) -> list[list[str]]:
    """Chunk each (kind, text) document, dropping chunks already seen anywhere in this build."""
    out = []
    for kind, text in docs:
        chunks = []
        for c in _chunks(text, chunk_chars):
            h = hashlib.sha256(c.encode()).hexdigest()
            if h not in seen:
                seen.add(h)
                chunks.append(c)
        if chunks:
            out.append(chunks)
            kinds[kind] += len(chunks)
    return out


def _round_robin(per_doc: list[list[str]], want: int) -> list[str]:
    """Chunk `depth` of every document before chunk `depth + 1` of any, so no document dominates."""
    rows, depth = [], 0
    while len(rows) < want and any(depth < len(c) for c in per_doc):
        for chunks in per_doc:
            if depth < len(chunks) and len(rows) < want:
                rows.append(chunks[depth])
        depth += 1
    return rows


def _write(rows: list[dict], out: str) -> str:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return hashlib.sha256(Path(out).read_bytes()).hexdigest()


def build(sources: list[str], out: str, max_rows: int = 2000, chunk_chars: int = 1500, seed: int = 0,
          max_file_bytes: int = 400_000, chat: str | None = None, chat_share: float = 0.25,
          skip: list[str] | None = None, include_eval_sources: bool = False) -> dict:
    """Write `{"text": ...}` rows (and `{"messages": ...}` rows from `chat`, if given) to `out`."""
    kinds: Counter = Counter()
    per_file = _chunk_docs(
        _repo_docs(sources, max_file_bytes, skip or [], include_eval_sources),
        chunk_chars,
        set(),
        kinds,
    )
    rng = random.Random(seed)
    rng.shuffle(per_file)
    for chunks in per_file:
        rng.shuffle(chunks)
    n_chat = 0
    chat_rows = []
    if chat:
        chat_rows = [json.loads(l) for l in Path(chat).read_text().splitlines() if l.strip()]
        rng.shuffle(chat_rows)
        chat_rows = chat_rows[: int(max_rows * chat_share)]
        n_chat = len(chat_rows)
    rows = [{"text": c} for c in _round_robin(per_file, max_rows - n_chat)]
    if not rows and not chat_rows:
        raise SystemExit(f"calib: no usable text found under {sources}")
    rows += chat_rows
    rng.shuffle(rows)
    digest = _write(rows, out)
    return {"out": out, "rows": len(rows), "files": len(per_file), "chat_rows": n_chat,
            "available_chunks": dict(kinds), "sha256": digest}


def find_data_dir(hint: str | None = None) -> Path:
    """The soma repo's data/ directory (holds calib_docs.py): `hint`, else `SOMA_DATA`, else data/
    in the working directory or a parent, else next to this source checkout."""
    for cand in filter(None, [hint, os.environ.get("SOMA_DATA")]):
        if (Path(cand) / "calib_docs.py").is_file():
            return Path(cand)
        raise SystemExit(f"calib: {cand} has no calib_docs.py (it should be the data/ directory of xirtus/soma)")
    for d in [Path.cwd(), *Path.cwd().parents, *Path(__file__).resolve().parents]:
        if (d / "data" / "calib_docs.py").is_file():
            return d / "data"
    raise SystemExit("calib: data/calib_docs.py not found; set SOMA_DATA to the data/ directory of xirtus/soma")


def code_docs(exclude_suite: str = "smoke", synth_per_family: int = 100, data_dir: str | None = None,
              out: str | None = None) -> tuple[list[dict], dict]:
    """Run data/calib_docs.py (the harvester owns which eval material is allowed) and read its documents."""
    script = find_data_dir(data_dir) / "calib_docs.py"
    with tempfile.TemporaryDirectory() as tmp:
        dst = out or str(Path(tmp) / "docs.jsonl")
        proc = subprocess.run([sys.executable, str(script), "--out", dst, "--exclude-suite", exclude_suite,
                               "--synth-per-family", str(synth_per_family)], capture_output=True, text=True)
        if proc.returncode != 0:
            raise SystemExit(f"calib: {script} failed: {proc.stderr[-600:]}")
        docs = [json.loads(l) for l in Path(dst).read_text().splitlines() if l.strip()]
    return docs, json.loads(proc.stdout.strip().splitlines()[-1])


def build_code(out: str, docs: list[dict], repos: list[str] = (), mix: dict | None = None, max_rows: int = 1500,
               chunk_chars: int = 1500, seed: int = 0, max_file_bytes: int = 400_000,
               skip: list[str] | None = None, include_eval_sources: bool = False) -> dict:
    """Code calibration: chunks of harvester documents (`synth`, `task`) and optional repo text,
    mixed by `mix` shares (default all code, half synth half task). Groups that run short leave
    their rows to the others, in the order synth, task, repo."""
    mix = dict(mix or {"synth": 0.5, "task": 0.5, "repo": 0.0})
    order = ("synth", "task", "repo")
    if set(mix) - set(order) or any(v < 0 for v in mix.values()) or not sum(mix.values()):
        raise SystemExit(f"calib: mix must give non-negative shares for {order}")
    seen: set[str] = set()
    kinds: Counter = Counter()
    groups = {}
    for g in ("synth", "task"):
        groups[g] = _chunk_docs([(g, d["text"]) for d in docs if d.get("source") == g], chunk_chars, seen, kinds)
    groups["repo"] = _chunk_docs(
        _repo_docs(list(repos), max_file_bytes, skip or [], include_eval_sources),
        chunk_chars,
        seen,
        kinds,
    ) if repos and mix.get("repo") else []
    rng = random.Random(seed)
    ordered = {}
    for g in order:
        rng.shuffle(groups[g])
        for chunks in groups[g]:
            rng.shuffle(chunks)
        ordered[g] = _round_robin(groups[g], sum(map(len, groups[g])))
    total = sum(mix.get(g, 0.0) for g in order)  # fixed order: the Rust port sums the same way
    quota = {g: int(max_rows * mix.get(g, 0.0) / total) for g in order}
    taken = {g: min(quota[g], len(ordered[g])) for g in order}
    for g in order:  # rows a short group could not fill go to the others
        spare = max_rows - sum(taken.values())
        if spare <= 0:
            break
        if mix.get(g, 0.0) > 0:
            taken[g] = min(len(ordered[g]), taken[g] + spare)
    rows = [{"text": c} for g in order for c in ordered[g][: taken[g]]]
    if not rows:
        raise SystemExit("calib: the code source produced no rows")
    rng.shuffle(rows)
    digest = _write(rows, out)
    return {"out": out, "rows": len(rows), "rows_by_source": taken, "documents": {g: len(groups[g]) for g in order},
            "available_chunks": dict(kinds), "sha256": digest}


def build_from_config(cfg, out: str) -> dict:
    """Build `out` from a recipe's `data.calib` (CalibConfig)."""
    include = bool(getattr(cfg, "include_eval_sources", False))
    if cfg.kind == "repos":
        return build(
            cfg.repos, out, cfg.max_rows, cfg.chunk_chars, cfg.seed,
            skip=cfg.skip, include_eval_sources=include,
        )
    docs, summary = code_docs(cfg.exclude_suite, cfg.synth_per_family, cfg.data_dir) if not cfg.docs else (
        [json.loads(l) for l in Path(cfg.docs).read_text().splitlines() if l.strip()], {"docs": cfg.docs})
    res = build_code(
        out, docs, cfg.repos, cfg.mix, cfg.max_rows, cfg.chunk_chars, cfg.seed,
        skip=cfg.skip, include_eval_sources=include,
    )
    res["harvester"] = summary
    return res
