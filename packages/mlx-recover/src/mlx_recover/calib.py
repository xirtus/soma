"""Build calibration text from files already on disk. Pure Python.

Calibration should look like what the model will be asked to do. For a coding model that means
your own repositories: this walks them, drops generated and vendored files, cuts on line
boundaries, and takes chunks round-robin across files so one large repo cannot dominate.
Nothing leaves the machine.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

CODE = {".rs", ".c", ".h", ".cpp", ".hpp", ".py", ".go", ".ts", ".js", ".zig", ".s", ".asm", ".sh", ".swift", ".java"}
PROSE = {".md", ".txt", ".rst"}
CONFIG = {".toml", ".yaml", ".yml", ".ld", ".cmake", ".mk"}
SKIP_DIRS = {"node_modules", "target", "build", "dist", "venv", "__pycache__", "runs", "vendor", "third_party", "site-packages"}
SKIP_NAMES = {"Cargo.lock", "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "uv.lock", "poetry.lock"}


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


def build(sources: list[str], out: str, max_rows: int = 2000, chunk_chars: int = 1500, seed: int = 0,
          max_file_bytes: int = 400_000, chat: str | None = None, chat_share: float = 0.25) -> dict:
    """Write `{"text": ...}` rows (and `{"messages": ...}` rows from `chat`, if given) to `out`."""
    per_file: list[list[str]] = []
    kinds: Counter = Counter()
    seen: set[str] = set()
    for src in sources:
        root = Path(src)
        if not root.is_dir():
            raise SystemExit(f"calib: {src} is not a directory")
        for f in sorted(p for p in root.rglob("*") if p.is_file()):
            if not _usable(f, root, max_file_bytes):
                continue
            chunks = []
            for c in _chunks(f.read_text("utf-8", errors="replace"), chunk_chars):
                h = hashlib.sha256(c.encode()).hexdigest()
                if h not in seen:
                    seen.add(h)
                    chunks.append(c)
            if chunks:
                per_file.append(chunks)
                ext = f.suffix.lower()
                kinds["code" if ext in CODE else "prose" if ext in PROSE else "config"] += len(chunks)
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
    rows, depth = [], 0
    want = max_rows - n_chat
    while len(rows) < want and any(depth < len(c) for c in per_file):  # round-robin across files
        for chunks in per_file:
            if depth < len(chunks) and len(rows) < want:
                rows.append({"text": chunks[depth]})
        depth += 1
    if not rows and not chat_rows:
        raise SystemExit(f"calib: no usable text found under {sources}")
    rows += chat_rows
    rng.shuffle(rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"out": out, "rows": len(rows), "files": len(per_file), "chat_rows": n_chat, "available_chunks": dict(kinds)}
