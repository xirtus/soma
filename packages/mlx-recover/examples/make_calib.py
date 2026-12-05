"""Build a small calibration .jsonl from text files already on disk (docs and source in this repo).

    python examples/make_calib.py <repo root> runs/calib.jsonl

Good enough for a smoke run. For real recipes use a proper mixed corpus (`data.hf` in the recipe).
"""

import json
import sys
from pathlib import Path

SUFFIXES = {".md", ".py", ".toml", ".yaml", ".json", ".rs", ".txt"}


def main(root: str, out: str, chunk: int = 1200, limit: int = 400) -> None:
    rows = []
    for f in sorted(Path(root).rglob("*")):
        parts = f.relative_to(root).parts
        if not f.is_file() or f.suffix not in SUFFIXES or any(p.startswith(".") or p == "runs" for p in parts):
            continue
        text = f.read_text("utf-8", errors="replace")
        rows += [{"text": text[i : i + chunk]} for i in range(0, len(text), chunk) if len(text[i : i + chunk]) > 200]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        for row in rows[:limit]:
            fh.write(json.dumps(row) + "\n")
    if not rows:
        raise SystemExit(f"no usable text found under {root}")
    print(f"wrote {min(len(rows), limit)} rows to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
