#!/usr/bin/env python3
"""Replace absolute paths of this machine in the text files a job keeps.

    redact_paths.py OUT_DIR /abs/path=LABEL [...]

Rewrites .txt, .md, .toml and .log files under OUT_DIR, plus night-report.json. Other JSON
documents are left alone: receipts are signed and eval reports are named by their hash.
"""
import sys
from pathlib import Path

out = Path(sys.argv[1])
pairs = sorted((a.split("=", 1) for a in sys.argv[2:] if "=" in a and a.split("=", 1)[0]), key=lambda p: -len(p[0]))
for f in out.rglob("*"):
    if not f.is_file() or not (f.suffix in (".txt", ".md", ".toml", ".log") or f.name == "night-report.json"):
        continue
    try:
        text = f.read_text()
    except (OSError, UnicodeDecodeError):
        continue
    new = text
    for path, label in pairs:
        new = new.replace(path, label)
    if new != text:
        f.write_text(new)
