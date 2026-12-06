#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write tests/fixtures/calib.json: a small source tree, harvester documents, and the exact
calibration files Python's mlx_recover.calib writes from them for several settings.
tests/calib.rs rebuilds the tree and checks the Rust port writes the same bytes.

    python crates/fnords-rs/scripts/calib_fixtures.py   # needs packages/mlx-recover importable
"""
import json
import random
import tempfile
from pathlib import Path

from mlx_recover import calib

HERE = Path(__file__).resolve().parents[1]


def tree():
    rng = random.Random(1)
    words = ["fn", "let", "x", "Ünïcødé", "struct", "→", "match", "😀", "impl", "\t", "pub", "0x2a"]

    def body(n, eol="\n"):
        return "".join(" ".join(rng.choice(words) for _ in range(rng.randint(1, 12))) + eol for _ in range(n))

    files = {
        "a/lib.rs": body(120),
        "a/b/deep.py": body(80, "\r\n"),
        "a-b/x.rs": body(60),
        "a/mixed.md": body(30) + "\x0c" + body(30, "\r") + " " + body(10),
        "a/long.js": body(5) + "x" * 1200 + "\n",
        "a/tiny.toml": "k = 1\n",
        "a/empty.rs": "",
        "a/.hidden.rs": body(40),
        ".git/config.toml": body(40),
        "target/out.rs": body(40),
        "pkg.egg-info/s.py": body(40),
        "a/Cargo.lock": body(40),
        "a/data.bin": body(40),
        "evals/tasks/sol.rs": body(90),
        "Z/upper.RS": body(50),
        "a/dup1.rs": "same line\n" * 200,
        "a/dup2.rs": "same line\n" * 200,
        "bad/utf8.rs": None,  # invalid UTF-8, written as bytes below
    }
    return files, b"ok line\n" * 40 + b"\xff\xfe broken \xc3\n" * 40


def main():
    files, bad = tree()
    rng = random.Random(2)
    docs = []
    for i in range(12):
        lines = "".join(f"fn synth_{i}_{j}() -> u{rng.choice([8, 16, 32])} {{ {j} }}\n" for j in range(rng.randint(10, 90)))
        docs.append({"source": "synth", "id": f"frame/{i}", "text": lines})
    for i in range(4):
        lines = "".join(f"pub struct T{i}F{j} {{ x: [u8; {j}] }}\n" for j in range(rng.randint(50, 200)))
        docs.append({"source": "task", "id": f"t{i}", "text": lines})
    docs.append({"source": "task", "id": "dup", "text": docs[0]["text"]})
    cases = [
        {"kind": "repos", "max_rows": 40, "chunk_chars": 300, "seed": 0, "skip": []},
        {"kind": "repos", "max_rows": 1000, "chunk_chars": 200, "seed": 9, "skip": ["evals/tasks/*", "a/b/*"]},
        {"kind": "code", "max_rows": 30, "chunk_chars": 300, "seed": 1, "mix": {"synth": 0.5, "task": 0.5, "repo": 0.0}},
        {"kind": "code", "max_rows": 500, "chunk_chars": 250, "seed": 3, "mix": {"synth": 0.7, "task": 0.1, "repo": 0.2}, "skip": ["evals/*"]},
        {"kind": "code", "max_rows": 37, "chunk_chars": 400, "seed": 5, "mix": {"synth": 1.0, "task": 0.0, "repo": 3.0}},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "src"
        for rel, text in files.items():
            f = root / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            if text is None:
                f.write_bytes(bad)
            else:
                f.write_bytes(text.encode())
        for c in cases:
            out = Path(tmp) / "out.jsonl"
            if c["kind"] == "repos":
                calib.build([str(root)], str(out), c["max_rows"], c["chunk_chars"], c["seed"], skip=c["skip"])
            else:
                calib.build_code(str(out), docs, [str(root)], c["mix"], c["max_rows"], c["chunk_chars"], c["seed"], skip=c.get("skip"))
            c["expected"] = out.read_text()
    enc = {k: v for k, v in files.items() if v is not None}
    fixture = {"files": enc, "bad_utf8": {"path": "bad/utf8.rs", "hex": bad.hex()}, "docs": docs, "cases": cases}
    (HERE / "tests" / "fixtures" / "calib.json").write_text(json.dumps(fixture, indent=1, ensure_ascii=True) + "\n")
    print(f"wrote {len(cases)} cases")


if __name__ == "__main__":
    main()
