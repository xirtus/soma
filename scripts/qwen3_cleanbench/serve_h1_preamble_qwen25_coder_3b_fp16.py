#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""H1 arm serving wrapper for Clean Bench v1.

Prepends the *exact* H1 Rust-hygiene preamble from evals/clean/PROTOCOL.md Step C1 to the one
user message built by soma-eval. Nothing else changes: same model, system prompt, parser,
verifier and decoding. It subclasses the tested spine-scan server; run under the same env vars.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serve_spine_scan_fp16 as base  # noqa: E402

# PROTOCOL.md Step C1, exact text (line-wrapped in Markdown; single-spaced here).
H1_PREAMBLE = (
    "Before you answer, check: the code compiles on stable Rust 2021 with no external crates; "
    "the signature is unchanged; every variable is initialised before use; empty inputs and the "
    "minimum and maximum values of each integer type are handled; arithmetic that could overflow "
    "uses a wider type or checked operations; and the answer is the whole `src/lib.rs`."
)


class H1Generator(base.Generator):
    def complete(self, req):
        messages = [dict(m) for m in req["messages"]]
        user_idx = [i for i, m in enumerate(messages) if m.get("role") == "user"]
        if len(user_idx) != 1:
            raise base.P.RequestError("H1 arm expects exactly one user message")
        i = user_idx[0]
        messages[i]["content"] = H1_PREAMBLE + "\n\n" + messages[i]["content"]
        out = dict(req)
        out["messages"] = messages
        return super().complete(out)


def main(argv=None):
    original = base.Generator
    base.Generator = H1Generator
    try:
        return base.main(argv)
    finally:
        base.Generator = original


if __name__ == "__main__":
    sys.exit(main())
