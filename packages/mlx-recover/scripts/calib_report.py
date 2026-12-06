#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Table for the F4 calibration comparison (macq/f4-calib-qwen3-0.6b.sh): one row per gate and
calibration source, from <dir>/<source>.state.json and <dir>/<source>.<gate>.code_nll.json.

Columns that compare across sources (same text for every source): heldout_kl, heldout ppl ratio,
code loss ratio on all smoke fixes and on harvested ones only (the generated smoke tasks share a
template with the `synth` calibration documents, so the harvested-only column is the stricter one).
ppl_ratio / kl are on each source's own test split and do not compare across sources.

    python scripts/calib_report.py docs/macq/f4-calib-qwen3-0.6b
"""
import json
import sys
from pathlib import Path

SOURCES = ("repos", "code", "mix")


def generated(task_id: str) -> bool:
    return task_id.startswith(("frame-", "struct-"))


def harvested_nll(path: Path):
    if not path.is_file():
        return None
    rows = [r for r in json.loads(path.read_text())["tasks"] if not generated(r["id"])]
    n = sum(r["answer_tokens"] for r in rows)
    return sum(r["nll"] * r["answer_tokens"] for r in rows) / n if n else None


def main(d: Path):
    out = ["# F4: repo-text vs code calibration, Qwen3-0.6B", ""]
    env = d / "env.txt"
    if env.is_file():
        out += [env.read_text().strip(), ""]
    cols = ["gate", "source", "bpw", "heldout_kl", "heldout_ppl_ratio", "code_nll_ratio", "code_nll_ratio_harvested",
            "own ppl_ratio", "own kl", "calib rows"]
    out += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    best = {}
    for src in SOURCES:
        f = d / f"{src}.state.json"
        if not f.is_file():
            continue
        st = json.loads(f.read_text())
        stages = st["stages"]
        base_h = harvested_nll(d / f"{src}.gate_base.code_nll.json")
        for gid, e in stages.items():
            if not gid.startswith("gate_") or gid == "gate_base" or "result" not in e:
                continue
            m = e["result"]["metrics"]
            h = harvested_nll(d / f"{src}.{gid}.code_nll.json")
            hr = h / base_h if h and base_h else None
            fmt = lambda v, p=4: "-" if v is None else f"{v:.{p}f}"  # noqa: E731
            out.append("| " + " | ".join([gid, src, fmt(m.get("bits_per_weight"), 2), fmt(m.get("heldout_kl")),
                                           fmt(m.get("heldout_ppl_ratio")), fmt(m.get("code_nll_ratio")), fmt(hr),
                                           fmt(m.get("ppl_ratio")), fmt(m.get("kl")), str(st.get("calib", {}).get("rows", "-"))]) + " |")
            best.setdefault(gid, {})[src] = (m.get("heldout_kl"), m.get("code_nll_ratio"), hr)
    out += ["", "## Gate: code source vs repo text at the same bpw", ""]
    verdict = True
    for gid, by in best.items():
        if gid == "gate_u4" or "repos" not in by:
            continue  # gate_u4 is round-to-nearest: calibration is not used (control)
        r = by["repos"]
        for src in ("code", "mix"):
            if src not in by:
                continue
            c = by[src]
            ok = all(a is not None and b is not None and a < b for a, b in zip(c[:2], r[:2]))
            if src == "code":
                verdict &= ok
            out.append(f"- {gid} {src}: heldout_kl {c[0]:.4f} vs {r[0]:.4f}, code_nll_ratio {c[1]:.4f} vs {r[1]:.4f}"
                       f" (harvested only {c[2] or 0:.4f} vs {r[2] or 0:.4f}): {'LOWER' if ok else 'not lower'}")
    out += ["", f"Gate (code < repos on held-out KL and code loss ratio at every recovered size): {'PASS' if verdict and best else 'FAIL'}"]
    print("\n".join(out))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
