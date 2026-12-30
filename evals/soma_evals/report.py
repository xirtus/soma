# SPDX-License-Identifier: Apache-2.0
"""Build the `soma.eval_report/0.1` document defined in CONTRACT.md."""
import platform
import subprocess

from . import PROMPT_FORMAT, REPORT_SCHEMA, RUNNER_VERSION
from .hashing import code_digest


def _ver(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def environment(sandbox):
    osname = {"darwin": "macos"}.get(platform.system().lower(), platform.system().lower())
    tools = {k: v for k, v in (("rustc", _ver(["rustc", "-V"])), ("cargo", _ver(["cargo", "-V"]))) if v}
    return {"runner": f"soma-evals {RUNNER_VERSION}", "prompt_format": PROMPT_FORMAT, "os": osname,
            "arch": platform.machine(), "tools": tools,
            "sandbox": {"kind": sandbox["kind"], "network": sandbox["network"]}}


def build(suite, target, results, sandbox, started_at, finished_at, hide_tasks=False):
    results = sorted(results, key=lambda r: r["id"])
    total = len(results)
    passed = sum(1 for r in results if r["pass"])
    metrics = {"pass_rate": round(passed / total, 6) if total else 0.0}
    kinds = {}
    for r in results:
        k = kinds.setdefault(r["kind"], [0, 0])
        k[0] += int(r["pass"])
        k[1] += 1
    for kind, (p, n) in sorted(kinds.items()):
        metrics[f"pass_rate/{kind}"] = round(p / n, 6)
    failures = {}
    for r in results:
        if not r["pass"]:
            failures[r["failure"] or "unknown"] = failures.get(r["failure"] or "unknown", 0) + 1
    doc = {
        "schema": REPORT_SCHEMA,
        "suite": dict(suite, tasks=total),
        "target": target,
        "environment": environment(sandbox),
        "metrics": metrics,
        "started_at": started_at,
        "finished_at": finished_at,
        # Counts are here and not in `metrics`: a gate treats every metric as "must not drop".
        # `sandbox_writes` ("workdir" or "anywhere") is here because the 0.1 schema fixes `sandbox`.
        "ext": {"soma_evals": {"passed": passed, "total": total, "failures": failures,
                               "sandbox_writes": sandbox.get("writes", "anywhere"),
                               "runner_code_hash": code_digest()}},
    }
    if not hide_tasks:  # hidden reports are published without per-task detail
        doc["tasks"] = [{"id": r["id"], "score": 1.0 if r["pass"] else 0.0, "hash": r["digest"], "kind": r["kind"],
                         "failure": r["failure"], "duration_s": r["duration_s"]} for r in results]
    return doc


def validate(doc):
    """Validate against the shared contract if its library is installed. Returns True if checked."""
    try:
        import soma_contract
    except ImportError:
        return False
    soma_contract.validate(doc, "eval_report")
    return True
