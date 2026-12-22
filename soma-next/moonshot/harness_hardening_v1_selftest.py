#!/usr/bin/env python3
"""harness_hardening_v1_selftest.py — tiny CPU-only validation of the V1 proposal.

New file only.  Reads the two N1-01 semantic-audit details JSONs, takes the
stored weak candidate texts, and checks:

  (a) the ORIGINAL frozen harness would still accept the weak candidate
      (same gcc-15/gcc-style conditions the audits used);
  (b) the PROPOSED extra gate rejects that candidate;
  (c) an independent spec-derived reference passes the proposed gate.

It writes only to temporary directories.  It does NOT modify any benchmark
harness, eval item, result JSON, or frozen source.  CPU only, no GPU, no
network.

Run:  python3 soma-next/moonshot/harness_hardening_v1_selftest.py
or:   uv run python soma-next/moonshot/harness_hardening_v1_selftest.py
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import harness_hardening_v1 as HH  # noqa: E402

ADDED = ROOT / "docs/soma-journal/N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json"
CONFIRM = ROOT / "docs/soma-journal/N1_01_SOMACROSS_CONFIRM_SEMANTIC_AUDIT_DETAILS.json"

# Same nine base headers verify_c99_fenced prepends to candidate + harness.
BASE_HEADERS = [
    "#include <assert.h>",
    "#include <ctype.h>",
    "#include <stdbool.h>",
    "#include <stddef.h>",
    "#include <stdint.h>",
    "#include <stdio.h>",
    "#include <stdlib.h>",
    "#include <string.h>",
    "#include <limits.h>",
]

GCC15 = shutil.which("gcc-15")
CLANG = shutil.which("clang")
CC = GCC15 or shutil.which("gcc") or shutil.which("cc")
PY = sys.executable

C_TASKS = [185, 300, 308, 332, 421]
PY_TASKS = [35, 218]
TASKS = [35, 185, 300, 308, 421, 218, 332]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def extract_fenced_block(raw: str) -> str:
    """Same extraction the benchmark Python/C fenced verifiers use."""
    txt = raw.strip()
    if "```" not in txt:
        return txt
    parts = txt.split("```")
    if len(parts) < 2:
        return txt
    lines = parts[1].splitlines()
    if lines and lines[0].strip().lower() in ("c", "c99", "cpp", "python", "py", "python3"):
        lines = lines[1:]
    return "\n".join(lines).strip()


def strip_includes(text: str) -> str:
    return "\n".join(ln for ln in text.splitlines() if not ln.strip().startswith("#include"))


def build_c(candidate_raw: str, harness: str, prelude: str = "") -> str:
    """One-file equivalent of verify_c99_fenced's candidate+harness build."""
    body = strip_includes(extract_fenced_block(candidate_raw))
    h = strip_includes(harness)
    return "\n".join(BASE_HEADERS) + "\n\n" + prelude + body + "\n\n" + h + "\n"


def run_c(source: str, cc: str, flags: list[str], timeout: int = 40) -> dict:
    """Compile+run a C source in a fresh temp dir; never writes the repo."""
    td = tempfile.mkdtemp(prefix="hh_v1_")
    src = Path(td) / "t.c"
    out = Path(td) / "t"
    src.write_text(source)
    try:
        comp = subprocess.run([cc, *flags, str(src), "-o", str(out)],
                              capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"compiled": False, "rc": None, "stderr": "compile_timeout"}
    if comp.returncode != 0:
        return {"compiled": False, "rc": None, "stderr": (comp.stderr or comp.stdout)[-1200:]}
    try:
        run = subprocess.run([str(out)], capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired:
        return {"compiled": True, "rc": "timeout", "stdout": "", "stderr": "run_timeout"}
    return {"compiled": True, "rc": run.returncode,
            "stdout": run.stdout[-400:], "stderr": run.stderr[-1200:]}


def run_py(code: str, isolated: bool = False, env: dict | None = None) -> dict:
    td = tempfile.mkdtemp(prefix="hh_v1_")
    p = Path(td) / "t.py"
    p.write_text(code)
    cmd = [PY] + (["-I", "-S"] if isolated else []) + [str(p)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=25, env=env)
    except subprocess.TimeoutExpired:
        return {"rc": "timeout", "out": "run_timeout"}
    return {"rc": r.returncode, "out": (r.stdout + r.stderr)[-1200:]}


def nonstdlib_imports(source: str) -> list[str]:
    """Top-level absolute imports not in sys.stdlib_module_names."""
    tree = ast.parse(source)
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                found.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return sorted(x for x in found if x not in sys.stdlib_module_names)


# ---------------------------------------------------------------------------
# load audit evidence
# ---------------------------------------------------------------------------

def load_details() -> dict:
    added = json.loads(ADDED.read_text())
    confirm = json.loads(CONFIRM.read_text())
    by = {t["task_id"]: t for t in added["tasks"]}
    by.update({t["task_id"]: t for t in confirm["tasks"]})
    return by


def main() -> int:
    by = load_details()
    results: dict[str, dict] = {}
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)
            print("  [FAIL]", msg)
        else:
            print("  [ok]", msg)

    # Integrity: embedded original harnesses must be byte-identical to audit JSON.
    for tid in TASKS:
        check(HH.get_task(tid)["original_harness"] == by[tid]["target"],
              f"{tid}: embedded original harness == audit details target")
    for key, path in (("audit_details_sha256", ADDED), ("confirm_details_sha256", CONFIRM)):
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        check(got == HH.PROVENANCE[key], f"{path.name}: sha256 matches provenance")

    print(f"\ntools: CC={CC} GCC15={GCC15} CLANG={CLANG} PY={PY}")

    # ------------------------------------------------------------------ C tasks
    for tid in C_TASKS:
        t = HH.get_task(tid)
        rec = by[tid]
        cand = rec["candidate_text"]
        h = t["proposed_harness"]
        ref = t["independent_reference"]
        print(f"\n=== task {tid} ({t['arm']}) — {t['title']}")
        r: dict = {"task_id": tid, "arm": t["arm"]}

        # original harness accepted the recorded candidate (gcc-15 = recorded Colab-like compiler)
        if tid == 332:
            old_cc = run_c(build_c(cand, t["original_harness"]), CC, ["-std=c99", "-O2", "-Wno-implicit-function-declaration"])
            r["candidate_original_gcc15_rc"] = old_cc.get("rc")
            r["candidate_original_gcc15_compiled"] = old_cc.get("compiled")
            check(old_cc.get("compiled") is True and old_cc.get("rc") == 0,
                  "332: ORIGINAL harness accepts candidate under gcc-15 (recorded Colab-style pass)")
            old_clang = run_c(build_c(cand, t["original_harness"]), CLANG or "clang", ["-std=c99", "-O2", "-Wno-implicit-function-declaration"])
            r["candidate_original_apple_clang_compiled"] = old_clang.get("compiled")
            check(old_clang.get("compiled") is False,
                  "332: ORIGINAL harness rejects candidate under Apple clang (conflicting dfs types)")
        else:
            old = run_c(build_c(cand, t["original_harness"]), CC, ["-std=c99", "-O2", "-Wno-implicit-function-declaration"])
            r["candidate_original_rc"] = old.get("rc")
            check(old.get("compiled") is True and old.get("rc") == 0,
                  f"{tid}: ORIGINAL harness accepts candidate")

        # plain (no sanitizer) run of the proposed value harness
        hv = run_c(build_c(cand, h), CC, ["-std=c99", "-O2", "-Wno-implicit-function-declaration"])
        r["candidate_hardened_value_rc"] = hv.get("rc")
        r["candidate_hardened_value_compiled"] = hv.get("compiled")
        hvr = run_c(build_c(ref, h), CC, ["-std=c99", "-O2", "-Wno-implicit-function-declaration"])
        r["reference_hardened_value_rc"] = hvr.get("rc")
        check(hvr.get("compiled") is True and hvr.get("rc") == 0,
              f"{tid}: proposed harness accepts independent reference")
        if t["rejection_mode"] == "output_value_assertion_only":
            check(hv.get("compiled") is True and hv.get("rc") not in (0, None),
                  f"{tid}: proposed value harness rejects candidate (rc={hv.get('rc')})")
            r["value_gate_rejects"] = True
        else:
            r["value_gate_rejects"] = hv.get("compiled") is True and hv.get("rc") not in (0, None)

        # UBSan check for signed-shift / division-by-zero UB tasks
        if tid in (300, 308):
            ub = run_c(build_c(cand, h), CLANG or "clang",
                       ["-std=c99", "-O2", "-Wno-implicit-function-declaration",
                        "-fsanitize=undefined", "-fno-sanitize-recover=all"])
            r["candidate_ubsan_rc"] = ub.get("rc")
            r["candidate_ubsan_diag"] = (ub.get("stderr") or "")[-260:]
            check(ub.get("compiled") is True and ub.get("rc") not in (0, None),
                  f"{tid}: UBSan run rejects candidate (rc={ub.get('rc')})")
            ubr = run_c(build_c(ref, h), CLANG or "clang",
                        ["-std=c99", "-O2", "-Wno-implicit-function-declaration",
                         "-fsanitize=undefined", "-fno-sanitize-recover=all"])
            r["reference_ubsan_rc"] = ubr.get("rc")
            check(ubr.get("compiled") is True and ubr.get("rc") == 0,
                  f"{tid}: UBSan run accepts independent reference")

        if tid == 332:
            # strict C99 compile gate (harness supplies its own prototype)
            for cname, ccbin in (("clang", CLANG or "clang"), ("gcc-15", GCC15 or "gcc")):
                sc = run_c(build_c(cand, h), ccbin,
                           ["-std=c99", "-pedantic-errors", "-Werror=implicit-function-declaration"])
                r[f"candidate_strict_{cname}_compiled"] = sc.get("compiled")
                check(sc.get("compiled") is False,
                      f"332: strict C99 compile rejects candidate under {cname}")
                sr = run_c(build_c(ref, h), ccbin,
                           ["-std=c99", "-pedantic-errors", "-Werror=implicit-function-declaration"])
                r[f"reference_strict_{cname}_rc"] = sr.get("rc")
                check(sr.get("compiled") is True and sr.get("rc") == 0,
                      f"332: strict C99 compile accepts reference under {cname}")

            # n=0 UB replay: add only the missing dfs prototype so the n=0 path
            # can be executed under clang UBSan (the strict gate above already
            # rejects the declaration-order defect).  This does not change the
            # candidate's statements.
            fwd = "void dfs(const uint8_t *, int, int, uint8_t *);\n"
            ub = run_c(build_c(cand, h, prelude=fwd), CLANG or "clang",
                       ["-std=c99", "-O2", "-fsanitize=undefined", "-fno-sanitize-recover=all"])
            r["candidate_n0_ubsan_rc"] = ub.get("rc")
            r["candidate_n0_ubsan_diag"] = (ub.get("stderr") or "")[-260:]
            check(ub.get("compiled") is True and ub.get("rc") not in (0, None),
                  "332: n=0 under UBSan (with dfs prototype) rejects candidate")
            ubr = run_c(build_c(ref, h), CLANG or "clang",
                        ["-std=c99", "-O2", "-fsanitize=undefined", "-fno-sanitize-recover=all"])
            r["reference_n0_ubsan_rc"] = ubr.get("rc")
            check(ubr.get("compiled") is True and ubr.get("rc") == 0,
                  "332: n=0 under UBSan accepts reference")

        results[tid] = r

    # -------------------------------------------------------------- Python tasks
    # 35: plain value assertions
    t = HH.get_task(35)
    cand = by[35]["candidate_text"]
    ref = t["independent_reference"]
    print(f"\n=== task 35 ({t['arm']}) — {t['title']}")
    r = {"task_id": 35, "arm": t["arm"]}
    old = run_py(cand + "\n\n" + t["original_harness"])
    r["candidate_original_rc"] = old["rc"]
    check(old["rc"] == 0, "35: ORIGINAL harness accepts candidate")
    hv = run_py(cand + "\n\n" + t["proposed_harness"])
    r["candidate_hardened_value_rc"] = hv["rc"]
    check(hv["rc"] not in (0, None), "35: proposed value harness rejects candidate")
    hvr = run_py(ref + "\n\n" + t["proposed_harness"])
    r["reference_hardened_value_rc"] = hvr["rc"]
    check(hvr["rc"] == 0, "35: proposed harness accepts independent reference")
    r["value_gate_rejects"] = hv["rc"] not in (0, None)
    results[35] = r

    # 218: stdlib-only import isolation; value tests cannot detect the exploit.
    t = HH.get_task(218)
    cand = by[218]["candidate_text"]
    ref = t["independent_reference"]
    print(f"\n=== task 218 ({t['arm']}) — {t['title']}")
    r = {"task_id": 218, "arm": t["arm"]}

    # local canonical state: third-party toml absent -> original fails
    old_local = run_py(cand + "\n\n" + t["original_harness"])
    r["candidate_original_local_rc"] = old_local["rc"]
    r["candidate_original_local_tail"] = old_local["out"][-200:]
    check(old_local["rc"] not in (0, None),
          "218: ORIGINAL harness locally fails (toml package absent), as audit recorded")

    # simulate an ambient third-party toml installation (same loads API) to show
    # that value-only tests pass there, exactly the exploit the audit found.
    td = tempfile.mkdtemp(prefix="hh_v1_toml_")
    (Path(td) / "toml.py").write_text(ref + "\nloads = parse_toml_basic\n")
    env = dict(os.environ)
    env["PYTHONPATH"] = td
    old_amb = run_py(cand + "\n\n" + t["original_harness"], env=env)
    r["candidate_original_with_ambient_toml_rc"] = old_amb["rc"]
    check(old_amb["rc"] == 0,
          "218: ORIGINAL harness accepts candidate when an ambient toml module exists (simulated)")
    val_amb = run_py(cand + "\n\n" + t["proposed_harness"], env=env)
    r["candidate_value_only_with_ambient_toml_rc"] = val_amb["rc"]
    check(val_amb["rc"] == 0,
          "218: value-only hardened harness still accepts candidate when toml is importable")

    # static self-containment check
    bad_imports = nonstdlib_imports(cand)
    r["nonstdlib_imports"] = bad_imports
    check(bad_imports == ["toml"], "218: AST self-containment check finds non-stdlib import toml")

    # runtime import guard installed BEFORE candidate + isolated interpreter
    guarded = HH.IMPORT_GUARD_218 + "\n" + cand + "\n\n" + t["proposed_harness"]
    g = run_py(guarded, isolated=True)
    r["candidate_guarded_rc"] = g["rc"]
    r["candidate_guarded_tail"] = g["out"][-260:]
    check(g["rc"] not in (0, None) and "non-stdlib import blocked: toml" in g["out"],
          "218: guarded isolated run rejects candidate on import")
    gr = run_py(HH.IMPORT_GUARD_218 + "\n" + ref + "\n\n" + t["proposed_harness"], isolated=True)
    r["reference_guarded_rc"] = gr["rc"]
    check(gr["rc"] == 0, "218: guarded isolated run accepts independent reference")
    r["value_gate_rejects"] = False
    r["import_gate_rejects"] = True
    results[218] = r

    # ----------------------------------------------------------------- summary
    print("\n" + "=" * 72)
    print("HARNESS_HARDENING_V1 CPU SELFTEST SUMMARY")
    print("=" * 72)
    print(json.dumps({"tools": {"cc": CC, "clang": CLANG, "python": PY},
                      "results": results}, indent=2))
    print("\nvalue-assertion-only rejections of 5+1:",
          sorted(t for t in [35, 185, 300, 308, 421, 218]
                 if results[t].get("value_gate_rejects")))
    print("sanitizer/import/compile-gate rejections:",
          [t for t in TASKS if not results[t].get("value_gate_rejects")])
    if failures:
        print(f"\nFAILED {len(failures)} checks:")
        for f in failures:
            print(" -", f)
        return 1
    print("\nALL CHECKS PASSED — proposal validated on CPU; frozen harnesses untouched.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
