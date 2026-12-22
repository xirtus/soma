#!/usr/bin/env python3
"""SomaExact CPU preflight (NEW file, 2026-12-21) -- exhaustive-oracle mechanics only.

This is NOT the SomaExact experiment and contains NO SomaExact task.  It exercises the
grading mechanics of a "closed-domain exact-equivalence" oracle on two throwaway toy
specs whose entire legal input domain is enumerable (65,536 tuples each):

  * one independently written Python reference and one C reference agree on every input;
  * a correct C candidate is ACCEPTED by the exhaustive check;
  * six designed mutants (including single-input boundary-only defects) are REJECTED;
  * a 64-case seeded random battery misses some of those defects (leniency witness);
  * the whole thing compiles and runs under -fsanitize=address,undefined in seconds.

No model, no GPU, no Colab, no network, no existing file is read or modified.  Writes one
new receipt JSON.  Exit code 0 iff every expected check holds.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RECEIPT_PATH = os.path.join(
    ROOT, "docs", "soma-journal", "SOMAEXACT_PREFLIGHT_RECEIPT_2026-12-21.json"
)
SEED = 20261227
CC = os.environ.get("CC", "cc")
CFLAGS = [
    "-std=c11", "-O1", "-g", "-fsanitize=address,undefined",
    "-fno-sanitize-recover=all",
]


def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Toy A: popcount of a uint16, domain 0..65535 (65,536 inputs).
# ---------------------------------------------------------------------------
PY_A = lambda x: bin(x & 0xFFFF).count("1")

CAND_PREFIX = "#include <stdint.h>\n"

C_REF_A = """
#include <stdint.h>
uint32_t sxe_ref_popcount16(uint16_t x) {
    uint32_t c = 0;
    while (x) { c += (uint32_t)(x & 1u); x >>= 1; }
    return c;
}
"""

A_EXHAUSTIVE = r"""
#include <stdint.h>
#include <stdio.h>
uint32_t sxe_ref_popcount16(uint16_t);
uint32_t sxe_cand_popcount16(uint16_t);
int main(void) {
    unsigned long n = 0;
    for (unsigned x = 0; x < 65536u; ++x) {
        uint16_t v = (uint16_t)x;
        uint32_t got = sxe_cand_popcount16(v), want = sxe_ref_popcount16(v);
        if (got != want) { printf("MISMATCH x=%u got=%u want=%u\n", x, got, want); return 1; }
        n++;
    }
    printf("OK n=%lu\n", n);
    return 0;
}
"""

A_DUMP = r"""
#include <stdint.h>
#include <stdio.h>
uint32_t sxe_ref_popcount16(uint16_t);
int main(void) {
    for (unsigned x = 0; x < 65536u; ++x) printf("%u\n", (unsigned)sxe_ref_popcount16((uint16_t)x));
    return 0;
}
"""

A_CANDIDATES = {
    "correct": "uint32_t sxe_cand_popcount16(uint16_t x) { return (uint32_t)__builtin_popcount((unsigned)x); }",
    "mutant_lowbyte": "uint32_t sxe_cand_popcount16(uint16_t x) { return (uint32_t)__builtin_popcount((unsigned)(x & 0xffu)); }",
    "mutant_zero_only": "uint32_t sxe_cand_popcount16(uint16_t x) { return x == 0 ? 1u : (uint32_t)__builtin_popcount((unsigned)x); }",
    "mutant_65535_only": "uint32_t sxe_cand_popcount16(uint16_t x) { return (uint32_t)__builtin_popcount((unsigned)x) - (x == 65535u ? 1u : 0u); }",
}

# ---------------------------------------------------------------------------
# Toy B: clamp(x*k, -1000, 1000) for int8 x and uint8 k; domain 256*256=65,536.
# ---------------------------------------------------------------------------
def py_b(x: int, k: int) -> int:
    p = x * k
    return -1000 if p < -1000 else (1000 if p > 1000 else p)


C_REF_B = """
#include <stdint.h>
int16_t sxe_ref_clamp_scaled(int8_t x, uint8_t k) {
    int32_t p = (int32_t)x * (int32_t)k;
    if (p < -1000) return (int16_t)-1000;
    if (p > 1000) return (int16_t)1000;
    return (int16_t)p;
}
"""

B_EXHAUSTIVE = r"""
#include <stdint.h>
#include <stdio.h>
int16_t sxe_ref_clamp_scaled(int8_t, uint8_t);
int16_t sxe_cand_clamp_scaled(int8_t, uint8_t);
int main(void) {
    unsigned long n = 0;
    for (int xi = -128; xi <= 127; ++xi)
        for (int ki = 0; ki <= 255; ++ki) {
            int16_t got = sxe_cand_clamp_scaled((int8_t)xi, (uint8_t)ki);
            int16_t want = sxe_ref_clamp_scaled((int8_t)xi, (uint8_t)ki);
            if (got != want) { printf("MISMATCH x=%d k=%d got=%d want=%d\n", xi, ki, (int)got, (int)want); return 1; }
            n++;
        }
    printf("OK n=%lu\n", n);
    return 0;
}
"""

B_DUMP = r"""
#include <stdint.h>
#include <stdio.h>
int16_t sxe_ref_clamp_scaled(int8_t, uint8_t);
int main(void) {
    for (int xi = -128; xi <= 127; ++xi)
        for (int ki = 0; ki <= 255; ++ki)
            printf("%d\n", (int)sxe_ref_clamp_scaled((int8_t)xi, (uint8_t)ki));
    return 0;
}
"""

B_CANDIDATES = {
    "correct": "int16_t sxe_cand_clamp_scaled(int8_t x, uint8_t k) { int32_t p = (int32_t)x * (int32_t)k; if (p < -1000) return (int16_t)-1000; if (p > 1000) return (int16_t)1000; return (int16_t)p; }",
    "mutant_no_lower_clamp": "int16_t sxe_cand_clamp_scaled(int8_t x, uint8_t k) { int32_t p = (int32_t)x * (int32_t)k; if (p > 1000) return (int16_t)1000; return (int16_t)p; }",
    "mutant_minus1000_only": "int16_t sxe_cand_clamp_scaled(int8_t x, uint8_t k) { int32_t p = (int32_t)x * (int32_t)k; if (p < -1000) return (int16_t)-1000; if (p > 1000) return (int16_t)1000; if (p == -1000) return (int16_t)-999; return (int16_t)p; }",
    "mutant_zero_k": "int16_t sxe_cand_clamp_scaled(int8_t x, uint8_t k) { if (k == 0) return (int16_t)1; int32_t p = (int32_t)x * (int32_t)k; if (p < -1000) return (int16_t)-1000; if (p > 1000) return (int16_t)1000; return (int16_t)p; }",
}


def compile_run(work: str, tag: str, srccodes, extra_cflags=None):
    """Compile given C sources together, run the binary, return timing/exit/stdout/stderr."""
    files = []
    for i, code in enumerate(srccodes):
        p = os.path.join(work, f"{tag}_{i}.c")
        with open(p, "w") as f:
            f.write(code)
        files.append(p)
    exe = os.path.join(work, tag)
    cmd = [CC, *CFLAGS, *(extra_cflags or []), *files, "-o", exe]
    t0 = time.perf_counter()
    cp = subprocess.run(cmd, capture_output=True, text=True)
    t_compile = time.perf_counter() - t0
    out = {"compile_rc": cp.returncode, "compile_s": round(t_compile, 4),
           "compile_stderr_tail": cp.stderr[-400:]}
    if cp.returncode != 0:
        out.update({"run_rc": None, "run_s": None, "stdout_tail": "", "stderr_tail": ""})
        return out
    t0 = time.perf_counter()
    try:
        rp = subprocess.run([exe], capture_output=True, text=True, timeout=120)
        out.update({"run_rc": rp.returncode, "run_s": round(time.perf_counter() - t0, 4),
                    "stdout_tail": rp.stdout[-200:], "stderr_tail": rp.stderr[-300:]})
    except subprocess.TimeoutExpired:
        out.update({"run_rc": "TIMEOUT", "run_s": round(time.perf_counter() - t0, 4),
                    "stdout_tail": "", "stderr_tail": ""})
    return out


def main() -> int:
    t_start = time.time()
    compiler_version = subprocess.run([CC, "--version"], capture_output=True, text=True).stdout.strip()
    work = tempfile.mkdtemp(prefix="somaexact_preflight_")
    receipt = {
        "schema": "somaexact.preflight.v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "RUNNING",
        "scope": "toy mechanics only; NOT the SomaExact panel; no model/GPU/Colab/network; only this new script + receipt created",
        "seed": SEED,
        "compiler_version_first_line": compiler_version.splitlines()[0] if compiler_version else "",
        "cflags": CFLAGS,
        "script_path": os.path.relpath(os.path.abspath(__file__), ROOT),
        "receipt_path": os.path.relpath(RECEIPT_PATH, ROOT),
        "tasks": [],
        "checks": {},
        "totals": {},
    }

    total_eval = 0
    mutants = 0
    mutants_rejected = 0
    correct_accepted = 0

    for label, dump_code, ref_py_lines, refcode, cands, etor, enum_sha in [
        ("toy_popcount16", A_DUMP, None, C_REF_A, A_CANDIDATES, A_EXHAUSTIVE,
         sha_text("\n".join(str(i) for i in range(65536)) + "\n")),
        ("toy_clamp_scaled", B_DUMP, None, C_REF_B, B_CANDIDATES, B_EXHAUSTIVE,
         sha_text("\n".join(f"{xi},{ki}" for xi in range(-128, 128) for ki in range(256)) + "\n")),
    ]:
        task = {"task": label, "domain_size": 65536, "domain_enum_sha256": enum_sha}
        # 1) Python reference over the whole domain, as one canonical text blob.
        if label == "toy_popcount16":
            py_lines = [str(PY_A(x)) for x in range(65536)]
            py_ref_src = "lambda x: bin(x & 0xFFFF).count('1')"
        else:
            vals = []
            for xi in range(-128, 128):
                for ki in range(256):
                    vals.append(str(py_b(xi, ki)))
            py_lines = vals
            py_ref_src = "p=x*k; clamp to [-1000,1000]"
        py_blob = "\n".join(py_lines) + "\n"
        task["python_reference"] = {"source_sha256": sha_text(py_ref_src),
                                    "all_inputs_sha256": sha_text(py_blob),
                                    "all_inputs_n": len(py_lines)}
        # 2) C reference dump over the whole domain -> must hash identically.
        rr = compile_run(work, f"{label}_refdump", [refcode, dump_code])
        c_blob = rr.pop("stdout_tail", "")
        # rerun to get the full stdout (compile_run keeps only a tail); cheap and explicit
        exe = os.path.join(work, f"{label}_refdump")
        full = subprocess.run([exe], capture_output=True, text=True, timeout=120).stdout if rr.get("run_rc") == 0 else ""
        task["c_reference_dump"] = rr
        task["python_vs_c_reference"] = {
            "agree_all_inputs": sha_text(full) == sha_text(py_blob) and len(full) == len(py_blob),
            "c_all_inputs_sha256": sha_text(full), "c_bytes": len(full), "python_bytes": len(py_blob),
        }
        # 3) candidates on the exhaustive check
        results = []
        for cname, csrc in cands.items():
            r = compile_run(work, f"{label}_{cname}", [refcode, etor, CAND_PREFIX + csrc])
            nm = os.path.basename(os.path.join(work, f"{label}_{cname}"))
            started = r.get("run_s") or 0
            passed = (r.get("run_rc") == 0 and "OK n=65536" in (r.get("stdout_tail") or ""))
            results.append({"candidate": cname, "sha256": sha_text(csrc), "exhaustive_verdict":
                            "EXACT_PASS" if passed else "EXACT_FAIL", **r})
            if cname == "correct":
                correct_accepted += int(passed)
            else:
                mutants += 1
                mutants_rejected += int(not passed)
            total_eval += 65536
        task["exhaustive_candidates"] = results
        # 4) a fixed 64-case seeded random battery on the same candidates (leniency witness)
        rng = random.Random(SEED)
        if label == "toy_popcount16":
            cases = [rng.randrange(65536) for _ in range(64)]
            array_decl = "static const uint16_t CASES[64] = {" + ",".join(map(str, cases)) + "};"
            sample_body = (
                "int main(void){ unsigned long n=0; for(unsigned i=0;i<64;i++){ uint16_t v=CASES[i];"
                " if(sxe_cand_popcount16(v)!=sxe_ref_popcount16(v)){ printf(\"MISMATCH i=%u\\n\",i); return 1;} n++;}"
                " printf(\"OK n=%lu\\n\", n); return 0; }")
            sample_fields = "uint32_t sxe_ref_popcount16(uint16_t); uint32_t sxe_cand_popcount16(uint16_t);\n"
        else:
            cases = [(rng.randrange(-128, 128), rng.randrange(256)) for _ in range(64)]
            array_decl = ("static const int16_t CX[64] = {" + ",".join(str(a) for a, _ in cases) + "};\n"
                          "static const uint8_t CK[64] = {" + ",".join(str(b) for _, b in cases) + "};")
            sample_body = (
                "int main(void){ unsigned long n=0; for(unsigned i=0;i<64;i++){"
                " int16_t got=sxe_cand_clamp_scaled((int8_t)CX[i],(uint8_t)CK[i]);"
                " int16_t want=sxe_ref_clamp_scaled((int8_t)CX[i],(uint8_t)CK[i]);"
                " if(got!=want){ printf(\"MISMATCH i=%u\\n\",i); return 1;} n++;}"
                " printf(\"OK n=%lu\\n\", n); return 0; }")
            sample_fields = "int16_t sxe_ref_clamp_scaled(int8_t,uint8_t); int16_t sxe_cand_clamp_scaled(int8_t,uint8_t);\n"
        sample_driver = ("#include <stdint.h>\n#include <stdio.h>\n" + sample_fields +
                         array_decl + "\n" + sample_body + "\n")
        sample_results = []
        for cname, csrc in cands.items():
            r = compile_run(work, f"{label}_sample_{cname}", [refcode, sample_driver, CAND_PREFIX + csrc])
            passed = (r.get("run_rc") == 0 and "OK n=64" in (r.get("stdout_tail") or ""))
            sample_results.append({"candidate": cname, "sampled_verdict":
                                   "SAMPLED_PASS" if passed else "SAMPLED_FAIL", **r})
        task["sampled_64_battery"] = {"seed": SEED, "n_cases": 64, "candidates": sample_results}
        # leniency witness: any exact-fail candidate accepted by the 64-case battery
        exmap = {r["candidate"]: r["exhaustive_verdict"] for r in results}
        lenient = [r["candidate"] for r in sample_results
                   if r["sampled_verdict"] == "SAMPLED_PASS" and exmap.get(r["candidate"]) == "EXACT_FAIL"]
        task["sampled_battery_misses"] = lenient
        receipt["tasks"].append(task)

    receipt["checks"] = {
        "python_vs_c_reference_all_inputs_both_tasks":
            all(t["python_vs_c_reference"]["agree_all_inputs"] for t in receipt["tasks"]),
        "correct_candidates_accepted_2_of_2": correct_accepted == 2,
        "designed_mutants_rejected": f"{mutants_rejected}/{mutants}",
        "all_mutants_rejected": mutants_rejected == mutants,
        "sampled_battery_misses_at_least_one_single_input_defect":
            any(t["sampled_battery_misses"] for t in receipt["tasks"]),
        "exhaustive_checks_domains_are_65536_each": all(t["domain_size"] == 65536 for t in receipt["tasks"]),
    }
    receipt["totals"] = {
        "tasks": len(receipt["tasks"]), "inputs_per_task": 65536,
        "exhaustive_candidate_evaluations": total_eval,
        "correct_accepted": correct_accepted, "mutants": mutants,
        "mutants_rejected": mutants_rejected,
        "wall_s_preflight": round(time.time() - t_start, 2),
    }
    ok = (receipt["checks"]["python_vs_c_reference_all_inputs_both_tasks"]
          and receipt["checks"]["correct_candidates_accepted_2_of_2"]
          and receipt["checks"]["all_mutants_rejected"]
          and receipt["checks"]["sampled_battery_misses_at_least_one_single_input_defect"])
    receipt["status"] = "PASS" if ok else "FAIL"

    # Self-hash of the script and deterministic-ish receipt (hash only meaningful after write).
    receipt["script_sha256"] = sha_file(os.path.abspath(__file__))
    with open(RECEIPT_PATH, "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=False)
        f.write("\n")
    print(json.dumps({"status": receipt["status"], "checks": receipt["checks"],
                      "totals": receipt["totals"], "receipt": RECEIPT_PATH}, indent=2))
    print("script_sha256", receipt["script_sha256"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
