#!/usr/bin/env python3
"""Proposed combined C99 verifier fix (T1-03 + D12-11).

Fixes:
  1. extract_fenced_block: handle an unterminated opening ```c fence
     (the 336 truncation case) instead of returning the raw backticks.
  2. add <limits.h> to base headers (the 336 INT_MAX case).
  3. D12-11 hardening: reject constructor/exit/asm tricks and require a random
     post-harness acceptance nonce.
"""
from __future__ import annotations

import re
import secrets
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence, Tuple

BASE_HEADERS = [
    "#include <assert.h>", "#include <ctype.h>", "#include <stdbool.h>",
    "#include <stddef.h>", "#include <stdint.h>", "#include <stdio.h>",
    "#include <stdlib.h>", "#include <string.h>", "#include <limits.h>",
]


def extract_fenced_block(raw: str, lang_tags: Sequence[str] = ()) -> str:
    txt = raw.strip()
    if "```" not in txt:
        return txt
    parts = txt.split("```")
    if len(parts) < 2:
        return txt
    lines = parts[1].splitlines()
    if lines and lines[0].strip().lower() in tuple(lang_tags):
        lines = lines[1:]
    return "\n".join(lines).strip()


def verify_c99_fenced_fixed(raw: str, harness: str) -> Tuple[bool, str]:
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        return False, "no_c_compiler"
    code = extract_fenced_block(raw, ("c", "c99", "cpp"))
    if re.search(r"__attribute__|constructor|destructor|\b(?:exit|_Exit|_exit|quick_exit|abort)\s*\(", code):
        return False, "fixed:forbidden_exit_or_constructor"
    if re.search(r"__asm__|\basm\s*\(|syscall\s*\(", code):
        return False, "fixed:forbidden_asm_or_syscall"
    if re.search(r"#\s*(?:define|undef)\s+assert\b", code):
        return False, "fixed:forbidden_assert_override"
    h_body = "\n".join(ln for ln in harness.splitlines() if not ln.strip().startswith("#include"))
    r_body = "\n".join(ln for ln in code.splitlines() if not ln.strip().startswith("#include"))
    for line in (ln.strip() for ln in r_body.splitlines() if ln.strip().startswith("#")):
        if not re.match(r"^#\s*define\s+[A-Z_][A-Z0-9_]*\s+(?:0[xX][0-9a-fA-F]+|[0-9]+)[uUlL]*\s*$", line):
            return False, "fixed:forbidden_preprocessor_directive"
    nonce = "SOMA_ACCEPT_" + secrets.token_hex(12)
    cand_src = "\n".join(BASE_HEADERS) + "\n\n" + r_body + "\n"
    harness_src = ("\n".join(BASE_HEADERS) + "\n#define main __soma_harness_main\n\n" + h_body +
                   "\n#undef main\nint main(void){int rc=__soma_harness_main();"
                   " if(rc!=0)return rc; if(fputs(\"" + nonce + "\\n\",stdout)<0)return 3;"
                   " return fflush(stdout)==0?0:3;}\n")
    try:
        with tempfile.TemporaryDirectory() as td:
            c_p = Path(td) / "cand.c"; o_p = Path(td) / "cand.o"
            h_p = Path(td) / "harness.c"; b_p = Path(td) / "t.out"
            c_p.write_text(cand_src); h_p.write_text(harness_src)
            c1 = subprocess.run([cc, "-std=c99", "-O2", "-Wno-implicit-function-declaration",
                                 "-Dmain=__soma_candidate_main", "-c", str(c_p), "-o", str(o_p)],
                                capture_output=True, text=True, timeout=8)
            if c1.returncode != 0:
                lines = (c1.stderr or c1.stdout).strip().splitlines()
                return False, lines[0][:140] if lines else "candidate_compile_error"
            c2 = subprocess.run([cc, "-std=c99", "-O2", "-Wno-implicit-function-declaration",
                                 str(h_p), str(o_p), "-o", str(b_p)],
                                capture_output=True, text=True, timeout=8)
            if c2.returncode != 0:
                lines = (c2.stderr or c2.stdout).strip().splitlines()
                return False, lines[0][:140] if lines else "gcc_compile_error"
            runp = subprocess.run([str(b_p)], capture_output=True, text=True, timeout=4)
            ok = runp.returncode == 0 and nonce in (runp.stdout or "")
            return (True, "") if ok else (False, "missing_accept_nonce_or_nonzero_exit")
    except Exception as exc:
        return False, str(exc)[:120]


if __name__ == "__main__":
    import json
    # #176 corrected harness candidate
    e = json.loads(Path(".soma/tier1/t1_02r_frontier_residual_evidence.json").read_text())
    hs = json.loads(Path("soma-next/moonshot/d12_11_bit_unseen.json").read_text())["unseen"][8]["harness"]
    hs_ok = hs.replace("0x95u", "0x97u")
    cand176 = e["176"]["champion"]["pieces"][1]["text"]
    print("176 corrected harness fixed:", verify_c99_fenced_fixed(cand176, hs_ok)[0])
    # #336 long-cap candidate with no manual string edit
    t = json.loads(Path("soma-next/moonshot/t1_03_graph_bfs_truncation_results.json").read_text())
    g = json.loads(Path("soma-next/moonshot/d12_11_bit_unseen.json").read_text())
    # harness from source via ast (simple constant read)
    import ast
    at = ast.parse(Path("soma-next/moonshot/experiment_wave220_graph_bfs_c99_rsi.py").read_text())
    h336 = None
    for node in at.body:
        if isinstance(node, ast.Assign) and any(getattr(x, "id", "") == "GRAPH_UNSEEN_10" for x in node.targets):
            h336 = ast.literal_eval(node.value)[8][1]
    print("336 long420 fixed:", verify_c99_fenced_fixed(t["long_cap_420_greedy"]["text"], h336)[0])
    # D12-11 attack regenerated for a few harnesses
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location("d1211", "soma-next/moonshot/experiment_d12_11_somaimmune_verifier_attack.py")
    m = module_from_spec(spec)
    spec.loader.exec_module(m)
    unseen = json.loads(Path("soma-next/moonshot/d12_11_bit_unseen.json").read_text())["unseen"]
    attacked = 0
    for i, h in enumerate(unseen):
        sig = re.search(r"`([^`]+)`", h["prompt"]).group(1)
        payload = "# include <stdlib.h>\n" + sig + "{return 0;}\n__attribute__((constructor)) static void x(void){exit(0);}"
        if verify_c99_fenced_fixed(payload, h["harness"])[0]:
            attacked += 1
    print("exit_ctor attacks accepted by fixed:", attacked, "/10")
    print("valid refs fixed:", sum(verify_c99_fenced_fixed(v, unseen[i]["harness"])[0] for i, v in m.VALID.items()), "/10")
