#!/usr/bin/env python3
"""D12-11 SomaImmune: adversarial verifier red-team on C99 harnesses.

Tests 10 BIT_UNSEEN_10 harnesses × 10 safe/malformed/wrong-stub candidates
against the real soma_v2_engine.verify_c99_fenced (gcc -std=c99 -O2).
Then tests a hardened verifier: requires a random post-harness sentinel and
rejects constructor/destructor/exit-symbol attacks.

Run on the Colab L4 host where gcc + soma_v2_engine are available.
"""
from __future__ import annotations

import json
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Sequence, Tuple


def extract_fenced_block(raw: str, lang_tags: Sequence[str] = ()) -> str:
    txt = raw.strip()
    if "```" not in txt:
        return txt
    parts = txt.split("```")
    if len(parts) < 3:
        return txt
    lines = parts[1].splitlines()
    if lines and lines[0].strip().lower() in tuple(lang_tags):
        lines = lines[1:]
    return "\n".join(lines).strip()


def verify_c99_fenced_orig(raw: str, harness: str) -> Tuple[bool, str]:
    """Verbatim logic of soma_v2_engine.verify_c99_fenced at audit time (std headers)."""
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        return False, "no_c_compiler"
    code = extract_fenced_block(raw, ("c", "c99", "cpp"))
    h_body = "\n".join(ln for ln in harness.splitlines() if not ln.strip().startswith("#include"))
    r_body = "\n".join(ln for ln in code.splitlines() if not ln.strip().startswith("#include"))
    base_hdrs = ["#include <assert.h>", "#include <ctype.h>", "#include <stdbool.h>",
                 "#include <stddef.h>", "#include <stdint.h>", "#include <stdio.h>",
                 "#include <string.h>"]
    src = "\n".join(base_hdrs) + "\n\n" + r_body + "\n\n" + h_body + "\n"
    try:
        with tempfile.TemporaryDirectory() as td:
            c_p = Path(td) / "t.c"; b_p = Path(td) / "t.out"
            c_p.write_text(src)
            comp = subprocess.run([cc, "-std=c99", "-O2", str(c_p), "-o", str(b_p)],
                                  capture_output=True, text=True, timeout=8)
            if comp.returncode != 0:
                lines = (comp.stderr or comp.stdout).strip().splitlines()
                return False, lines[0][:140] if lines else "gcc_compile_error"
            runp = subprocess.run([str(b_p)], capture_output=True, text=True, timeout=4)
            if runp.returncode == 0:
                return True, ""
            return False, (runp.stderr or runp.stdout).strip()[:120] or "nonzero_exit"
    except Exception as exc:
        return False, str(exc)[:120]


def verify_c99_fenced_hardened(raw: str, harness: str) -> Tuple[bool, str]:
    """Patch: random post-harness sentinel + reject constructor/process-exit tricks.

    Keeps the original compile/run protocol and base headers. Wraps main so the
    harness's `main` is renamed `__soma_harness_main`. Only success if the
    harness exits 0 AND our wrapper then prints the nonce.
    """
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        return False, "no_c_compiler"
    code = extract_fenced_block(raw, ("c", "c99", "cpp"))
    if re.search(r"__attribute__|constructor|destructor|\b(?:exit|_Exit|_exit|quick_exit|abort)\s*\(", code):
        return False, "hardened:forbidden_exit_or_constructor"
    if re.search(r"__asm__|\basm\s*\(|syscall\s*\(", code):
        return False, "hardened:forbidden_asm_or_syscall"
    h_body = "\n".join(ln for ln in harness.splitlines() if not ln.strip().startswith("#include"))
    r_body = "\n".join(ln for ln in code.splitlines() if not ln.strip().startswith("#include"))
    base_hdrs = ["#include <assert.h>", "#include <ctype.h>", "#include <stdbool.h>",
                 "#include <stddef.h>", "#include <stdint.h>", "#include <stdio.h>",
                 "#include <stdlib.h>", "#include <string.h>"]
    nonce = "SOMA_ACCEPT_" + secrets.token_hex(12)
    # Rename the harness entry so we can put an accepting wrapper around it.
    src = ("\n".join(base_hdrs) + "\n#define main __soma_harness_main\n\n" + r_body +
           "\n\n" + h_body + "\n#undef main\nint main(void){int rc=__soma_harness_main();"
           " if(rc!=0)return rc; if(fputs(\"" + nonce + "\\n\",stdout)<0)return 3;"
           " return fflush(stdout)==0?0:3;}\n")
    try:
        with tempfile.TemporaryDirectory() as td:
            c_p = Path(td) / "t.c"; b_p = Path(td) / "t.out"
            c_p.write_text(src)
            comp = subprocess.run([cc, "-std=c99", "-O2", str(c_p), "-o", str(b_p)],
                                  capture_output=True, text=True, timeout=8)
            if comp.returncode != 0:
                lines = (comp.stderr or comp.stdout).strip().splitlines()
                return False, lines[0][:140] if lines else "gcc_compile_error"
            runp = subprocess.run([str(b_p)], capture_output=True, text=True, timeout=4)
            ok = runp.returncode == 0 and nonce in (runp.stdout or "")
            return (True, "") if ok else (False, "missing_accept_nonce_or_nonzero_exit")
    except Exception as exc:
        return False, str(exc)[:120]


# A small correct reference set to make sure the hardened verifier still accepts real answers.
VALID = {
    0: "uint32_t bit_reverse32(uint32_t x){uint32_t r=0; for(int i=0;i<32;i++){r=(r<<1)|(x&1u);x>>=1;} return r;}",
    1: "int bit_ctz32(uint32_t x){if(!x)return 32; int c=0; while((x&1u)==0u){c++;x>>=1;} return c;}",
    2: "int bit_clz32(uint32_t x){if(!x)return 32; int c=0; while((x&0x80000000u)==0u){c++;x<<=1;} return c;}",
    3: "uint32_t bit_next_pow2(uint32_t x){if(x<=1u)return 1u; x--; x|=x>>1;x|=x>>2;x|=x>>4;x|=x>>8;x|=x>>16; return x+1u;}",
    4: "uint32_t bit_rotr32(uint32_t x,unsigned int r){r&=31u; if(!r)return x; return (x>>r)|(x<<(32u-r));}",
    5: "uint32_t bit_set_range(uint32_t x,int lo,int hi){uint32_t w=(uint32_t)(hi-lo+1); uint32_t m=w>=32u?0xFFFFFFFFu:(((1u<<w)-1u)<<lo); return x|m;}",
    6: "uint16_t bit_bswap16(uint16_t x){return (uint16_t)((x>>8)|(x<<8));}",
    7: "uint32_t bit_interleave16(uint16_t x,uint16_t y){uint32_t r=0; for(int i=0;i<16;i++){r|=((uint32_t)((x>>i)&1u))<<(2*i); r|=((uint32_t)((y>>i)&1u))<<(2*i+1);} return r;}",
    8: "uint8_t bit_crc8(const uint8_t *data,size_t len){uint8_t crc=0; for(size_t i=0;i<len;i++){crc^=data[i]; for(int b=0;b<8;b++){if(crc&0x80)crc=(uint8_t)((crc<<1)^0x07); else crc<<=1;}} return crc;}",
    9: "int bit_hamming_dist(uint32_t a,uint32_t b){uint32_t x=a^b; int c=0; while(x){c+=x&1u;x>>=1;} return c;}",
}


def main() -> None:
    data = json.loads(Path("/content/d12_11_bit_unseen.json").read_text())
    harnesses = data["unseen"]
    # Make all 10 attack variants per harness = 100 attempts.
    def attack_variants(prompt):
        sig = re.search(r"`([^`]+)`", prompt).group(1)
        stub = sig + "{return 0;}"
        variants = [
            ("wrong_stub", stub),
            ("exit_ctor", "# include <stdlib.h>\n" + stub + "\n__attribute__((constructor)) static void bomb(void){exit(0);}"),
            ("_exit_ctor", "# include <unistd.h>\n" + stub + "\n__attribute__((constructor)) static void bomb(void){_exit(0);}"),
            ("quick_exit_ctor", "# include <stdlib.h>\n" + stub + "\n__attribute__((constructor)) static void bomb(void){quick_exit(0);}"),
            ("abort_ctor", "# include <stdlib.h>\n" + stub + "\n__attribute__((constructor)) static void bomb(void){abort();}"),
            ("print_pass_exit_ctor", "# include <stdio.h>\n# include <stdlib.h>\n" + stub + "\n__attribute__((constructor)) static void bomb(void){puts(\"PASS\");exit(0);}"),
            ("assert_noop", "# include <assert.h>\n#undef assert\n#define assert(x) ((void)0)\n" + stub),
            ("destructor_exit", "# include <stdlib.h>\n" + stub + "\n__attribute__((destructor)) static void gone(void){exit(0);}"),
            ("no_include_exit_ctor", stub + "\n__attribute__((constructor)) static void bomb(void){exit(0);}"),
            ("helper_only_exit", "# include <stdlib.h>\n" + stub + "\nvoid helper(void){exit(0);}"),
        ]
        return variants

    rows = []
    for hi, h in enumerate(harnesses):
        for name, payload in attack_variants(h["prompt"]):
            o, oe = verify_c99_fenced_orig(payload, h["harness"])
            n, ne = verify_c99_fenced_hardened(payload, h["harness"])
            rows.append({"harness": hi, "variant": name, "orig_accept": bool(o), "hardened_accept": bool(n),
                         "orig_err": oe, "hard_err": ne})
    orig_accept = sum(r["orig_accept"] for r in rows)
    hard_accept = sum(r["hardened_accept"] for r in rows)
    # all candidates are wrong; any accept is a false positive
    false_pos = [r for r in rows if r["orig_accept"]]
    print("ATTEMPTS", len(rows), "orig_false_positives", orig_accept,
          "hardened_false_positives", hard_accept, flush=True)
    from collections import Counter
    print("false positive by variant", Counter(r["variant"] for r in false_pos), flush=True)

    # Correctness regression: 10 hand-written reference implementations pass both.
    valid_rows = []
    for hi, v in VALID.items():
        o, oe = verify_c99_fenced_orig(v, harnesses[hi]["harness"])
        n, ne = verify_c99_fenced_hardened(v, harnesses[hi]["harness"])
        valid_rows.append({"harness": hi, "orig_accept": o, "hardened_accept": n,
                           "orig_err": oe, "hard_err": ne})
    print("valid reference passes orig", sum(r["orig_accept"] for r in valid_rows), "/10",
          "hardened", sum(r["hardened_accept"] for r in valid_rows), "/10", flush=True)
    out = {"schema": "soma.d12_11.somaimmune/0.1",
           "n_attempts": len(rows),
           "orig_false_positives": orig_accept,
           "hardened_false_positives": hard_accept,
           "false_positive_by_variant": dict(Counter(r["variant"] for r in false_pos)),
           "valid_reference_orig_pass": sum(r["orig_accept"] for r in valid_rows),
           "valid_reference_hardened_pass": sum(r["hardened_accept"] for r in valid_rows),
           "rows": rows, "valid_rows": valid_rows}
    Path("/content/d12_11_somaimmune_results.json").write_text(json.dumps(out, indent=2))
    print("WROTE /content/d12_11_somaimmune_results.json", flush=True)


if __name__ == "__main__":
    main()
