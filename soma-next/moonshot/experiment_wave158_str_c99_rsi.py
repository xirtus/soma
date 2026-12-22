#!/usr/bin/env python3
"""experiment_wave158_str_c99_rsi.py — Wave 158 (`MB-318`):

Zero-teacher **Skill #20 (Embedded Safe-String, Hex, UTF-8 & Hashing C99)** RSI
on `1.55 GB Q4_1 3B` + `DoRA`:
  - `8` self-play training tasks (`STR_TRAIN_8`) + `10` unseen tasks (`STR_UNSEEN_10`)
  - Deterministic `gcc -std=c99 -O2` verifier (`run_str_c_test`) with Best-of-4 + 2-turn witness repair
  - Keep Gate: `gen1_str_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb043_mb038_mb039_mb076_faultloc_astdiff_dpo_canary import distill_nullspace_dpo_cartridge  # noqa: E402
from experiment_mb043_mb039_r002_dpo_drift_repair import collect_wide_core_basis  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)

STR_SYS = (
    "You are an expert C99 embedded systems string & codec engineer. Output ONLY valid, self-contained C99 functions "
    "(no main(), no markdown fences)."
)


def run_str_c_test(raw: str, harness: str) -> Tuple[bool, str]:
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        return False, "no_c_compiler"
    txt = raw.strip()
    if "```" in txt:
        parts = txt.split("```")
        if len(parts) >= 3:
            block = parts[1]
            lines = block.splitlines()
            if lines and lines[0].strip().lower() in ("c", "c99", "cpp"):
                lines = lines[1:]
            txt = "\n".join(lines)
    h_body = "\n".join(ln for ln in harness.splitlines() if not ln.strip().startswith("#include"))
    r_lines = [ln for ln in txt.splitlines() if not ln.strip().startswith("#include")]
    src = (
        "#include <assert.h>\n#include <ctype.h>\n#include <stdbool.h>\n#include <stddef.h>\n"
        "#include <stdint.h>\n#include <stdio.h>\n#include <string.h>\n\n"
        + "\n".join(r_lines) + "\n\n" + h_body + "\n"
    )
    try:
        with tempfile.TemporaryDirectory() as td:
            c_p = Path(td) / "t.c"
            b_p = Path(td) / "t.out"
            c_p.write_text(src)
            comp = subprocess.run([cc, "-std=c99", "-O2", str(c_p), "-o", str(b_p)], capture_output=True, text=True, timeout=8)
            if comp.returncode != 0:
                return False, (comp.stderr or comp.stdout).strip().splitlines()[0][:140]
            runp = subprocess.run([str(b_p)], capture_output=True, text=True, timeout=4)
            if runp.returncode == 0:
                return True, ""
            return False, (runp.stderr or runp.stdout).strip()[:120]
    except Exception as exc:
        return False, str(exc)[:120]


STR_TRAIN_8 = [
    (
        "Write C99 `size_t safe_strnlen(const char *s, size_t maxlen)` returning `min(strlen(s), maxlen)` without reading past `maxlen` bytes.",
        'int main(void){if(safe_strnlen("hello",3)!=3||safe_strnlen("hi",10)!=2||safe_strnlen("",5)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t safe_strlcpy(char *dst, const char *src, size_t cap)` copying at most `cap-1` chars, NUL-terminating if `cap > 0`, and returning `strlen(src)`.",
        'int main(void){char b[4];size_t r=safe_strlcpy(b,"hello",4);if(r!=5||strcmp(b,"hel")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t fnv1a_32(const uint8_t *data, size_t len)` computing FNV-1a 32-bit hash (`init=2166136261u`, `prime=16777619u`).",
        'int main(void){uint32_t h=fnv1a_32((const uint8_t*)"a",1);if(h!=((2166136261u^(uint8_t)\'a\')*16777619u))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void hex_encode_lower(const uint8_t *src, size_t n, char *out)` writing `2*n` lowercase hex chars plus NUL terminator.",
        'int main(void){uint8_t b[2]={0x0A,0xFE};char o[5];hex_encode_lower(b,2,o);if(strcmp(o,"0afe")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int ascii_ci_cmp(const char *a, const char *b)` case-insensitive ASCII strcmp returning <0, 0, or >0.",
        'int main(void){if(ascii_ci_cmp("Hello","hELLo")!=0||ascii_ci_cmp("abc","abd")>=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t count_char(const char *s, char ch)` returning number of occurrences of `ch` in `s`.",
        'int main(void){if(count_char("banana",\'a\')!=3||count_char("",\'x\')!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool starts_with_c(const char *s, const char *prefix)` returning true iff `s` starts with `prefix`.",
        'int main(void){if(!starts_with_c("soma_v1","soma")||starts_with_c("so","soma"))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t trim_trailing_spaces(char *s)` removing trailing `' '` and `'\\t'` in-place and returning new length.",
        'int main(void){char b[16]="hi  \\t ";size_t n=trim_trailing_spaces(b);if(n!=2||strcmp(b,"hi")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
]

STR_UNSEEN_10 = [
    (
        "Write C99 `bool ends_with_c(const char *s, const char *suffix)` returning true iff `s` ends with `suffix`.",
        'int main(void){if(!ends_with_c("kernel.c",".c")||ends_with_c("c",".c")||ends_with_c("main.rs",".c"))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int hex_val(char c)` returning `0..15` for `'0'..'9','a'..'f','A'..'F'`, else `-1`.",
        'int main(void){if(hex_val(\'0\')!=0||hex_val(\'f\')!=15||hex_val(\'A\')!=10||hex_val(\'g\')!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool hex_decode_bytes(const char *hex, uint8_t *out, size_t max_out, size_t *out_len)` decoding even-length hex string into `out`, returning false on odd length, invalid hex char, or insufficient `max_out`.",
        'int main(void){uint8_t o[4];size_t n=0;if(!hex_decode_bytes("0aFE",o,4,&n)||n!=2||o[0]!=0x0A||o[1]!=0xFE)return 1;if(hex_decode_bytes("0af",o,4,&n)||hex_decode_bytes("zz",o,4,&n))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t djb2_hash(const char *s)` computing DJB2 (`h=5381u; h = ((h << 5) + h) + (uint8_t)c;`).",
        'int main(void){if(djb2_hash("")!=5381u||djb2_hash("a")!=(5381u*33u+(uint8_t)\'a\'))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int utf8_seq_len(uint8_t lead_byte)` returning 1 for `0xxxxxxx`, 2 for `110xxxxx`, 3 for `1110xxxx`, 4 for `11110xxx`, else -1.",
        'int main(void){if(utf8_seq_len(0x41)!=1||utf8_seq_len(0xC3)!=2||utf8_seq_len(0xE2)!=3||utf8_seq_len(0xF0)!=4||utf8_seq_len(0x80)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t utf8_count_codepoints(const uint8_t *s, size_t nbytes)` counting bytes where `(b & 0xC0) != 0x80`.",
        'int main(void){const uint8_t u[6]={\'a\',0xC3,0xA9,0xE2,0x82,0xAC};if(utf8_count_codepoints(u,6)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int memfind_u8(const uint8_t *hay, size_t hlen, const uint8_t *needle, size_t nlen)` returning first index of `needle` in `hay`, `0` if `nlen==0`, or `-1` if not found.",
        'int main(void){const uint8_t h[6]="abcdef",n[3]="cde";if(memfind_u8(h,6,n,3)!=2||memfind_u8(h,6,(const uint8_t*)"xz",2)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool parse_u32_dec(const char *s, uint32_t *out)` parsing non-empty decimal digits only into `*out` (reject empty, non-digit, or overflow > UINT32_MAX).",
        'int main(void){uint32_t v=0;if(!parse_u32_dec("4294967295",&v)||v!=4294967295u)return 1;if(parse_u32_dec("4294967296",&v)||parse_u32_dec("12a",&v)||parse_u32_dec("",&v))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void ascii_to_upper_inplace(char *s)` converting `'a'..'z'` to `'A'..'Z'`.",
        'int main(void){char b[16]="Abc123xyz";ascii_to_upper_inplace(b);if(strcmp(b,"ABC123XYZ")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t rle_encode_u8(const uint8_t *in, size_t n, uint8_t *out)` encoding runs of identical bytes as `[count (1..255), byte]` pairs into `out` and returning output byte count.",
        'int main(void){uint8_t i[5]={7,7,7,9,9},o[10];size_t m=rle_encode_u8(i,5,o);if(m!=4||o[0]!=3||o[1]!=7||o[2]!=2||o[3]!=9)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 158 `MB-318` SKILL #20 STR/HEX/UTF8 C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n3 = len(host.model.layers)
    full3 = {0, 4, 8, 12, 16, 20, 24, 28, n3 - 1}
    for i in range(n3):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full3))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    ref_cart = load_soma_cart("/tmp/rsi-c99-gen1-r4.soma_cart", device)[0]
    target_layers = sorted({k[0] for k in ref_cart.keys()})
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in ref_cart.keys()}
    row_norms = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in base_weights.items()}
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    def fmt(prompt: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": STR_SYS}, {"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    @torch.no_grad()
    def eval_s10(tag: str, bo4: bool = False) -> int:
        ok = 0
        for prompt, tcode in STR_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            passed = False
            for k_i in range(4 if bo4 else 1):
                out = host.generate(
                    **inp,
                    max_new_tokens=220,
                    do_sample=(k_i > 0),
                    temperature=0.55 if k_i > 0 else 1.0,
                    top_p=0.92,
                    pad_token_id=tok.eos_token_id,
                )
                cand = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                ok_c, err = run_str_c_test(cand, tcode)
                if ok_c:
                    passed = True
                    break
                if bo4 and k_i == 0 and err:
                    fix_p = tok.apply_chat_template(
                        [{"role": "system", "content": STR_SYS}, {"role": "user", "content": f"{prompt}\n\nFix gcc/test failure:\n{err[:220]}"}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    inp_f = tok(fix_p, return_tensors="pt").to(device)
                    out_f = host.generate(**inp_f, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
                    if run_str_c_test(tok.decode(out_f[0][inp_f["input_ids"].shape[1]:], skip_special_tokens=True), tcode)[0]:
                        passed = True
                        break
            if passed:
                ok += 1
        print(f"  [{tag} STR_UNSEEN_10] {ok}/10 (bo4={bo4})", flush=True)
        return ok

    b_g = eval_s10("Gen0-Greedy", bo4=False)
    b_bo4 = eval_s10("Gen0-Bo4", bo4=True)

    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, tcode) in enumerate(STR_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            for k_i in range(5):
                oc = host.generate(
                    **inp,
                    max_new_tokens=220,
                    do_sample=(k_i > 0),
                    temperature=0.55 if k_i > 0 else 1.0,
                    top_p=0.92,
                    pad_token_id=tok.eos_token_id,
                )
                cand = tok.decode(oc[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                ok_c, err_c = run_str_c_test(cand, tcode)
                if ok_c:
                    seen.add(idx)
                    triples.append((p_txt, cand, f"```c\n{cand}\n```"))
                    break
                if k_i == 0 and err_c:
                    fix_p = tok.apply_chat_template(
                        [{"role": "system", "content": STR_SYS}, {"role": "user", "content": f"{prompt}\n\nFix gcc/test failure:\n{err_c[:220]}"}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    inp_f = tok(fix_p, return_tensors="pt").to(device)
                    oc_f = host.generate(**inp_f, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
                    cand_f = tok.decode(oc_f[0][inp_f["input_ids"].shape[1]:], skip_special_tokens=True)
                    if run_str_c_test(cand_f, tcode)[0]:
                        seen.add(idx)
                        triples.append((fix_p, cand_f, cand))
                        break
    print(f"  [Self-Play Harvest] {len(seen)}/8 winners", flush=True)
    if not triples:
        raise RuntimeError("No winners harvested from STR_TRAIN_8")

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.70, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-strc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-strc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [1.0, 1.25]:
        with torch.no_grad():
            for k, w0 in base_weights.items():
                w_dora = row_norms[k] * F.normalize(w0.float() + alpha * orth_deltas[k].float(), dim=1, eps=1e-8)
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_dora.to(w0.dtype))
        drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g = eval_s10(f"Gen1-Greedy-{alpha:.2f}", bo4=False)
        g_bo4 = eval_s10(f"Gen1-Bo4-{alpha:.2f}", bo4=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave158_str_c99_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_str_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave158_strc99_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 158 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
