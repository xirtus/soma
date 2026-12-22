#!/usr/bin/env python3
"""experiment_wave109_fsm_c99_rsi.py — Wave 109 Colab Milestone (`MB-269`):

Zero-teacher **Skill #16 (Finite-State-Machine, Lexer & State-Table C99)** RSI on `1.55 GB Q4_1 3B`:
  - `8` self-play training tasks (`FSM_TRAIN_8`) + `10` unseen tasks (`FSM_UNSEEN_10`)
  - Deterministic verifier: `gcc -std=c99 -O2` + unit-test harness (`run_c_test`)
  - Nullspace-projected DPO distillation -> `/tmp/rsi-fsm-gen1-r4.soma_cart` (`124.42 KB`, rank-4)
  - Keep Gate: `gen1_fsm_unseen_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch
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
from experiment_wave68_c99_systems_rsi import run_c_test  # noqa: E402

FSM_SYS = (
    "You are an expert C99 systems engineer. Output ONLY valid, self-contained C99 functions "
    "(no main(), no markdown fences, include any needed standard headers like <stdint.h>, <stddef.h>, <stdbool.h>)."
)

FSM_TRAIN_8 = [
    (
        "Write `int fsm_binary_div3(const char *s)` in C99: a deterministic finite automaton that reads a non-empty '0'/'1' string `s` and returns 1 if the binary value is divisible by 3, else 0 (return -1 if any char is not '0' or '1').",
        '#include <stdio.h>\nint main(void){if(fsm_binary_div3("0")!=1||fsm_binary_div3("11")!=1||fsm_binary_div3("110")!=1||fsm_binary_div3("101")!=0||fsm_binary_div3("10x")!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `int fsm_count_ab_subseq(const char *s)` in C99: using a 2-state FSM, count non-overlapping occurrences of \"ab\" in `s`.",
        '#include <stdio.h>\nint main(void){if(fsm_count_ab_subseq("ababab")!=3||fsm_count_ab_subseq("aabba")!=1||fsm_count_ab_subseq("bbb")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `int fsm_valid_ident(const char *s)` in C99: FSM returning 1 if `s` is a valid C identifier (`[A-Za-z_][A-Za-z0-9_]*`), else 0 (empty string -> 0).",
        '#include <stdio.h>\nint main(void){if(fsm_valid_ident("_x9")!=1||fsm_valid_ident("9x")!=0||fsm_valid_ident("")!=0||fsm_valid_ident("a_B_2")!=1||fsm_valid_ident("a-b")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `int fsm_strip_c_comments(const char *in, char *out)` in C99: FSM that strips `/* ... */` block comments (respecting `\"...\"` string literals with `\\\"` escapes), writes NUL-terminated result to `out`, and returns output length.",
        '#include <stdio.h>\n#include <string.h>\nint main(void){char b[128];int n=fsm_strip_c_comments("int x=1;/*hi*/char*s=\\"/*no*/\\";",b);if(n!=(int)strlen(b)||strcmp(b,"int x=1;char*s=\\"/*no*/\\";")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `int fsm_debounce(const int *samples, int n, int thresh)` in C99: state machine starting at output 0; requires `thresh` consecutive 1s to switch output to 1, and `thresh` consecutive 0s to switch back to 0. Return the final output state (0 or 1).",
        '#include <stdio.h>\nint main(void){int a[]={1,1,0,1,1,1,0,0};if(fsm_debounce(a,8,3)!=1)return 1;int b[]={1,1,1,0,0,0};if(fsm_debounce(b,6,3)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `int fsm_count_words(const char *s)` in C99: 2-state FSM (IN_SPACE / IN_WORD) counting whitespace-delimited words (' ', '\\t', '\\n', '\\r').",
        '#include <stdio.h>\nint main(void){if(fsm_count_words("  hello\\tworld \\n foo ")!=3||fsm_count_words("   ")!=0||fsm_count_words("one")!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `int fsm_traffic_step(int state, int timer_expired, int ped_req)` in C99: states 0=GREEN, 1=YELLOW, 2=RED. On `timer_expired!=0`: 0->1, 1->2, 2->0. If `state==0 && !timer_expired && ped_req!=0`, transition 0->1. Otherwise stay in `state`.",
        '#include <stdio.h>\nint main(void){if(fsm_traffic_step(0,0,1)!=1||fsm_traffic_step(0,1,0)!=1||fsm_traffic_step(1,1,0)!=2||fsm_traffic_step(2,1,0)!=0||fsm_traffic_step(2,0,1)!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `int fsm_parse_uint_hex(const char *s, unsigned int *out)` in C99: FSM matching optional `0x`/`0X` prefix followed by 1+ hex digits (`0-9a-fA-F`). On full-string match store value in `*out` and return 1, else return 0.",
        '#include <stdio.h>\nint main(void){unsigned int v=0;if(fsm_parse_uint_hex("0x1aF",&v)!=1||v!=0x1AF)return 1;if(fsm_parse_uint_hex("0x",&v)!=0||fsm_parse_uint_hex("ff",&v)!=1||v!=255)return 1;printf("PASS\\n");return 0;}',
    ),
]

FSM_UNSEEN_10 = [
    (
        "Write `int fsm_balanced_parens(const char *s)` in C99: single-counter FSM for `(` and `)` (ignoring other chars); returns 1 if balanced and never negative, else 0.",
        '#include <stdio.h>\nint main(void){if(fsm_balanced_parens("(a(b)c)")!=1||fsm_balanced_parens(")(")!=0||fsm_balanced_parens("(()")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `int fsm_even_zeros_odd_ones(const char *s)` in C99: 4-state DFA over '0'/'1' returning 1 iff `s` has an even number of '0's and an odd number of '1's (0 if invalid char).",
        '#include <stdio.h>\nint main(void){if(fsm_even_zeros_odd_ones("001")!=1||fsm_even_zeros_odd_ones("1")!=1||fsm_even_zeros_odd_ones("01")!=0||fsm_even_zeros_odd_ones("11")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `int fsm_rle_decode_len(const char *s)` in C99: FSM parsing `<digits><letter>` pairs (e.g. `\"12a3b\"` -> 15). Return total decoded length, or -1 if malformed (empty, trailing digits, or missing count).",
        '#include <stdio.h>\nint main(void){if(fsm_rle_decode_len("12a3b")!=15||fsm_rle_decode_len("a")!=-1||fsm_rle_decode_len("3")!=-1||fsm_rle_decode_len("")!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `int fsm_vend(int *balance, int coin)` in C99: adds valid coin (5, 10, or 25) to `*balance` (ignores others). If `*balance >= 30`, subtracts 30 from `*balance` and returns 1, else returns 0.",
        '#include <stdio.h>\nint main(void){int b=0;if(fsm_vend(&b,10)!=0||b!=10)return 1;if(fsm_vend(&b,25)!=1||b!=5)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `int fsm_find_pattern_101(const char *s)` in C99: overlapping DFA counting how many times \"101\" occurs in `s` (e.g., `\"10101\"` -> 2).",
        '#include <stdio.h>\nint main(void){if(fsm_find_pattern_101("10101")!=2||fsm_find_pattern_101("101")!=1||fsm_find_pattern_101("1001")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `int fsm_csv_field_count(const char *line)` in C99: FSM counting comma-separated fields in `line`, ignoring commas inside `\"...\"` quotes (with `\"\"` escaped quote). Empty string returns 1.",
        '#include <stdio.h>\nint main(void){if(fsm_csv_field_count("a,\\"b,c\\",d")!=3||fsm_csv_field_count("")!=1||fsm_csv_field_count("x,\\"\\"\\"y\\",z")!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `int fsm_turnstile(int locked, int event)` in C99: `locked` is 1 (LOCKED) or 0 (UNLOCKED). `event`: 0=COIN (unlocks -> 0), 1=PUSH (locks -> 1). Return new `locked` state (0 or 1).",
        '#include <stdio.h>\nint main(void){if(fsm_turnstile(1,0)!=0||fsm_turnstile(1,1)!=1||fsm_turnstile(0,1)!=1||fsm_turnstile(0,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `int fsm_valid_int(const char *s)` in C99: FSM matching optional `+` or `-` followed by 1+ ASCII digits `'0'..'9'`. Return 1 if valid, else 0.",
        '#include <stdio.h>\nint main(void){if(fsm_valid_int("-42")!=1||fsm_valid_int("+0")!=1||fsm_valid_int("-")!=0||fsm_valid_int("12a")!=0||fsm_valid_int("")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `int fsm_slip_decode(const unsigned char *in, int n, unsigned char *out)` in C99: SLIP framing decoder where `0xC0` is END (stop if seen after data, skip leading `0xC0`), `0xDB 0xDC` -> `0xC0`, `0xDB 0xDD` -> `0xDB`. Write decoded bytes to `out` and return decoded length.",
        '#include <stdio.h>\nint main(void){unsigned char in[]={0xC0,0x01,0xDB,0xDC,0xDB,0xDD,0x02,0xC0},out[16];int k=fsm_slip_decode(in,8,out);if(k!=4||out[0]!=0x01||out[1]!=0xC0||out[2]!=0xDB||out[3]!=0x02)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `int fsm_collapse_spaces(const char *in, char *out)` in C99: 2-state FSM collapsing runs of `' '` into a single `' '` (preserving non-space chars), writing NUL-terminated `out` and returning its length.",
        '#include <stdio.h>\n#include <string.h>\nint main(void){char b[64];int k=fsm_collapse_spaces("a   b  c ",b);if(k!=6||strcmp(b,"a b c ")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 109 `MB-269` ZERO-TEACHER FSM / LEXER C99 RSI on {hw} (`1.55 GB 3B`)")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    c_game = load_soma_cart(str(here / "soma-game-v1-ecs-14b-r4.soma_cart"), device)[0]
    target_layers = sorted({k[0] for k in c_game.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_game.keys()
    }
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": FSM_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_f10(tag: str) -> int:
        ok = 0
        for prompt, harn in FSM_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=180, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_c_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), harn)[0]:
                ok += 1
        print(f"  [{tag} FSM_UNSEEN_10] {ok}/10 ({ok*10:.0f}%)", flush=True)
        return ok

    b_d = eval_f10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, harn) in enumerate(FSM_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=180, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            ok, err = run_c_test(rg, harn)
            neg = f"```c\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(f"{prompt}\n// gcc error: {err}\n// Output ONLY raw C99 code with zero markdown fences."), return_tensors="pt").to(device)
                for k_i in range(4):
                    si = id_p if k_i == 0 else inp
                    oc = host.generate(**si, max_new_tokens=180, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1]:], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_c_test(cand, harn)[0]:
                        win = cand
                        break
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```c\n{win}\n```"))

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.65, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-fsm-gen1-r4.soma_cart")
    apply_svd_guarded_hive(host, base_weights, [load_soma_cart("/tmp/rsi-fsm-gen1-r4.soma_cart", device)[0]], orthogonal=True)

    drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    a_d = eval_f10("Gen1")
    keep = (a_d >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave109_fsm_c99_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "core_drift_pct": round(drift, 4),
        "gen0_fsm_unseen_10": b_d,
        "gen1_fsm_unseen_10": a_d,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave109_fsm_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 109 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | FSM={b_d}/10 -> {a_d}/10 | Drift={drift:+.4f}% | {out['elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
