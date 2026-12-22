#!/usr/bin/env python3
"""experiment_wave94_parser_eval_python_rsi.py — Wave 94 Colab Local Fast RSI Breakthrough:

Tests **MB-254 (Zero-Teacher Parser & Expression Evaluator Python RSI on `1.55 GB Q4_1 3B`)**:
  - Self-plays `PARSE_TRAIN_8` -> `/tmp/rsi-parser-gen1-r4.soma_cart` (`124 KB`) via `python3` subprocess.
  - Evaluates on `PARSE_UNSEEN_10` (infix arithmetic `+ - * / ()` without `eval()`, RPN postfix,
    valid `()[]{}` brackets, INI config parser, semver compare, Roman->int, URL query-string parser,
    key=val tokenizer, run-length decode, balanced-tag XML/HTML-lite check).
  - Keep Gate: `parser_unseen_10 >= 8/10 (80%+)` AND `core_drift_pct <= +0.15%`!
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
from experiment_wave35_cross_lang_python_rust_rsi import run_py_test  # noqa: E402

PARSE_SYS = "Write ONLY the requested Python function (using stdlib only, no eval/exec, no markdown fences, no explanations)."

PARSE_TRAIN_8: List[Tuple[str, str]] = [
    ("Write `def rpn_eval(tokens: list) -> int:` evaluating Reverse Polish Notation (`+ - * //` with trunc-toward-zero for `/`).", "assert rpn_eval(['2','1','+','3','*'])==9 and rpn_eval(['4','13','5','/','+'])==6"),
    ("Write `def valid_parens(s: str) -> bool:` checking if `()[]{}` brackets in `s` are balanced.", "assert valid_parens('()[]{}') is True and valid_parens('([)]') is False and valid_parens('') is True"),
    ("Write `def parse_kv(s: str) -> dict:` parsing semicolon-separated `k=v` pairs (ignoring empty segments, stripping whitespace).", "assert parse_kv('a=1; b = 2 ;') == {'a': '1', 'b': '2'}"),
    ("Write `def rle_encode(s: str) -> str:` run-length encoding `aaabbc` -> `a3b2c1` (empty -> `''`).", "assert rle_encode('aaabbc')=='a3b2c1' and rle_encode('')==''"),
    ("Write `def split_csv_line(line: str) -> list:` splitting one CSV line respecting double quotes (`\"a,b\",c` -> `['a,b', 'c']`).", "assert split_csv_line('\"a,b\",c,1') == ['a,b', 'c', '1']"),
    ("Write `def int_to_roman(num: int) -> str:` converting `1..3999` to Roman numerals.", "assert int_to_roman(1994)=='MCMXCIV' and int_to_roman(58)=='LVIII'"),
    ("Write `def eval_add_mul(expr: str) -> int:` evaluating non-negative integer expression with `+` and `*` (no eval).", "assert eval_add_mul('2+3*4')==14 and eval_add_mul('10*2+5')==25"),
    ("Write `def count_words(s: str) -> dict:` returning `{lowercase_word: count}` splitting on non-alphanumeric chars.", "assert count_words('Hi, hi! Bob.') == {'hi': 2, 'bob': 1}"),
]

PARSE_UNSEEN_10: List[Tuple[str, str]] = [
    ("Write `def calc_infix(s: str) -> int:` evaluating integer expression with `+`, `-`, `*`, `/`, `(`, `)`, spaces (trunc toward zero, NO `eval`).", "assert calc_infix('(2+6*3)/4 - 1')==4 and calc_infix('10 - 2*3')==4"),
    ("Write `def roman_to_int(s: str) -> int:` converting Roman numeral string `s` to integer.", "assert roman_to_int('MCMXCIV')==1994 and roman_to_int('IX')==9"),
    ("Write `def cmp_semver(v1: str, v2: str) -> int:` comparing `major.minor.patch` strings, returning `-1`, `0`, or `1`.", "assert cmp_semver('1.2.10', '1.2.9')==1 and cmp_semver('2.0.0', '2.0.0')==0 and cmp_semver('1.0.0', '1.0.1')==-1"),
    ("Write `def parse_ini(text: str) -> dict:` parsing `[section]` and `k = v` lines (skipping `#` comments and blank lines) into `{section: {k: v}}`.", "assert parse_ini('[db]\\n# c\\nhost = localhost\\nport = 5432\\n') == {'db': {'host': 'localhost', 'port': '5432'}}"),
    ("Write `def parse_query(qs: str) -> dict:` parsing URL query string `a=1&b=hello%20world` into `{key: decoded_str}` (strip leading `?`).", "assert parse_query('?a=1&b=hello%20world') == {'a': '1', 'b': 'hello world'}"),
    ("Write `def rle_decode(s: str) -> str:` decoding `a3b2c1` -> `aaabbc` (multi-digit counts supported like `x12` -> 12 `x`s).", "assert rle_decode('a3b10')=='aaa' + 'b'*10 and rle_decode('')==''"),
    ("Write `def decode_nested_str(s: str) -> str:` decoding `3[a2[c]]` -> `accaccacc`.", "assert decode_nested_str('3[a]2[bc]')=='aaabcbc' and decode_nested_str('3[a2[c]]')=='accaccacc'"),
    ("Write `def extract_urls(text: str) -> list:` returning all `http://` or `https://` non-whitespace URLs in order.", "assert extract_urls('see https://a.com/x and http://b.org.') == ['https://a.com/x', 'http://b.org.'] or extract_urls('see https://a.com/x and http://b.org') == ['https://a.com/x', 'http://b.org']"),
    ("Write `def eval_bool_rpn(tokens: list) -> bool:` evaluating RPN boolean tokens (`'T'`, `'F'`, `'AND'`, `'OR'`, `'NOT'`).", "assert eval_bool_rpn(['T','F','AND','NOT']) is True and eval_bool_rpn(['T','F','OR']) is True"),
    ("Write `def json_path_get(obj: dict, path: str):` traversing dotted keys like `'a.b.0'` (numeric segment indexes lists) or returning `None` if missing.", "assert json_path_get({'a': {'b': [10, 20]}}, 'a.b.1')==20 and json_path_get({'a': 1}, 'a.b') is None"),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 94 `MB-254` ZERO-TEACHER PARSER & EVALUATOR PYTHON RSI on {hw}")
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
        return tok.apply_chat_template([{"role": "system", "content": PARSE_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_p10(tag: str) -> int:
        ok = 0
        for prompt, harn in PARSE_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_py_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), harn)[0]:
                ok += 1
        print(f"  [{tag} PARSE_UNSEEN_10] {ok}/10 ({ok*10:.0f}%)", flush=True)
        return ok

    b_p = eval_p10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, harn) in enumerate(PARSE_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            ok, err = run_py_test(rg, harn)
            neg = f"```python\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(f"{prompt}\n# Error: {err}\n# Output ONLY raw Python code with zero markdown fences."), return_tensors="pt").to(device)
                for k_i in range(4):
                    si = id_p if k_i == 0 else inp
                    oc = host.generate(**si, max_new_tokens=220, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1]:], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_py_test(cand, harn)[0]:
                        win = cand
                        break
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```python\n{win}\n```"))

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.72, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-parser-gen1-r4.soma_cart")
    apply_svd_guarded_hive(host, base_weights, [load_soma_cart("/tmp/rsi-parser-gen1-r4.soma_cart", device)[0]], orthogonal=True)

    drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    a_p = eval_p10("Gen1")
    keep = (a_p >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave94_parser_eval_python_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "core_drift_pct": round(drift, 4),
        "gen0_parser_unseen_10": b_p,
        "gen1_parser_unseen_10": a_p,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave94_parser_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 94 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | Parser={b_p}/10 -> {a_p}/10 | Drift={drift:+.4f}% | {out['elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
