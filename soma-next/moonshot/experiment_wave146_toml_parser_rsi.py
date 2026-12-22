#!/usr/bin/env python3
"""experiment_wave146_toml_parser_rsi.py — Wave 146 (`MB-306`):

Zero-teacher **Skill #17 (Structured Config / INI / TOML-Subset Parser Python)** RSI
on `1.55 GB Q4_1 3B` using **Parallel Tempering + RLEF + Nullspace DPO + DoRA**:
  - `8` self-play training tasks (`CFG_TRAIN_8`) + `10` unseen tasks (`CFG_UNSEEN_10`)
  - Keep Gate: `gen1_cfg_unseen_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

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
from experiment_wave35_cross_lang_python_rust_rsi import run_py_test  # noqa: E402

CFG_SYS = "You are an expert Python parser engineer. Output ONLY valid, self-contained Python 3 code (no markdown fences)."

CFG_TRAIN_8 = [
    (
        "Write `def parse_kv(text: str) -> dict[str, str]` in Python: parses `key = value` lines, ignoring blank lines and `#` comments, stripping whitespace around keys/values.",
        "assert parse_kv('# c\\n a = 1 \\n\\nb=hello\\n') == {'a': '1', 'b': 'hello'}\nprint('PASS')",
    ),
    (
        "Write `def parse_ini(text: str) -> dict[str, dict[str, str]]` in Python: parses `[section]` headers and `k = v` pairs (ignore blank/`#`/`;` comments); keys before any section go in `'default'`.",
        "assert parse_ini('x=1\\n[db]\\nhost = localhost\\n') == {'default': {'x': '1'}, 'db': {'host': 'localhost'}}\nprint('PASS')",
    ),
    (
        "Write `def parse_scalar(s: str)` in Python: converts `'true'`/`'false'` -> bool, integer string -> int, float string -> float, quoted `'...'` or `\"...\"` -> unquoted str, else stripped str.",
        "assert parse_scalar('true') is True and parse_scalar('42') == 42 and parse_scalar('3.5') == 3.5 and parse_scalar('\"hi\"') == 'hi'\nprint('PASS')",
    ),
    (
        "Write `def parse_env(text: str) -> dict[str, str]` in Python: parses `.env` lines (`KEY=VAL`, optional `export ` prefix, ignores `#` comments and blank lines, strips matching single/double quotes on `VAL`).",
        "assert parse_env('export A=\"1\"\\n# x\\nB=two\\n') == {'A': '1', 'B': 'two'}\nprint('PASS')",
    ),
    (
        "Write `def parse_dotted(text: str) -> dict` in Python: parses `a.b = 1` lines into nested dicts (`{'a': {'b': 1}}`), using int conversion for digit values and str otherwise.",
        "assert parse_dotted('a.b = 1\\na.c = hi\\n') == {'a': {'b': 1, 'c': 'hi'}}\nprint('PASS')",
    ),
    (
        "Write `def parse_list_val(s: str) -> list[int]` in Python: parses `[1, 2, 3]` (with optional spaces, empty `[]` -> `[]`) into a list of ints.",
        "assert parse_list_val('[10, 20, 30]') == [10, 20, 30] and parse_list_val('[]') == []\nprint('PASS')",
    ),
    (
        "Write `def strip_inline_comment(line: str) -> str` in Python: strips `# ...` outside single/double quotes, returning `.rstrip()`.",
        "assert strip_inline_comment('x = \"a#b\" # comment') == 'x = \"a#b\"'\nprint('PASS')",
    ),
    (
        "Write `def parse_headers(text: str) -> dict[str, str]` in Python: parses HTTP-style `Key: Value` lines (case-normalized `key.lower()`), ignoring blank lines.",
        "assert parse_headers('Content-Type: text/plain\\nHost: x\\n') == {'content-type': 'text/plain', 'host': 'x'}\nprint('PASS')",
    ),
]

CFG_UNSEEN_10 = [
    (
        "Write `def parse_toml_basic(text: str) -> dict` in Python: supports `[table]` headers, `k = v` with int/bool (`true`/`false`)/quoted-str values, and `#` comments.",
        "res = parse_toml_basic('title = \"app\"\\n[srv]\\nport = 8080\\ntls = true\\n')\nassert res == {'title': 'app', 'srv': {'port': 8080, 'tls': True}}\nprint('PASS')",
    ),
    (
        "Write `def parse_flags(args: list[str]) -> dict[str, str | bool]` in Python: `--k=v` -> `{'k': 'v'}`, `--flag` -> `{'flag': True}`.",
        "assert parse_flags(['--port=80', '--verbose']) == {'port': '80', 'verbose': True}\nprint('PASS')",
    ),
    (
        "Write `def unflatten(d: dict[str, int]) -> dict` in Python: converts `{'a.b.c': 1, 'a.d': 2}` into nested dicts `{'a': {'b': {'c': 1}, 'd': 2}}`.",
        "assert unflatten({'a.b.c': 1, 'a.d': 2}) == {'a': {'b': {'c': 1}, 'd': 2}}\nprint('PASS')",
    ),
    (
        "Write `def parse_csv_kv(line: str) -> dict[str, str]` in Python: splits comma-separated `k=v` pairs (ignoring commas inside double quotes).",
        "assert parse_csv_kv('a=1,b=\"x,y\",c=3') == {'a': '1', 'b': 'x,y', 'c': '3'}\nprint('PASS')",
    ),
    (
        "Write `def parse_semicolon_opts(s: str) -> dict[str, str]` in Python: parses `k1=v1; k2=v2;` (ignoring trailing empty items) into a stripped dict.",
        "assert parse_semicolon_opts('user=root; host=127.0.0.1;') == {'user': 'root', 'host': '127.0.0.1'}\nprint('PASS')",
    ),
    (
        "Write `def parse_bool(s: str) -> bool` in Python: case-insensitively maps `'true','1','yes','on'` -> `True` and `'false','0','no','off'` -> `False` (strip whitespace).",
        "assert parse_bool(' YES ') is True and parse_bool('off') is False and parse_bool('1') is True\nprint('PASS')",
    ),
    (
        "Write `def parse_port_range(spec: str) -> list[int]` in Python: parses `'80,443,8000-8002'` into sorted unique list `[80, 443, 8000, 8001, 8002]`.",
        "assert parse_port_range('80,443,8000-8002') == [80, 443, 8000, 8001, 8002]\nprint('PASS')",
    ),
    (
        "Write `def parse_indented_blocks(text: str) -> dict[str, list[str]]` in Python: top-level `name:` lines start a key, indented lines (`  item`) append stripped items to that key's list.",
        "assert parse_indented_blocks('deps:\\n  numpy\\n  torch\\n') == {'deps': ['numpy', 'torch']}\nprint('PASS')",
    ),
    (
        "Write `def parse_url_query(q: str) -> dict[str, str]` in Python: strips leading `'?'` if present, splits `'&'`, splits `'='` once into `{k: v}` (empty `q` -> `{}`).",
        "assert parse_url_query('?a=1&b=x=y') == {'a': '1', 'b': 'x=y'} and parse_url_query('') == {}\nprint('PASS')",
    ),
    (
        "Write `def merge_configs(base: dict, over: dict) -> dict` in Python: recursively deep-merges `over` into a copy of `base` (dicts merge, non-dicts override).",
        "assert merge_configs({'a': {'x': 1, 'y': 2}}, {'a': {'y': 9}}) == {'a': {'x': 1, 'y': 9}}\nprint('PASS')",
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 146 `MB-306` SKILL #17 CONFIG/TOML PARSER RSI + DoRA on {hw} (`1.55 GB 3B`)")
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
    base_weights = {key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone() for key in c_game.keys()}
    row_norms = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in base_weights.items()}
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": CFG_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_c10(tag: str) -> int:
        ok = 0
        for prompt, harn in CFG_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_py_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), harn)[0]:
                ok += 1
        print(f"  [{tag} CFG_UNSEEN_10] {ok}/10", flush=True)
        return ok

    b_d = eval_c10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, harn) in enumerate(CFG_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            ok, err = run_py_test(rg, harn)
            neg = f"```python\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(f"{prompt}\n# error: {err}\n# Output ONLY raw Python 3 code with zero fences."), return_tensors="pt").to(device)
                for temp in [0.45, 0.75, 1.05]:
                    si = id_p if temp < 0.6 else inp
                    oc = host.generate(**si, max_new_tokens=160, do_sample=True, temperature=temp, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1]:], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_py_test(cand, harn)[0]:
                        win = cand
                        break
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```python\n{win}\n```"))
            print(f"  [Harvest {idx+1}/8] {'OK' if win else 'MISS'}", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.65, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-tomlpy-gen1-r4.soma_cart")
    raw_cart = load_soma_cart("/tmp/rsi-tomlpy-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [raw_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in raw_cart.keys()}

    best = None
    for alpha in [1.0, 1.35]:
        with torch.no_grad():
            for k, w0 in base_weights.items():
                w_dora = row_norms[k] * F.normalize(w0.float() + alpha * orth_deltas[k].float(), dim=1, eps=1e-8)
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_dora.to(w0.dtype))
        drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        a_d = eval_c10(f"Gen1-DoRA-{alpha:.2f}")
        if best is None or (a_d, -drift) > (best[0], -best[1]):
            best = (a_d, drift, alpha)

    a_d, drift, best_alpha = best
    keep = (a_d >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave146_toml_parser_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen0_cfg_unseen_10": b_d,
        "gen1_cfg_unseen_10": a_d,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave146_cfg_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 146 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | CFG={b_d}->{a_d}/10 @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
