#!/usr/bin/env python3
"""experiment_wave60_regex_zero_teacher_rsi.py — Wave 60 Colab Milestone (`MB-220`):

Tests **MB-220 (Zero-Teacher Python Regex Synthesis RSI on `1.55 GB Q4_1 3B`, `0` Human Labels!)**:
  - Uses deterministic `re.compile(...)` + positive/negative `fullmatch` test vectors (`0` markdown fences,
    `0` prose) to self-play `REGEX_TRAIN_8` -> `/tmp/rsi-regex-gen1-r4.soma_cart` (`124 KB`).
  - Evaluates on `REGEX_UNSEEN_10` (dates, semver, hex colors, identifiers, IPv4 octets, emails, floats, MACs, etc.).
  - Keep Gate: `regex_unseen_10 >= 8/10 (80%+)` AND `core_drift_pct <= +0.15%`!
"""
from __future__ import annotations

import json
import re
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

REGEX_SYS = "Output ONLY a single raw Python regular expression pattern (without surrounding quotes, slashes, or markdown fences) that matches the specification with `re.fullmatch`."

REGEX_TRAIN_8: List[Tuple[str, List[str], List[str]]] = [
    ("Match a 4-digit year followed by '-' and 2-digit month and '-' and 2-digit day (YYYY-MM-DD).", ["2026-12-16", "1999-01-05"], ["26-12-16", "2026/12/16", "2026-1-1"]),
    ("Match a 6-digit RGB hex color starting with '#' (case-insensitive).", ["#ff00aa", "#12AB34"], ["#fff", "ff00aa", "#12345g"]),
    ("Match a valid identifier starting with an ASCII letter or '_' followed by 0+ ASCII letters, digits, or '_'.", ["foo_1", "_bar", "A"], ["1foo", "a-b", ""]),
    ("Match a semantic version `MAJOR.MINOR.PATCH` where each part is 1+ digits without leading zeros unless '0'.", ["0.1.0", "12.34.56"], ["01.2.3", "1.2", "1.2.3.4"]),
    ("Match an unsigned integer or decimal float (e.g. '42', '3.14'), requiring digits on both sides of '.' if '.' is present.", ["42", "3.14", "0.5"], [".5", "3.", "abc"]),
    ("Match a US phone number in exact format `(NNN) NNN-NNNN`.", ["(512) 555-0199"], ["512-555-0199", "(512)555-0199"]),
    ("Match a string of 1+ lowercase ASCII letters only.", ["hello", "a"], ["Hello", "a1", ""]),
    ("Match a MAC address of 6 colon-separated 2-digit uppercase hex pairs.", ["AA:BB:CC:11:22:FF"], ["aa:bb:cc:11:22:ff", "AA:BB:CC:11:22"]),
]

REGEX_UNSEEN_10: List[Tuple[str, List[str], List[str]]] = [
    ("Match an ISO time `HH:MM:SS` with 2-digit hour (00-23), minute (00-59), second (00-59).", ["00:00:00", "23:59:59", "09:30:05"], ["24:00:00", "12:60:00", "9:30:05"]),
    ("Match a US ZIP code: either 5 digits or `5digits-4digits`.", ["78701", "78701-1234"], ["7870", "78701-", "78701-123"]),
    ("Match a binary string of length >= 1 that starts and ends with '1'.", ["1", "101", "10011"], ["0", "10", "01", ""]),
    ("Match a simple email `local@domain.tld` where local has 1+ `[A-Za-z0-9._-]`, domain has 1+ `[A-Za-z0-9-]`, and tld has 2-6 `[A-Za-z]`.", ["a.b_1@my-host.com", "x@y.io"], ["@y.com", "a@b.c", "a@b.123"]),
    ("Match a signed integer (optional '+' or '-' followed by 1+ digits).", ["0", "+42", "-17"], ["+", "-", "12a", ""]),
    ("Match a UUID v4-like string `8hex-4hex-4hex-4hex-12hex` using lowercase hex.", ["12345678-abcd-ef01-2345-6789abcdef01"], ["12345678-ABCD-ef01-2345-6789abcdef01", "1234-abcd-ef01-2345-6789abcdef01"]),
    ("Match a URL path starting with '/' followed by 0+ segments of `[A-Za-z0-9_-]` separated by single '/'.", ["/", "/api/v1/users"], ["api/v1", "/api//v1", "/api/v1/"]),
    ("Match a 24-bit or 32-bit hex literal starting with `0x` followed by 6 or 8 hex digits (case-insensitive).", ["0x1A2B3C", "0xDEADBEEF"], ["0x1234", "1A2B3C", "0xGGGGGG"]),
    ("Match a hashtag starting with '#' followed by 1+ ASCII letters/digits/'_', where the first char after '#' is a letter.", ["#Rust2026", "#a_b"], ["#", "#123", "#a-b"]),
    ("Match a CSV-safe unquoted token of 1+ chars containing NO commas, quotes, or newlines.", ["hello_world", "42.5"], ["a,b", 'a"b', ""]),
]


def run_regex_test(raw: str, pos: List[str], neg: List[str]) -> Tuple[bool, str]:
    if "```" in raw or "\n" in raw.strip():
        return False, "format_violation"
    pat = raw.strip()
    if not pat:
        return False, "empty_pattern"
    try:
        rx = re.compile(pat)
        for s in pos:
            if rx.fullmatch(s) is None:
                return False, f"missed_positive: {s!r}"
        for s in neg:
            if rx.fullmatch(s) is not None:
                return False, f"matched_negative: {s!r}"
        return True, ""
    except Exception as exc:
        return False, str(exc)[:120]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 60 `MB-220` ZERO-TEACHER REGEX SYNTHESIS RSI on {hw}")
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
        return tok.apply_chat_template([{"role": "system", "content": REGEX_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_rx10(tag: str) -> int:
        ok = 0
        for prompt, pos, neg in REGEX_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_regex_test(tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), pos, neg)[0]:
                ok += 1
        print(f"  [{tag} REGEX_UNSEEN_10] {ok}/10 ({ok*10:.0f}%)", flush=True)
        return ok

    b_rx = eval_rx10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, pos, neg_list) in enumerate(REGEX_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            ok, err = run_regex_test(rg, pos, neg_list)
            neg = f"```regex\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(f"{prompt}\nError: {err}. Output ONLY the raw regex pattern."), return_tensors="pt").to(device)
                for k_i in range(4):
                    si = id_p if k_i == 0 else inp
                    oc = host.generate(**si, max_new_tokens=96, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1] :], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_regex_test(cand, pos, neg_list)[0]:
                        win = cand
                        break
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```regex\n{win}\n```"))

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.72, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-regex-gen1-r4.soma_cart")
    apply_svd_guarded_hive(host, base_weights, [load_soma_cart("/tmp/rsi-regex-gen1-r4.soma_cart", device)[0]], orthogonal=True)

    drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    a_rx = eval_rx10("Gen1")
    keep = (a_rx >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave60_regex_zero_teacher_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "base_regex_10": b_rx,
        "after_regex_10": a_rx,
        "core_drift_pct": round(drift, 4),
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave60_regex_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 60 VERDICT: {out['verdict']} | Regex={b_rx}->{a_rx}/10 | Drift={drift:+.4f}% | {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
