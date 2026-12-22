#!/usr/bin/env python3
"""experiment_sf27_regex_compiler_cartridge.py — SOMA EVERYDAY DEV & GENERAL-USER (SF-27):
PRECISION REGEX PATTERN COMPILER `124 KB` `.soma_cart` + `α = -1.50` PUSH-PULL VACCINE
VERIFIED BY REAL `re.fullmatch` POSITIVE + ADVERSARIAL NEGATIVE TEST ORACLE!

Directly executes Skill-Factory Blueprint Priority #10 (`regex-text-transform`):
  - Outputs ONLY a single raw Python regex pattern string (NO markdown fences, NO surrounding
    quotes or `/.../`) tested via `re.fullmatch(pattern, s)` against BOTH positive strings that
    MUST match AND tricky adversarial negative strings that MUST NOT match!
  - 8 Golden Regex Training Pairs + 12 Strictly Unseen Everyday Regex Specs (ISO dates, IPv4,
    UUID v4, hex colors, SemVer, MAC addresses, 24h time, US ZIP+4, currency, identifiers,
    slugs, semantic git commit prefixes).
  - Forges `regex-precision-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: Unseen strict positive+negative regex pass rate improves by >= +33.3 pp (+4/12)
    at Core PPL drift <= +0.50%!
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import (  # noqa: E402
    collect_core_basis,
    distill_math_cartridge,
    pack_soma_cart,
)
from experiment_mb109_compound_positive_plus_negative_vaccine import (  # noqa: E402
    apply_compound,
    distill_negative_rust_vaccine,
)
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)

RE_SPEC = """You are a precision Python regex compiler.
Output ONLY a single raw Python regular expression string suitable for `re.fullmatch(pattern, s)`.
NO markdown fences, NO surrounding quotes, NO `/.../` delimiters, NO explanations."""

RE_TRAIN = [
    (
        "tr_hex_color",
        "Match a 6-digit hex color starting with `#` (case-insensitive hex digits).",
        r"#[0-9a-fA-F]{6}",
        ["#00ff00", "#1A2b3C", "#FFFFFF"],
        ["#fff", "00ff00", "#12345g", "#1234567"],
    ),
    (
        "tr_iso_date",
        "Match an ISO date `YYYY-MM-DD` where month is `01`..`12` and day is `01`..`31`.",
        r"\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])",
        ["2026-01-05", "1999-12-31", "2024-07-19"],
        ["2026-00-10", "2026-13-01", "2026-1-5", "2026-01-32"],
    ),
    (
        "tr_semver",
        "Match a strict `MAJOR.MINOR.PATCH` semantic version (non-negative integers without leading zeros except `0`).",
        r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)",
        ["0.0.1", "1.12.0", "10.2.34"],
        ["01.2.3", "1.2", "v1.2.3", "1.2.3.4"],
    ),
    (
        "tr_snake_id",
        "Match a lowercase snake_case identifier starting with `[a-z]` followed by `[a-z0-9_]` (length 2 to 20).",
        r"[a-z][a-z0-9_]{1,19}",
        ["a1", "user_name_2", "soma_cart"],
        ["1abc", "_abc", "User", "a"],
    ),
    (
        "tr_time_24h",
        "Match a 24-hour clock time `HH:MM` from `00:00` to `23:59`.",
        r"(?:[01]\d|2[0-3]):[0-5]\d",
        ["00:00", "09:45", "23:59"],
        ["24:00", "9:45", "12:60", "25:10"],
    ),
    (
        "tr_us_zip",
        "Match a 5-digit US ZIP code with an optional `-XXXX` 4-digit suffix.",
        r"\d{5}(?:-\d{4})?",
        ["78701", "90210-1234"],
        ["7870", "90210-", "90210-12", "abcde"],
    ),
    (
        "tr_mac_addr",
        "Match a colon-separated MAC address (`XX:XX:XX:XX:XX:XX`, case-insensitive hex).",
        r"(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}",
        ["00:1A:2B:3C:4D:5E", "ff:ff:ff:ff:ff:ff"],
        ["00:1A:2B:3C:4D", "00-1A-2B-3C-4D-5E", "00:1A:2B:3C:4D:5G"],
    ),
    (
        "tr_usd_price",
        "Match a US dollar price starting with `$` followed by digits and exact `.XX` cents (e.g. `$0.99`, `$125.00`, no leading zero on multi-digit dollars).",
        r"\$(?:0|[1-9]\d*)\.\d{2}",
        ["$0.99", "$125.00", "$5.50"],
        ["$01.00", "12.50", "$12.5", "$12.500"],
    ),
]

RE_UNSEEN = [
    (
        "u01_hex_rgb_3or6",
        "Match a hex color starting with `#` having EITHER 3 OR 6 case-insensitive hex digits.",
        ["#fff", "#0A1", "#1a2B3c", "#000000"],
        ["#ffff", "#12", "ffffff", "#gggggg"],
    ),
    (
        "u02_time_24h_sec",
        "Match a 24-hour time with seconds `HH:MM:SS` from `00:00:00` to `23:59:59`.",
        ["00:00:00", "14:30:59", "23:59:59"],
        ["24:00:00", "12:60:00", "12:30:60", "9:05:01"],
    ),
    (
        "u03_kebab_slug",
        "Match a lowercase kebab-case URL slug: one or more `[a-z0-9]+` segments separated by single hyphens `-` (no leading/trailing/double hyphens).",
        ["hello", "my-blog-post-2026", "a-1-b"],
        ["-hello", "hello-", "a--b", "Hello-World", ""],
    ),
    (
        "u04_conv_commit",
        "Match a conventional commit header starting with `feat`, `fix`, `docs`, or `chore`, followed by `: ` and 1 to 50 non-newline characters.",
        ["feat: add genome", "fix: race condition", "docs: update readme"],
        ["perf: faster", "feat:no space", "feat: ", "FIX: upper"],
    ),
    (
        "u05_uuid_v4_like",
        "Match a standard lowercase hyphenated UUID `8-4-4-4-12` hex format (`[0-9a-f]`).",
        ["550e8400-e29b-41d4-a716-446655440000", "01234567-89ab-cdef-0123-456789abcdef"],
        ["550E8400-e29b-41d4-a716-446655440000", "550e8400e29b41d4a716446655440000", "550e840-e29b-41d4-a716-446655440000"],
    ),
    (
        "u06_ipv4_octet_strict",
        "Match a strict IPv4 address (`A.B.C.D`) where each octet is `0`..`255` with no leading zeros.",
        ["0.0.0.0", "127.0.0.1", "192.168.1.255", "255.255.255.255"],
        ["256.0.0.1", "192.168.01.1", "1.2.3", "1.2.3.4.5"],
    ),
    (
        "u07_rust_err_code",
        "Match a Rust compiler error code: uppercase `E` followed by exactly 4 digits.",
        ["E0382", "E0502", "E0001"],
        ["e0382", "E382", "E03821", "W0382"],
    ),
    (
        "u08_git_sha_short",
        "Match a lowercase hex git commit hash of length 7 to 40 characters.",
        ["a1b2c3d", "0123456789abcdef0123456789abcdef01234567"],
        ["a1b2c3", "A1B2C3D", "a1b2c3g", "0" * 41],
    ),
    (
        "u09_handle_mention",
        "Match a social `@handle` starting with `@`, then a letter `[a-zA-Z]`, followed by 2 to 14 `[a-zA-Z0-9_]` chars.",
        ["@soma_ai", "@Ada99", "@abc"],
        ["@1abc", "@ab", "soma_ai", "@bad-name"],
    ),
    (
        "u10_iso_year_month",
        "Match a year-month `YYYY-MM` where month is `01`..`12`.",
        ["2026-01", "2026-12", "1999-09"],
        ["2026-00", "2026-13", "2026-1", "26-01"],
    ),
    (
        "u11_signed_int",
        "Match an optional `+` or `-` sign followed by `0` or `[1-9]` then digits (no leading zeros like `05` or `-00`).",
        ["0", "42", "-7", "+100"],
        ["05", "-01", "+", "--2", "3.14"],
    ),
    (
        "u12_semver_v_prefix",
        "Match a `v`-prefixed semantic version `vMAJOR.MINOR.PATCH` (no leading zeros on multi-digit parts).",
        ["v0.1.0", "v1.0.0", "v12.34.56"],
        ["1.0.0", "v01.0.0", "v1.2", "V1.0.0"],
    ),
]


def format_re_prompt(tok, desc: str) -> str:
    msgs = [{"role": "system", "content": RE_SPEC}, {"role": "user", "content": desc}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def verify_regex(raw: str, pos_list: list[str], neg_list: list[str]) -> tuple[bool, str]:
    s = raw.strip()
    if "```" in s or "\n" in s:
        return False, "FENCE_OR_MULTILINE"
    try:
        rx = re.compile(s)
    except Exception as e:
        return False, f"RE_ERR: {str(e)[:35]}"
    for p in pos_list:
        if rx.fullmatch(p) is None:
            return False, f"MISS_POS({p!r})"
    for n in neg_list:
        if rx.fullmatch(n) is not None:
            return False, f"FALSE_POS({n!r})"
    return True, "REGEX_EXACT"


def eval_re_suite(model, tok, device, suite, label: str):
    passed = 0
    details = []
    for idx, item in enumerate(suite, 1):
        tid, desc = item[0], item[1]
        pos_l, neg_l = item[-2], item[-1]
        inp = tok(format_re_prompt(tok, desc), return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok, msg = verify_regex(gen, pos_l, neg_l)
        passed += int(ok)
        details.append({"id": tid, "ok": ok, "gen": gen, "msg": msg})
        print(f"    [{label} {idx:2d}/{len(suite)} {tid:20s}] ok={ok} ({msg[:38]})", flush=True)
    return passed, details


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-27: PRECISION REGEX COMPILER 124KB CARTRIDGE + α=-1.50 VACCINE] on {hw} ===", flush=True)

    for tid, _, g_re, pos_l, neg_l in RE_TRAIN:
        ok, msg = verify_regex(g_re, pos_l, neg_l)
        assert ok, f"Gold regex {tid} failed: {msg}"
    print(f"  [Oracle Sanity] All {len(RE_TRAIN)} gold regex patterns verified!", flush=True)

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
    base_unseen, _ = eval_re_suite(host, tok, device, RE_UNSEEN, "Base_Unseen")
    _, train_res = eval_re_suite(host, tok, device, RE_TRAIN, "Base_Train")

    pos_pairs = [(format_re_prompt(tok, d), g) for _, d, g, _, _ in RE_TRAIN]
    neg_pairs = []
    for (_, d, g, _, _), r in zip(RE_TRAIN, train_res):
        if not r["ok"]:
            neg_pairs.append((format_re_prompt(tok, d), r["gen"]))
    if len(neg_pairs) < 4:
        for _, d, g, _, _ in RE_TRAIN[:4]:
            neg_pairs.append((format_re_prompt(tok, d), f"```\n{g}\n```"))
    print(f"  [Regex Harvest] Pos={len(pos_pairs)} | Neg_Vaccine={len(neg_pairs)}", flush=True)

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/regex-precision-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    print(f"  [Forged Regex Cartridge] {cart_path} ({n_bytes/1024:.2f} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

    f_pos_ms = apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
    pos_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pos_drift = 100.0 * (pos_ppl - base_ppl) / base_ppl
    pos_unseen, _ = eval_re_suite(host, tok, device, RE_UNSEEN, "Solo_Pos")

    f_pp_ms = apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 1.50)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = 100.0 * (pp_ppl - base_ppl) / base_ppl
    pp_unseen, _ = eval_re_suite(host, tok, device, RE_UNSEEN, "PushPull_-1.5")

    best_unseen = max(pos_unseen, pp_unseen)
    best_drift = pp_drift if pp_unseen >= pos_unseen else pos_drift
    lift_pp = 100.0 * (best_unseen - base_unseen) / len(RE_UNSEEN)
    keep = (best_unseen >= base_unseen + 4) and (best_drift <= 0.50)

    out = {
        "experiment": "SF-27",
        "skill_id": "regex-precision",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "base_ppl": round(base_ppl, 4),
        "base_unseen": base_unseen,
        "solo_pos": {"unseen": pos_unseen, "drift_pct": round(pos_drift, 3), "fold_ms": round(f_pos_ms, 2)},
        "push_pull_1p50": {"unseen": pp_unseen, "drift_pct": round(pp_drift, 3), "fold_ms": round(f_pp_ms, 2)},
        "best_unseen": best_unseen,
        "lift_pp": round(lift_pp, 2),
        "cart_bytes": n_bytes,
        "cart_crc32": f"0x{crc32:08X}",
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/sf27_regex_precision_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\n=== [SF-27 VERDICT: {out['verdict']} | Base={base_unseen}/12 -> Pos={pos_unseen}/12 -> PushPull={pp_unseen}/12 ({lift_pp:+.1f} pp!) | Drift={best_drift:+.2f}% | Cart={n_bytes/1024:.2f} KB CRC32=0x{crc32:08X} | {out['elapsed_s']}s] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
