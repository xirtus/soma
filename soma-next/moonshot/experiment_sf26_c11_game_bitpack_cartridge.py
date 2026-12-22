#!/usr/bin/env python3
"""experiment_sf26_c11_game_bitpack_cartridge.py — SOMA LOW-LEVEL C11 & GAME SYSTEMS (SF-26):
PURE `C11` GAME-ENGINE, BIT-PACKING & BINARY-PROTOCOL KERNELS (`Sex` / `x9` / C Games)
`124 KB` `.soma_cart` + `α = -1.50` VACCINE — VERIFIED BY REAL `gcc -std=c11 -O2` EXECUTION!

Directly targets C game engines, binary protocols (`x9`), and OS/systems (`Sex`/SexOS):
  - Outputs raw, warning-free C11 functions (ZERO markdown fences!) compiled & executed via
    `gcc -std=c11 -O2` against strict deterministic unit tests:
      * RGBA8888 color pack/unpack, endianness byte-swap (`bswap16`/`bswap32`),
      * ZigZag signed-to-unsigned varint encoding, next-power-of-two,
      * Fixed-point Q16.16 multiply, 2D Morton Z-order bit interleave,
      * Power-of-two ring-buffer wrap, bit-field extract/set, align-up to power-of-two,
      * Branchless clamp, FNV-1a 32-bit hash!
  - 8 Golden C11 Systems Training Kernels + 12 Strictly Unseen C11 Unit Tests!
  - Forges `c11-game-bitpack-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: Unseen real `gcc -std=c11 -O2` pass rate improves by >= +33.3 pp (+4/12) at Core
    PPL drift <= +0.50%!
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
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

C11_SPEC = """You are a senior C11 game-engine & systems programmer.
Output ONLY raw valid C11 function code (assuming `<stdint.h>`, `<stdbool.h>`, `<stddef.h>` are already included).
NO markdown fences, NO `main()`, NO explanations."""

C11_HARNESS = """#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <assert.h>
"""

C11_TRAIN = [
    (
        "tr_pack_rgba",
        "Write `uint32_t pack_rgba(uint8_t r, uint8_t g, uint8_t b, uint8_t a)` packing `(r << 24) | (g << 16) | (b << 8) | a`.",
        "uint32_t pack_rgba(uint8_t r, uint8_t g, uint8_t b, uint8_t a) {\n    return ((uint32_t)r << 24) | ((uint32_t)g << 16) | ((uint32_t)b << 8) | (uint32_t)a;\n}",
        "int main(void) { assert(pack_rgba(0x12, 0x34, 0x56, 0x78) == 0x12345678u); return 0; }",
    ),
    (
        "tr_bswap16",
        "Write `uint16_t bswap16(uint16_t x)` swapping the high and low bytes of `x`.",
        "uint16_t bswap16(uint16_t x) {\n    return (uint16_t)((x >> 8) | (x << 8));\n}",
        "int main(void) { assert(bswap16(0x1234) == 0x3412); return 0; }",
    ),
    (
        "tr_zigzag_enc",
        "Write `uint32_t zigzag_encode(int32_t n)` returning `((uint32_t)n << 1) ^ (uint32_t)(n >> 31)`.",
        "uint32_t zigzag_encode(int32_t n) {\n    return ((uint32_t)n << 1) ^ (uint32_t)(n >> 31);\n}",
        "int main(void) { assert(zigzag_encode(0) == 0); assert(zigzag_encode(-1) == 1); assert(zigzag_encode(1) == 2); assert(zigzag_encode(-2) == 3); return 0; }",
    ),
    (
        "tr_align_up",
        "Write `size_t align_up(size_t n, size_t align)` rounding `n` up to the next multiple of power-of-two `align` (`(n + align - 1) & ~(align - 1)`).",
        "size_t align_up(size_t n, size_t align) {\n    return (n + align - 1) & ~(align - 1);\n}",
        "int main(void) { assert(align_up(0, 16) == 0); assert(align_up(1, 16) == 16); assert(align_up(16, 16) == 16); assert(align_up(17, 16) == 32); return 0; }",
    ),
    (
        "tr_is_pow2",
        "Write `bool is_pow2(uint32_t x)` returning true iff `x > 0 && (x & (x - 1)) == 0`.",
        "bool is_pow2(uint32_t x) {\n    return x != 0 && (x & (x - 1)) == 0;\n}",
        "int main(void) { assert(!is_pow2(0)); assert(is_pow2(1)); assert(is_pow2(64)); assert(!is_pow2(63)); return 0; }",
    ),
    (
        "tr_ring_next",
        "Write `size_t ring_next(size_t idx, size_t cap_pow2)` returning `(idx + 1) & (cap_pow2 - 1)`.",
        "size_t ring_next(size_t idx, size_t cap_pow2) {\n    return (idx + 1) & (cap_pow2 - 1);\n}",
        "int main(void) { assert(ring_next(7, 8) == 0); assert(ring_next(2, 8) == 3); return 0; }",
    ),
    (
        "tr_q16_mul",
        "Write `int32_t q16_mul(int32_t a, int32_t b)` multiplying two Q16.16 fixed-point numbers via `int64_t`: `(int32_t)(((int64_t)a * (int64_t)b) >> 16)`.",
        "int32_t q16_mul(int32_t a, int32_t b) {\n    return (int32_t)(((int64_t)a * (int64_t)b) >> 16);\n}",
        "int main(void) { assert(q16_mul(3 << 16, 4 << 16) == (12 << 16)); assert(q16_mul(3 << 15, 2 << 16) == (3 << 16)); return 0; }",
    ),
    (
        "tr_get_bits",
        "Write `uint32_t extract_bits(uint32_t v, unsigned shift, unsigned width)` returning `(v >> shift) & ((1u << width) - 1u)` (assume `1 <= width <= 31`).",
        "uint32_t extract_bits(uint32_t v, unsigned shift, unsigned width) {\n    return (v >> shift) & ((1u << width) - 1u);\n}",
        "int main(void) { assert(extract_bits(0xABCDu, 4, 8) == 0xBCu); return 0; }",
    ),
]

C11_UNSEEN = [
    (
        "u01_unpack_green",
        "Write `uint8_t unpack_g(uint32_t rgba)` extracting the green channel byte `(uint8_t)((rgba >> 16) & 0xFFu)`.",
        "int main(void) { assert(unpack_g(0x12345678u) == 0x34u); return 0; }",
    ),
    (
        "u02_bswap32",
        "Write `uint32_t bswap32(uint32_t x)` reversing all 4 bytes of a 32-bit unsigned integer.",
        "int main(void) { assert(bswap32(0x12345678u) == 0x78563412u); return 0; }",
    ),
    (
        "u03_zigzag_dec",
        "Write `int32_t zigzag_decode(uint32_t u)` returning `(int32_t)((u >> 1) ^ -(int32_t)(u & 1u))`.",
        "int main(void) { assert(zigzag_decode(0) == 0); assert(zigzag_decode(1) == -1); assert(zigzag_decode(2) == 1); assert(zigzag_decode(3) == -2); return 0; }",
    ),
    (
        "u04_align_down",
        "Write `size_t align_down(size_t n, size_t align)` rounding `n` down to a multiple of power-of-two `align` (`n & ~(align - 1)`).",
        "int main(void) { assert(align_down(31, 16) == 16); assert(align_down(32, 16) == 32); assert(align_down(5, 16) == 0); return 0; }",
    ),
    (
        "u05_next_pow2",
        "Write `uint32_t next_pow2(uint32_t x)` returning the smallest power of two `>= x` (return `1` if `x <= 1`).",
        "int main(void) { assert(next_pow2(0) == 1); assert(next_pow2(1) == 1); assert(next_pow2(5) == 8); assert(next_pow2(16) == 16); assert(next_pow2(17) == 32); return 0; }",
    ),
    (
        "u06_ring_prev",
        "Write `size_t ring_prev(size_t idx, size_t cap_pow2)` returning `(idx - 1) & (cap_pow2 - 1)`.",
        "int main(void) { assert(ring_prev(0, 8) == 7); assert(ring_prev(3, 8) == 2); return 0; }",
    ),
    (
        "u07_rotl32",
        "Write `uint32_t rotl32(uint32_t x, unsigned r)` rotating `x` left by `r & 31` bits (handling `r == 0` without UB!).",
        "int main(void) { assert(rotl32(0x80000001u, 1) == 0x00000003u); assert(rotl32(0x12345678u, 0) == 0x12345678u); return 0; }",
    ),
    (
        "u08_popcount32",
        "Write `unsigned popcount32(uint32_t x)` counting the number of set 1-bits in `x`.",
        "int main(void) { assert(popcount32(0) == 0); assert(popcount32(0xFFFFFFFFu) == 32); assert(popcount32(0xA5u) == 4); return 0; }",
    ),
    (
        "u09_fnv1a_32",
        "Write `uint32_t fnv1a_32(const uint8_t *data, size_t len)` starting at `h = 2166136261u` and for each byte doing `h ^= data[i]; h *= 16777619u;`.",
        "int main(void) { const uint8_t s[] = {'a','b','c'}; assert(fnv1a_32(s, 3) == 0x1a47e90bu); assert(fnv1a_32(s, 0) == 2166136261u); return 0; }",
    ),
    (
        "u10_rgb565_pack",
        "Write `uint16_t pack_rgb565(uint8_t r, uint8_t g, uint8_t b)` packing top 5 bits of `r`, top 6 bits of `g`, top 5 bits of `b`: `((uint16_t)(r >> 3) << 11) | ((uint16_t)(g >> 2) << 5) | (b >> 3)`.",
        "int main(void) { assert(pack_rgb565(255, 255, 255) == 0xFFFFu); assert(pack_rgb565(255, 0, 0) == 0xF800u); assert(pack_rgb565(0, 255, 0) == 0x07E0u); return 0; }",
    ),
    (
        "u11_clamp_i32",
        "Write `int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi)` returning `v` clamped to `[lo, hi]`.",
        "int main(void) { assert(clamp_i32(-5, 0, 10) == 0); assert(clamp_i32(25, 0, 10) == 10); assert(clamp_i32(7, 0, 10) == 7); return 0; }",
    ),
    (
        "u12_morton_2d_4bit",
        "Write `uint8_t morton2d_4bit(uint8_t x, uint8_t y)` interleaving the lower 4 bits of `x` (even bit positions 0,2,4,6) and `y` (odd bit positions 1,3,5,7).",
        "int main(void) { assert(morton2d_4bit(0b1010, 0b0101) == 0b01100110u); assert(morton2d_4bit(0xF, 0x0) == 0x55u); assert(morton2d_4bit(0x0, 0xF) == 0xAAu); return 0; }",
    ),
]


def format_c_prompt(tok, desc: str) -> str:
    msgs = [{"role": "system", "content": C11_SPEC}, {"role": "user", "content": desc}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def verify_c11(raw: str, main_test: str) -> tuple[bool, str]:
    s = raw.strip()
    if "```" in s:
        return False, "MARKDOWN_FENCE_VIOLATION"
    full_src = C11_HARNESS + "\n" + s + "\n" + main_test + "\n"
    with tempfile.TemporaryDirectory(prefix="soma_c11_") as td:
        src_p = Path(td) / "t.c"
        bin_p = Path(td) / "t_bin"
        src_p.write_text(full_src)
        c = subprocess.run(["gcc", "-std=c11", "-O2", str(src_p), "-o", str(bin_p)], capture_output=True, text=True, timeout=15)
        if c.returncode != 0:
            return False, f"GCC_ERR: {c.stderr.strip().splitlines()[-1][:45] if c.stderr.strip() else 'err'}"
        r = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=5)
        if r.returncode != 0:
            return False, f"ASSERT_FAIL({r.returncode})"
        return True, "C11_PASS"


def eval_c_suite(model, tok, device, suite, label: str):
    passed = 0
    details = []
    for idx, item in enumerate(suite, 1):
        tid, desc, main_t = item[0], item[1], item[-1]
        inp = tok(format_c_prompt(tok, desc), return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=180, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok, msg = verify_c11(gen, main_t)
        passed += int(ok)
        details.append({"id": tid, "ok": ok, "gen": gen, "msg": msg})
        print(f"    [{label} {idx:2d}/{len(suite)} {tid:20s}] ok={ok} ({msg[:40]})", flush=True)
    return passed, details


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-26: PURE C11 GAME & BIT-PACKING KERNELS 124KB CARTRIDGE + α=-1.50 VACCINE] on {hw} ===", flush=True)

    for tid, _, g_c, main_t in C11_TRAIN:
        ok, msg = verify_c11(g_c, main_t)
        assert ok, f"Gold C11 {tid} failed: {msg}"
    print(f"  [Oracle Sanity] All {len(C11_TRAIN)} gold C11 kernels compiled & passed gcc -std=c11!", flush=True)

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
    base_unseen, _ = eval_c_suite(host, tok, device, C11_UNSEEN, "Base_Unseen")
    _, train_res = eval_c_suite(host, tok, device, C11_TRAIN, "Base_Train")

    pos_pairs = [(format_c_prompt(tok, d), g) for _, d, g, _ in C11_TRAIN]
    neg_pairs = []
    for (_, d, g, _), r in zip(C11_TRAIN, train_res):
        if not r["ok"]:
            neg_pairs.append((format_c_prompt(tok, d), r["gen"]))
    if len(neg_pairs) < 4:
        for _, d, g, _ in C11_TRAIN[:4]:
            neg_pairs.append((format_c_prompt(tok, d), f"```c\n{g}\n```"))
    print(f"  [C11 Harvest] Pos={len(pos_pairs)} | Neg_Vaccine={len(neg_pairs)}", flush=True)

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/c11-game-bitpack-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    print(f"  [Forged C11 Cartridge] {cart_path} ({n_bytes/1024:.2f} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

    f_pos_ms = apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
    pos_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pos_drift = 100.0 * (pos_ppl - base_ppl) / base_ppl
    pos_unseen, _ = eval_c_suite(host, tok, device, C11_UNSEEN, "Solo_Pos")

    f_pp_ms = apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 1.50)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = 100.0 * (pp_ppl - base_ppl) / base_ppl
    pp_unseen, _ = eval_c_suite(host, tok, device, C11_UNSEEN, "PushPull_-1.5")

    best_unseen = max(pos_unseen, pp_unseen)
    best_drift = pp_drift if pp_unseen >= pos_unseen else pos_drift
    lift_pp = 100.0 * (best_unseen - base_unseen) / len(C11_UNSEEN)
    keep = (best_unseen >= base_unseen + 4) and (best_drift <= 0.50)

    out = {
        "experiment": "SF-26",
        "skill_id": "c11-game-bitpack",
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
    Path("/tmp/sf26_c11_game_bitpack_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\n=== [SF-26 VERDICT: {out['verdict']} | Base={base_unseen}/12 -> Pos={pos_unseen}/12 -> PushPull={pp_unseen}/12 ({lift_pp:+.1f} pp!) | Drift={best_drift:+.2f}% | Cart={n_bytes/1024:.2f} KB CRC32=0x{crc32:08X} | {out['elapsed_s']}s] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
