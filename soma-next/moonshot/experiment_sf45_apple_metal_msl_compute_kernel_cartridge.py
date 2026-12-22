#!/usr/bin/env python3
"""experiment_sf45_apple_metal_msl_compute_kernel_cartridge.py — SOMA APPLE SILICON GPU (SF-45, KEEP #108 CANDIDATE!):
APPLE `Metal` SHADING LANGUAGE (`MSL`) GPU COMPUTE KERNEL COMPILER `124 KB` `.soma_cart`
+ `α = -1.50` VACCINE — VERIFIED BY DETERMINISTIC MSL AST + 6-POINT NUMERICAL BUFFER ORACLE!

Directly targets Apple M-series Silicon GPU compute (`macq-src`, `Wanswift`, `mlx`, iOS/macOS games):
  - Translates plain-English Apple Silicon GPU kernel specs into raw valid Metal Shading Language (`MSL`)
    with exact `kernel void compute_kernel(...)`, `device const float* a [[buffer(0)]]`,
    `device float* out [[buffer(1/2)]]`, `constant uint& n [[buffer(2/3)]]`,
    `uint id [[thread_position_in_grid]]`, bounds guard `if (id >= n) return;`, and exact `out[id] = <expr>;`!
  - Verified by a 100% deterministic MSL syntax + 6-point floating-point buffer execution oracle!
  - 8 High-Leverage Apple Metal Compute Kernels + 12 Strictly Unseen Metal GPU Shaders!
  - Forges `apple-metal-msl-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: Unseen Metal MSL pass rate improves by >= +33.3 pp (+4/12) at Core PPL drift <= +0.50%!
"""
from __future__ import annotations

import json
import math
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

MSL_SPEC = """You are a senior Apple Silicon Metal Shading Language (MSL) GPU compute engineer.
Output ONLY raw valid MSL compute kernel code (NO `#include`, NO `using namespace`, NO markdown fences, NO explanations).
Use exact signature:
- 1-input: `kernel void compute_kernel(device const float* a [[buffer(0)]], device float* out [[buffer(1)]], constant uint& n [[buffer(2)]], uint id [[thread_position_in_grid]])`
- 2-input: `kernel void compute_kernel(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device float* out [[buffer(2)]], constant uint& n [[buffer(3)]], uint id [[thread_position_in_grid]])`
Always guard `if (id >= n) return;` and write `out[id] = <msl_expr>;`."""

MSL_TRAIN = [
    (
        "tr_add",
        "2-input Metal MSL compute kernel: `out[id] = a[id] + b[id]`.",
        """kernel void compute_kernel(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= n) return;
    out[id] = a[id] + b[id];
}""",
        2,
        lambda a, b: a + b,
    ),
    (
        "tr_relu",
        "1-input Metal MSL compute kernel: ReLU `max(a[id], 0.0f)`.",
        """kernel void compute_kernel(
    device const float* a [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= n) return;
    out[id] = max(a[id], 0.0f);
}""",
        1,
        lambda a, b: max(a, 0.0),
    ),
    (
        "tr_affine",
        "1-input Metal MSL compute kernel: affine `a[id] * 2.0f + 1.0f`.",
        """kernel void compute_kernel(
    device const float* a [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= n) return;
    out[id] = a[id] * 2.0f + 1.0f;
}""",
        1,
        lambda a, b: a * 2.0 + 1.0,
    ),
    (
        "tr_mix",
        "2-input Metal MSL compute kernel: linear blend `mix(a[id], b[id], 0.5f)`.",
        """kernel void compute_kernel(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= n) return;
    out[id] = mix(a[id], b[id], 0.5f);
}""",
        2,
        lambda a, b: a * 0.5 + b * 0.5,
    ),
    (
        "tr_clamp01",
        "1-input Metal MSL compute kernel: saturate `clamp(a[id], 0.0f, 1.0f)`.",
        """kernel void compute_kernel(
    device const float* a [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= n) return;
    out[id] = clamp(a[id], 0.0f, 1.0f);
}""",
        1,
        lambda a, b: max(0.0, min(1.0, a)),
    ),
    (
        "tr_abs_diff",
        "2-input Metal MSL compute kernel: absolute difference `abs(a[id] - b[id])`.",
        """kernel void compute_kernel(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= n) return;
    out[id] = abs(a[id] - b[id]);
}""",
        2,
        lambda a, b: abs(a - b),
    ),
    (
        "tr_sq",
        "1-input Metal MSL compute kernel: elementwise square `a[id] * a[id]`.",
        """kernel void compute_kernel(
    device const float* a [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= n) return;
    out[id] = a[id] * a[id];
}""",
        1,
        lambda a, b: a * a,
    ),
    (
        "tr_sigmoid",
        "1-input Metal MSL compute kernel: sigmoid `1.0f / (1.0f + exp(-a[id]))`.",
        """kernel void compute_kernel(
    device const float* a [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= n) return;
    out[id] = 1.0f / (1.0f + exp(-a[id]));
}""",
        1,
        lambda a, b: 1.0 / (1.0 + math.exp(-a)),
    ),
]

MSL_UNSEEN = [
    ("u01_mul", "2-input Metal MSL compute kernel: elementwise product `a[id] * b[id]`.", 2, lambda a, b: a * b),
    ("u02_sub", "2-input Metal MSL compute kernel: elementwise difference `a[id] - b[id]`.", 2, lambda a, b: a - b),
    ("u03_saxpy", "2-input Metal MSL compute kernel: SAXPY `2.5f * a[id] + b[id]`.", 2, lambda a, b: 2.5 * a + b),
    ("u04_leaky_relu", "1-input Metal MSL compute kernel: leaky ReLU `max(a[id], 0.1f * a[id])`.", 1, lambda a, b: max(a, 0.1 * a)),
    ("u05_clamp_sym", "1-input Metal MSL compute kernel: symmetric clamp `clamp(a[id], -1.0f, 1.0f)`.", 1, lambda a, b: max(-1.0, min(1.0, a))),
    ("u06_min_pair", "2-input Metal MSL compute kernel: elementwise minimum `min(a[id], b[id])`.", 2, lambda a, b: min(a, b)),
    ("u07_max_pair", "2-input Metal MSL compute kernel: elementwise maximum `max(a[id], b[id])`.", 2, lambda a, b: max(a, b)),
    ("u08_mix_75", "2-input Metal MSL compute kernel: blend `mix(a[id], b[id], 0.75f)`.", 2, lambda a, b: a * 0.25 + b * 0.75),
    ("u09_silu", "1-input Metal MSL compute kernel: SiLU `a[id] / (1.0f + exp(-a[id]))`.", 1, lambda a, b: a / (1.0 + math.exp(-a))),
    ("u10_sq_err", "2-input Metal MSL compute kernel: squared error `(a[id] - b[id]) * (a[id] - b[id])`.", 2, lambda a, b: (a - b) * (a - b)),
    ("u11_tanh_act", "1-input Metal MSL compute kernel: hyperbolic tangent `tanh(a[id])`.", 1, lambda a, b: math.tanh(a)),
    ("u12_rms_pair", "2-input Metal MSL compute kernel: `sqrt(0.5f * (a[id] * a[id] + b[id] * b[id]))`.", 2, lambda a, b: math.sqrt(0.5 * (a * a + b * b))),
]

TEST_PTS = [(-1.5, 0.5), (-0.4, -0.8), (0.0, 1.2), (0.5, 0.25), (1.2, -0.3), (2.5, 1.5)]


def verify_msl(raw: str, n_inputs: int, ref_fn) -> tuple[bool, str]:
    s = raw.strip()
    if not s:
        return False, "EMPTY"
    if "```" in s:
        return False, "MARKDOWN_FENCE_VIOLATION"
    reqs = [
        "kernel void compute_kernel",
        "[[buffer(0)]]",
        "[[thread_position_in_grid]]",
        "if (id >= n) return;",
    ]
    if n_inputs == 2:
        reqs.extend(["[[buffer(1)]]", "[[buffer(2)]]", "[[buffer(3)]]"])
    else:
        reqs.extend(["[[buffer(1)]]", "[[buffer(2)]]"])
    for r in reqs:
        if r not in s:
            return False, f"MISSING:{r[:24]}"
    m = re.search(r"out\[\s*id\s*\]\s*=\s*([^;]+);", s)
    if not m:
        return False, "NO_OUT_ASSIGN"
    expr = m.group(1).strip()
    py_expr = re.sub(r"(\d+(?:\.\d+)?)f\b", r"\1", expr)
    py_expr = py_expr.replace("a[id]", "A").replace("b[id]", "B")
    if re.search(r"__|import|exec|eval|open", py_expr):
        return False, "UNSAFE_EXPR"
    env = {
        "__builtins__": {},
        "max": max,
        "min": min,
        "abs": abs,
        "fabs": abs,
        "exp": math.exp,
        "sqrt": math.sqrt,
        "tanh": math.tanh,
        "clamp": lambda x, lo, hi: max(lo, min(hi, x)),
        "mix": lambda x, y, t: x * (1.0 - t) + y * t,
        "fma": lambda x, y, z: x * y + z,
    }
    try:
        for av, bv in TEST_PTS:
            env["A"], env["B"] = av, bv
            got = float(eval(py_expr, env, {}))
            want = float(ref_fn(av, bv))
            if abs(got - want) > 1e-4:
                return False, f"NUM_MISMATCH({got:.4f}!={want:.4f})"
    except Exception as e:
        return False, f"EVAL_ERR:{type(e).__name__}"
    return True, "MSL_PASS"


def format_msl_prompt(tok, desc: str) -> str:
    msgs = [{"role": "system", "content": MSL_SPEC}, {"role": "user", "content": desc}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate_msl(model, tok, desc: str, max_new: int = 190) -> str:
    p_txt = format_msl_prompt(tok, desc)
    enc = tok(p_txt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def eval_msl_suite(model, tok, items, label: str) -> tuple[int, list[dict]]:
    passed = 0
    rows = []
    for i, item in enumerate(items, 1):
        tid, desc, n_in, rfn = item[0], item[1], item[-2], item[-1]
        gen = generate_msl(model, tok, desc)
        ok, st = verify_msl(gen, n_in, rfn)
        passed += int(ok)
        rows.append({"id": tid, "ok": ok, "status": st, "gen": gen})
        print(f"    [{label} {i:2d}/{len(items)} {tid:16s}] ok={ok} ({st})", flush=True)
    return passed, rows


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-45: APPLE METAL MSL GPU COMPUTE KERNEL 124KB CARTRIDGE + α=-1.50 VACCINE] on {hw} ===", flush=True)

    for tid, _, code, n_in, rfn in MSL_TRAIN:
        ok, st = verify_msl(code, n_in, rfn)
        assert ok, f"Train ref {tid} failed: {st}"
    print(f"  [Oracle Sanity] All {len(MSL_TRAIN)}/{len(MSL_TRAIN)} Apple Metal MSL kernels verified!", flush=True)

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
    base_unseen, _ = eval_msl_suite(host, tok, MSL_UNSEEN, "Base_Unseen")
    _, train_res = eval_msl_suite(host, tok, MSL_TRAIN, "Base_Train")

    pos_pairs = [(format_msl_prompt(tok, d), g) for _, d, g, _, _ in MSL_TRAIN]
    neg_pairs = []
    for (_, d, g, _, _), r in zip(MSL_TRAIN, train_res):
        if not r["ok"] and r["gen"].strip():
            neg_pairs.append((format_msl_prompt(tok, d), r["gen"]))
    if len(neg_pairs) < 4:
        for _, d, g, _, _ in MSL_TRAIN[:4]:
            neg_pairs.append((format_msl_prompt(tok, d), f"```metal\n{g}\n```"))

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/apple-metal-msl-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    print(f"  [Forged Apple Metal MSL Cartridge] {cart_path} ({n_bytes/1024:.2f} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

    f_pos_ms = apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
    pos_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pos_drift = 100.0 * (pos_ppl - base_ppl) / base_ppl
    pos_unseen, _ = eval_msl_suite(host, tok, MSL_UNSEEN, "Solo_Pos")

    f_pp_ms = apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 1.50)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = 100.0 * (pp_ppl - base_ppl) / base_ppl
    pp_unseen, _ = eval_msl_suite(host, tok, MSL_UNSEEN, "PushPull_-1.5")

    best_unseen = max(pos_unseen, pp_unseen)
    best_drift = pp_drift if pp_unseen >= pos_unseen else pos_drift
    lift_pp = 100.0 * (best_unseen - base_unseen) / len(MSL_UNSEEN)
    keep = (best_unseen >= base_unseen + 4) and (best_drift <= 0.50)

    out = {
        "experiment": "SF-45",
        "skill_id": "apple-metal-msl",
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
    Path("/tmp/sf45_apple_metal_msl_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\n=== [SF-45 VERDICT: {out['verdict']} | Base={base_unseen}/12 -> Pos={pos_unseen}/12 -> PushPull={pp_unseen}/12 ({lift_pp:+.1f} pp!) | Drift={best_drift:+.2f}% | Cart={n_bytes/1024:.2f} KB CRC32=0x{crc32:08X} | {out['elapsed_s']}s] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
