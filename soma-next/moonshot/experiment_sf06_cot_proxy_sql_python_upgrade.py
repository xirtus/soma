#!/usr/bin/env python3
"""experiment_sf06_cot_proxy_sql_python_upgrade.py — SOMA SKILL-FACTORY WAVE 5 (SF-06):
CONCISE `CoT-PROXY` DIAGNOSTIC REASONING CARTRIDGE (`124 KB`) + `α = -1.50` PUSH-PULL VACCINE
FOR HARD PYTHON & APPSEC DEBUGGING (REPAIR OF SF-04)!

Falsification Hypothesis (from SF-01 / SF-04 bare-code kills):
  - Bare-code 8-example distillation (`No explanations`) crushed format/reflex skills (`SF-02` JSON
    `0->11/12`, `SF-03` Shell `3->7/12`), but stalled on `SF-04` Python/AppSec (`7/12 -> 7/12`)
    because `Qwen2.5-Coder-3B` already knows Python syntax — its failures are **edge-case logic
    blind spots** (sibling-prefix `/tmp/root_evil`, `$` vs `re.fullmatch` newline bypass,
    `ROUND_HALF_UP` Decimal, `isinstance(True, int)` bool trap, `lo <= hi` binary search).
  - Test: Give the `124 KB` Rank-4 cartridge a **1-line 15-30 token `CoT-Proxy` diagnostic
    checkpoint (`# Check: ...`) BEFORE the code block** + `α = -1.50` Push-Pull Vaccine!
  - Evaluates on the EXACT same 12 strictly unseen `PY_UNSEEN` real Python unit-test suites!
  - Keep Gate: Unseen Python/AppSec pass rate improves by >= +16.7 pp (+2/12 over Pristine 3B!)
    at Core PPL drift <= +0.50%!
"""
from __future__ import annotations

import json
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
from experiment_sf04_python_appsec_debugger_cartridge import (  # noqa: E402
    PY_TRAIN,
    PY_UNSEEN,
    extract_py,
    verify_py,
)

# Concise 15-25 token CoT-Proxy diagnostic checkpoints for each of the 8 PY_TRAIN families
COT_PROXIES = {
    "tr_mutable_default": "Check: Mutable default list/dict shares state across calls. Default to None and allocate inside body.",
    "tr_late_binding_closure": "Check: Loop variable binds late in lambda. Capture current value via default arg `i=i`.",
    "tr_sqli_param": "Check: Never f-string SQL values. Pass user input strictly as `?` placeholder tuple `(val,)`.",
    "tr_path_traversal": "Check: `startswith` fails on `/base_evil` sibling prefix. Resolve with `os.path.realpath` and verify `os.path.commonpath([base, target]) == base`.",
    "tr_decimal_money": "Check: Binary float drifts on `.10+.20` and banker-rounds `.005`. Use `Decimal` + `quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)`.",
    "tr_deep_copy_nested": "Check: `.copy()` aliases nested inner lists. Use `copy.deepcopy` or list comprehension per row.",
    "tr_bsearch_exact": "Check: Inclusive bounds need `while lo <= hi`, `lo = mid + 1`, `hi = mid - 1` (or half-open `[0, len)` for lower_bound).",
    "tr_anchored_username_re": "Check: `re.match(... + '$')` allows trailing `\\n` bypass! Always use `re.fullmatch(pattern, s)` without `$`.",
}


def format_cot_py_prompt(tok, task_desc: str) -> str:
    msgs = [
        {
            "role": "system",
            "content": (
                "You are a senior Python & AppSec engineer. First write a 1-line `Check: <edge-case trap>` "
                "diagnosis, then output the fixed Python code (with stdlib imports) inside a single "
                "```python ... ``` block."
            ),
        },
        {"role": "user", "content": task_desc},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def eval_cot_py_suite(model, tok, device, suite, label: str):
    passed = 0
    details = []
    for idx, (tid, desc, _gold, tests) in enumerate(suite, 1):
        inp = tok(format_cot_py_prompt(tok, desc), return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=260, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        code = extract_py(gen)
        ok, msg = verify_py(code, tests)
        passed += int(ok)
        details.append({"id": tid, "ok": ok, "gen": gen, "msg": msg})
        print(f"    [{label} {idx:2d}/{len(suite)} {tid:24s}] ok={ok} ({msg[:42]})", flush=True)
    return passed, details


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-06: CoT-PROXY DIAGNOSTIC PYTHON/APPSEC 124KB CARTRIDGE + α=-1.50 VACCINE] on {hw} ===", flush=True)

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
    base_unseen, _ = eval_cot_py_suite(host, tok, device, PY_UNSEEN, "Base_CoT_Unseen")
    _, train_res = eval_cot_py_suite(host, tok, device, PY_TRAIN, "Base_CoT_Train")

    pos_pairs = [
        (format_cot_py_prompt(tok, d), f"{COT_PROXIES[tid]}\n```python\n{g}\n```")
        for tid, d, g, _ in PY_TRAIN
    ]
    neg_pairs = []
    for (tid, d, _, _), r in zip(PY_TRAIN, train_res):
        if not r["ok"]:
            neg_pairs.append((format_cot_py_prompt(tok, d), r["gen"]))
    if len(neg_pairs) < 4:
        for tid, d, _, _ in PY_TRAIN[:4]:
            neg_pairs.append((format_cot_py_prompt(tok, d), "Check: Looks fine.\n```python\npass\n```"))
    print(f"  [CoT-Proxy Harvest] Pos={len(pos_pairs)} | Neg_Vaccine={len(neg_pairs)}", flush=True)

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/python-appsec-cotproxy-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    print(f"  [Forged CoT-Proxy Cartridge] {cart_path} ({n_bytes/1024:.2f} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

    f_pos_ms = apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
    pos_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pos_drift = 100.0 * (pos_ppl - base_ppl) / base_ppl
    pos_unseen, _ = eval_cot_py_suite(host, tok, device, PY_UNSEEN, "Solo_CoT")

    f_pp_ms = apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 1.50)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = 100.0 * (pp_ppl - base_ppl) / base_ppl
    pp_unseen, _ = eval_cot_py_suite(host, tok, device, PY_UNSEEN, "PushPull_CoT")

    best_unseen = max(pos_unseen, pp_unseen)
    best_drift = pp_drift if pp_unseen >= pos_unseen else pos_drift
    lift_pp = 100.0 * (best_unseen - base_unseen) / len(PY_UNSEEN)
    keep = (best_unseen >= base_unseen + 2) and (best_drift <= 0.50)

    out = {
        "experiment": "SF-06",
        "skill_id": "python-appsec-cotproxy",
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
    Path("/tmp/sf06_cot_proxy_python_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\n=== [SF-06 VERDICT: {out['verdict']} | Base={base_unseen}/12 -> Solo_CoT={pos_unseen}/12 -> PushPull_CoT={pp_unseen}/12 ({lift_pp:+.1f} pp!) | Drift={best_drift:+.2f}% | Cart={n_bytes/1024:.2f} KB CRC32=0x{crc32:08X} | {out['elapsed_s']}s] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
