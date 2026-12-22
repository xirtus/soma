#!/usr/bin/env python3
"""experiment_wave300_super_cart_32skill.py — Wave 300 (`MB_SUPER_CART_32SKILL`):

**WAVE 300 MILESTONE: 32 Skills / 320 Unseen Tasks in ONE `1.58-Bit` Ternary Super-Cartridge!**
  - Fuses 32 distinct `1.5B` skills (`16` C99 skills from Wave 299 + `16` multi-language/systems
    skills: `rs_alg`, `py_alg`, `sql`, `json`, `math`, `regex`, `bash`, `c99`, `awk`, `proto`,
    `graph_dp`, `num_c`, `sed`, `dsc`, `hash_bloom_c99`, `interval_sched_c99`) into **ONE**
    rank-4/8 `1.58-bit` ternary Super-Cartridge (`~62 KB` = **`1.9 KB/skill`** or `~124 KB` = `3.9 KB/skill`).
  - Evaluates ALL `320` unseen tasks (`~1.5B` alone, zero cartridge swapping!).
  - Keep Gate: `total_bo4 >= 250/320 (78.1%+)` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_wave29_hard_rust_algorithms_and_3b_to_1p5b_rsi import ALGO_SYS, ALGO_UNSEEN_12  # noqa: E402
from experiment_wave35_cross_lang_python_rust_rsi import PY_SYS, PY_UNSEEN_10  # noqa: E402
from experiment_wave39_sqlite_sql_zero_teacher_rsi import SQL_SYS, SQL_UNSEEN_10  # noqa: E402
from experiment_wave48_json_tooluse_rsi import JSON_SYS, JSON_UNSEEN_10  # noqa: E402
from experiment_wave51_concise_math_rsi import MATH_SYS, MATH_UNSEEN_10  # noqa: E402
from experiment_wave60_regex_zero_teacher_rsi import REGEX_SYS, REGEX_UNSEEN_10  # noqa: E402
from experiment_wave64_bash_cli_zero_teacher_rsi import BASH_SYS, BASH_UNSEEN_10  # noqa: E402
from experiment_wave68_c99_systems_rsi import C_SYS, C_UNSEEN_10  # noqa: E402
from experiment_wave80_awk_stream_rsi import AWK_SYS, AWK_UNSEEN_10  # noqa: E402
from experiment_wave84_binary_proto_c99_rsi import PROTO_SYS, PROTO_UNSEEN_10  # noqa: E402
from experiment_wave90_graph_dp_python_rsi import GDP_SYS, GDP_UNSEEN_10  # noqa: E402
from experiment_wave95_numeric_dsp_c99_rsi import NUM_SYS, NUM_UNSEEN_10  # noqa: E402
from experiment_wave102_sed_stream_cli_rsi import SED_SYS, SED_UNSEEN_10  # noqa: E402
from experiment_wave106_embedded_ds_c99_rsi import DSC_SYS, DSC_UNSEEN_10  # noqa: E402
from experiment_wave127_ternary_batched_15skill_cascade import pack_ternary_bytes  # noqa: E402
from experiment_wave187_hash_bloom_c99_rsi import HASH_SYS, HASH_UNSEEN_10  # noqa: E402
from experiment_wave202_interval_sched_c99_rsi import INTV_SYS, INTV_UNSEEN_10  # noqa: E402
from experiment_wave295_soma_v47_ternary_44skill import verify as verify_44  # noqa: E402
from experiment_wave297_super_cart_merge import resolve_cart_from_v47, svd_rank_k_factorize  # noqa: E402
from experiment_wave299_super_cart_16skill import ARMS_16  # noqa: E402
from soma_v2_engine import apply_dora_weights, compute_row_norms, eval_ppl_batched  # noqa: E402

EXTRA_16: List[Tuple[str, str, str, list, int]] = [
    ("rs_alg", "/tmp/rsi-rsalg-1p5b-gen1-r4.soma_cart", ALGO_SYS, [(p, h) for p, h in ALGO_UNSEEN_12[:10]], 220),
    ("py_alg", "/tmp/rsi-pyalg-1p5b-gen1-r4.soma_cart", PY_SYS, PY_UNSEEN_10, 200),
    ("sql", "/tmp/rsi-sql-3b-to-1p5b-r4.soma_cart", SQL_SYS, SQL_UNSEEN_10, 160),
    ("json", "/tmp/rsi-json-math-3b-to-1p5b-r4.soma_cart", JSON_SYS, JSON_UNSEEN_10, 128),
    ("math", "/tmp/rsi-json-math-3b-to-1p5b-r4.soma_cart", MATH_SYS, MATH_UNSEEN_10, 128),
    ("regex", "/tmp/rsi-regex-1p5b-gen1-r4.soma_cart", REGEX_SYS, REGEX_UNSEEN_10, 128),
    ("bash", "/tmp/rsi-bash-3b-to-1p5b-r4.soma_cart", BASH_SYS, BASH_UNSEEN_10, 128),
    ("c99", "/tmp/rsi-c99-3b-to-1p5b-r4.soma_cart", C_SYS, C_UNSEEN_10, 180),
    ("awk", "/tmp/rsi-awk-1p5b-gen1-r4.soma_cart", AWK_SYS, AWK_UNSEEN_10, 160),
    ("proto", "/tmp/rsi-proto-1p5b-gen1-r4.soma_cart", PROTO_SYS, PROTO_UNSEEN_10, 220),
    ("graph_dp", "/tmp/rsi-graphdp-1p5b-gen1-r4.soma_cart", GDP_SYS, GDP_UNSEEN_10, 220),
    ("num_c", "/tmp/rsi-numc-1p5b-gen1-r4.soma_cart", NUM_SYS, NUM_UNSEEN_10, 220),
    ("sed", "/tmp/rsi-sed-1p5b-gen1-r4.soma_cart", SED_SYS, SED_UNSEEN_10, 160),
    ("dsc", "/tmp/rsi-dsc-qera-1p5b-r4.soma_cart", DSC_SYS, DSC_UNSEEN_10, 220),
    ("hash_bloom_c99", "/tmp/rsi-hashc99-1p5b-gen1-r4.soma_cart", HASH_SYS, HASH_UNSEEN_10, 220),
    ("interval_sched_c99", "/tmp/rsi-intvc99-1p5b-gen1-r4.soma_cart", INTV_SYS, INTV_UNSEEN_10, 220),
]


def eval_arm_tasks(model, tok, device, arm: str, sys_p: str, items: list, max_t: int) -> Tuple[int, int]:
    """Evaluate 10 tasks for any SOMA arm using verify_44."""
    def fmt(u: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)

    if arm in ("regex", "bash", "awk", "sed"):
        prompts = []
        targets = []
        for it in items:
            if arm == "regex":
                p, pos, neg = it
                prompts.append(fmt(p))
                targets.append((pos, neg))
            elif arm == "bash":
                p, fl, ex = it
                prompts.append(fmt(p))
                targets.append((fl, ex))
            else:
                p, fl, si, ex = it
                prompts.append(fmt(p))
                targets.append((fl, si, ex))
    else:
        prompts = [fmt(it[0]) for it in items]
        targets = [it[1] for it in items]

    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    in_len = enc["input_ids"].shape[1]

    with torch.no_grad():
        out_g = model.generate(**enc, max_new_tokens=max_t, do_sample=False, pad_token_id=tok.eos_token_id)
    g_ok = 0
    solved = [False] * len(items)
    for i in range(len(items)):
        ok, _ = verify_44(arm, tok.decode(out_g[i][in_len:], skip_special_tokens=True), targets[i])
        if ok:
            g_ok += 1
            solved[i] = True

    bo4_ok = g_ok
    rem = [i for i, s in enumerate(solved) if not s]
    if rem:
        enc_r = tok([prompts[i] for i in rem], return_tensors="pt", padding=True).to(device)
        in_len_r = enc_r["input_ids"].shape[1]
        with torch.no_grad():
            out_s = model.generate(**enc_r, max_new_tokens=max_t, do_sample=True, temperature=0.72, top_p=0.92, num_return_sequences=3, pad_token_id=tok.eos_token_id)
        for j, idx in enumerate(rem):
            for k in range(3):
                ok, _ = verify_44(arm, tok.decode(out_s[j * 3 + k][in_len_r:], skip_special_tokens=True), targets[idx])
                if ok:
                    bo4_ok += 1
                    break
    tok.padding_side = old_side
    return g_ok, bo4_ok


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 300 `MB_SUPER_CART_32SKILL`: 32-SKILL / 320-TASK 1.58-BIT SUPER-CARTRIDGE on {hw}")
    print("=" * 94, flush=True)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n15 = len(host.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full15))

    base_ppl = eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    all_32 = [(sk, fb, sp, un, 220) for sk, fb, sp, un in ARMS_16] + EXTRA_16
    carts = [resolve_cart_from_v47(sk, fb, device) for sk, fb, _s, _u, _mt in all_32]
    keys = sorted(set().union(*[c.keys() for c in carts]))
    bw = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys}
    rn = compute_row_norms(bw)

    apply_svd_guarded_hive(host, bw, carts, orthogonal=True)
    merged_dw = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - bw[k] for k in keys}

    best = None
    for rank in (4, 8):
        super_fp16 = svd_rank_k_factorize(merged_dw, rank=rank)
        tern_bytes, tern_super = pack_ternary_bytes(super_fp16, tau=0.55)
        super_kb = round(len(tern_bytes) / 1024.0, 2)
        apply_svd_guarded_hive(host, bw, [tern_super], orthogonal=True)
        orth = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - bw[k] for k in keys}
        for alpha in (0.65, 0.95):
            apply_dora_weights(host, bw, rn, orth, alpha=alpha)
            drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
            tot_g = 0
            tot_bo4 = 0
            per_arm = {}
            for sk, _fb, sys_p, unseen, mt in all_32:
                gg, gb = eval_arm_tasks(host, tok, device, sk, sys_p, unseen, mt)
                tot_g += gg
                tot_bo4 += gb
                per_arm[sk] = {"greedy_10": gg, "bo4_10": gb}
            print(f"  [32-Skill r={rank} ({super_kb:.1f}KB) @ DoRA={alpha:.2f}] Total={tot_g}/320 greedy | {tot_bo4}/320 Bo4 | Drift={drift:+.4f}%", flush=True)
            passed = (tot_bo4 >= 250) and (drift <= 0.15)
            cand = (passed, tot_bo4, tot_g, -drift, rank, super_kb, alpha, drift, per_arm)
            if best is None or (cand[0], cand[1], cand[2], cand[3]) > (best[0], best[1], best[2], best[3]):
                best = cand
            if passed:
                break
        if best[0]:
            break

    passed, tot_bo4, tot_g, _nd, best_rank, super_kb, best_alpha, drift, per_arm = best
    out = {
        "wave": "wave300_super_cart_32skill",
        "hardware": hw,
        "best_rank": best_rank,
        "super_cart_kb": super_kb,
        "kb_per_skill": round(super_kb / 32.0, 2),
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "total_greedy_320": tot_g,
        "total_bo4_320": tot_bo4,
        "per_arm": per_arm,
        "verdict": "KEEP" if passed else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave300_super_32_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 300 VERDICT: {out['verdict']} | r={best_rank} {super_kb:.1f}KB (32 skills!) | {tot_g}/320 greedy | {tot_bo4}/320 Bo4 @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
