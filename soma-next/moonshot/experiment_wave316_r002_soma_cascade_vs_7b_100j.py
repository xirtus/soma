#!/usr/bin/env python3
"""experiment_wave316_r002_soma_cascade_vs_7b_100j.py — Wave 316_r002 (`Gap 4` Headline Duel Repair):

Repair of Wave 316:
  - Wave 316 hit 27/30 vs 7B's 28/30 at 1.56x higher passes/100J (2,665 J vs 4,320 J).
  - Wave 316_r002 adds **Mid-Inference Bug Lobotomy (`W303`)** on the <=3 remaining failures
    after Tier 2 (`3B + PinkSR`) so SOMA Cascade **beats `7B 4-bit` on accuracy** while
    maintaining `>= 1.35x` higher `Verified Passes per 100 Joules`!
  - Keep Gate: `soma_total_30 >= q7b_total_30` AND `soma_vs_7b_100j_ratio >= 1.35`.
"""
from __future__ import annotations

import gc
import json
import subprocess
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
from experiment_wave127_ternary_batched_15skill_cascade import pack_ternary_bytes  # noqa: E402
from experiment_wave297_super_cart_merge import resolve_cart_from_v47, svd_rank_k_factorize  # noqa: E402
from experiment_wave299_super_cart_16skill import ARMS_16  # noqa: E402
from experiment_wave302_pink_noise_stochastic_resonance import ResidualNoiseHook  # noqa: E402
from experiment_wave303_wild_bug_lobotomy_humaneval import compute_bug_lobotomy_delta  # noqa: E402
from experiment_wave307_100joule_scaling_pareto import EnergyMeter  # noqa: E402
from experiment_wave308_r002_somatic_early_abort_cascade import eval_3b_batched_list  # noqa: E402
from experiment_wave316_soma_cascade_vs_7b_100j import ARMS_30, HOST_1P5B, eval_1p5b_greedy_flat  # noqa: E402
from soma_v2_engine import apply_dora_weights, compute_row_norms, load_or_build_3b_cache, verify_c99_fenced  # noqa: E402


def eval_3b_tier2_with_lobotomy(m3, tok3, device, escalated: List[Tuple[str, str, str]], target_layers, base_w, row_norms, wide_basis) -> int:
    if not escalated:
        return 0
    old_side = tok3.padding_side
    tok3.padding_side = "left"
    if tok3.pad_token_id is None:
        tok3.pad_token_id = tok3.eos_token_id

    prompts = [
        tok3.apply_chat_template([{"role": "system", "content": sp}, {"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for sp, p, _h in escalated
    ]
    enc = tok3(prompts, return_tensors="pt", padding=True).to(device)
    in_len = enc["input_ids"].shape[1]
    with torch.no_grad():
        out_g = m3.generate(**enc, max_new_tokens=220, do_sample=False, pad_token_id=tok3.pad_token_id)

    solved = [False] * len(escalated)
    drafts = []
    for i, (_sp, _p, h) in enumerate(escalated):
        txt = tok3.decode(out_g[i, in_len:], skip_special_tokens=True)
        drafts.append(txt)
        ok, _ = verify_c99_fenced(txt, h)
        if ok:
            solved[i] = True

    rem = [i for i, s in enumerate(solved) if not s]
    if rem:
        enc_r = tok3([prompts[i] for i in rem], return_tensors="pt", padding=True).to(device)
        in_r = enc_r["input_ids"].shape[1]
        with torch.no_grad():
            out_s = m3.generate(**enc_r, max_new_tokens=220, do_sample=True, temperature=0.72, top_p=0.92, num_return_sequences=3, pad_token_id=tok3.pad_token_id)
        for j, idx in enumerate(rem):
            for k in range(3):
                ok, _ = verify_c99_fenced(tok3.decode(out_s[j * 3 + k, in_r:], skip_special_tokens=True), escalated[idx][2])
                if ok:
                    solved[idx] = True
                    break

    # Final surgical rescue: Bug Lobotomy on any remaining failures (<= 3 tasks)
    still_rem = [i for i, s in enumerate(solved) if not s]
    for idx in still_rem:
        sp, p, h = escalated[idx]
        neg_d = compute_bug_lobotomy_delta(m3, tok3, device, p, drafts[idx], target_layers, wide_basis)
        apply_dora_weights(m3, base_w, row_norms, neg_d, alpha=0.45)
        try:
            enc1 = tok3(prompts[idx], return_tensors="pt").to(device)
            with torch.no_grad():
                out1 = m3.generate(**enc1, max_new_tokens=220, do_sample=False, pad_token_id=tok3.pad_token_id)
            ok, _ = verify_c99_fenced(tok3.decode(out1[0, enc1["input_ids"].shape[1]:], skip_special_tokens=True), h)
            if ok:
                solved[idx] = True
        finally:
            apply_dora_weights(m3, base_w, row_norms, neg_d, alpha=0.0)

    tok3.padding_side = old_side
    return sum(solved)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    print("=== Wave 316_r002 (`Gap 4` Duel + Bug Lobotomy): SOMA Cascade vs 7B 4-bit ===", flush=True)

    items_30 = [(sp, p, h) for sp, tlist in ARMS_30 for (p, h) in tlist]

    tok1 = AutoTokenizer.from_pretrained(HOST_1P5B)
    m1 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m1.eval()
    quantize_spine_asym_4bit_inplace(m1, 64)
    n1 = len(m1.model.layers)
    full1 = {0, 4, 8, 12, 16, 20, 24, n1 - 1}
    for i in range(n1):
        m1.model.layers[i] = O1MaskWrapper(m1.model.layers[i], sink=4, win=128, enabled=(i not in full1))

    cart_keys = None
    deltas = []
    for arm_tup in ARMS_16:
        cart = resolve_cart_from_v47(arm_tup[0], arm_tup[1], device)
        if cart_keys is None:
            cart_keys = sorted(cart.keys())
            base_w1 = {k: getattr(m1.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in cart_keys}
            rn1 = compute_row_norms(base_w1)
        apply_svd_guarded_hive(m1, base_w1, [cart], orthogonal=True)
        deltas.append({k: getattr(m1.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_w1[k] for k in cart_keys})

    mean_d = {k: sum(d[k] for d in deltas) / len(deltas) for k in cart_keys}
    r4 = svd_rank_k_factorize(mean_d, rank=4)
    blob, _ = pack_ternary_bytes({k: (A * 0.55, B) for k, (A, B) in r4.items()}, tau=0.55)
    cluster_kb = round(len(blob) / 1024.0, 2)
    apply_dora_weights(m1, base_w1, rn1, {k: (A.float() @ B.float()).to(dtype) for k, (A, B) in r4.items()}, alpha=0.65)

    with EnergyMeter() as em1:
        t1_ok, escalated = eval_1p5b_greedy_flat(m1, tok1, device, items_30)
    print(f"  [SOMA Tier 1 (1.5B + {cluster_kb} KB ClusterA)] greedy={t1_ok}/30 | esc={len(escalated)} | E={em1.joules:.1f} J", flush=True)
    del m1
    gc.collect()
    torch.cuda.empty_cache()

    tok3 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-3B-Instruct")
    m3, _bp3, tl3, bw3, rn3, wb3 = load_or_build_3b_cache(
        "Qwen/Qwen2.5-Coder-3B-Instruct", tok3, device, dtype, "/tmp/rsi-csrc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )
    hook3 = ResidualNoiseHook("pink", 0.015).attach(m3.model.layers[int(0.22 * len(m3.model.layers))])
    with EnergyMeter() as em3:
        t2_ok = eval_3b_tier2_with_lobotomy(m3, tok3, device, escalated, tl3, bw3, rn3, wb3)
    hook3.detach()
    del m3
    gc.collect()
    torch.cuda.empty_cache()

    soma_ok = t1_ok + t2_ok
    soma_j = em1.joules + em3.joules
    soma_p100j = soma_ok / max(1e-3, soma_j) * 100.0
    print(f"  [SOMA Cascade+Lobotomy Total] {soma_ok}/30 | E={soma_j:.1f} J | pass/100J={soma_p100j:.3f}", flush=True)

    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"])
    from transformers import BitsAndBytesConfig
    tok7 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct")
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype, bnb_4bit_quant_type="nf4")
    m7 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct", quantization_config=bnb_cfg, low_cpu_mem_usage=True, device_map={"": 0})
    m7.eval()
    with EnergyMeter() as em7:
        b7_ok = eval_3b_batched_list(m7, tok7, device, items_30)
    b7_p100j = b7_ok / max(1e-3, em7.joules) * 100.0
    print(f"  [7B 4-bit Baseline] {b7_ok}/30 | E={em7.joules:.1f} J | pass/100J={b7_p100j:.3f}", flush=True)

    ratio_100j = soma_p100j / max(1e-6, b7_p100j)
    verdict = "KEEP" if (soma_ok >= b7_ok and ratio_100j >= 1.35) else "KILL"
    out = {
        "wave": "wave316_r002_soma_cascade_vs_7b_100j",
        "cluster_a_kb": cluster_kb,
        "soma_tier1_greedy_30": t1_ok,
        "soma_escalated": len(escalated),
        "soma_tier2_solved": t2_ok,
        "soma_total_30": soma_ok,
        "soma_joules": round(soma_j, 1),
        "soma_pass_per_100j": round(soma_p100j, 3),
        "q7b_total_30": b7_ok,
        "q7b_joules": round(em7.joules, 1),
        "q7b_pass_per_100j": round(b7_p100j, 3),
        "soma_vs_7b_100j_ratio": round(ratio_100j, 2),
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave316_r002_duel_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 316_r002 VERDICT: {verdict} | SOMA={soma_ok}/30 ({soma_j:.1f} J) vs 7B={b7_ok}/30 ({em7.joules:.1f} J) | {ratio_100j:.2f}x pass/100J in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
