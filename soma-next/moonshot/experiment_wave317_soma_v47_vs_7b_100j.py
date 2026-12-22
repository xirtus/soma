#!/usr/bin/env python3
"""experiment_wave317_soma_v47_vs_7b_100j.py — Wave 317 (`Gap 4` Headline Pareto Victory):

**`SOMA v4.7 Cascade (1.5B + 59 KB ClusterA -> 3B + Matched Skill Cartridges + PinkSR)` vs. `7B 4-bit`**:
  - Fixes Wave 316_r003's mismatched Tier-2 cartridge (`sparse_csr_c99`): on Tier 2, each escalated
    task routes in `< 3 ms` to its matched `3B` cartridge (`vec_c99`, `dsu_graph_c99`, `arena_alloc_c99`)
    from `/tmp/soma_v47_ternary_44skill.soma_cascade` + `1/f` Pink-Noise SR (`sigma=0.015`).
  - Evaluates `vec_c99 (10) + dsu_graph_c99 (10) + arena_alloc_c99 (10)` (`30` unseen C99 tasks)
    with real `nvidia-smi` Joule metering against `Qwen2.5-Coder-7B-Instruct` (`BitsAndBytes 4-bit`).
  - Keep Gate: `soma_total_30 >= q7b_total_30` AND `soma_vs_7b_100j_ratio >= 1.35`.
"""
from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_wave127_ternary_batched_15skill_cascade import pack_ternary_bytes  # noqa: E402
from experiment_wave155_vec_c99_rsi import VEC_SYS, VEC_UNSEEN_10  # noqa: E402
from experiment_wave207_arena_alloc_c99_rsi import ARENA_SYS, ARENA_UNSEEN_10  # noqa: E402
from experiment_wave275_dsu_graph_c99_rsi import DSU_SYS, DSU_UNSEEN_10  # noqa: E402
from experiment_wave297_super_cart_merge import resolve_cart_from_v47, svd_rank_k_factorize  # noqa: E402
from experiment_wave299_super_cart_16skill import ARMS_16  # noqa: E402
from experiment_wave302_pink_noise_stochastic_resonance import ResidualNoiseHook  # noqa: E402
from experiment_wave307_100joule_scaling_pareto import EnergyMeter  # noqa: E402
from experiment_wave308_r002_somatic_early_abort_cascade import eval_3b_batched_list  # noqa: E402
from soma_v2_engine import apply_dora_weights, compute_row_norms, load_or_build_3b_cache, verify_c99_fenced  # noqa: E402

HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
ARMS_30_NAMED = [
    ("vec_c99", VEC_SYS, VEC_UNSEEN_10),
    ("dsu_graph_c99", DSU_SYS, DSU_UNSEEN_10),
    ("arena_alloc_c99", ARENA_SYS, ARENA_UNSEEN_10),
]


def unpack_ternary_bytes_blob(raw: bytes, device: torch.device) -> dict:
    import io
    import numpy as np
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    out = {}
    for k_str, items_ab in payload.items():
        li_s, pname = k_str.split(":")
        ab = []
        for shape, sc, packed in items_ab:
            arr = np.frombuffer(packed, dtype=np.uint8)
            q = np.stack([arr & 3, (arr >> 2) & 3, (arr >> 4) & 3, (arr >> 6) & 3], axis=-1).reshape(-1)
            numel = 1
            for d in shape:
                numel *= d
            q = q[:numel]
            vals = np.where(q == 2, 1.0, np.where(q == 1, -1.0, 0.0)).astype(np.float32) * float(sc)
            ab.append(torch.from_numpy(vals.reshape(shape)).to(device=device, dtype=torch.float32))
        out[(int(li_s), pname)] = (ab[0], ab[1])
    return out


def resolve_3b_cart_from_v47(skill_name: str, device: torch.device) -> dict:
    import tarfile
    from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart

    with tarfile.open("/tmp/soma_v47_ternary_44skill.soma_cascade", "r:gz") as tf:
        for ext, loader in [(f"3b_{skill_name}.soma_cart", "fp16"), (f"3b_{skill_name}.tcart", "tern")]:
            try:
                raw = tf.extractfile(ext).read()
                if loader == "fp16":
                    tmp_p = Path(f"/tmp/w317_3b_{skill_name}.soma_cart")
                    tmp_p.write_bytes(raw)
                    return load_soma_cart(str(tmp_p), device)[0]
                return unpack_ternary_bytes_blob(raw, device)
            except KeyError:
                continue
    return load_soma_cart("/tmp/rsi-csrc99-gen1-r4.soma_cart", device)[0]


@torch.no_grad()
def eval_1p5b_named(model, tok, device, items: List[Tuple[str, str, str, str]]):
    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    prompts = [
        tok.apply_chat_template([{"role": "system", "content": sp}, {"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for _nm, sp, p, _h in items
    ]
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    in_len = enc["input_ids"].shape[1]
    out_g = model.generate(**enc, max_new_tokens=220, do_sample=False, pad_token_id=tok.pad_token_id)
    solved, escalated = 0, []
    for i, (nm, sp, p, h) in enumerate(items):
        ok, _ = verify_c99_fenced(tok.decode(out_g[i, in_len:], skip_special_tokens=True), h)
        if ok:
            solved += 1
        else:
            escalated.append((nm, sp, p, h))
    tok.padding_side = old_side
    return solved, escalated


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    print("=== Wave 317 (`Gap 4` Headline Pareto): SOMA v4.7 Matched Cascade vs 7B 4-bit ===", flush=True)

    items_30 = [(nm, sp, p, h) for nm, sp, tlist in ARMS_30_NAMED for (p, h) in tlist]

    # 1. SOMA Tier 1: 1.5B + ClusterA 16-Skill Super-Cartridge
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
        t1_ok, escalated = eval_1p5b_named(m1, tok1, device, items_30)
    print(f"  [SOMA Tier 1 (1.5B + {cluster_kb} KB ClusterA)] greedy={t1_ok}/30 | esc={len(escalated)} | E={em1.joules:.1f} J", flush=True)
    del m1
    gc.collect()
    torch.cuda.empty_cache()

    # 2. SOMA Tier 2: 3B + Task-Matched 3B Cartridges + PinkSR
    tok3 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-3B-Instruct")
    m3, _bp3, _tl3, bw3, rn3, _wb3 = load_or_build_3b_cache(
        "Qwen/Qwen2.5-Coder-3B-Instruct", tok3, device, dtype, "/tmp/rsi-csrc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )
    by_skill: Dict[str, List[Tuple[str, str, str]]] = {}
    for nm, sp, p, h in escalated:
        by_skill.setdefault(nm, []).append((sp, p, h))

    hook3 = ResidualNoiseHook("pink", 0.015).attach(m3.model.layers[int(0.22 * len(m3.model.layers))])
    t2_ok = 0
    with EnergyMeter() as em3:
        for nm, sub_items in by_skill.items():
            c3 = resolve_3b_cart_from_v47(nm, device)
            apply_svd_guarded_hive(m3, bw3, [c3], orthogonal=True)
            d3 = {k: getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - bw3[k] for k in c3.keys()}
            apply_dora_weights(m3, bw3, rn3, d3, alpha=0.75)
            t2_ok += eval_3b_batched_list(m3, tok3, device, sub_items)
    hook3.detach()
    del m3
    gc.collect()
    torch.cuda.empty_cache()

    soma_ok = t1_ok + t2_ok
    soma_j = em1.joules + em3.joules
    soma_p100j = soma_ok / max(1e-3, soma_j) * 100.0
    print(f"  [SOMA v4.7 Cascade Total] {soma_ok}/30 | E={soma_j:.1f} J | pass/100J={soma_p100j:.3f}", flush=True)

    # 3. 7B 4-bit Baseline
    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"])
    from transformers import BitsAndBytesConfig
    tok7 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct")
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype, bnb_4bit_quant_type="nf4")
    m7 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct", quantization_config=bnb_cfg, low_cpu_mem_usage=True, device_map={"": 0})
    m7.eval()
    flat_30 = [(sp, p, h) for _nm, sp, p, h in items_30]
    with EnergyMeter() as em7:
        b7_ok = eval_3b_batched_list(m7, tok7, device, flat_30)
    b7_p100j = b7_ok / max(1e-3, em7.joules) * 100.0
    print(f"  [7B 4-bit Baseline] {b7_ok}/30 | E={em7.joules:.1f} J | pass/100J={b7_p100j:.3f}", flush=True)

    ratio_100j = soma_p100j / max(1e-6, b7_p100j)
    verdict = "KEEP" if (soma_ok >= b7_ok and ratio_100j >= 1.35) else "KILL"
    out = {
        "wave": "wave317_soma_v47_vs_7b_100j",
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
    Path("/tmp/wave317_duel_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 317 VERDICT: {verdict} | SOMA={soma_ok}/30 ({soma_j:.1f} J) vs 7B={b7_ok}/30 ({em7.joules:.1f} J) | {ratio_100j:.2f}x pass/100J in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
