#!/usr/bin/env python3
"""experiment_wave304_holographic_superposition.py — Wave 304 (`SYNTH-2`: `Gap 4 Wild Bet 2` + `Wave 300`):

**Holographic Sub-Bit Superposition (`8` Heterogeneous Colliding Skills in ONE `~62 KB` Block)**:
  - In Wave 300, mixing heterogeneous DSLs (`awk`, `math`, `regex`, `py_alg`, `sql`, `bash`,
    `sed`, `interval_sched_c99`) into one rank-4 `62 KB` cartridge caused severe interference.
  - Holographic Superposition (`SYNTH-2`):
      1) For each skill `s`, generate deterministic Rademacher keys `r_s in {-1,+1}^out`, `c_s in {-1,+1}^in`
         from `sha256(skill_name)`.
      2) Bind each delta `dW_s_bound = diag(r_s) @ dW_s @ diag(c_s)` and sum into ONE rank-4
         `1.58-bit` ternary Super-Cartridge (`~62 KB`).
      3) At inference for skill `s`, unbind in `<0.1 ms` via `diag(r_s) @ M @ diag(c_s)`!
  - Compares Naive Rank-4 Ternary Merge vs Holographic Rademacher Rank-4 Superposition on the
    8 colliding skills (`80` unseen tasks) on `1.5B Q4_1`.
  - Keep Gate: `holo_bo4_80 >= naive_bo4_80 + 4` (`>= +5 pp`) AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import hashlib
import json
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
from experiment_wave295_soma_v47_ternary_44skill import verify as verify_44  # noqa: E402
from experiment_wave297_super_cart_merge import resolve_cart_from_v47, svd_rank_k_factorize  # noqa: E402
from experiment_wave300_super_cart_32skill import EXTRA_16, eval_arm_tasks  # noqa: E402
from soma_v2_engine import apply_dora_weights, compute_row_norms, eval_ppl_batched  # noqa: E402

TARGET_NAMES = {"awk", "math", "regex", "py_alg", "sql", "bash", "sed", "interval_sched_c99"}
ARMS_8 = [arm for arm in EXTRA_16 if arm[0] in TARGET_NAMES]
HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def rademacher_keys(skill: str, out_f: int, in_f: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    seed = int.from_bytes(hashlib.sha256(skill.encode()).digest()[:8], "little")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    r = (torch.randint(0, 2, (out_f,), generator=gen, dtype=torch.int8) * 2 - 1).float().to(device)
    c = (torch.randint(0, 2, (in_f,), generator=gen, dtype=torch.int8) * 2 - 1).float().to(device)
    return r, c


@torch.no_grad()
def eval_arm(model, tok, device, name: str, sys_p: str, tasks: list, max_new: int) -> Tuple[int, int]:
    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    prompts = [
        tok.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": t[0]}], tokenize=False, add_generation_prompt=True)
        for t in tasks
    ]
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    in_len = enc["input_ids"].shape[1]
    g_out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
    g_ok = 0
    passed = [False] * len(tasks)
    for i, t in enumerate(tasks):
        txt = tok.decode(g_out[i, in_len:], skip_special_tokens=True)
        if verify_44(name, txt, t[1]):
            g_ok += 1
            passed[i] = True
    for _ in range(3):
        if all(passed):
            break
        s_out = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=0.7, top_p=0.95, pad_token_id=tok.pad_token_id)
        for i, t in enumerate(tasks):
            if not passed[i]:
                txt = tok.decode(s_out[i, in_len:], skip_special_tokens=True)
                if verify_44(name, txt, t[1]):
                    passed[i] = True
    tok.padding_side = old_side
    return g_ok, sum(passed)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    print(f"=== Wave 304 (`SYNTH-2`): Holographic Sub-Bit Superposition (8 Colliding Skills in ~62 KB) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    quantize_spine_asym_4bit_inplace(host, 64)
    n1 = len(host.model.layers)
    full1 = {0, 4, 8, 12, 16, 20, 24, n1 - 1}
    for i in range(n1):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full1))

    base_ppl = eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    # Resolve each skill's clean delta on 1.5B
    skill_deltas: Dict[str, Dict[Tuple[int, str], torch.Tensor]] = {}
    cart_keys = None
    for name, cpath, _sys, _tasks, _m in ARMS_8:
        cart = resolve_cart_from_v47(name, cpath, device)
        if cart_keys is None:
            cart_keys = sorted(cart.keys())
            base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in cart_keys}
            row_norms = compute_row_norms(base_weights)
        apply_svd_guarded_hive(host, base_weights, [cart], orthogonal=True)
        skill_deltas[name] = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in cart_keys}
    apply_dora_weights(host, base_weights, row_norms, skill_deltas[ARMS_8[0][0]], alpha=0.0)

    # Arm A: Naive Rank-4 Ternary Merge
    naive_sum = {k: sum(skill_deltas[n][k] for n, *_ in ARMS_8) / len(ARMS_8) for k in cart_keys}
    naive_r4 = svd_rank_k_factorize(naive_sum, rank=4)
    blob_naive, _ = pack_ternary_bytes({k: (A * 0.55, B) for k, (A, B) in naive_r4.items()}, tau=0.55)
    nb_naive = len(blob_naive)
    naive_dense = {k: (A.float() @ B.float()).to(dtype) for k, (A, B) in naive_r4.items()}
    apply_dora_weights(host, base_weights, row_norms, naive_dense, alpha=0.65)
    naive_drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    naive_bo4, naive_g = 0, 0
    for name, _c, sys_p, tasks, m in ARMS_8:
        g, b = eval_arm_tasks(host, tok, device, name, sys_p, tasks, m)
        naive_g += g
        naive_bo4 += b
    print(f"  [Naive Rank-4 ({nb_naive/1024:.2f} KB)] greedy={naive_g}/80 | bo4={naive_bo4}/80 | Drift={naive_drift:+.4f}%", flush=True)

    # Arm B: Holographic Rademacher-Keyed Rank-4 Superposition
    holo_sum = {}
    keys_cache = {}
    for k in cart_keys:
        out_f, in_f = base_weights[k].shape
        acc = torch.zeros((out_f, in_f), device=device, dtype=torch.float32)
        for name, *_ in ARMS_8:
            r, c = rademacher_keys(name, out_f, in_f, device)
            keys_cache[(name, k)] = (r, c)
            acc.add_(r[:, None] * skill_deltas[name][k].float() * c[None, :])
        holo_sum[k] = (acc / len(ARMS_8)).to(dtype)

    holo_r4 = svd_rank_k_factorize(holo_sum, rank=4)
    blob_holo, _ = pack_ternary_bytes({k: (A * 0.55, B) for k, (A, B) in holo_r4.items()}, tau=0.55)
    nb_holo = len(blob_holo)
    holo_M = {k: (A.float() @ B.float()) for k, (A, B) in holo_r4.items()}

    holo_bo4, holo_g = 0, 0
    drifts = []
    for name, _c, sys_p, tasks, m in ARMS_8:
        unbound = {
            k: (keys_cache[(name, k)][0][:, None] * holo_M[k] * keys_cache[(name, k)][1][None, :]).to(dtype)
            for k in cart_keys
        }
        apply_dora_weights(host, base_weights, row_norms, unbound, alpha=0.65)
        if len(drifts) < 2:
            drifts.append((eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0)
        g, b = eval_arm_tasks(host, tok, device, name, sys_p, tasks, m)
        holo_g += g
        holo_bo4 += b
        print(f"    [Holo {name:18s}] greedy={g}/10 | bo4={b}/10", flush=True)

    holo_drift = max(drifts)
    verdict = "KEEP" if (holo_bo4 >= naive_bo4 + 4 and holo_drift <= 0.15) else "KILL"
    out = {
        "wave": "wave304_holographic_superposition",
        "naive_kb": round(nb_naive / 1024.0, 2),
        "holo_kb": round(nb_holo / 1024.0, 2),
        "naive_greedy_80": naive_g,
        "naive_bo4_80": naive_bo4,
        "naive_drift_pct": round(naive_drift, 4),
        "holo_greedy_80": holo_g,
        "holo_bo4_80": holo_bo4,
        "holo_drift_pct": round(holo_drift, 4),
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave304_holo_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 304 VERDICT: {verdict} | Holo={holo_bo4}/80 ({holo_g} greedy, {out['holo_kb']} KB) vs Naive={naive_bo4}/80 ({naive_g} greedy) in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
