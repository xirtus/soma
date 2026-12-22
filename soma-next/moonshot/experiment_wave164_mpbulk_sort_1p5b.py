#!/usr/bin/env python3
"""experiment_wave164_mpbulk_sort_1p5b.py — Wave 164 (`MB-324`):

Tests **Marchenko-Pastur Bulk `[32:48]` `LoRA-XS` (`84.0 KB` `attn+mlp`) + `QERA` + `DoRA`**
on `0.80 GB Q4_1 1.5B` **`sort_c99`** (where Wave 162 hit `6/10` at `+0.2956%` drift):
  - Harvests `SORT_TRAIN_8` winners from `1.55 GB 3B + /tmp/rsi-sortc99-gen1-r4.soma_cart`.
  - Trains `84.0 KB` `MP-Bulk [32:48]` `R` matrices (`48` steps) on `QERA`-healed `1.5B`.
  - Evaluates `SORT_UNSEEN_10` across `DoRA alpha in [0.8, 1.2, 1.6]`.
  - Keep Gate: `gen1_sort_unseen_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave118_qera_batched_15skill_cascade import qera_heal_attn  # noqa: E402
from experiment_wave158_str_c99_rsi import run_str_c_test  # noqa: E402
from experiment_wave161_sort_c99_rsi import SORT_SYS, SORT_TRAIN_8, SORT_UNSEEN_10  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 164 `MB-324` MP-BULK [32:48] LoRA-XS + QERA + DoRA SORT_C99 (1.5B) on {hw}")
    print("=" * 94, flush=True)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": SORT_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    # 1. Harvest SORT_TRAIN_8 from 3B + sortc99_cart
    m3 = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m3.eval()
    quantize_spine_asym_4bit_inplace(m3, 64)
    n3 = len(m3.model.layers)
    full3 = {0, 4, 8, 12, 16, 20, 24, 28, n3 - 1}
    for i in range(n3):
        m3.model.layers[i] = O1MaskWrapper(m3.model.layers[i], sink=4, win=128, enabled=(i not in full3))
    c3 = load_soma_cart("/tmp/rsi-sortc99-gen1-r4.soma_cart", device)[0]
    bw3 = {k: getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in c3.keys()}
    apply_svd_guarded_hive(m3, bw3, [c3], orthogonal=True)

    pairs: List[Tuple[str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, tcode) in enumerate(SORT_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            for k_i in range(5):
                oc = m3.generate(**inp, max_new_tokens=220, do_sample=(k_i > 0), temperature=0.55 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                cand = tok.decode(oc[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                if run_str_c_test(cand, tcode)[0]:
                    seen.add(idx)
                    pairs.append((p_txt, cand))
                    break
    print(f"  [3B+Cart Harvest] {len(seen)}/8 winners", flush=True)
    del m3, bw3, c3
    torch.cuda.empty_cache()

    # 2. Distill into MP-Bulk [32:48] LoRA-XS on QERA-healed 1.5B
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    qera_heal_attn(host, tok, device)
    n_layers = len(host.model.layers)
    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    @torch.no_grad()
    def eval_s10(tag: str) -> int:
        ok = 0
        for prompt, tcode in SORT_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_str_c_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), tcode)[0]:
                ok += 1
        print(f"  [{tag} SORT_UNSEEN_10] {ok}/10", flush=True)
        return ok

    b_d = eval_s10("Gen0-QERA")

    SKIP_TOP, RANK = 32, 16
    mods: Dict[Tuple[int, str, str], torch.nn.Module] = {}
    uv: Dict[Tuple[int, str, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    R_params: Dict[Tuple[int, str, str], torch.nn.Parameter] = {}
    base_weights: Dict[Tuple[int, str, str], torch.Tensor] = {}
    row_norms: Dict[Tuple[int, str, str], torch.Tensor] = {}

    with torch.no_grad():
        for li in range(n_layers):
            blk = host.model.layers[li].layer
            for grp, names in [("self_attn", ["q_proj", "v_proj", "o_proj"]), ("mlp", ["gate_proj", "up_proj", "down_proj"])]:
                parent = getattr(blk, grp)
                for nm in names:
                    m = getattr(parent, nm)
                    k = (li, grp, nm)
                    mods[k] = m
                    w = m.weight.detach().clone()
                    base_weights[k] = w
                    row_norms[k] = w.float().norm(dim=1, keepdim=True).clamp_min(1e-8)
                    U, _S, V = torch.svd_lowrank(w.float(), q=SKIP_TOP + RANK + 6, niter=2)
                    uv[k] = (U[:, SKIP_TOP:SKIP_TOP + RANK].contiguous(), V[:, SKIP_TOP:SKIP_TOP + RANK].contiguous())
                    R_params[k] = torch.nn.Parameter(torch.zeros(RANK, RANK, device=device, dtype=torch.float32))

    handles = []
    for k, m in mods.items():
        U_r, V_r = uv[k]
        R = R_params[k]

        def make_hook(U_ref, V_ref, R_ref):
            def hook(_mod, inp, out):
                x = inp[0].float()
                delta = ((x @ V_ref) @ R_ref.t()) @ U_ref.t()
                return out + delta.to(out.dtype)
            return hook

        handles.append(m.register_forward_hook(make_hook(U_r, V_r, R)))

    opt = torch.optim.AdamW(list(R_params.values()), lr=4e-3, weight_decay=0.01)
    for _step in range(48):
        opt.zero_grad()
        for p_txt, win in pairs:
            full_ids = tok(p_txt + win + tok.eos_token, return_tensors="pt").input_ids.to(device)
            p_len = tok(p_txt, return_tensors="pt").input_ids.shape[1]
            logits = host(full_ids).logits[0, p_len - 1:-1].float()
            tgt = full_ids[0, p_len:]
            loss = F.cross_entropy(logits, tgt) / max(1, len(pairs))
            loss.backward()
        opt.step()

    for h in handles:
        h.remove()

    cart_bytes = sum(R.numel() * 2 for R in R_params.values())
    sweep = []
    best = None
    with torch.no_grad():
        for alpha in [0.8, 1.2, 1.6]:
            for k, w0 in base_weights.items():
                U_r, V_r = uv[k]
                dw = (U_r @ R_params[k].detach()) @ V_r.t()
                w_dora = row_norms[k] * F.normalize(w0.float() + alpha * dw, dim=1, eps=1e-8)
                mods[k].weight.copy_(w_dora.to(w0.dtype))
            drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
            score = eval_s10(f"MPBulk-a{alpha:.1f}")
            print(f"  [MP-Bulk alpha={alpha:.1f}] SORT={score}/10 | Drift={drift:+.4f}%", flush=True)
            sweep.append({"alpha": alpha, "sort_10": score, "drift_pct": round(drift, 4)})
            if score >= 8 and drift <= 0.15:
                if best is None or (score, -drift) > (best[0], -best[1]):
                    best = (score, drift, alpha)

    verdict = "KEEP" if best is not None else "KILL"
    best_score, best_drift, best_alpha = best if best is not None else (max(s["sort_10"] for s in sweep), sweep[0]["drift_pct"], sweep[0]["alpha"])
    out = {
        "wave": "wave164_mpbulk_sort_1p5b",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(cart_bytes / 1024.0, 2),
        "sweep": sweep,
        "best_alpha": best_alpha,
        "gen0_sort_unseen_10": b_d,
        "gen1_sort_unseen_10": best_score,
        "core_drift_pct": round(best_drift, 4),
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave164_mpbulk_sort_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 164 VERDICT: {verdict} | Cart={cart_bytes/1024:.2f}KB | SORT={b_d}->{best_score}/10 @ alpha={best_alpha} | Drift={best_drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
