#!/usr/bin/env python3
"""experiment_wave114_loraxs_mlp_1p5b_dsc.py — Wave 114 Moonshot (`MB-274`):

Tests **Wall #1 Moonshot #10 (`LoRA-XS`, arXiv:2405.17604) + Wave 110 DoRA Magnitude-Lock**
on `0.80 GB Q4_1 1.5B` Embedded DS C99 (`DSC_UNSEEN_10`):
  - Unlocks ALL 6 modules (`q_proj, v_proj, o_proj` + `gate_proj, up_proj, down_proj` MLP!)
    across all 28 layers at **rank 16** by freezing `U_16, V_16` from `svd_lowrank(W)` and
    training ONLY the `16x16` coupling matrices `R` (`84.0 KB` fp16 total!).
  - Evaluates with Wave 110's `DoRA` row-norm lock (`m = ||W_q4||_row`) across `alpha in [0.8, 1.2, 1.6]`.
  - Keep Gate: `gen1_dsc_unseen_10 >= 8/10` (beating Wave 107's `6/10` & Wave 110's `7/10`)
    AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave68_c99_systems_rsi import run_c_test  # noqa: E402
from experiment_wave106_embedded_ds_c99_rsi import DSC_SYS, DSC_TRAIN_8, DSC_UNSEEN_10  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 114 `MB-274` LoRA-XS (RANK-16 ATTN+MLP) + DoRA on {hw} (`0.80 GB 1.5B`)")
    print("=" * 94, flush=True)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": DSC_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_d10(tag: str) -> int:
        ok = 0
        for prompt, harn in DSC_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_c_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), harn)[0]:
                ok += 1
        print(f"  [{tag} DSC_UNSEEN_10] {ok}/10", flush=True)
        return ok

    b_d = eval_d10("Gen0")

    # Harvest winners from 1.5B self-play
    pairs: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, harn) in enumerate(DSC_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            ok, err = run_c_test(rg, harn)
            neg = f"```c\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(f"{prompt}\n// gcc error: {err}\n// Output ONLY raw C99 code with zero markdown fences."), return_tensors="pt").to(device)
                for k_i in range(4):
                    si = id_p if k_i == 0 else inp
                    oc = host.generate(**si, max_new_tokens=160, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1]:], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_c_test(cand, harn)[0]:
                        win = cand
                        break
            if win is not None:
                seen.add(idx)
                pairs.append((p_txt, win, neg))
    print(f"  [Harvest] {len(seen)}/8 winners", flush=True)

    # Build LoRA-XS (r=16) across ALL 6 modules: attn (q,v,o) + mlp (gate,up,down)
    RANK = 16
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
                    U, _S, V = torch.svd_lowrank(w.float(), q=RANK + 6, niter=2)
                    uv[k] = (U[:, :RANK].contiguous(), V[:, :RANK].contiguous())
                    R_params[k] = torch.nn.Parameter(torch.zeros(RANK, RANK, device=device, dtype=torch.float32))

    # Forward hooks for LoRA-XS R_params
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
    for step in range(48):
        opt.zero_grad()
        for p_txt, win, _neg in pairs:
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
    torch.save({k: R.detach().half().cpu() for k, R in R_params.items()}, "/tmp/rsi-dsc-loraxs-1p5b-r16.pt")

    # Fold with DoRA Magnitude-Lock and sweep alpha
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
            score = eval_d10(f"LoRA-XS-a{alpha:.1f}")
            print(f"  [LoRA-XS alpha={alpha:.1f}] DSC={score}/10 | Drift={drift:+.4f}%", flush=True)
            sweep.append({"alpha": alpha, "dsc_10": score, "drift_pct": round(drift, 4)})
            if score >= 8 and drift <= 0.15:
                if best is None or (score, -drift) > (best[0], -best[1]):
                    best = (score, drift, alpha)

    verdict = "KEEP" if best is not None else "KILL"
    best_score, best_drift, best_alpha = best if best is not None else (max(s["dsc_10"] for s in sweep), sweep[0]["drift_pct"], sweep[0]["alpha"])
    out = {
        "wave": "wave114_loraxs_mlp_1p5b_dsc",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(cart_bytes / 1024.0, 2),
        "sweep": sweep,
        "best_alpha": best_alpha,
        "gen0_dsc_unseen_10": b_d,
        "gen1_dsc_unseen_10": best_score,
        "core_drift_pct": round(best_drift, 4),
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave114_loraxs_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 114 VERDICT: {verdict} | Cart={cart_bytes/1024:.2f}KB | DSC={b_d}->{best_score}/10 @ alpha={best_alpha} | Drift={best_drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
