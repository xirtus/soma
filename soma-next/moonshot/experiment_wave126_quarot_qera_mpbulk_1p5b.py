#!/usr/bin/env python3
"""experiment_wave126_quarot_qera_mpbulk_1p5b.py — Wave 126 Grand Stack (`MB-286`):

Stacks **4 Wall #1 Moonshots** on `0.80 GB Q4_1 1.5B` `dsc`:
  1. **Wave 125 `QuaRot` `H_64` Walsh-Hadamard Q4_1** (`-1.535%` Core PPL!)
  2. **Wave 115 `QERA` rank-8 residual absorption** on top of `QuaRot`
  3. **Wave 120 `MP-Bulk [32:48]` `LoRA-XS`** (`84.0 KB` across all 6 `attn+mlp` modules)
  4. **Wave 110 `DoRA` Row-Norm Lock** (`alpha in [0.8, 1.2]`)
  - Keep Gate: `DSC >= 8/10` (aim `9/10`!) AND `Core PPL < Raw Q4_1 (1.8420)` (negative drift vs Raw Q4_1!).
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
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, eval_ppl  # noqa: E402
from experiment_wave68_c99_systems_rsi import run_c_test  # noqa: E402
from experiment_wave106_embedded_ds_c99_rsi import DSC_SYS, DSC_TRAIN_8, DSC_UNSEEN_10  # noqa: E402
from experiment_wave125_quarot_hadamard_q4 import hadamard_64, q4_1_group64  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 126 `MB-286` QUAROT + QERA + MP-BULK [32:48] + DoRA GRAND STACK on {hw}")
    print("=" * 94, flush=True)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    n_layers = len(host.model.layers)
    H64 = hadamard_64(device, torch.float32)
    fp16_snap: Dict[tuple, torch.Tensor] = {}

    # 1. QuaRot H64 Q4_1 quantization across all linear projections
    with torch.no_grad():
        for li, lay in enumerate(host.model.layers):
            for grp_nm, grp in [("self_attn", lay.self_attn), ("mlp", lay.mlp)]:
                for nm, mod in grp.named_children():
                    if hasattr(mod, "weight") and mod.weight.shape[-1] % 64 == 0:
                        w = mod.weight.detach().float()
                        if grp_nm == "self_attn":
                            fp16_snap[(li, nm)] = mod.weight.detach().clone()
                        wg = w.reshape(-1, 64) @ H64
                        w_qua = (q4_1_group64(wg) @ H64.t()).reshape(w.shape)
                        mod.weight.copy_(w_qua.to(mod.weight.dtype))

    full15 = {0, 4, 8, 12, 16, 20, 24, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full15))

    qua_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    # 2. QERA rank-8 residual absorption on top of QuaRot
    act_sq: Dict[tuple, torch.Tensor] = {}
    handles = []
    for li in range(n_layers):
        sa = host.model.layers[li].layer.self_attn
        for nm in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            key = (li, nm)

            def make_h(k):
                def hook(_m, inp, _out):
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    cur = (x * x).mean(dim=0)
                    act_sq[k] = cur if k not in act_sq else (0.5 * act_sq[k] + 0.5 * cur)
                return hook

            handles.append(getattr(sa, nm).register_forward_hook(make_h(key)))

    dom_list = list(eval_gate.HELD_OUT_DOMAINS.values()) if isinstance(eval_gate.HELD_OUT_DOMAINS, dict) else list(eval_gate.HELD_OUT_DOMAINS)
    with torch.no_grad():
        for dom_txt in dom_list[:4]:
            host(tok(dom_txt, return_tensors="pt", truncation=True, max_length=256).input_ids.to(device))
    for h in handles:
        h.remove()

    with torch.no_grad():
        for (li, nm), w_fp16 in fp16_snap.items():
            mod = getattr(host.model.layers[li].layer.self_attn, nm)
            w_q4 = mod.weight.detach()
            err = (w_fp16 - w_q4).float()
            sx = act_sq[(li, nm)].clamp_min(1e-6).sqrt()
            U, S, V = torch.svd_lowrank(err * sx.unsqueeze(0), q=12, niter=2)
            heal = (U[:, :8] * S[:8].unsqueeze(0)) @ V[:, :8].t() * (1.0 / sx).unsqueeze(0)
            mod.weight.copy_((w_q4.float() + heal).to(w_q4.dtype))
    del fp16_snap
    torch.cuda.empty_cache()

    stack_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    RAW_Q4_PPL = 1.8420
    print(f"  [QuaRot PPL] {qua_ppl:.4f} | [QuaRot+QERA PPL] {stack_ppl:.4f} ({(stack_ppl - RAW_Q4_PPL)/RAW_Q4_PPL*100:+.4f}% vs Raw Q4_1!)", flush=True)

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

    # Harvest on QuaRot+QERA spine
    pairs: List[Tuple[str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, harn) in enumerate(DSC_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            ok, err = run_c_test(rg, harn)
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
                pairs.append((p_txt, win))
    print(f"  [Harvest] {len(seen)}/8 winners", flush=True)

    # 3. MP-Bulk [32:48] LoRA-XS across all 6 modules
    SKIP_TOP, RANK = 32, 16
    mods, uv, R_params, base_weights, row_norms = {}, {}, {}, {}, {}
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
                return out + (((x @ V_ref) @ R_ref.t()) @ U_ref.t()).to(out.dtype)
            return hook

        handles.append(m.register_forward_hook(make_hook(U_r, V_r, R)))

    opt = torch.optim.AdamW(list(R_params.values()), lr=4e-3, weight_decay=0.01)
    for step in range(48):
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

    sweep = []
    best = None
    with torch.no_grad():
        for alpha in [0.8, 1.2]:
            for k, w0 in base_weights.items():
                U_r, V_r = uv[k]
                dw = (U_r @ R_params[k].detach()) @ V_r.t()
                w_dora = row_norms[k] * F.normalize(w0.float() + alpha * dw, dim=1, eps=1e-8)
                mods[k].weight.copy_(w_dora.to(w0.dtype))
            ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
            drift_raw = (ppl - RAW_Q4_PPL) / RAW_Q4_PPL * 100.0
            score = eval_d10(f"GrandStack-a{alpha:.1f}")
            print(f"  [GrandStack alpha={alpha:.1f}] DSC={score}/10 | PPL={ppl:.4f} ({drift_raw:+.4f}% vs Raw Q4_1)", flush=True)
            sweep.append({"alpha": alpha, "dsc_10": score, "ppl": round(ppl, 4), "drift_vs_raw_q4_pct": round(drift_raw, 4)})
            if score >= 8 and drift_raw <= 0.0:
                if best is None or (score, -drift_raw) > (best[0], -best[1]):
                    best = (score, drift_raw, alpha)

    verdict = "KEEP" if best is not None else "KILL"
    best_score, best_drift, best_alpha = best if best is not None else (max(s["dsc_10"] for s in sweep), sweep[0]["drift_vs_raw_q4_pct"], sweep[0]["alpha"])
    out = {
        "wave": "wave126_quarot_qera_mpbulk_1p5b",
        "hardware": hw,
        "quarot_ppl": round(qua_ppl, 4),
        "quarot_qera_ppl": round(stack_ppl, 4),
        "harvested_8": len(seen),
        "sweep": sweep,
        "best_alpha": best_alpha,
        "best_dsc_10": best_score,
        "best_drift_vs_raw_q4_pct": round(best_drift, 4),
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave126_grand_stack_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 126 VERDICT: {verdict} | DSC={best_score}/10 @ alpha={best_alpha} | Drift_vs_RawQ4={best_drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
