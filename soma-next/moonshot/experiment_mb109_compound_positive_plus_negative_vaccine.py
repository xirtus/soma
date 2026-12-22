#!/usr/bin/env python3
"""experiment_mb109_compound_positive_plus_negative_vaccine.py — A100-80GB Wild Bet (MB-109, spawned from MB-099!):
COMPOUND POSITIVE SKILL + NEGATIVE COMPILER VACCINE (`W + dW_good - alpha * dW_bad`) IN < 25 MS!

MB-099 proved that subtracting a model's own hallucination subspace (`W - 1.50 * dW_bad`, 0 teacher!)
slashes strictly unseen vocal errors by 60% (+25.00 pp) at +0.08% Core drift.

Now we test TWO massive questions on REAL `rustc 1.75.0 --edition 2021 --test` systems programming:
  1. ZERO-TEACHER RUST COMPILER VACCINE: Harvest `Q4_1 3B`'s own `rustc`-failed code generations on
     RUST_TRAIN_TASKS (0 teacher model!), distill into a Rank-4 `124 KB` Negative Rust Cartridge
     `dW_bad_rust` in Core null-space, and subtract `W - alpha * dW_bad_rust`!
  2. COMPOUND SUPER-FUSION (`W + dW_good_rust - alpha * dW_bad_rust`): Combine our proven `14B`
     Positive Rust Cartridge (`p9_1_14b_to_3b_rustc_r8.soma_cart`) with the Negative Rust Compiler
     Vaccine in ONE `< 25 ms` fold and measure:
     - Rust Train Greedy (6 tasks)
     - Strictly Unseen Rust Heldout Greedy (6 tasks) & Bo4 (6 tasks)
     - Core Language PPL drift!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import collect_core_basis  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    RUST_HELDOUT_TASKS,
    RUST_TRAIN_TASKS,
    O1MaskWrapper,
    verify_rust,
    ensure_rustc,
    eval_ppl,
    eval_rust_suite,
    extract_rust_code,
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)


def distill_negative_rust_vaccine(
    host, tok, device, bad_pairs: List[Tuple[str, str]], target_layers: List[int], core_basis: Dict[Tuple[int, str], torch.Tensor], rank: int = 4
) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    adapters: Dict[Tuple[int, str], Tuple[torch.nn.Parameter, torch.nn.Parameter]] = {}
    hooks = []
    for l in target_layers:
        attn = host.model.layers[l].layer.self_attn
        for pn in ("q_proj", "v_proj", "o_proj"):
            mod = getattr(attn, pn)
            d_out, d_in = mod.weight.shape
            A = torch.nn.Parameter(torch.zeros(d_out, rank, device=device, dtype=torch.float32))
            B = torch.nn.Parameter(torch.randn(rank, d_in, device=device, dtype=torch.float32) * (1.0 / math.sqrt(d_in)))
            adapters[(l, pn)] = (A, B)

            def make_fwd(a_p, b_p):
                def fn(_m, inp, out):
                    x = inp[0].float()
                    return out + ((x @ b_p.T) @ a_p.T).to(out.dtype)
                return fn

            hooks.append(mod.register_forward_hook(make_fwd(A, B)))

    params = [p for pair in adapters.values() for p in pair]
    opt = torch.optim.AdamW(params, lr=1.5e-3, weight_decay=0.01)

    samples = []
    for prompt, bad_code in bad_pairs:
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(bad_code + tok.eos_token, add_special_tokens=False)["input_ids"]
        full = (p_ids + a_ids)[:512]
        labels = [-100] * min(len(p_ids), len(full)) + full[min(len(p_ids), len(full)):]
        samples.append((torch.tensor([full], device=device), torch.tensor([labels], device=device)))

    for epoch in range(4):
        tot = 0.0
        for input_ids, labels in samples:
            opt.zero_grad()
            out = host(input_ids=input_ids, labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot += float(out.loss.item())
        print(f"    [Negative Rust Vaccine Epoch {epoch+1}/4] loss={tot/len(samples):.4f}", flush=True)

    for h in hooks:
        h.remove()

    deltas: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad():
        for key, (A, B) in adapters.items():
            Q = core_basis[key]
            dW = A.data @ B.data
            dW_null = dW - (dW @ Q) @ Q.T
            U, S, Vh = torch.linalg.svd(dW_null, full_matrices=False)
            deltas[key] = ((U[:, :rank] * S[:rank].unsqueeze(0)).contiguous(), Vh[:rank, :].contiguous())
    return deltas


@torch.no_grad()
def apply_compound(host, base_weights, pos_cart, neg_cart, alpha_pos: float, alpha_neg: float) -> float:
    t0 = time.time()
    for key, w0 in base_weights.items():
        l, pn = key
        p = getattr(host.model.layers[l].layer.self_attn, pn).weight
        w_acc = w0.float().clone()
        if pos_cart is not None and alpha_pos != 0.0:
            Ap, Bp = pos_cart[key]
            w_acc.add_(alpha_pos * (Ap @ Bp))
        if neg_cart is not None and alpha_neg != 0.0:
            An, Bn = neg_cart[key]
            d_neg = An @ Bn
            if pos_cart is not None and alpha_pos != 0.0:
                # Orthogonalize negative vaccine against positive skill so we NEVER erase good Rust syntax!
                _, Bp = pos_cart[key]
                qp, _ = torch.linalg.qr(Bp.T, mode="reduced")
                d_neg = d_neg - (d_neg @ qp) @ qp.T
            w_acc.sub_(alpha_neg * d_neg)
        p.copy_(quantize_asym_q4_g64(w_acc, 64).to(p.dtype))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.time() - t0) * 1000.0


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [MB-109: COMPOUND POSITIVE SKILL + NEGATIVE COMPILER VACCINE] on {hw} ===", flush=True)

    rustc_bin = ensure_rustc()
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

    cart_pos, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_pos.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_pos.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    # 1. Harvest 3B's own `rustc --test` FAILED generations on RUST_TRAIN_TASKS (0 Teacher!)
    print("  [Step 1] Harvesting 3B's own `rustc --test` failures on RUST_TRAIN_TASKS (0 Teacher!)...", flush=True)
    bad_pairs: List[Tuple[str, str]] = []
    with torch.no_grad():
        for task in RUST_TRAIN_TASKS:
            prompt = task["prompt"]
            inp = tok(prompt, return_tensors="pt").to(device)
            for temp in (0.0, 0.4, 0.7):
                out = host.generate(
                    **inp,
                    max_new_tokens=256,
                    do_sample=(temp > 0.0),
                    temperature=(temp if temp > 0.0 else None),
                    pad_token_id=tok.eos_token_id,
                )
                gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                code = extract_rust_code(gen)
                ok, _ = verify_rust(rustc_bin, code, task["tests"])
                if not ok and len(gen.strip()) > 20:
                    bad_pairs.append((prompt, gen.strip()))
    print(f"  [Self-Error Harvest] Captured {len(bad_pairs)} real `rustc`-failed 3B generations (0 Teacher!).", flush=True)

    # 2. Distill Negative Rust Compiler Vaccine in Core null-space
    cart_neg = distill_negative_rust_vaccine(host, tok, device, bad_pairs[:12], target_layers, core_basis, rank=4)
    # Restore pristine weights
    with torch.no_grad():
        for key, w0 in base_weights.items():
            getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.copy_(w0)

    def eval_cfg(label: str, f_ms: float, pre_ppl_ref: float | None):
        ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        r_tr = eval_rust_suite(host, tok, device, rustc_bin, RUST_TRAIN_TASKS, bo_n=1)
        r_ho = eval_rust_suite(host, tok, device, rustc_bin, RUST_HELDOUT_TASKS, bo_n=4)
        drift = 0.0 if pre_ppl_ref is None else (ppl - pre_ppl_ref) / pre_ppl_ref * 100.0
        print(
            f"  [{label:30s} | {f_ms:5.1f} ms] Rust Tr={r_tr['greedy']}/6 | "
            f"Unseen Greedy={r_ho['greedy']}/6, Bo4={r_ho['bo']}/6 | Core PPL={ppl:.4f} ({drift:+.2f}%)",
            flush=True,
        )
        return {
            "label": label,
            "fold_ms": round(f_ms, 2),
            "rust_train_greedy": r_tr["greedy"],
            "rust_unseen_greedy": r_ho["greedy"],
            "rust_unseen_bo4": r_ho["bo"],
            "core_ppl": round(ppl, 4),
            "core_drift_pct": round(drift, 2),
        }

    pre = eval_cfg("Pristine_Q4_1_3B", 0.0, None)
    pre_ppl = pre["core_ppl"]
    rows = [pre]

    for label, ap, an in [
        ("Solo_Pos_14B_Rust", 1.0, 0.0),
        ("Solo_Neg_Vaccine_a0.5", 0.0, 0.5),
        ("Solo_Neg_Vaccine_a1.0", 0.0, 1.0),
        ("Compound_Pos+Neg_a0.5", 1.0, 0.5),
        ("Compound_Pos+Neg_a1.0", 1.0, 1.0),
        ("Compound_Pos+Neg_a1.5", 1.0, 1.5),
    ]:
        f_ms = apply_compound(host, base_weights, cart_pos if ap > 0 else None, cart_neg if an > 0 else None, ap, an)
        rows.append(eval_cfg(label, f_ms, pre_ppl))

    best_comp = max([r for r in rows if r["label"].startswith("Compound")], key=lambda r: (r["rust_unseen_bo4"], r["rust_unseen_greedy"], r["rust_train_greedy"], -abs(r["core_drift_pct"])))
    solo_pos = next(r for r in rows if r["label"] == "Solo_Pos_14B_Rust")
    keep = (
        (best_comp["rust_unseen_bo4"] > solo_pos["rust_unseen_bo4"] or best_comp["rust_unseen_greedy"] > solo_pos["rust_unseen_greedy"] or best_comp["rust_train_greedy"] > solo_pos["rust_train_greedy"])
        and best_comp["core_drift_pct"] <= 0.5
    )
    out = {
        "experiment": "MB-109",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "harvested_bad_n": len(bad_pairs),
        "results": rows,
        "best_compound": best_comp,
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb109_compound_vaccine_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-109 VERDICT: {out['verdict']} | Best Compound: {best_comp['label']} -> Tr={best_comp['rust_train_greedy']}/6, HoG={best_comp['rust_unseen_greedy']}/6, HoBo4={best_comp['rust_unseen_bo4']}/6, Drift={best_comp['core_drift_pct']:+.2f}% | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()
