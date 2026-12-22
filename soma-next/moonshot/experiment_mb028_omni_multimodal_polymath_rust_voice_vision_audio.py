#!/usr/bin/env python3
"""experiment_mb028_omni_multimodal_polymath_rust_voice_vision_audio.py — A100-80GB GRAND UNIFICATION (MB-028):
THE UNIFIED SOMA OMNI-POLYMATH BRAIN (`3.00 GB` `Qwen2.5-Omni-3B` `Q4_1` THINKER-ONLY):
SIMULTANEOUSLY SEES (VISION) + HEARS (16kHz AUDIO) + DIAGNOSES VOCAL PHYSICS + FIXES REAL `rustc` BORROW-CHECKER BUGS!

1. Loads `Qwen2_5OmniThinkerForConditionalGeneration` (Talker stripped, 3.00 GB Q4_1).
2. Evaluates Pristine Omni-3B Q4_1 across ALL FOUR MODALITIES/DOMAINS:
   - Native Vision QA (4/4)
   - Native 16kHz Audio Perception (2/2)
   - Strictly Unseen Vocal Physics A/B (12 cases)
   - Strictly Unseen Real `rustc 1.75.0` Borrow-Checker Repairs (8 cases)
3. Harvests verified `14B` borrow-checker repairs + `Omni-3B` self-errors -> distills
   `omni-3b-rust-borrow-r4.soma_cart` (`124 KB`) + Zero-Teacher Negative Vaccine (`-1.50 * dW_bad_perp`)!
4. Folds BOTH `omni-3b-voice-physicist-r4.soma_cart` (`124 KB`) AND `omni-3b-rust-borrow-r4.soma_cart`
   (`124 KB`) + Push-Pull Vaccine into ONE `3.00 GB` `Qwen2.5-Omni-3B` `Q4_1` brain in `< 40 ms`!
5. Re-evaluates ALL FOUR MODALITIES/DOMAINS SIMULTANEOUSLY!
Keep Gate: Preserves 4/4 (100%) Vision + 2/2 (100%) Audio + >= 11/12 Vocal Physics AND lifts
           strictly unseen `rustc` borrow-checker fixes by >= +12.5 pp at <= +1.0% Core drift!
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, Qwen2_5OmniThinkerForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
import omni_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import TEACHER_14B, pack_soma_cart  # noqa: E402
from experiment_mb026_qwen_omni_3b_thinker_q4 import (  # noqa: E402
    OMNI_3B,
    eval_multimodal,
    eval_thinker_ppl,
    make_audio_cases,
    make_vision_cases,
    quantize_thinker_llm_q4,
)
from experiment_mb027_omni_sensory_cartridge_fold import (  # noqa: E402
    collect_omni_core_basis,
    distill_omni_cartridge,
    get_omni_layers,
)
from experiment_mb037_rust_borrow_checker_reflex_cartridge import (  # noqa: E402
    BC_TRAIN,
    BC_UNSEEN,
    eval_bc_suite,
    make_prompt,
)
from experiment_omni_m3_voice_physicist_cartridge import eval_omni_suite  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    ensure_rustc,
    extract_rust_code,
    quantize_asym_q4_g64,
    verify_rust,
)


def main():
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hw = torch.cuda.get_device_name(0)
    print(f"=== [MB-028: UNIFIED SOMA OMNI-POLYMATH (VISION + AUDIO + VOICE PHYSICS + REAL RUSTC)] on {hw} ===", flush=True)

    rustc_bin = ensure_rustc()
    # 1. Harvest verified 14B borrow-checker repairs
    tok14 = AutoTokenizer.from_pretrained(TEACHER_14B)
    m14 = AutoModelForCausalLM.from_pretrained(TEACHER_14B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m14.eval()
    bc_pos_pairs: List[Tuple[str, str]] = []
    with torch.no_grad():
        for item in BC_TRAIN:
            p = make_prompt(tok14, rustc_bin, item)
            inp = tok14(p, return_tensors="pt").to(device)
            out = m14.generate(**inp, max_new_tokens=220, do_sample=False, pad_token_id=tok14.eos_token_id)
            gen = tok14.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
            ok, _ = verify_rust(rustc_bin, extract_rust_code(gen), item["tests"])
            if ok:
                bc_pos_pairs.append((p, gen.strip()))
    print(f"  [14B Teacher Harvest] Verified {len(bc_pos_pairs)}/{len(BC_TRAIN)} real rustc borrow-checker repairs.", flush=True)
    del m14
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load Qwen2.5-Omni-3B Q4_1 Thinker-Only Spine (3.00 GB)
    processor = AutoProcessor.from_pretrained(OMNI_3B)
    tok = processor.tokenizer
    thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        OMNI_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0}
    )
    thinker.eval()
    for p in thinker.parameters():
        p.requires_grad_(False)
    quantize_thinker_llm_q4(thinker)

    layers = get_omni_layers(thinker)
    cart_voice, _, _ = load_soma_cart("/content/omni-3b-voice-physicist-r4.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_voice.keys()})
    base_weights = {
        key: getattr(layers[key[0]].self_attn, key[1]).weight.detach().clone()
        for key in cart_voice.keys()
    }

    vis_cases = make_vision_cases()
    aud_cases = make_audio_cases()
    voice_cases = omni_gate.build_omni_ab_suite(seed=20261213)

    # Pristine Omni-3B Q4_1 Baseline across ALL 4 modalities/domains
    pre_ppl = eval_thinker_ppl(thinker, tok, device)
    v_pre, v_tot, _, a_pre = eval_multimodal(thinker, processor, device, vis_cases, aud_cases)
    vp_pre = eval_omni_suite(thinker, tok, device, voice_cases)
    bc_pre, _ = eval_bc_suite(thinker, tok, device, rustc_bin, BC_UNSEEN)
    print(
        f"  [Pristine Omni-3B Q4_1  ] Vision={v_pre}/{v_tot} | Audio={sum(a['non_empty'] for a in a_pre)}/2 | "
        f"Vocal={vp_pre['joint_n']:2d}/12 | BorrowUnseen={bc_pre}/8 | Core PPL={pre_ppl:.4f}",
        flush=True,
    )

    # 3. Harvest Omni-3B's own rustc borrow-checker failures (for Push-Pull Vaccine)
    bc_neg_pairs: List[Tuple[str, str]] = []
    with torch.no_grad():
        for item in BC_TRAIN:
            p = make_prompt(tok, rustc_bin, item)
            inp = tok(p, return_tensors="pt").to(device)
            for temp in (0.0, 0.5):
                out = thinker.generate(**inp, max_new_tokens=220, do_sample=(temp > 0.0), temperature=(temp if temp > 0 else None), pad_token_id=tok.eos_token_id)
                gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                ok, _ = verify_rust(rustc_bin, extract_rust_code(gen), item["tests"])
                if not ok and len(gen.strip()) > 20:
                    bc_neg_pairs.append((p, gen.strip()))
    print(f"  [Omni-3B Self-Error Harvest] Captured {len(bc_neg_pairs)} failed borrow-checker attempts.", flush=True)

    # 4. Distill Omni-3B Rust Borrow-Checker Reflex Cartridge (124 KB) + Negative Vaccine
    bc_pos_deltas = distill_omni_cartridge(thinker, tok, device, bc_pos_pairs, target_layers, rank=4)
    bc_cart_path = "/content/omni-3b-rust-borrow-r4.soma_cart"
    bc_b, bc_crc = pack_soma_cart(bc_pos_deltas, bc_cart_path)
    cart_bc_pos, _, _ = load_soma_cart(bc_cart_path, device)
    print(f"  [Forged Omni Rust Cartridge] {bc_b/1024:.2f} KB | CRC32=0x{bc_crc:08X}", flush=True)

    cart_bc_neg = distill_omni_cartridge(thinker, tok, device, bc_neg_pairs[:10], target_layers, rank=4) if bc_neg_pairs else None

    # 5. Fold ALL TOGETHER: Omni Voice (124 KB) + Omni Rust Borrow-Checker (124 KB) + Push-Pull Vaccine (-1.50)!
    rows = [{"label": "Pristine_Omni_3B_Q4", "vision": v_pre, "audio": sum(a["non_empty"] for a in a_pre), "vocal_n": vp_pre["joint_n"], "bc_unseen_n": bc_pre, "core_ppl": round(pre_ppl, 4), "drift_pct": 0.0}]
    for label, neg_alpha in [("Omni_Polymath_Voice+Rust", 0.0), ("Omni_Polymath_Voice+Rust+Vac1.5", 1.5)]:
        torch.cuda.synchronize()
        tf0 = time.time()
        with torch.no_grad():
            for key, w0 in base_weights.items():
                l, pn = key
                w_acc = w0.float().clone()
                Av, Bv = cart_voice[key]
                Ab, Bb = cart_bc_pos[key]
                w_acc.add_(Av @ Bv)
                w_acc.add_(Ab @ Bb)
                if neg_alpha > 0.0 and cart_bc_neg is not None:
                    An, Bn = cart_bc_neg[key]
                    d_neg = An @ Bn
                    # Orthogonalize negative vaccine against BOTH positive voice & positive rust!
                    B_pos = torch.cat([Bv, Bb], dim=0)
                    U_p, S_p, _ = torch.linalg.svd(B_pos.T, full_matrices=False)
                    keep_s = S_p > (1e-2 * S_p[0])
                    Qp = U_p[:, keep_s]
                    d_neg = d_neg - (d_neg @ Qp) @ Qp.T
                    w_acc.sub_(neg_alpha * d_neg)
                getattr(layers[l].self_attn, pn).weight.copy_(quantize_asym_q4_g64(w_acc, 64).to(dtype))
        torch.cuda.synchronize()
        f_ms = (time.time() - tf0) * 1000.0

        ppl = eval_thinker_ppl(thinker, tok, device)
        v_n, _, _, a_l = eval_multimodal(thinker, processor, device, vis_cases, aud_cases)
        vp = eval_omni_suite(thinker, tok, device, voice_cases)
        bc_n, _ = eval_bc_suite(thinker, tok, device, rustc_bin, BC_UNSEEN)
        drift = (ppl - pre_ppl) / pre_ppl * 100.0
        print(
            f"  [{label:32s} | {f_ms:5.1f} ms] Vision={v_n}/{v_tot} | Audio={sum(a['non_empty'] for a in a_l)}/2 | "
            f"Vocal={vp['joint_n']:2d}/12 | BorrowUnseen={bc_n}/8 ({100*(bc_n-bc_pre)/8:+5.1f} pp) | Core PPL={ppl:.4f} ({drift:+.2f}%)",
            flush=True,
        )
        rows.append({"label": label, "fold_ms": round(f_ms, 2), "vision": v_n, "audio": sum(a["non_empty"] for a in a_l), "vocal_n": vp["joint_n"], "bc_unseen_n": bc_n, "bc_lift_pp": round(100 * (bc_n - bc_pre) / 8, 2), "core_ppl": round(ppl, 4), "drift_pct": round(drift, 2)})

    best = max(rows[1:], key=lambda r: (r["bc_unseen_n"], r["vocal_n"], -abs(r["drift_pct"])))
    keep = (best["vision"] == v_tot) and (best["audio"] == 2) and (best["vocal_n"] >= 11) and (best["bc_unseen_n"] > bc_pre) and (best["drift_pct"] <= 1.0)
    out = {"experiment": "MB-028", "hw": hw, "elapsed_s": round(time.time() - t0, 1), "bc_cart_kb": round(bc_b / 1024, 2), "bc_cart_crc32": f"0x{bc_crc:08X}", "results": rows, "best": best, "verdict": "KEEP" if keep else "KILL"}
    Path("/tmp/mb028_omni_polymath_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-028 VERDICT: {out['verdict']} | Unified 3GB Omni-Polymath: Vision={best['vision']}/4, Audio={best['audio']}/2, Vocal={best['vocal_n']}/12, RustBC={bc_pre}->{best['bc_unseen_n']}/8, Drift={best['drift_pct']:+.2f}% | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()
