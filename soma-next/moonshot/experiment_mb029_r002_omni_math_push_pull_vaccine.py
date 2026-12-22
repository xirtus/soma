#!/usr/bin/env python3
"""experiment_mb029_r002_omni_math_push_pull_vaccine.py — A100-80GB REPAIR (MB-029_r002):
MULTIMODAL OMNI-3B ALGORITHMIC MATH + ZERO-TEACHER NEGATIVE MATH VACCINE (UNIVERSAL alpha=-1.50 LAW)!

Repairs MB-029:
  - In MB-029, folding 3 cartridges into Omni-3B without a Push-Pull Vaccine dropped Math 4->3/12.
  - MB-029_r002 tests our already-forged `omni-3b-math-r4.soma_cart` (124.42 KB, CRC32=0xEF353975)
    BOTH solo AND combined with a Zero-Teacher Negative Math Vaccine (`-1.50 * dW_bad_math_perp`)
    harvested from Omni-3B's own failed math attempts on MATH_TRAIN!
Keep Gate: Lifts Omni-3B strictly unseen Math above 4/12 (>= 6/12 = +16.7 pp) while preserving
           4/4 Vision + 2/2 Audio and Core PPL drift <= +1.0%!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoProcessor, Qwen2_5OmniThinkerForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_mb001_3domain_polymath_fusion import (  # noqa: E402
    MATH_TRAIN,
    MATH_UNSEEN,
    eval_math_suite,
    extract_int_answer,
    format_math_prompt,
)
from experiment_mb026_qwen_omni_3b_thinker_q4 import (  # noqa: E402
    OMNI_3B,
    eval_multimodal,
    eval_thinker_ppl,
    make_audio_cases,
    make_vision_cases,
    quantize_thinker_llm_q4,
)
from experiment_mb027_omni_sensory_cartridge_fold import (  # noqa: E402
    distill_omni_cartridge,
    get_omni_layers,
)
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import quantize_asym_q4_g64  # noqa: E402


def main():
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hw = torch.cuda.get_device_name(0)
    print(f"=== [MB-029_r002: OMNI-3B MATH CARTRIDGE + ZERO-TEACHER NEGATIVE MATH VACCINE] on {hw} ===", flush=True)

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
    cart_math, _, _ = load_soma_cart("/content/omni-3b-math-r4.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_math.keys()})
    base_weights = {
        key: getattr(layers[key[0]].self_attn, key[1]).weight.detach().clone()
        for key in cart_math.keys()
    }
    vis_cases = make_vision_cases()
    aud_cases = make_audio_cases()

    pre_ppl = eval_thinker_ppl(thinker, tok, device)
    pre_m = eval_math_suite(thinker, tok, device, MATH_UNSEEN, max_new_tokens=384)
    print(f"  [Pristine Omni-3B Q4_1  ] Math={pre_m['passed']:2d}/12 ({pre_m['pct']:5.1f}%) | PPL={pre_ppl:.4f}", flush=True)

    # Harvest Omni-3B's own failed math attempts on MATH_TRAIN (0 teacher!)
    bad_pairs: List[Tuple[str, str]] = []
    with torch.no_grad():
        for _tid, q, want in MATH_TRAIN:
            p = format_math_prompt(tok, q)
            inp = tok(p, return_tensors="pt").to(device)
            out = thinker.generate(**inp, max_new_tokens=384, do_sample=False, pad_token_id=tok.eos_token_id)
            gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
            if extract_int_answer(gen) != want and len(gen.strip()) > 20:
                bad_pairs.append((p, gen.strip()))
    print(f"  [Omni-3B Self-Error Harvest] Captured {len(bad_pairs)}/16 real math errors (0 teacher!).", flush=True)

    cart_neg = distill_omni_cartridge(thinker, tok, device, bad_pairs[:10], target_layers, rank=4)

    rows = [{"label": "Pristine_Omni_3B", "math_n": pre_m["passed"], "math_pct": pre_m["pct"], "core_ppl": round(pre_ppl, 4), "drift_pct": 0.0}]
    for label, ap, an in [
        ("Omni_Math_Solo_124KB", 1.0, 0.0),
        ("Omni_Math_ZeroTeacherVac_1.5", 0.0, 1.5),
        ("Omni_Math_PushPull_a1.0", 1.0, 1.0),
        ("Omni_Math_PushPull_a1.5", 1.0, 1.5),
    ]:
        with torch.no_grad():
            for key, w0 in base_weights.items():
                l, pn = key
                w_acc = w0.float().clone()
                if ap > 0.0:
                    Am, Bm = cart_math[key]
                    w_acc.add_(ap * (Am @ Bm))
                if an > 0.0:
                    An, Bn = cart_neg[key]
                    d_neg = An @ Bn
                    if ap > 0.0:
                        _, Bm = cart_math[key]
                        U_p, S_p, _ = torch.linalg.svd(Bm.T, full_matrices=False)
                        Qp = U_p[:, S_p > (1e-2 * S_p[0])]
                        d_neg = d_neg - (d_neg @ Qp) @ Qp.T
                    w_acc.sub_(an * d_neg)
                getattr(layers[l].self_attn, pn).weight.copy_(quantize_asym_q4_g64(w_acc, 64).to(dtype))
        ppl = eval_thinker_ppl(thinker, tok, device)
        m = eval_math_suite(thinker, tok, device, MATH_UNSEEN, max_new_tokens=384)
        v_n, v_tot, _, a_l = eval_multimodal(thinker, processor, device, vis_cases, aud_cases)
        drift = (ppl - pre_ppl) / pre_ppl * 100.0
        lift = m["pct"] - pre_m["pct"]
        print(
            f"  [{label:29s}] Vis={v_n}/{v_tot} | Aud={sum(a['non_empty'] for a in a_l)}/2 | "
            f"Math={m['passed']:2d}/12 ({m['pct']:5.1f}%, {lift:+5.1f} pp!) | PPL={ppl:.4f} ({drift:+.2f}%)",
            flush=True,
        )
        rows.append({"label": label, "vision": v_n, "audio": sum(a["non_empty"] for a in a_l), "math_n": m["passed"], "math_pct": m["pct"], "lift_pp": round(lift, 2), "core_ppl": round(ppl, 4), "drift_pct": round(drift, 2)})

    best = max(rows[1:], key=lambda r: (r["math_n"], -abs(r["drift_pct"])))
    keep = best["math_n"] >= pre_m["passed"] + 2 and best["vision"] == 4 and best["audio"] == 2 and best["drift_pct"] <= 1.0
    out = {"experiment": "MB-029_r002", "hw": hw, "elapsed_s": round(time.time() - t0, 1), "harvested_errors": len(bad_pairs), "results": rows, "best": best, "verdict": "KEEP" if keep else "KILL"}
    Path("/tmp/mb029_r002_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-029_r002 VERDICT: {out['verdict']} | Best={best['label']}: Math {pre_m['passed']}->{best['math_n']}/12 ({best['lift_pp']:+.1f} pp!), Vis={best['vision']}/4, Drift={best['drift_pct']:+.2f}% | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()
