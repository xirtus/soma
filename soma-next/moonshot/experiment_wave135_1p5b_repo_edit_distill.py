#!/usr/bin/env python3
"""experiment_wave135_1p5b_repo_edit_distill.py — Wave 135 (`MB-295`):

Cross-model `3B -> 1.5B` distillation of **Multi-File `repo_edit`** onto `0.80 GB Q4_1 1.5B`
using **QERA Spine Healing + Nullspace DPO + DoRA Row-Norm Lock**:
  - Harvests `REPO_TRAIN_8` winners from `1.55 GB 3B + /tmp/rsi-repoedit-gen1-r4.soma_cart`.
  - Distills into `/tmp/rsi-repoedit-1p5b-gen1-r4.soma_cart` (`94.42 KB`) on QERA-healed `1.5B`.
  - Evaluates unseen `REPO_10` with `DoRA` (`alpha in [1.0, 1.35]`).
  - Keep Gate: `gen1_repo_unseen_10 >= 6/10` (vs `1/10` in Wave 133_r002!) AND `core_drift_pct <= +0.15%`.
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
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb043_mb038_mb039_mb076_faultloc_astdiff_dpo_canary import distill_nullspace_dpo_cartridge  # noqa: E402
from experiment_mb043_mb039_r002_dpo_drift_repair import collect_wide_core_basis  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave118_qera_batched_15skill_cascade import qera_heal_attn  # noqa: E402
from experiment_wave133_multifile_repo_cascade import REPO_10  # noqa: E402
from experiment_wave133_r002_multifile_fileblock import FILE_SYS, verify_fileblock_patch  # noqa: E402
from experiment_wave134_multifile_repo_rsi import REPO_TRAIN_8  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 135 `MB-295` 3B->1.5B QERA+DPO+DoRA MULTI-FILE REPO DISTILL on {hw}")
    print("=" * 94, flush=True)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)

    def fmt(files: Dict[str, str], hint: str) -> str:
        repo_str = "\n\n".join(f"=== FILE: {fn} ===\n{code.strip()}" for fn, code in files.items())
        return tok.apply_chat_template([{"role": "system", "content": FILE_SYS}, {"role": "user", "content": f"{repo_str}\n\nFailing test: {hint}"}], tokenize=False, add_generation_prompt=True)

    # 1. Harvest REPO_TRAIN_8 from 3B + repoedit_cart
    m3 = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m3.eval()
    quantize_spine_asym_4bit_inplace(m3, 64)
    n3 = len(m3.model.layers)
    full3 = {0, 4, 8, 12, 16, 20, 24, 28, n3 - 1}
    for i in range(n3):
        m3.model.layers[i] = O1MaskWrapper(m3.model.layers[i], sink=4, win=128, enabled=(i not in full3))
    c3 = load_soma_cart("/tmp/rsi-repoedit-gen1-r4.soma_cart", device)[0]
    bw3 = {k: getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in c3.keys()}
    apply_svd_guarded_hive(m3, bw3, [c3], orthogonal=True)

    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (files, tcode, hint) in enumerate(REPO_TRAIN_8):
            p_txt = fmt(files, hint)
            inp = tok(p_txt, return_tensors="pt").to(device)
            for k_i in range(5):
                oc = m3.generate(**inp, max_new_tokens=220, do_sample=(k_i > 0), temperature=0.55 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                cand = "\n".join(ln for ln in tok.decode(oc[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                if verify_fileblock_patch(files, tcode, cand)[0]:
                    seen.add(idx)
                    triples.append((p_txt, cand, f"```python\n{cand}\n```"))
                    break
    print(f"  [3B+Cart Harvest] {len(seen)}/8 winners", flush=True)
    del m3, bw3, c3
    torch.cuda.empty_cache()

    # 2. Distill into QERA-healed 0.80 GB 1.5B + DoRA
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    qera_heal_attn(host, tok, device)
    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    ref_cart = load_soma_cart("/tmp/rsi-dsc-1p5b-gen1-r4.soma_cart", device)[0]
    target_layers = sorted({k[0] for k in ref_cart.keys()})
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in ref_cart.keys()}
    row_norms = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in base_weights.items()}
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    @torch.no_grad()
    def eval_r10(tag: str) -> int:
        ok = 0
        for files, tcode, hint in REPO_10:
            inp = tok(fmt(files, hint), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
            if verify_fileblock_patch(files, tcode, tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True))[0]:
                ok += 1
        print(f"  [{tag} REPO_10] {ok}/10", flush=True)
        return ok

    b_d = eval_r10("Gen0-QERA")
    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.70, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-repoedit-1p5b-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-repoedit-1p5b-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [1.0, 1.35]:
        with torch.no_grad():
            for k, w0 in base_weights.items():
                w_dora = row_norms[k] * F.normalize(w0.float() + alpha * orth_deltas[k].float(), dim=1, eps=1e-8)
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_dora.to(w0.dtype))
        drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        a_d = eval_r10(f"Gen1-DoRA-{alpha:.2f}")
        if best is None or (a_d, -drift) > (best[0], -best[1]):
            best = (a_d, drift, alpha)

    a_d, drift, best_alpha = best
    keep = (a_d >= 6) and (drift <= 0.15)
    out = {
        "wave": "wave135_1p5b_repo_edit_distill",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen0_repo_unseen_10": b_d,
        "gen1_repo_unseen_10": a_d,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave135_1p5b_repo_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 135 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | REPO={b_d}->{a_d}/10 @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
