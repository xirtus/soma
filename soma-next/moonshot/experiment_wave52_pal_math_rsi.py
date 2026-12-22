#!/usr/bin/env python3
"""experiment_wave52_pal_math_rsi.py — Wave 52 Colab Local Fast RSI Breakthrough:

Tests **MB-212 (Zero-Teacher Program-Aided Math `PAL` RSI on `1.55 GB Q4_1 3B`, `0` Human Labels!)**:
  - Wave 51 (`MB-211`) hit `6/10 -> 7/10` with mental arithmetic.
  - Now we teach `1.55 GB 3B` via zero-teacher self-play to emit a short raw Python script
    that `print(...)`s the exact integer answer (`python3` execution verifier, zero markdown fences!).
  - Keep Gate: `pal_math_10 >= 9/10 (90%+)` AND `core_drift_pct <= +0.15%`!
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch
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
from experiment_wave51_concise_math_rsi import MATH_TRAIN_8, MATH_UNSEEN_10  # noqa: E402

PAL_SYS = "Write a short Python 3 script that computes and prints ONLY the final integer answer using `print(...)`. Output raw Python code ONLY with zero markdown fences and zero explanations."


def run_pal_math(raw: str, expected: int) -> Tuple[bool, str]:
    if "```" in raw:
        return False, "markdown_fence_violation"
    src = raw.strip()
    if not src:
        return False, "empty_code"
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(src + "\n")
            p = tf.name
        proc = subprocess.run([sys.executable, p], capture_output=True, text=True, timeout=4)
        Path(p).unlink(missing_ok=True)
        if proc.returncode != 0:
            return False, (proc.stderr or proc.stdout).strip().splitlines()[-1][:120]
        out_s = proc.stdout.strip().splitlines()[-1].strip() if proc.stdout.strip() else ""
        if int(out_s) == expected:
            return True, ""
        return False, f"expected={expected}, got={out_s}"
    except Exception as exc:
        return False, str(exc)[:120]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 52 `MB-212` ZERO-TEACHER PROGRAM-AIDED MATH (`PAL`) RSI on {hw}")
    print("=" * 94, flush=True)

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

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    c_game = load_soma_cart(str(here / "soma-game-v1-ecs-14b-r4.soma_cart"), device)[0]
    target_layers = sorted({k[0] for k in c_game.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_game.keys()
    }
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": PAL_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_pal10(tag: str) -> int:
        ok = 0
        for prompt, exp in MATH_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=140, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_pal_math(tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), exp)[0]:
                ok += 1
        print(f"  [{tag} PAL_MATH_10] {ok}/10 ({ok*10:.0f}%)", flush=True)
        return ok

    b_pal = eval_pal10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, exp) in enumerate(MATH_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=140, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            ok, err = run_pal_math(rg, exp)
            neg = f"```python\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(f"{prompt}\n# Error: {err}\n# Write raw Python 3 code using print(...) with zero markdown fences."), return_tensors="pt").to(device)
                for k_i in range(4):
                    si = id_p if k_i == 0 else inp
                    oc = host.generate(**si, max_new_tokens=140, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1] :], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_pal_math(cand, exp)[0]:
                        win = cand
                        break
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```python\n{win}\n```"))

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.72, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-pal-math-gen1-r4.soma_cart")
    apply_svd_guarded_hive(host, base_weights, [load_soma_cart("/tmp/rsi-pal-math-gen1-r4.soma_cart", device)[0]], orthogonal=True)

    drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    a_pal = eval_pal10("Gen1")
    keep = (a_pal >= 9) and (drift <= 0.15)
    out = {
        "wave": "wave52_pal_math_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "base_pal_10": b_pal,
        "after_pal_10": a_pal,
        "core_drift_pct": round(drift, 4),
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave52_pal_math_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 52 VERDICT: {out['verdict']} | PAL_Math={b_pal}->{a_pal}/10 | Drift={drift:+.4f}% | {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
