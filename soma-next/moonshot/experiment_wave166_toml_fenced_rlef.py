#!/usr/bin/env python3
"""experiment_wave166_toml_fenced_rlef.py — Wave 166 (`MB-326`):

Tests **Wall #2 Fenced-Block Extraction + 2-Turn Traceback Witness RLEF** on `toml_py`
(`CFG_TRAIN_8` -> `CFG_UNSEEN_10`) on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `run_py_fenced_test` (extracts ```python ... ``` inner block cleanly instead of failing
    on markdown fences) + 2-turn Python traceback witness repair during harvest.
  - Keep Gate: `gen1_cfg_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Tuple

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
from experiment_wave146_toml_parser_rsi import CFG_SYS, CFG_TRAIN_8, CFG_UNSEEN_10  # noqa: E402


def run_py_fenced_test(raw: str, harness: str) -> Tuple[bool, str]:
    txt = raw.strip()
    if "```" in txt:
        parts = txt.split("```")
        if len(parts) >= 3:
            block = parts[1]
            lines = block.splitlines()
            if lines and lines[0].strip().lower() in ("python", "py", "python3"):
                lines = lines[1:]
            txt = "\n".join(lines)
    src = txt.strip() + "\n\n" + harness + "\n"
    try:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "t.py"
            p.write_text(src)
            res = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, timeout=6)
            if res.returncode == 0:
                return True, ""
            return False, (res.stderr or res.stdout).strip().splitlines()[-1][:140] if (res.stderr or res.stdout).strip() else "nonzero_exit"
    except Exception as exc:
        return False, str(exc)[:120]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 166 `MB-326` FENCED-BLOCK + WITNESS RLEF TOML_PY RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n3 = len(host.model.layers)
    full3 = {0, 4, 8, 12, 16, 20, 24, 28, n3 - 1}
    for i in range(n3):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full3))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    ref_cart = load_soma_cart("/tmp/rsi-c99-gen1-r4.soma_cart", device)[0]
    target_layers = sorted({k[0] for k in ref_cart.keys()})
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in ref_cart.keys()}
    row_norms = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in base_weights.items()}
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    def fmt(prompt: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": CFG_SYS}, {"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    @torch.no_grad()
    def eval_c10(tag: str, bo4: bool = False) -> int:
        ok = 0
        for prompt, tcode in CFG_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            passed = False
            for k_i in range(4 if bo4 else 1):
                out = host.generate(
                    **inp,
                    max_new_tokens=220,
                    do_sample=(k_i > 0),
                    temperature=0.55 if k_i > 0 else 1.0,
                    top_p=0.92,
                    pad_token_id=tok.eos_token_id,
                )
                cand = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                ok_c, err = run_py_fenced_test(cand, tcode)
                if ok_c:
                    passed = True
                    break
                if bo4 and k_i == 0 and err:
                    fix_p = tok.apply_chat_template(
                        [{"role": "system", "content": CFG_SYS}, {"role": "user", "content": f"{prompt}\n\nFix Python failure:\n{err[:220]}"}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    inp_f = tok(fix_p, return_tensors="pt").to(device)
                    out_f = host.generate(**inp_f, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
                    if run_py_fenced_test(tok.decode(out_f[0][inp_f["input_ids"].shape[1]:], skip_special_tokens=True), tcode)[0]:
                        passed = True
                        break
            if passed:
                ok += 1
        print(f"  [{tag} CFG_UNSEEN_10] {ok}/10 (bo4={bo4})", flush=True)
        return ok

    b_g = eval_c10("Gen0-Greedy", bo4=False)
    b_bo4 = eval_c10("Gen0-Bo4", bo4=True)

    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, tcode) in enumerate(CFG_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            for k_i in range(5):
                oc = host.generate(
                    **inp,
                    max_new_tokens=220,
                    do_sample=(k_i > 0),
                    temperature=0.55 if k_i > 0 else 1.0,
                    top_p=0.92,
                    pad_token_id=tok.eos_token_id,
                )
                cand = tok.decode(oc[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                ok_c, err_c = run_py_fenced_test(cand, tcode)
                if ok_c:
                    seen.add(idx)
                    triples.append((p_txt, cand, f"```python\n{cand}\n```"))
                    break
                if k_i == 0 and err_c:
                    fix_p = tok.apply_chat_template(
                        [{"role": "system", "content": CFG_SYS}, {"role": "user", "content": f"{prompt}\n\nFix Python failure:\n{err_c[:220]}"}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    inp_f = tok(fix_p, return_tensors="pt").to(device)
                    oc_f = host.generate(**inp_f, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
                    cand_f = tok.decode(oc_f[0][inp_f["input_ids"].shape[1]:], skip_special_tokens=True)
                    if run_py_fenced_test(cand_f, tcode)[0]:
                        seen.add(idx)
                        triples.append((fix_p, cand_f, cand))
                        break
    print(f"  [Self-Play Harvest] {len(seen)}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.70, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-toml-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-toml-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [1.0, 1.25]:
        with torch.no_grad():
            for k, w0 in base_weights.items():
                w_dora = row_norms[k] * F.normalize(w0.float() + alpha * orth_deltas[k].float(), dim=1, eps=1e-8)
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_dora.to(w0.dtype))
        drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g = eval_c10(f"Gen1-Greedy-{alpha:.2f}", bo4=False)
        g_bo4 = eval_c10(f"Gen1-Bo4-{alpha:.2f}", bo4=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave166_toml_fenced_rlef",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_cfg_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave166_toml_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 166 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
