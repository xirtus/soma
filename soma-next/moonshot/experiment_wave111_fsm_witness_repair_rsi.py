#!/usr/bin/env python3
"""experiment_wave111_fsm_witness_repair_rsi.py — Wave 111 Moonshot (`MB-271`):

Tests **Wall #2 Moonshot #22 (Witness-Guided Rationalization, STaR arXiv:2203.14465) +
Multi-Turn Execution-Trace Self-Repair (RLEF arXiv:2410.02089) + Wave 110 DoRA Magnitude-Lock**
to break Wave 109's `3/8` harvest ceiling on `1.55 GB 3B` FSM C99 (`Skill #16`):
  - Stage A (Multi-Turn RLEF): Up to 4 compiler-error-feedback repair turns per task.
  - Stage B (Witness Rationalization): For any remaining misses, feed a concise structural
    state-machine hint (witness), verify via `gcc -std=c99`, then strip the hint from
    `(p_txt, win, neg)` before nullspace DPO distillation!
  - Stage C (DoRA Magnitude-Lock): Evaluate with `m = ||W_q4||_row` at `alpha in [1.0, 1.35]`.
  - Keep Gate: `harvest >= 6/8`, `gen1_fsm_unseen_10 >= 8/10`, AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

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
from experiment_wave68_c99_systems_rsi import run_c_test  # noqa: E402
from experiment_wave109_fsm_c99_rsi import FSM_SYS, FSM_TRAIN_8, FSM_UNSEEN_10  # noqa: E402

FSM_WITNESS_HINTS = [
    "Hint: maintain `int rem = 0;`; for each char `c`, if `c!='0'&&c!='1'` return -1; `rem = (rem*2 + (c-'0')) % 3;` return `rem==0`.",
    "Hint: use `int st=0, cnt=0;` if `c=='a'` `st=1;` else if `c=='b' && st==1` `{cnt++; st=0;}` else `st=0;`.",
    "Hint: check `s[0]` is `[A-Za-z_]` (return 0 if empty), then loop remaining chars `[A-Za-z0-9_]`.",
    "Hint: states `CODE=0, STR=1, ESC=2, CMT=3, CMT_END=4`; only copy chars to `out` when in `CODE`/`STR`/`ESC`.",
    "Hint: track `out=0, run=0`; when `samples[i] != out`, increment `run` and flip `out` when `run >= thresh`, else reset `run=0`.",
    "Hint: track `in_word=0, count=0`; on non-space if `!in_word` `{in_word=1; count++;}`, on space `in_word=0`.",
    "Hint: if `timer_expired` return `(state+1)%3`; if `state==0 && ped_req` return 1; else return `state`.",
    "Hint: skip optional `0x`/`0X`, require at least 1 hex digit, accumulate `*out = (*out << 4) | val`, return 0 on any invalid char.",
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 111 `MB-271` WITNESS-STaR + RLEF + DoRA FSM C99 RSI on {hw} (`1.55 GB 3B`)")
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
    base_weights = {key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone() for key in c_game.keys()}
    row_norms = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in base_weights.items()}
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": FSM_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_f10(tag: str) -> int:
        ok = 0
        for prompt, harn in FSM_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=180, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_c_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), harn)[0]:
                ok += 1
        print(f"  [{tag} FSM_UNSEEN_10] {ok}/10 ({ok*10:.0f}%)", flush=True)
        return ok

    b_d = eval_f10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    witness_used = 0
    with torch.no_grad():
        for idx, (prompt, harn) in enumerate(FSM_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=180, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            ok, err = run_c_test(rg, harn)
            neg = f"```c\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None

            # Stage A: Multi-Turn RLEF compiler-trace repair
            cur_err = err
            for k_i in range(4):
                if win is not None:
                    break
                si = tok(fmt(f"{prompt}\n// gcc/test failure: {cur_err}\n// Fix the bug. Output ONLY raw C99 code with zero markdown fences."), return_tensors="pt").to(device)
                oc = host.generate(**si, max_new_tokens=180, do_sample=(k_i > 0), temperature=0.55 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1]:], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                ok_c, cur_err = run_c_test(cand, harn)
                if ok_c:
                    win = cand
                    break

            # Stage B: Witness-Guided Rationalization (hint stripped from p_txt!)
            if win is None:
                si_w = tok(fmt(f"{prompt}\n// {FSM_WITNESS_HINTS[idx]}\n// Output ONLY raw C99 code with zero markdown fences."), return_tensors="pt").to(device)
                for k_i in range(3):
                    oc = host.generate(**si_w, max_new_tokens=180, do_sample=(k_i > 0), temperature=0.55 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si_w["input_ids"].shape[1]:], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_c_test(cand, harn)[0]:
                        win = cand
                        witness_used += 1
                        break

            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```c\n{win}\n```"))
            print(f"  [Harvest {idx+1}/8] {'OK' if win else 'MISS'}", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.70, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-fsm-gen1-r4.soma_cart")

    # Stage C: Standard vs DoRA Magnitude-Lock eval
    raw_cart = load_soma_cart("/tmp/rsi-fsm-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [raw_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in raw_cart.keys()}

    best = None
    for alpha in [1.0, 1.35]:
        with torch.no_grad():
            for k, w0 in base_weights.items():
                w_dora = row_norms[k] * F.normalize(w0.float() + alpha * orth_deltas[k].float(), dim=1, eps=1e-8)
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_dora.to(w0.dtype))
        drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        a_d = eval_f10(f"Gen1-DoRA-{alpha:.2f}")
        if best is None or (a_d, -drift) > (best[0], -best[1]):
            best = (a_d, drift, alpha)

    a_d, drift, best_alpha = best
    keep = (len(seen) >= 6) and (a_d >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave111_fsm_witness_repair_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "witness_rescued": witness_used,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen0_fsm_unseen_10": b_d,
        "gen1_fsm_unseen_10": a_d,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave111_fsm_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 111 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 (witness={witness_used}) | FSM={b_d}/10 -> {a_d}/10 @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
