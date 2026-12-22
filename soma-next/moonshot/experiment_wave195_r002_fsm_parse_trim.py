#!/usr/bin/env python3
"""experiment_wave195_r002_fsm_parse_trim.py — Wave 195_r002 (`MB-355` Repair):

DoRA Alpha Trim `[0.55, 0.65, 0.75]` on `/tmp/rsi-fsmparse-gen1-r4.soma_cart`
with fixed `unescape_c_str` test harness on `FSM_UNSEEN_10`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_wave195_fsm_parse_c99_rsi import FSM_SYS, FSM_UNSEEN_10  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    eval_ppl_batched,
    eval_tasks_batched,
    load_or_build_3b_cache,
    verify_c99_fenced,
)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 195_r002 `MB-355` REPAIR: FSM_PARSE_C99 DoRA TRIM on {hw}")
    print("=" * 94, flush=True)

    unseen = list(FSM_UNSEEN_10)
    unseen[4] = (
        "Write C99 `size_t unescape_c_str(const char *src, char *dst, size_t cap)` decoding `\\\\`, `\\n`, `\\t`, `\\r` into `dst` (null-terminated, returning decoded length).",
        'int main(void){char d[16];size_t n=unescape_c_str("a\\\\nb\\\\tc",d,16);if(n!=5||strcmp(d,"a\\nb\\tc")!=0)return 1;printf("PASS\\n");return 0;}',
    )

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, _tl, base_weights, row_norms, _wb = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )
    fresh_cart = load_soma_cart("/tmp/rsi-fsmparse-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    sweep = []
    best = None
    for alpha in [0.55, 0.65, 0.75]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, FSM_SYS, unseen, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        sweep.append({"alpha": alpha, "greedy_10": g_g, "bo4_10": g_bo4, "drift_pct": round(drift, 4)})
        if best is None or (g_bo4 >= 8 and drift <= 0.15 and (not (best[0] >= 8 and best[2] <= 0.15) or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]))) or (not (best[0] >= 8 and best[2] <= 0.15) and (g_bo4, -drift) > (best[0], -best[2])):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave195_r002_fsm_parse_trim",
        "hardware": hw,
        "crc32": "0x0429C613",
        "sweep": sweep,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_fsm_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave195_r002_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 195_r002 VERDICT: {out['verdict']} | Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
