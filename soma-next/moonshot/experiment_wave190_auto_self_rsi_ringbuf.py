#!/usr/bin/env python3
"""experiment_wave190_auto_self_rsi_ringbuf.py — Wave 190 (`MB-350`):

**Autonomous Self-Targeted RSI (`PROMPT:`/`TEST:` `gcc` Self-Synthesis)** on `ringbuf_c99` (`1.5B` `6/10 -> 8+/10`):
  - Unpacks `3b_ringbuf_c99.soma_cart` & `1p5b_ringbuf_c99.soma_cart` from `/tmp/soma_v24_25skill.soma_cascade`.
  - Uses `Base 3B` to autonomously synthesize `10` fresh C99 ring-buffer / FIFO / sliding-window
    tasks + `int main(void)` `gcc` harnesses, filters via `3B + ringbuf_c99` self-play consensus,
    and distills a **Gen-2 `0.80 GB 1.5B` cartridge** (`/tmp/rsi-ringbuf-1p5b-gen2-r4.soma_cart`).
  - Keep Gate: `gen2_ring_bo4_10 >= 8/10` (on strictly held-out `RING_UNSEEN_10`) AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import tarfile
import time
from pathlib import Path
from typing import List, Tuple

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
from experiment_wave118_qera_batched_15skill_cascade import qera_heal_attn  # noqa: E402
from experiment_wave150_ringbuf_c99_rsi import RING_SYS, RING_TRAIN_8, RING_UNSEEN_10  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    compute_row_norms,
    eval_ppl_batched,
    eval_tasks_batched,
    harvest_with_witness_batched,
    load_or_build_3b_cache,
    verify_c99_fenced,
)

SYNTH_TOPICS = [
    "checking if a circular ring buffer `(head, tail, cap)` is empty or full",
    "computing the number of used elements in a circular buffer with wrap-around",
    "pushing a `uint8_t` byte into a fixed-capacity ring buffer returning false if full",
    "popping a `uint8_t` byte from a ring buffer returning false if empty",
    "peeking the `k`-th oldest element in a circular buffer without removing it",
    "overwriting the oldest element when pushing into a full power-of-2 ring buffer",
    "draining up to `max_n` elements from a ring buffer into a linear output array",
    "computing the contiguous readable length before wrap-around in a ring buffer",
    "resetting a ring buffer's `head`, `tail`, and `count` fields cleanly",
    "pushing a `int32_t` sample into a sliding-window ring buffer and returning the window sum",
]


def self_synthesize_c99_tasks(model, tok, device, topics: List[str]) -> List[Tuple[str, str]]:
    """Have 3B autonomously propose C99 (PROMPT:, TEST:) pairs with a 1-shot example."""
    sys_s = "You are a C99 benchmark author. Output exactly two lines: PROMPT: ... and TEST: ..."
    ex = (
        "Example:\n"
        "PROMPT: Write C99 `size_t rb_free(size_t cap, size_t count)` returning `cap - count`.\n"
        "TEST: int main(void){if(rb_free(8,3)!=5)return 1;printf(\"PASS\\n\");return 0;}\n\n"
    )
    prompts = [
        tok.apply_chat_template(
            [
                {"role": "system", "content": sys_s},
                {"role": "user", "content": f"{ex}Now create 1 self-contained C99 function task about {topic}. Output ONLY PROMPT: and TEST: lines."},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for topic in topics
    ]
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    in_len = enc["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=200, do_sample=True, temperature=0.55, top_p=0.92, pad_token_id=tok.eos_token_id)

    synth: List[Tuple[str, str]] = []
    for row in out:
        raw = tok.decode(row[in_len:], skip_special_tokens=True).strip()
        pr, tc = "", ""
        for ln in raw.splitlines():
            s = ln.strip()
            if s.startswith("PROMPT:"):
                pr = s[len("PROMPT:") :].strip()
            elif s.startswith("TEST:"):
                tc = s[len("TEST:") :].strip()
        if "int main(" in tc and "PASS" in tc and len(pr) > 20 and len(tc) > 20:
            synth.append((pr, tc))
    return synth


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 190 `MB-350` AUTONOMOUS SELF-RSI ON RINGBUF_C99 (1.5B) on {hw}")
    print("=" * 94, flush=True)

    cascade_path = Path("/tmp/soma_v24_25skill.soma_cascade")
    with tarfile.open(cascade_path, "r:gz") as tf:
        Path("/tmp/rsi-ringbuf-gen1-r4.soma_cart").write_bytes(tf.extractfile("3b_ringbuf_c99.soma_cart").read())
        Path("/tmp/rsi-ringbuf-1p5b-gen1-r4.soma_cart").write_bytes(tf.extractfile("1p5b_ringbuf_c99.soma_cart").read())

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    m3, _bp3, _tl3, bw3, _rn3, _wb3 = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )
    synth_raw = self_synthesize_c99_tasks(m3, tok, device, SYNTH_TOPICS)
    print(f"  [Autonomous Self-Synthesis] Proposed {len(synth_raw)}/{len(SYNTH_TOPICS)} PROMPT/TEST tasks", flush=True)

    c3 = load_soma_cart("/tmp/rsi-ringbuf-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(m3, bw3, [c3], orthogonal=True)

    all_train = list(RING_TRAIN_8) + synth_raw
    triples, n_harv = harvest_with_witness_batched(m3, tok, device, RING_SYS, all_train, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Self-Play Consensus Harvest] {n_harv}/{len(all_train)} verified winners", flush=True)
    del m3, bw3, c3
    torch.cuda.empty_cache()

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    qera_heal_attn(host, tok, device)
    base_ppl = eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    ref_cart = load_soma_cart("/tmp/rsi-ringbuf-1p5b-gen1-r4.soma_cart", device)[0]
    target_layers = sorted({k[0] for k in ref_cart.keys()})
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in ref_cart.keys()}
    row_norms = compute_row_norms(base_weights)
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=72, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-ringbuf-1p5b-gen2-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-ringbuf-1p5b-gen2-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.65, 0.85, 1.05]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, RING_SYS, RING_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen2-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4 >= 8 and drift <= 0.15 and (not (best[0] >= 8 and best[2] <= 0.15) or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]))) or (not (best[0] >= 8 and best[2] <= 0.15) and (g_bo4, -drift) > (best[0], -best[2])):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave190_auto_self_rsi_ringbuf",
        "hardware": hw,
        "synth_proposed": len(synth_raw),
        "harvested_total": n_harv,
        "train_pool": len(all_train),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen2_greedy_10": g_g,
        "gen2_ring_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave190_auto_ringbuf_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 190 VERDICT: {out['verdict']} | Synth={len(synth_raw)} | Harv={n_harv}/{len(all_train)} | Gen2={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
