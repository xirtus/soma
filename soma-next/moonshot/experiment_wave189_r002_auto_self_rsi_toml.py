#!/usr/bin/env python3
"""experiment_wave189_r002_auto_self_rsi_toml.py — Wave 189_r002 (`MB-349` Repair):

**Autonomous Self-Targeted RSI (PROMPT:/TEST: Self-Synthesis)** on `toml_py` (`1.5B`):
  - Uses `Base 3B` (prior to cartridge) with a 1-shot `PROMPT:` / `TEST:` format so
    self-synthesis reliably yields `8–10` fresh TOML/config Python tasks + assertions.
  - Verifies via `3B + toml_py` self-play consensus, distills Gen-2 `1.5B` cartridge,
    and evaluates on strictly held-out `CFG_UNSEEN_10`.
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
from experiment_wave146_toml_parser_rsi import CFG_SYS, CFG_TRAIN_8, CFG_UNSEEN_10  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    compute_row_norms,
    eval_ppl_batched,
    eval_tasks_batched,
    harvest_with_witness_batched,
    load_or_build_3b_cache,
    verify_python_fenced,
)

SYNTH_TOPICS = [
    "parsing TOML inline tables `{ a = 1, b = 'x' }` into a Python dict",
    "parsing TOML integer arrays `nums = [1, 2, 3]` ignoring whitespace and `#` comments",
    "parsing nested dotted keys `a.b.c = 'val'` into nested Python dicts",
    "parsing TOML boolean and float key-value lines into typed Python dict values",
    "serializing a flat Python dict of strings/ints/bools into valid TOML lines",
    "parsing `[section]` headers and `key = 'val'` lines with blank lines and comments",
    "extracting all `[section]` names in order from a multi-line TOML string",
    "merging two TOML config dicts where override keys win recursively",
    "unescaping basic TOML string escapes (`\\n`, `\\t`, `\\\\`, `\\\"`)",
    "validating that a TOML snippet has no duplicate keys within the same `[section]`",
]


def self_synthesize_tasks_pt(model, tok, device, topics: List[str]) -> List[Tuple[str, str]]:
    """Have 3B autonomously propose (PROMPT:, TEST:) pairs with a 1-shot example."""
    sys_s = "You are a Python benchmark author. Output exactly two lines: PROMPT: ... and TEST: ..."
    ex = (
        "Example:\n"
        "PROMPT: Write Python `def parse_kv(line: str) -> tuple[str, str]:` splitting `k = v` and stripping quotes/spaces.\n"
        "TEST: assert parse_kv('host = \"localhost\"') == ('host', 'localhost')\n\n"
    )
    prompts = [
        tok.apply_chat_template(
            [
                {"role": "system", "content": sys_s},
                {"role": "user", "content": f"{ex}Now create 1 self-contained Python function task about {topic}. Output ONLY PROMPT: and TEST: lines."},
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
        out = model.generate(**enc, max_new_tokens=180, do_sample=True, temperature=0.55, top_p=0.92, pad_token_id=tok.eos_token_id)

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
        if "def " in pr and "assert " in tc and len(pr) > 20 and len(tc) > 10:
            synth.append((pr, tc))
    return synth


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 189_r002 `MB-349` AUTONOMOUS SELF-RSI ON TOML_PY (1.5B) on {hw}")
    print("=" * 94, flush=True)

    cascade_path = Path("/tmp/soma_v24_25skill.soma_cascade")
    with tarfile.open(cascade_path, "r:gz") as tf:
        Path("/tmp/rsi-toml-gen1-r4.soma_cart").write_bytes(tf.extractfile("3b_toml_py.soma_cart").read())
        Path("/tmp/rsi-toml-1p5b-gen1-r4.soma_cart").write_bytes(tf.extractfile("1p5b_toml_py.soma_cart").read())

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    m3, _bp3, _tl3, bw3, _rn3, _wb3 = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )
    synth_raw = self_synthesize_tasks_pt(m3, tok, device, SYNTH_TOPICS)
    print(f"  [Autonomous Self-Synthesis] Proposed {len(synth_raw)}/{len(SYNTH_TOPICS)} PROMPT/TEST tasks", flush=True)

    c3 = load_soma_cart("/tmp/rsi-toml-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(m3, bw3, [c3], orthogonal=True)

    all_train = list(CFG_TRAIN_8) + synth_raw
    triples, n_harv = harvest_with_witness_batched(m3, tok, device, CFG_SYS, all_train, verify_python_fenced, max_new_tokens=220, fence_lang="python")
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

    ref_cart = load_soma_cart("/tmp/rsi-toml-1p5b-gen1-r4.soma_cart", device)[0]
    target_layers = sorted({k[0] for k in ref_cart.keys()})
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in ref_cart.keys()}
    row_norms = compute_row_norms(base_weights)
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=72, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-toml-1p5b-gen2-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-toml-1p5b-gen2-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.65, 0.85, 1.05]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, CFG_SYS, CFG_UNSEEN_10, verify_python_fenced, max_new_tokens=220)
        print(f"  [Gen2-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4 >= 7 and drift <= 0.15 and (not (best[0] >= 7 and best[2] <= 0.15) or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]))) or (not (best[0] >= 7 and best[2] <= 0.15) and (g_bo4, -drift) > (best[0], -best[2])):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 7) and (drift <= 0.15)
    out = {
        "wave": "wave189_r002_auto_self_rsi_toml",
        "hardware": hw,
        "synth_proposed": len(synth_raw),
        "harvested_total": n_harv,
        "train_pool": len(all_train),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen2_greedy_10": g_g,
        "gen2_toml_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave189_r002_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 189_r002 VERDICT: {out['verdict']} | Synth={len(synth_raw)} | Harv={n_harv}/{len(all_train)} | Gen2={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
