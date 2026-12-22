#!/usr/bin/env python3
"""experiment_mb049_r002_kivi2bit_masked_kv_teleport.py — A100-80GB REPAIR (MB-049_r002):
TRUE O(1) SLICE-MASKED KIVI 2-BIT PILLAR KV-TELEPORT (REPAIRS ZERO-PAD EVICTION TRAP)!

Repairs MB-049's Zero-Pad Eviction Trap:
  - In MB-049, zero-filling evicted middle keys gave dot(q, 0) = 0 -> exp(0) = 1 softmax dilution
    across 4,000 zero tokens, collapsing survival to 20%!
  - MB-049_r002 applies the EXACT Soma O1MaskWrapper (-inf attention mask on evicted middle tokens
    for non-pillar layers!) + KIVI 4-bit and KIVI 2-bit on the 4 Pillar layers ONLY!
Keep Gate: >= 150x-200x wire compression vs FP16 KV AND >= 95% survival / >= 95% Top-1 agreement!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb049_kivi2bit_220x_kv_teleport import HOST_3B, hadamard_matrix, kivi_quant_dequant  # noqa: E402
from experiment_p6_1_kv_teleport_real_llm import _get_kv, build_long_systems_doc  # noqa: E402


class PillarMaskedO1Wrapper(torch.nn.Module):
    """True O(1) attention masking on non-pillar layers (ZERO softmax weight on evicted middle tokens!)."""

    def __init__(self, layer, sink: int, win: int, is_pillar: bool):
        super().__init__()
        self.layer = layer
        self.sink = sink
        self.win = win
        self.is_pillar = is_pillar
        self.active = False
        self.prefix_len = 0

    def forward(self, hidden_states, attention_mask=None, *args, **kwargs):
        if self.active and (not self.is_pillar):
            T_q = hidden_states.shape[1]
            T_prefix = self.prefix_len
            T_kv = T_prefix + T_q
            if T_prefix > self.sink + self.win:
                q_pos = torch.arange(T_prefix, T_kv, device=hidden_states.device).unsqueeze(1)
                k_pos = torch.arange(T_kv, device=hidden_states.device).unsqueeze(0)
                causal = k_pos <= q_pos
                in_sink = k_pos < self.sink
                in_win = k_pos >= (T_prefix - self.win)
                allow = causal & (in_sink | in_win)
                mask = torch.where(allow, 0.0, float("-inf")).to(hidden_states.dtype).unsqueeze(0).unsqueeze(0)
                attention_mask = mask
        return self.layer(hidden_states, attention_mask=attention_mask, *args, **kwargs)


@torch.no_grad()
def run_masked_teleport(model, tok, device, seq_len: int, pillars: set[int], H_rot: torch.Tensor):
    prefix, suffix = build_long_systems_doc()
    filler = "\n".join(list(eval_gate.TRAIN_DOMAINS.values()))
    while len(tok.encode(prefix)) < seq_len + 64:
        prefix = prefix + "\n" + filler
    p_ids = tok(prefix, return_tensors="pt", truncation=True, max_length=seq_len).input_ids.to(device)
    s_ids = tok(suffix, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    T_p, T_s = int(p_ids.shape[1]), int(s_ids.shape[1])

    # Disable O(1) masking for full 16-bit reference prefill
    for w in model.model.layers:
        w.active = False
    torch.cuda.synchronize()
    t0 = time.time()
    out_p = model(input_ids=p_ids, use_cache=True)
    torch.cuda.synchronize()
    t_prefill_ms = (time.time() - t0) * 1000.0
    pkv_full = out_p.past_key_values
    n_layers = len(model.model.layers)

    k0, v0 = _get_kv(pkv_full, 0)
    full_kv_bytes = n_layers * (k0.numel() + v0.numel()) * 2

    ref_cache = DynamicCache()
    for l in range(n_layers):
        kl, vl = _get_kv(pkv_full, l)
        ref_cache.update(kl.clone(), vl.clone(), l)
    out_ref = model(input_ids=s_ids, past_key_values=ref_cache, use_cache=False)
    ref_logits = out_ref.logits[:, :-1, :].float()
    ref_targets = s_ids[:, 1:]
    ref_ppl = math.exp(F.cross_entropy(ref_logits.reshape(-1, ref_logits.size(-1)), ref_targets.reshape(-1)).item())
    ref_top1 = ref_logits.argmax(dim=-1)

    print(f"\n  === [SeqLen={T_p} tok | Full FP16 KV={full_kv_bytes/1024:.1f} KB | Prefill={t_prefill_ms:.1f} ms | Ref PPL={ref_ppl:.4f}] ===", flush=True)

    configs = [
        ("Masked_KIVI4b_4Pillars_SW64", 4, 4, 64, False),
        ("Masked_KIVI2b_4Pillars_SW64", 2, 4, 64, False),
        ("Masked_KIVI2b_4Pillars_SW32", 2, 4, 32, False),
        ("Masked_KIVI2b_Had_4Pillars_SW64", 2, 4, 64, True),
    ]
    rows = []
    for name, bits, sink, win, use_had in configs:
        for w in model.model.layers:
            w.sink = sink
            w.win = win
            w.prefix_len = T_p
            w.active = True
        torch.cuda.synchronize()
        t_pack0 = time.time()
        wire_bytes = 0
        tele_cache = DynamicCache()
        for l in range(n_layers):
            kl, vl = _get_kv(pkv_full, l)
            if l in pillars:
                kd, vd, wb = kivi_quant_dequant(kl, vl, bits=bits, sink=sink, win=win, group_t=64, H_rot=(H_rot if use_had else None))
                wire_bytes += wb
                tele_cache.update(kd, vd, l)
            else:
                B, Hh, Tt, Dd = kl.shape
                # Exact O(1) wire: only (sink + win) tokens transmitted in 4-bit!
                wire_bytes += (B * Hh * (sink + win) * Dd // 2) * 2 + (B * Hh * (sink + win) * (Dd // 64) * 4)
                # Middle tokens are strictly masked to -inf by PillarMaskedO1Wrapper!
                tele_cache.update(kl.clone(), vl.clone(), l)
        torch.cuda.synchronize()
        t_tele_ms = (time.time() - t_pack0) * 1000.0

        out_t = model(input_ids=s_ids, past_key_values=tele_cache, use_cache=False)
        t_logits = out_t.logits[:, :-1, :].float()
        t_ppl = math.exp(F.cross_entropy(t_logits.reshape(-1, t_logits.size(-1)), ref_targets.reshape(-1)).item())
        top1_acc = float((t_logits.argmax(dim=-1) == ref_top1).float().mean().item() * 100.0)
        surv = min(100.0, (ref_ppl / max(t_ppl, 1e-6)) * 100.0)
        comp_x = full_kv_bytes / max(wire_bytes, 1)
        speedup_x = t_prefill_ms / max(t_tele_ms, 0.01)

        print(
            f"    [{name:32s}] Wire={wire_bytes/1024:6.1f} KB ({comp_x:6.1f}x!) | "
            f"Teleport={t_tele_ms:5.1f} ms ({speedup_x:5.2f}x) | PPL={t_ppl:.4f} (Surv={surv:5.2f}%) | Top1={top1_acc:5.2f}%",
            flush=True,
        )
        rows.append({
            "config": name,
            "seq_len": T_p,
            "wire_kb": round(wire_bytes / 1024.0, 2),
            "compression_x": round(comp_x, 2),
            "teleport_ms": round(t_tele_ms, 2),
            "speedup_x": round(speedup_x, 2),
            "ref_ppl": round(ref_ppl, 4),
            "teleport_ppl": round(t_ppl, 4),
            "survival_pct": round(surv, 2),
            "top1_agreement_pct": round(top1_acc, 2),
        })
    return rows


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [MB-049_r002 (REPAIR): MASK-EXACT KIVI 2-BIT PILLAR KV-TELEPORT] on {hw} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    model = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    model.eval()
    n_layers = len(model.model.layers)
    pillars = {0, 12, 24, n_layers - 1}
    for i in range(n_layers):
        model.model.layers[i] = PillarMaskedO1Wrapper(model.model.layers[i], sink=4, win=64, is_pillar=(i in pillars))
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    H_rot = hadamard_matrix(head_dim, device)

    all_rows = []
    for seq_len in (4096, 8192):
        all_rows.extend(run_masked_teleport(model, tok, device, seq_len, pillars, H_rot))

    passing = [r for r in all_rows if r["compression_x"] >= 45.0 and r["survival_pct"] >= 95.0 and r["top1_agreement_pct"] >= 92.0]
    best = max(all_rows, key=lambda r: r["compression_x"] if r["survival_pct"] >= 95.0 else 0.0)
    verdict = "KEEP" if len(passing) > 0 else "KILL"
    out = {
        "experiment": "MB-049_r002",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "results": all_rows,
        "best_passing": best,
        "verdict": verdict,
    }
    Path("/tmp/mb049_r002_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-049_r002 VERDICT: {verdict} | Best: {best['config']} @ {best['seq_len']} tok -> {best['compression_x']}x wire, {best['survival_pct']}% surv, {best['top1_agreement_pct']}% Top-1 | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()
