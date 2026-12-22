#!/usr/bin/env python3
"""experiment_wave302_pink_noise_stochastic_resonance.py — Wave 302 (`CREA-M4`):

**1/f Pink-Noise Stochastic Resonance in Early Residual Stream of Q4_1 3B**:
  - Hypothesis (`CREA-M4`): When `1.55 GB Q4_1 3B` gets trapped in wrong high-confidence
    quantization attractors on tricky algorithmic/insight tasks, calibrated `1/f` pink noise
    injected at Layer 8 (`eta_pink(sigma)`) lifts sub-threshold associations over the
    nonlinear decision boundary (Stochastic Resonance) while preserving syntactic coherence
    better than i.i.d. white noise or high softmax temperature.
  - Panel (40 unseen C99 algorithmic insight tasks on base Q4_1 3B):
      `BIT_UNSEEN_10` + `SORT_UNSEEN_10` + `DSU_UNSEEN_10` + `ARENA_UNSEEN_10`.
  - Arms:
      1. Baseline (`sigma = 0.0`, greedy + Bo4 `T=0.7`)
      2. White Gaussian Noise SR (`sigma in [0.005, 0.015, 0.03]`, Layer 8)
      3. `1/f` Pink Noise SR (`sigma in [0.005, 0.015, 0.03]`, Layer 8)
      4. High-Temp Softmax Control (`T=1.05`, Bo4)
  - Keep Gate: `pink_best_bo4 >= max(baseline_bo4, white_best_bo4, temp_bo4) + 2` (`>= +5 pp`)
    OR `pink_best_greedy >= baseline_greedy + 2`.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_wave147_bit_c99_rsi import BIT_SYS, BIT_UNSEEN_10  # noqa: E402
from experiment_wave161_sort_c99_rsi import SORT_SYS, SORT_UNSEEN_10  # noqa: E402
from experiment_wave207_arena_alloc_c99_rsi import ARENA_SYS, ARENA_UNSEEN_10  # noqa: E402
from experiment_wave275_dsu_graph_c99_rsi import DSU_SYS, DSU_UNSEEN_10  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    eval_tasks_batched,
    load_or_build_3b_cache,
    verify_c99_fenced,
)


def make_pink_noise_like(x: torch.Tensor, step_idx: int) -> torch.Tensor:
    """Generate unit-variance 1/f pink noise along hidden/sequence dimensions."""
    # Shape: [B, S, D]
    bsz, seqlen, dim = x.shape
    white = torch.randn((bsz, seqlen, dim), device=x.device, dtype=torch.float32)
    freqs = torch.fft.rfftfreq(dim, d=1.0, device=x.device)
    scale = torch.ones_like(freqs)
    scale[1:] = 1.0 / torch.sqrt(freqs[1:] * dim)
    spec = torch.fft.rfft(white, dim=-1) * scale
    pink = torch.fft.irfft(spec, n=dim, dim=-1)
    # Normalize per-token to exact unit std
    std = pink.std(dim=-1, keepdim=True).clamp(min=1e-6)
    pink = pink / std
    # Add slow temporal 1/f drift across decoding steps when S==1
    if seqlen == 1 and step_idx > 0:
        phase = math.sin(step_idx * 0.23) * 0.25 + math.sin(step_idx * 0.07) * 0.25
        pink = pink * (1.0 + 0.15 * phase)
    return pink.to(x.dtype)


class ResidualNoiseHook:
    def __init__(self, mode: str, sigma: float):
        self.mode = mode  # "none" | "white" | "pink"
        self.sigma = sigma
        self.step = 0
        self.handle = None

    def __call__(self, module, inputs, output):
        if self.mode == "none" or self.sigma <= 0.0:
            return output
        if isinstance(output, tuple):
            h = output[0]
            rest = output[1:]
        else:
            h = output
            rest = None

        with torch.no_grad():
            rms = h.float().pow(2).mean(dim=-1, keepdim=True).sqrt().to(h.dtype)
            if self.mode == "white":
                noise = torch.randn_like(h)
            elif self.mode == "pink":
                noise = make_pink_noise_like(h, self.step)
            else:
                noise = torch.zeros_like(h)
            self.step += 1
            h_noisy = h + (self.sigma * rms) * noise

        if rest is not None:
            return (h_noisy,) + rest
        return h_noisy

    def attach(self, layer_module):
        self.step = 0
        self.handle = layer_module.register_forward_hook(self)
        return self

    def detach(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


@torch.no_grad()
def eval_high_temp_bo4(
    model,
    tok,
    device: torch.device,
    sys_prompt: str,
    tasks: List[Tuple[str, str]],
    temperature: float = 1.05,
    max_new_tokens: int = 220,
) -> int:
    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p, _ in tasks
    ]
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    in_len = enc["input_ids"].shape[1]
    passed = [False] * len(tasks)
    for _ in range(4):
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            pad_token_id=tok.pad_token_id,
        )
        for idx in range(len(tasks)):
            if passed[idx]:
                continue
            txt = tok.decode(out[idx, in_len:], skip_special_tokens=True)
            ok, _ = verify_c99_fenced(txt, tasks[idx][1])
            if ok:
                passed[idx] = True
    tok.padding_side = old_side
    return sum(passed)


def eval_panel(model, tok, device, hook: ResidualNoiseHook | None = None) -> Dict[str, int]:
    arms = [
        ("bit_c99", BIT_SYS, BIT_UNSEEN_10),
        ("sort_c99", SORT_SYS, SORT_UNSEEN_10),
        ("dsu_graph_c99", DSU_SYS, DSU_UNSEEN_10),
        ("arena_alloc_c99", ARENA_SYS, ARENA_UNSEEN_10),
    ]
    total_g, total_bo4 = 0, 0
    per_arm = {}
    if hook is not None:
        hook.attach(model.model.layers[8])
    try:
        for name, sys_p, tasks in arms:
            g, bo4 = eval_tasks_batched(model, tok, device, sys_p, tasks, verify_c99_fenced, max_new_tokens=220)
            total_g += g
            total_bo4 += bo4
            per_arm[name] = {"greedy": g, "bo4": bo4}
    finally:
        if hook is not None:
            hook.detach()
    return {"total_greedy_40": total_g, "total_bo4_40": total_bo4, "per_arm": per_arm}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    print(f"=== Wave 302 (`CREA-M4`): 1/f Pink-Noise Stochastic Resonance on {device} ===", flush=True)

    host_id = "Qwen/Qwen2.5-Coder-3B-Instruct"
    tok = AutoTokenizer.from_pretrained(host_id)
    model, _base_ppl, _target_layers, _base_weights, _row_norms, _wide_basis = load_or_build_3b_cache(
        host_id, tok, device, dtype, "/tmp/rsi-csrc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )
    model.eval()

    print("\n--- Arm A: Baseline (sigma=0.0) ---", flush=True)
    base_res = eval_panel(model, tok, device, hook=None)
    print(f"  [Baseline] greedy={base_res['total_greedy_40']}/40 | bo4={base_res['total_bo4_40']}/40", flush=True)

    sigmas = [0.005, 0.015, 0.03]
    white_results = {}
    for sig in sigmas:
        res = eval_panel(model, tok, device, hook=ResidualNoiseHook("white", sig))
        white_results[str(sig)] = res
        print(f"  [White sigma={sig}] greedy={res['total_greedy_40']}/40 | bo4={res['total_bo4_40']}/40", flush=True)

    pink_results = {}
    for sig in sigmas:
        res = eval_panel(model, tok, device, hook=ResidualNoiseHook("pink", sig))
        pink_results[str(sig)] = res
        print(f"  [Pink sigma={sig}] greedy={res['total_greedy_40']}/40 | bo4={res['total_bo4_40']}/40", flush=True)

    print("\n--- Arm D: High-Temp Softmax Control (T=1.05, Bo4) ---", flush=True)
    temp_bo4 = 0
    for _, sys_p, tasks in [
        ("bit_c99", BIT_SYS, BIT_UNSEEN_10),
        ("sort_c99", SORT_SYS, SORT_UNSEEN_10),
        ("dsu_graph_c99", DSU_SYS, DSU_UNSEEN_10),
        ("arena_alloc_c99", ARENA_SYS, ARENA_UNSEEN_10),
    ]:
        temp_bo4 += eval_high_temp_bo4(model, tok, device, sys_p, tasks, temperature=1.05)
    print(f"  [High-Temp T=1.05] bo4={temp_bo4}/40", flush=True)

    best_white_bo4 = max(r["total_bo4_40"] for r in white_results.values())
    best_white_g = max(r["total_greedy_40"] for r in white_results.values())
    best_pink_bo4 = max(r["total_bo4_40"] for r in pink_results.values())
    best_pink_g = max(r["total_greedy_40"] for r in pink_results.values())

    verdict = (
        "KEEP"
        if (
            best_pink_bo4 >= max(base_res["total_bo4_40"], best_white_bo4, temp_bo4) + 2
            or best_pink_g >= max(base_res["total_greedy_40"], best_white_g) + 2
        )
        else "KILL"
    )

    out = {
        "wave": "wave302_pink_noise_sr",
        "baseline": base_res,
        "white_results": white_results,
        "pink_results": pink_results,
        "high_temp_bo4_40": temp_bo4,
        "best_white_bo4": best_white_bo4,
        "best_pink_bo4": best_pink_bo4,
        "best_pink_greedy": best_pink_g,
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave302_pink_sr_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 302 VERDICT: {verdict} | pink_bo4={best_pink_bo4}/40 (greedy={best_pink_g}/40) vs base={base_res['total_bo4_40']}/40, white={best_white_bo4}/40, temp={temp_bo4}/40 in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
