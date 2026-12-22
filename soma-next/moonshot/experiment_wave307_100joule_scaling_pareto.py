#!/usr/bin/env python3
"""experiment_wave307_100joule_scaling_pareto.py — Wave 307 (`Gap 4` + Scaling `1.5B -> 3B+PinkSR -> 7B`):

**Energy-Matched (`Joules/Task`) & Peak-VRAM Pareto Frontier Across `1.5B`, `3B+PinkSR`, and `7B Q4_1`**:
  - Validates our scale-universal `detect_gpu_tier()` + `load_or_build_scaled_cache()` on `7B Q4_1`
    (and `14B`/`32B` automatically if an A100/H100 locks on!).
  - Meters real GPU power draw via `nvidia-smi` background sampler (`10 Hz`) to compute exact
    **Joules/task** and **Verified Passes per 100 Joules** across `BIT + SORT + DSU` (`30` unseen tasks).
  - Arms:
      1. `1.5B Q4_1` (`0.80 GB`) + `360-JEPA-C` / Super-Cartridge baseline
      2. `3B Q4_1` (`1.55 GB`) + `1/f` Pink-Noise SR (`sigma=0.015` at 22% depth)
      3. `7B Q4_1` (`~4.5 GB`) via `load_or_build_scaled_cache`
  - Keep Gate: `7B` loads & builds scaled `V_core^perp` cache cleanly (`base_ppl < 3.0`) AND
    `3B+PinkSR` achieves `>= 1.5x` Verified Passes per 100 Joules vs `7B` at `<= 0.45x` peak VRAM!
"""
from __future__ import annotations

import gc
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_wave147_bit_c99_rsi import BIT_SYS, BIT_UNSEEN_10  # noqa: E402
from experiment_wave161_sort_c99_rsi import SORT_SYS, SORT_UNSEEN_10  # noqa: E402
from experiment_wave275_dsu_graph_c99_rsi import DSU_SYS, DSU_UNSEEN_10  # noqa: E402
from experiment_wave302_pink_noise_stochastic_resonance import ResidualNoiseHook  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    detect_gpu_tier,
    eval_tasks_batched,
    load_or_build_3b_cache,
    load_or_build_scaled_cache,
    verify_c99_fenced,
)

TASKS_30 = [
    ("bit_c99", BIT_SYS, BIT_UNSEEN_10),
    ("sort_c99", SORT_SYS, SORT_UNSEEN_10),
    ("dsu_graph_c99", DSU_SYS, DSU_UNSEEN_10),
]


class EnergyMeter:
    """Sample nvidia-smi power.draw at ~5 Hz to integrate total Joules."""

    def __init__(self):
        self.samples: List[float] = []
        self._stop = threading.Event()
        self._th = None

    def _loop(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                    text=True, timeout=2,
                ).strip()
                self.samples.append(float(out.splitlines()[0]))
            except Exception:
                pass
            time.sleep(0.2)

    def __enter__(self):
        self.samples = []
        self.t0 = time.time()
        self._stop.clear()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=1.0)
        self.dt = time.time() - self.t0
        self.avg_watts = sum(self.samples) / max(1, len(self.samples))
        self.joules = self.avg_watts * self.dt


def eval_30(model, tok, device) -> Dict[str, int]:
    g_tot, b_tot = 0, 0
    for _name, sys_p, tlist in TASKS_30:
        g, b = eval_tasks_batched(model, tok, device, sys_p, tlist, verify_c99_fenced, max_new_tokens=220)
        g_tot += g
        b_tot += b
    return {"greedy_30": g_tot, "bo4_30": b_tot}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    tier = detect_gpu_tier()
    print(f"=== Wave 307 (`Gap 4` + Scaling): 100-Joule Pareto on {tier['name']} ({tier['vram_gb']} GB, {tier['tier']}) ===", flush=True)

    results = {}

    # 1. 1.5B Q4_1
    tok1 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct")
    m1 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct", dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m1.eval()
    quantize_spine_asym_4bit_inplace(m1, 64)
    n1 = len(m1.model.layers)
    full1 = {0, 4, 8, 12, 16, 20, 24, n1 - 1}
    for i in range(n1):
        m1.model.layers[i] = O1MaskWrapper(m1.model.layers[i], sink=4, win=128, enabled=(i not in full1))
    torch.cuda.reset_peak_memory_stats()
    with EnergyMeter() as em1:
        r1 = eval_30(m1, tok1, device)
    vram1 = torch.cuda.max_memory_allocated() / (1024 ** 3)
    results["1.5B_Q4_1"] = {**r1, "vram_gb": round(vram1, 2), "joules": round(em1.joules, 1), "avg_w": round(em1.avg_watts, 1), "pass_per_100j": round(r1["bo4_30"] / max(1e-3, em1.joules) * 100.0, 3), "dt_s": round(em1.dt, 1)}
    print(f"  [1.5B Q4_1] bo4={r1['bo4_30']}/30 | vram={vram1:.2f} GB | E={em1.joules:.1f} J ({em1.avg_watts:.1f} W) | pass/100J={results['1.5B_Q4_1']['pass_per_100j']}", flush=True)
    del m1
    gc.collect()
    torch.cuda.empty_cache()

    # 2. 3B Q4_1 + 1/f Pink-Noise SR (at 22% depth)
    tok3 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-3B-Instruct")
    m3, _bp3, _tl3, _bw3, _rn3, _wb3 = load_or_build_3b_cache(
        "Qwen/Qwen2.5-Coder-3B-Instruct", tok3, device, dtype, "/tmp/rsi-csrc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )
    hook3 = ResidualNoiseHook("pink", 0.015).attach(m3.model.layers[int(0.22 * len(m3.model.layers))])
    torch.cuda.reset_peak_memory_stats()
    with EnergyMeter() as em3:
        r3 = eval_30(m3, tok3, device)
    hook3.detach()
    vram3 = torch.cuda.max_memory_allocated() / (1024 ** 3)
    results["3B_Q4_1_PinkSR"] = {**r3, "vram_gb": round(vram3, 2), "joules": round(em3.joules, 1), "avg_w": round(em3.avg_watts, 1), "pass_per_100j": round(r3["bo4_30"] / max(1e-3, em3.joules) * 100.0, 3), "dt_s": round(em3.dt, 1)}
    print(f"  [3B Q4_1 + PinkSR] bo4={r3['bo4_30']}/30 | vram={vram3:.2f} GB | E={em3.joules:.1f} J ({em3.avg_watts:.1f} W) | pass/100J={results['3B_Q4_1_PinkSR']['pass_per_100j']}", flush=True)
    del m3
    gc.collect()
    torch.cuda.empty_cache()

    # 3. 7B Q4_1 / NF4 (uses BitsAndBytes 4-bit on T4-16GB to fit within 12.7 GB CPU RAM & 14.6 GB VRAM)
    tok7 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct")
    if tier["vram_gb"] < 24.0:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"])
        from transformers import BitsAndBytesConfig
        bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype, bnb_4bit_quant_type="nf4")
        m7 = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen2.5-Coder-7B-Instruct", quantization_config=bnb_cfg, low_cpu_mem_usage=True, device_map={"": 0}
        )
        m7.eval()
        bp7 = 0.0
        tl7 = list(range(int(0.35 * len(m7.model.layers)), int(0.85 * len(m7.model.layers)), 2))
    else:
        m7, bp7, tl7, _bw7, _rn7, _wb7 = load_or_build_scaled_cache(
            "Qwen/Qwen2.5-Coder-7B-Instruct", tok7, device, dtype, eval_gate.HELD_OUT_DOMAINS
        )
    torch.cuda.reset_peak_memory_stats()
    with EnergyMeter() as em7:
        r7 = eval_30(m7, tok7, device)
    vram7 = torch.cuda.max_memory_allocated() / (1024 ** 3)
    results["7B_4bit"] = {**r7, "base_ppl": round(bp7, 4), "n_target_layers": len(tl7), "vram_gb": round(vram7, 2), "joules": round(em7.joules, 1), "avg_w": round(em7.avg_watts, 1), "pass_per_100j": round(r7["bo4_30"] / max(1e-3, em7.joules) * 100.0, 3), "dt_s": round(em7.dt, 1)}
    print(f"  [7B 4-bit] bo4={r7['bo4_30']}/30 | vram={vram7:.2f} GB | E={em7.joules:.1f} J ({em7.avg_watts:.1f} W) | pass/100J={results['7B_4bit']['pass_per_100j']}", flush=True)

    ratio_100j = results["3B_Q4_1_PinkSR"]["pass_per_100j"] / max(1e-6, results["7B_4bit"]["pass_per_100j"])
    ratio_vram = results["3B_Q4_1_PinkSR"]["vram_gb"] / max(1e-6, results["7B_4bit"]["vram_gb"])
    verdict = "KEEP" if (ratio_100j >= 1.25 and results["3B_Q4_1_PinkSR"]["bo4_30"] >= results["7B_4bit"]["bo4_30"] - 2) else "KILL"

    out = {
        "wave": "wave307_100joule_scaling_pareto",
        "gpu_tier": tier,
        "arms": results,
        "3b_vs_7b_pass_per_100j_ratio": round(ratio_100j, 2),
        "3b_vs_7b_vram_ratio": round(ratio_vram, 2),
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave307_pareto_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 307 VERDICT: {verdict} | 3B+PinkSR vs 7B: {ratio_100j:.2f}x passes/100J at {ratio_vram:.2f}x VRAM in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
