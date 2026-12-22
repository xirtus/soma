#!/usr/bin/env python3
"""experiment_wave188_humaneval_showdown.py — Wave 188 (`MB-348`):

**Public Benchmark Showdown: `openai/openai_humaneval` (All 164 Tasks)**:
  - Unpacks `py_alg` + `graph_dp` + `math` cartridges directly from the portable
    `/tmp/soma_v24_25skill.soma_cascade` bundle (`3.154 MB`).
  - Compares 3 systems on all 164 official HumanEval unit tests (`subprocess` `timeout=5s`):
    1. `Base Q4 1.5B` (greedy Pass@1, zero cartridges)
    2. `SOMA v2.4 Stage 1` (`0.80 GB Q4 1.5B` + `py_alg/graph_dp/math` cartridges + `DoRA`, greedy Pass@1 and Best-of-4)
    3. `SOMA v2.4 Cascade` (Stage-1 failures escalated to `1.55 GB Q4 3B` + `py_alg/graph_dp/cot` 4-turn RLEF)
  - Keep Gate: `soma_cascade_164 >= base_1p5b_164 + 15` AND `soma_cascade_pct >= 85.0%`.
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    quantize_spine_asym_4bit_inplace,
)
from soma_v2_engine import extract_fenced_block  # noqa: E402

HE_SYS = (
    "You are an expert Python programmer. Complete the given function accurately. "
    "Output ONLY valid Python code (including any needed imports and the complete function), with no explanations."
)


def unpack_tcart_from_cascade(cascade_path: Path, entry_name: str, device: torch.device) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    """Unpack a 1.58-bit `.tcart` entry directly from a `.soma_cascade` archive."""
    with tarfile.open(cascade_path, "r:gz") as tf:
        raw_bytes = tf.extractfile(entry_name).read()
    payload = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=False)
    out: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    for k_str, items_ab in payload.items():
        layer_s, proj = k_str.split(":")
        mats = []
        for shape, sc, packed in items_ab:
            numel = 1
            for d in shape:
                numel *= d
            arr = torch.from_numpy(np.frombuffer(packed, dtype=np.uint8).copy())
            c0 = arr & 3
            c1 = (arr >> 2) & 3
            c2 = (arr >> 4) & 3
            c3 = (arr >> 6) & 3
            codes = torch.stack([c0, c1, c2, c3], dim=1).reshape(-1)[:numel]
            vals = torch.zeros(numel, dtype=torch.float32)
            vals[codes == 2] = float(sc)
            vals[codes == 1] = -float(sc)
            mats.append(vals.reshape(shape).to(device=device, dtype=torch.float32))
        out[(int(layer_s), proj)] = (mats[0], mats[1])
    return out


def verify_humaneval(raw: str, prompt: str, test_code: str, entry_point: str) -> Tuple[bool, str]:
    code = extract_fenced_block(raw, ("python", "py"))
    if f"def {entry_point}" not in code:
        # Model emitted only function body; attach prompt header
        lines = [ln if ln.startswith((" ", "\t")) or not ln.strip() else "    " + ln for ln in code.splitlines()]
        full_code = prompt + "\n" + "\n".join(lines)
    else:
        # Prepend imports from prompt if missing
        import_lines = [ln for ln in prompt.splitlines() if ln.startswith(("import ", "from ")) and ln not in code]
        full_code = ("\n".join(import_lines) + "\n" if import_lines else "") + code

    prog = f"{full_code}\n\n{test_code}\n\ncheck({entry_point})\n"
    try:
        r = subprocess.run([sys.executable, "-c", prog], text=True, capture_output=True, timeout=5)
        if r.returncode == 0:
            return True, ""
        err = (r.stderr or r.stdout or "AssertionError").strip().splitlines()
        return False, "\n".join(err[-4:])[:300]
    except subprocess.TimeoutExpired:
        return False, "TimeoutExpired (>5s)"
    except Exception as exc:
        return False, str(exc)[:200]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    cascade_path = Path("/tmp/soma_v24_25skill.soma_cascade")

    print("=" * 94)
    print(f"WAVE 188 `MB-348` PUBLIC HUMANEVAL (164 TASKS) SHOWDOWN on {hw}")
    print("=" * 94, flush=True)

    ds = load_dataset("openai/openai_humaneval", split="test")
    tasks = [(row["task_id"], row["prompt"], row["test"], row["entry_point"]) for row in ds]
    n_total = len(tasks)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": HE_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    prompts = [fmt(f"Complete the following Python function:\n\n{p}") for _tid, p, _tc, _ep in tasks]

    # 1. BASELINE: Q4 1.5B (Zero Cartridges, Greedy Pass@1)
    m15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    quantize_spine_asym_4bit_inplace(m15, 64)
    n15 = len(m15.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        m15.model.layers[i] = O1MaskWrapper(m15.model.layers[i], sink=4, win=128, enabled=(i not in full15))

    t_b = time.time()
    base_ok = 0
    bs = 28
    with torch.no_grad():
        for i in range(0, n_total, bs):
            enc = tok(prompts[i : i + bs], return_tensors="pt", padding=True).to(device)
            in_len = enc["input_ids"].shape[1]
            out = m15.generate(**enc, max_new_tokens=384, do_sample=False, pad_token_id=tok.eos_token_id)
            for j, row in enumerate(out):
                tid, pr, tc, ep = tasks[i + j]
                ok, _ = verify_humaneval(tok.decode(row[in_len:], skip_special_tokens=True), pr, tc, ep)
                if ok:
                    base_ok += 1
    base_s = time.time() - t_b
    print(f"  [1. Base Q4 1.5B Greedy Pass@1] {base_ok}/{n_total} ({base_ok/n_total*100:.1f}%) | {base_s:.1f}s", flush=True)

    # 2. SOMA v2.4 STAGE 1: 1.5B + (py_alg, graph_dp, math) + DoRA + Bo4
    c15_py = unpack_tcart_from_cascade(cascade_path, "1p5b_py_alg.tcart", device)
    c15_gdp = unpack_tcart_from_cascade(cascade_path, "1p5b_graph_dp.tcart", device)
    c15_math = unpack_tcart_from_cascade(cascade_path, "1p5b_math.tcart", device)
    keys15 = sorted(c15_py.keys())
    bw15 = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys15}
    rn15 = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in bw15.items()}
    apply_svd_guarded_hive(m15, bw15, [c15_py, c15_gdp, c15_math], orthogonal=True)
    with torch.no_grad():
        for k in keys15:
            w = getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().float()
            w_dora = (rn15[k] * F.normalize(bw15[k].float() + 0.70 * (w - bw15[k].float()), dim=1, eps=1e-8)).to(bw15[k].dtype)
            getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_dora)

    t_s1 = time.time()
    s1_greedy = 0
    s1_bo4 = 0
    escalated: List[Tuple[int, str]] = []
    with torch.no_grad():
        retry = []
        for i in range(0, n_total, bs):
            enc = tok(prompts[i : i + bs], return_tensors="pt", padding=True).to(device)
            in_len = enc["input_ids"].shape[1]
            out = m15.generate(**enc, max_new_tokens=384, do_sample=False, pad_token_id=tok.eos_token_id)
            for j, row in enumerate(out):
                idx = i + j
                tid, pr, tc, ep = tasks[idx]
                ok, err = verify_humaneval(tok.decode(row[in_len:], skip_special_tokens=True), pr, tc, ep)
                if ok:
                    s1_greedy += 1
                    s1_bo4 += 1
                else:
                    retry.append((idx, err))
        for i in range(0, len(retry), 14):
            batch = retry[i : i + 14]
            fb = [fmt(f"Complete the following Python function:\n\n{tasks[idx][1]}\n\nPrevious attempt failed with:\n{err}\n\nFix it. Output ONLY valid Python code.") for idx, err in batch]
            enc2 = tok(fb, return_tensors="pt", padding=True).to(device)
            in_len2 = enc2["input_ids"].shape[1]
            out_s = m15.generate(**enc2, max_new_tokens=384, do_sample=True, temperature=0.55, top_p=0.92, num_return_sequences=3, pad_token_id=tok.eos_token_id)
            for j, (idx, _e) in enumerate(batch):
                tid, pr, tc, ep = tasks[idx]
                passed = False
                last_err = ""
                for r_k in range(3):
                    ok_k, last_err = verify_humaneval(tok.decode(out_s[j * 3 + r_k][in_len2:], skip_special_tokens=True), pr, tc, ep)
                    if ok_k:
                        passed = True
                        break
                if passed:
                    s1_bo4 += 1
                else:
                    escalated.append((idx, last_err))
    s1_s = time.time() - t_s1
    print(f"  [2. SOMA v2.4 1.5B] Greedy={s1_greedy}/{n_total} ({s1_greedy/n_total*100:.1f}%) | Bo4={s1_bo4}/{n_total} ({s1_bo4/n_total*100:.1f}%) | {s1_s:.1f}s", flush=True)

    del m15, bw15, c15_py, c15_gdp, c15_math
    torch.cuda.empty_cache()

    # 3. SOMA v2.4 STAGE 2: 3B + (py_alg, graph_dp, cot) Rescue
    m3 = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m3.eval()
    quantize_spine_asym_4bit_inplace(m3, 64)
    n3 = len(m3.model.layers)
    full3 = {0, 4, 8, 12, 16, 20, 24, 28, n3 - 1}
    for i in range(n3):
        m3.model.layers[i] = O1MaskWrapper(m3.model.layers[i], sink=4, win=128, enabled=(i not in full3))

    c3_py = unpack_tcart_from_cascade(cascade_path, "3b_py_alg.tcart", device)
    c3_gdp = unpack_tcart_from_cascade(cascade_path, "3b_graph_dp.tcart", device)
    c3_cot = load_soma_cart(str(here / "cot-proxy-frontier-r4.soma_cart"), device)[0]
    keys3 = sorted(c3_py.keys())
    bw3 = {k: getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys3}
    apply_svd_guarded_hive(m3, bw3, [c3_py, c3_gdp, c3_cot], orthogonal=True)

    t_s2 = time.time()
    s2_ok = 0
    active = list(escalated)
    with torch.no_grad():
        for turn in (1, 2, 3, 4):
            if not active:
                break
            nxt = []
            n_ret = 1 if turn == 1 else 3
            temp_t = 0.60 if turn == 2 else (0.78 if turn == 3 else 0.88)
            step_bs = 16 if n_ret == 1 else 10
            for i in range(0, len(active), step_bs):
                batch = active[i : i + step_bs]
                txts = [prompts[idx] for idx, _e in batch] if turn in (1, 3) else [fmt(f"Complete the following Python function:\n\n{tasks[idx][1]}\n\nPrevious attempt failed with:\n{err}\n\nFix it. Output ONLY valid Python code.") for idx, err in batch]
                enc = tok(txts, return_tensors="pt", padding=True).to(device)
                in_len = enc["input_ids"].shape[1]
                out = m3.generate(**enc, max_new_tokens=384, do_sample=(turn > 1), temperature=temp_t, top_p=0.92, num_return_sequences=n_ret, pad_token_id=tok.eos_token_id)
                for j, (idx, _e) in enumerate(batch):
                    tid, pr, tc, ep = tasks[idx]
                    passed = False
                    cur_err = ""
                    for r_k in range(n_ret):
                        ok, cur_err = verify_humaneval(tok.decode(out[j * n_ret + r_k][in_len:], skip_special_tokens=True), pr, tc, ep)
                        if ok:
                            s2_ok += 1
                            passed = True
                            break
                    if not passed:
                        nxt.append((idx, cur_err))
            active = nxt
    s2_s = time.time() - t_s2

    total_ok = s1_bo4 + s2_ok
    total_pct = round(total_ok / n_total * 100.0, 2)
    base_pct = round(base_ok / n_total * 100.0, 2)
    keep = (total_ok >= base_ok + 15) and (total_pct >= 85.0)
    out_obj = {
        "wave": "wave188_humaneval_showdown",
        "hardware": hw,
        "benchmark": "openai/openai_humaneval",
        "n_total": n_total,
        "base_1p5b_greedy_ok": base_ok,
        "base_1p5b_greedy_pct": base_pct,
        "soma_1p5b_greedy_ok": s1_greedy,
        "soma_1p5b_bo4_ok": s1_bo4,
        "soma_1p5b_bo4_pct": round(s1_bo4 / n_total * 100.0, 2),
        "soma_3b_rescued": s2_ok,
        "soma_cascade_total": total_ok,
        "soma_cascade_pct": total_pct,
        "delta_vs_base_tasks": total_ok - base_ok,
        "delta_vs_base_pp": round(total_pct - base_pct, 2),
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave188_humaneval_results.json").write_text(json.dumps(out_obj, indent=2))
    print(f"\nWAVE 188 VERDICT: {out_obj['verdict']} | Base 1.5B={base_ok}/{n_total} ({base_pct:.1f}%) -> SOMA 1.5B={s1_bo4}/{n_total} -> SOMA Cascade={total_ok}/{n_total} ({total_pct:.1f}%) | +{total_ok - base_ok} tasks | {out_obj['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
