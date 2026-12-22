#!/usr/bin/env python3
"""experiment_wave133_r002_multifile_fileblock.py — Wave 133_r002 Repair (`MB-293_r002`):

Repairs Wave 133's `2/10` JSON-escaping failure on `REPO_10` by switching to **Aider-style
raw `# === FILE: <name> ===` blocks** (zero JSON escaping!) + `DoRA` Row-Norm Lock:
  - Keep Gate: `cascade_total_10 >= 8/10 (80%+)`!
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave133_multifile_repo_cascade import REPO_10  # noqa: E402

FILE_SYS = (
    "You are an expert Python engineer. Output ONLY the fixed file(s) using exact headers:\n"
    "=== FILE: filename.py ===\n<complete Python code>\n"
    "No markdown fences, no explanations."
)


def verify_fileblock_patch(files: Dict[str, str], test_code: str, raw: str) -> Tuple[bool, str]:
    cleaned = "\n".join(ln for ln in raw.splitlines() if not ln.strip().startswith("```"))
    parts = re.split(r"===\s*FILE:\s*([^\s=]+)\s*===", cleaned)
    if len(parts) < 3:
        return False, "Missing === FILE: filename.py === header."
    merged = dict(files)
    applied = 0
    for i in range(1, len(parts) - 1, 2):
        fn = parts[i].strip()
        code = parts[i + 1].lstrip("\n")
        if fn in merged and code.strip():
            merged[fn] = code
            applied += 1
    if applied == 0:
        return False, "No valid repo filename matched."
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        for fn, code in merged.items():
            (tp / fn).write_text(code)
        (tp / "test_repo.py").write_text(test_code)
        p = subprocess.run([sys.executable, str(tp / "test_repo.py")], cwd=td, capture_output=True, text=True, timeout=5)
        if p.returncode == 0 and "PASS" in p.stdout:
            return True, ""
        return False, (p.stderr or p.stdout or f"rc={p.returncode}")[-300:]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 133_r002 `MB-293_r002` FILE-BLOCK MULTI-FILE REPO CASCADE on {hw}")
    print("=" * 94, flush=True)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)

    def fmt(files: Dict[str, str], hint: str, err: str = "") -> str:
        repo_str = "\n\n".join(f"=== FILE: {fn} ===\n{code.strip()}" for fn, code in files.items())
        usr = f"{repo_str}\n\nFailing test: {hint}"
        if err:
            usr += f"\nPrevious patch failed with:\n{err}\nFix it."
        return tok.apply_chat_template([{"role": "system", "content": FILE_SYS}, {"role": "user", "content": usr}], tokenize=False, add_generation_prompt=True)

    m15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    quantize_spine_asym_4bit_inplace(m15, 64)
    n15 = len(m15.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        m15.model.layers[i] = O1MaskWrapper(m15.model.layers[i], sink=4, win=128, enabled=(i not in full15))

    c_py = load_soma_cart("/tmp/rsi-pyalg-1p5b-gen1-r4.soma_cart", device)[0]
    bw15 = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in c_py.keys()}
    apply_svd_guarded_hive(m15, bw15, [c_py], orthogonal=True)

    s1_ok = 0
    escalated = []
    with torch.no_grad():
        for idx, (files, tcode, hint) in enumerate(REPO_10):
            ids = tok(fmt(files, hint), return_tensors="pt").input_ids.to(device)
            out = m15.generate(ids, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
            ok, err = verify_fileblock_patch(files, tcode, tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True))
            if ok:
                s1_ok += 1
            else:
                ids2 = tok(fmt(files, hint, err), return_tensors="pt").input_ids.to(device)
                out2 = m15.generate(ids2, max_new_tokens=220, do_sample=True, temperature=0.45, top_p=0.92, pad_token_id=tok.eos_token_id)
                ok2, err2 = verify_fileblock_patch(files, tcode, tok.decode(out2[0][ids2.shape[1]:], skip_special_tokens=True))
                if ok2:
                    s1_ok += 1
                else:
                    escalated.append((idx, err2))
    print(f"  [Stage 1: 0.80 GB 1.5B] {s1_ok}/10 | Escalating={len(escalated)}", flush=True)
    del m15, bw15, c_py
    torch.cuda.empty_cache()

    s2_ok = 0
    if escalated:
        m3 = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
        m3.eval()
        quantize_spine_asym_4bit_inplace(m3, 64)
        n3 = len(m3.model.layers)
        full3 = {0, 4, 8, 12, 16, 20, 24, 28, n3 - 1}
        for i in range(n3):
            m3.model.layers[i] = O1MaskWrapper(m3.model.layers[i], sink=4, win=128, enabled=(i not in full3))
        c_py3 = load_soma_cart("/tmp/rsi-cross-lang-py-rs-r4.soma_cart", device)[0]
        bw3 = {k: getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in c_py3.keys()}
        apply_svd_guarded_hive(m3, bw3, [c_py3], orthogonal=True)

        with torch.no_grad():
            for idx, prev_err in escalated:
                files, tcode, hint = REPO_10[idx]
                cur_err = prev_err
                for turn in (1, 2, 3):
                    p_txt = fmt(files, hint) if turn == 1 else fmt(files, hint, cur_err)
                    ids = tok(p_txt, return_tensors="pt").input_ids.to(device)
                    out = m3.generate(ids, max_new_tokens=220, do_sample=(turn > 1), temperature=0.55 if turn > 1 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    ok, cur_err = verify_fileblock_patch(files, tcode, tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True))
                    if ok:
                        s2_ok += 1
                        break

    tot = s1_ok + s2_ok
    keep = tot >= 8
    out = {
        "wave": "wave133_r002_multifile_fileblock",
        "hardware": hw,
        "stage1_1p5b_10": s1_ok,
        "stage2_3b_rescued": s2_ok,
        "cascade_total_10": tot,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave133_r002_repo_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 133_r002 VERDICT: {out['verdict']} | 1.5B={s1_ok}/10 | 3B_rescued={s2_ok}/{len(escalated)} | Total={tot}/10 | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
