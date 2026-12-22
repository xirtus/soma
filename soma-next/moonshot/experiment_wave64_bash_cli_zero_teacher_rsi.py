#!/usr/bin/env python3
"""experiment_wave64_bash_cli_zero_teacher_rsi.py — Wave 64 Colab Local Fast RSI Breakthrough:

Tests **MB-224 (Zero-Teacher POSIX Shell / Bash CLI Pipeline RSI on `1.55 GB Q4_1 3B`, `0` Human Labels!)**:
  - Uses deterministic `bash -c` execution in an isolated temp directory with real input files
    to self-play `BASH_TRAIN_8` -> `/tmp/rsi-bash-gen1-r4.soma_cart` (`124 KB`).
  - Evaluates on `BASH_UNSEEN_10` (`grep`, `awk`, `sed`, `sort`, `uniq`, `wc`, `cut`, `tr`, `head`, `paste`).
  - Keep Gate: `bash_unseen_10 >= 7/10 (70%+)` AND `core_drift_pct <= +0.15%`!
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)

BASH_SYS = "Output ONLY a single-line POSIX bash command (no markdown fences, no backticks, no explanations) that reads the specified file(s) and prints the exact expected output to stdout."

BASH_TRAIN_8: List[Tuple[str, Dict[str, str], str]] = [
    ("Count the number of lines in `data.txt` (print just the integer).", {"data.txt": "a\nb\nc\nd\n"}, "4"),
    ("Print unique lines from `items.txt` sorted alphabetically.", {"items.txt": "pear\napple\npear\nbanana\n"}, "apple\nbanana\npear"),
    ("Extract column 2 from comma-separated `users.csv` (no header).", {"users.csv": "1,alice,eng\n2,bob,ops\n"}, "alice\nbob"),
    ("Print lines from `app.log` containing 'ERROR'.", {"app.log": "INFO ok\nERROR fail\nWARN low\nERROR timeout\n"}, "ERROR fail\nERROR timeout"),
    ("Replace every occurrence of 'foo' with 'bar' in `text.txt`.", {"text.txt": "foo 1\nfoo 2\n"}, "bar 1\nbar 2"),
    ("Convert all lowercase letters in `msg.txt` to uppercase.", {"msg.txt": "hello world\n"}, "HELLO WORLD"),
    ("Print the first 2 lines of `nums.txt`.", {"nums.txt": "10\n20\n30\n40\n"}, "10\n20"),
    ("Sum all integers (one per line) in `vals.txt`.", {"vals.txt": "10\n25\n15\n"}, "50"),
]

BASH_UNSEEN_10: List[Tuple[str, Dict[str, str], str]] = [
    ("Sort `scores.txt` numerically in descending order.", {"scores.txt": "9\n100\n25\n"}, "100\n25\n9"),
    ("Print only the 3rd space-delimited field from `rows.txt`.", {"rows.txt": "a b 10\nc d 20\n"}, "10\n20"),
    ("Count how many lines in `srv.log` contain '500' (print just the integer).", {"srv.log": "200 ok\n500 err\n500 crash\n404 miss\n"}, "2"),
    ("Print lines from `a.txt` that do NOT contain 'debug'.", {"a.txt": "init\ndebug x\nready\n"}, "init\nready"),
    ("Print the last 2 lines of `tail.txt`.", {"tail.txt": "w\nx\ny\nz\n"}, "y\nz"),
    ("Join lines of `col1.txt` and `col2.txt` side-by-side separated by a tab.", {"col1.txt": "a\nb\n", "col2.txt": "1\n2\n"}, "a\t1\nb\t2"),
    ("Delete all blank/empty lines from `raw.txt`.", {"raw.txt": "one\n\ntwo\n\nthree\n"}, "one\ntwo\nthree"),
    ("Print each unique word-line and its frequency from `w.txt` sorted by frequency descending? Wait: print unique lines from `w.txt` prefixed by no counts, just count total unique lines in `w.txt` (integer only).", {"w.txt": "x\ny\nx\nz\ny\n"}, "3"),
    ("Print the sum of column 2 in whitespace-separated `sales.txt`.", {"sales.txt": "jan 12\nfeb 18\nmar 30\n"}, "60"),
    ("Reverse the line order of `seq.txt`.", {"seq.txt": "first\nsecond\nthird\n"}, "third\nsecond\nfirst"),
]


def run_bash_test(raw_cmd: str, files: Dict[str, str], expected: str) -> Tuple[bool, str]:
    if "```" in raw_cmd or "\n" in raw_cmd.strip():
        return False, "format_violation"
    cmd = raw_cmd.strip()
    if not cmd:
        return False, "empty_cmd"
    try:
        with tempfile.TemporaryDirectory() as td:
            for fn, content in files.items():
                (Path(td) / fn).write_text(content)
            proc = subprocess.run(["bash", "-c", cmd], cwd=td, capture_output=True, text=True, timeout=4)
            if proc.returncode != 0:
                return False, (proc.stderr or proc.stdout).strip()[:120]
            got = proc.stdout.strip()
            if got == expected.strip():
                return True, ""
            return False, f"expected={expected!r}, got={got!r}"
    except Exception as exc:
        return False, str(exc)[:120]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 64 `MB-224` ZERO-TEACHER POSIX BASH CLI PIPELINE RSI on {hw}")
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
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_game.keys()
    }
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": BASH_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_bash10(tag: str) -> int:
        ok = 0
        for prompt, files, exp in BASH_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_bash_test(tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), files, exp)[0]:
                ok += 1
        print(f"  [{tag} BASH_UNSEEN_10] {ok}/10 ({ok*10:.0f}%)", flush=True)
        return ok

    b_sh = eval_bash10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, files, exp) in enumerate(BASH_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            ok, err = run_bash_test(rg, files, exp)
            neg = f"```bash\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(f"{prompt}\nError: {err}. Output ONLY the single-line bash command."), return_tensors="pt").to(device)
                for k_i in range(4):
                    si = id_p if k_i == 0 else inp
                    oc = host.generate(**si, max_new_tokens=96, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1] :], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_bash_test(cand, files, exp)[0]:
                        win = cand
                        break
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```bash\n{win}\n```"))

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.72, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-bash-gen1-r4.soma_cart")
    apply_svd_guarded_hive(host, base_weights, [load_soma_cart("/tmp/rsi-bash-gen1-r4.soma_cart", device)[0]], orthogonal=True)

    drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    a_sh = eval_bash10("Gen1")
    keep = (a_sh >= 7) and (drift <= 0.15)
    out = {
        "wave": "wave64_bash_cli_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "base_bash_10": b_sh,
        "after_bash_10": a_sh,
        "core_drift_pct": round(drift, 4),
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave64_bash_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 64 VERDICT: {out['verdict']} | Bash={b_sh}->{a_sh}/10 | Drift={drift:+.4f}% | {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
