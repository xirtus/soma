#!/usr/bin/env python3
"""experiment_wave80_awk_stream_rsi.py — Wave 80 Colab Local Fast RSI Breakthrough:

Tests **MB-240 (Zero-Teacher POSIX `awk` Stream Text-Processing RSI on `1.55 GB Q4_1 3B`, `0` Human Labels!)**:
  - Uses deterministic `awk` execution (`subprocess.run(["awk", ...])`, `0` markdown fences, `0` prose)
    to self-play `AWK_TRAIN_8` -> `/tmp/rsi-awk-gen1-r4.soma_cart` (`124 KB`).
  - Evaluates on `AWK_UNSEEN_10` (column sum, threshold filter, frequency count, max value, CSV `-F,`
    projection, line numbering, regex filter, average, deduplication, field swap).
  - Keep Gate: `awk_unseen_10 >= 8/10 (80%+)` AND `core_drift_pct <= +0.15%`!
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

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

AWK_SYS = "Write ONLY the raw POSIX awk program (e.g. `{print $1}` — no `awk` command prefix, no outer quotes, no markdown fences, no explanations)."

# (prompt, extra_flags, stdin_text, expected_stdout)
AWK_TRAIN_8: List[Tuple[str, List[str], str, str]] = [
    ("Print the 2nd whitespace-separated column of each line.", [], "a 10\nb 20\n", "10\n20"),
    ("Print the sum of the 1st column as a single integer.", [], "3\n7\n5\n", "15"),
    ("Print lines where the 2nd column is greater than 50.", [], "x 40\ny 80\nz 51\n", "y 80\nz 51"),
    ("Print the number of fields (`NF`) on each line.", [], "a b\nx y z\n", "2\n3"),
    ("Print only lines containing `ERR`.", [], "OK 1\nERR 2\nOK 3\nERR 4\n", "ERR 2\nERR 4"),
    ("Using `-F,`, print the 2nd field of each CSV line.", ["-F,"], "a,100\nb,200\n", "100\n200"),
    ("Print each line prefixed with its 1-based line number and a colon (e.g. `1:foo`).", [], "foo\nbar\n", "1:foo\n2:bar"),
    ("Print the maximum integer in column 1.", [], "4\n19\n7\n", "19"),
]

AWK_UNSEEN_10: List[Tuple[str, List[str], str, str]] = [
    ("Print the sum of column 2 across all lines.", [], "a 12\nb 8\nc 5\n", "25"),
    ("Print lines where column 1 equals `ok`.", [], "ok 1\nno 2\nok 3\n", "ok 1\nok 3"),
    ("Print column 2 followed by a space and column 1 on each line.", [], "10 alpha\n20 beta\n", "alpha 10\nbeta 20"),
    ("Using `-F:`, print the 1st and 3rd fields separated by a space.", ["-F:"], "u1:x:100\nu2:y:200\n", "u1 100\nu2 200"),
    ("Print the total number of lines (`NR`) at the end.", [], "a\nb\nc\nd\n", "4"),
    ("Print unique lines in first-seen order (`!seen[$0]++`).", [], "red\nblue\nred\ngreen\nblue\n", "red\nblue\ngreen"),
    ("Print lines whose length is strictly greater than 4 characters.", [], "hi\nhello\nno\nworld!\n", "hello\nworld!"),
    ("Print the integer average of column 1 (`int(sum/NR)`).", [], "10\n20\n30\n", "20"),
    ("Skip the header (line 1) and print column 2 of the remaining lines.", [], "k v\na 5\nb 9\n", "5\n9"),
    ("Print the count of non-empty lines (`NF > 0`).", [], "x\n\ny\nz\n\n", "3"),
]


def run_awk_test(raw_prog: str, flags: List[str], stdin_txt: str, expected: str, allow_strip: bool = False) -> Tuple[bool, str]:
    txt = raw_prog.strip()
    if not txt:
        return False, "empty"
    if "```" in txt:
        if not allow_strip:
            return False, "markdown_fence"
        txt = "\n".join(ln for ln in txt.splitlines() if not ln.strip().startswith("```")).strip()
    if txt.startswith("awk "):
        return False, "no_awk_prefix_allowed"
    if (txt.startswith("'") and txt.endswith("'")) or (txt.startswith('"') and txt.endswith('"')):
        txt = txt[1:-1].strip()
    try:
        res = subprocess.run(["awk", *flags, txt], input=stdin_txt, capture_output=True, text=True, timeout=4)
        if res.returncode != 0:
            return False, (res.stderr or res.stdout).strip()[:120]
        got = "\n".join(ln.rstrip() for ln in res.stdout.strip().splitlines())
        exp = "\n".join(ln.rstrip() for ln in expected.strip().splitlines())
        if got == exp:
            return True, ""
        return False, f"expected={exp!r} got={got!r}"
    except Exception as exc:
        return False, str(exc)[:120]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 80 `MB-240` ZERO-TEACHER POSIX `awk` STREAM RSI on {hw}")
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
        return tok.apply_chat_template([{"role": "system", "content": AWK_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_awk10(tag: str) -> int:
        ok = 0
        for prompt, flags, sin, exp in AWK_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=80, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_awk_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), flags, sin, exp)[0]:
                ok += 1
        print(f"  [{tag} AWK_UNSEEN_10] {ok}/10 ({ok*10:.0f}%)", flush=True)
        return ok

    b_awk = eval_awk10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, flags, sin, exp) in enumerate(AWK_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=80, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            ok, err = run_awk_test(rg, flags, sin, exp)
            neg = f"```awk\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(f"{prompt}\n# Error: {err}\n# Output ONLY raw awk code like `{{print $1}}` with zero fences or `awk` prefix."), return_tensors="pt").to(device)
                for k_i in range(5):
                    si = id_p if k_i == 0 else inp
                    oc = host.generate(**si, max_new_tokens=80, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1]:], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if cand.startswith("awk "):
                        cand = cand[4:].strip()
                    if run_awk_test(cand, flags, sin, exp)[0]:
                        win = cand
                        break
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```awk\n{win}\n```"))

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.72, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-awk-gen1-r4.soma_cart")
    apply_svd_guarded_hive(host, base_weights, [load_soma_cart("/tmp/rsi-awk-gen1-r4.soma_cart", device)[0]], orthogonal=True)

    drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    a_awk = eval_awk10("Gen1")
    keep = (a_awk >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave80_awk_stream_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "core_drift_pct": round(drift, 4),
        "gen0_awk_unseen_10": b_awk,
        "gen1_awk_unseen_10": a_awk,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave80_awk_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 80 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | AWK={b_awk}/10 -> {a_awk}/10 | Drift={drift:+.4f}% | {out['elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
