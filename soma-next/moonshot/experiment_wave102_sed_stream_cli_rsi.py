#!/usr/bin/env python3
"""experiment_wave102_sed_stream_cli_rsi.py — Wave 102 Colab Local Fast RSI Breakthrough:

Tests **MB-262 (Zero-Teacher POSIX `sed` Stream-Editor CLI RSI on `1.55 GB Q4_1 3B`, `0` Human Labels!)**:
  - Uses deterministic `sed` execution (`subprocess.run(["sed", ...])`, `0` markdown fences, `0` prose)
    to self-play `SED_TRAIN_8` -> `/tmp/rsi-sed-gen1-r4.soma_cart` (`124 KB`).
  - Evaluates on `SED_UNSEEN_10`.
  - Keep Gate: `sed_unseen_10 >= 8/10 (80%+)` AND `core_drift_pct <= +0.15%`!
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

SED_SYS = "Write ONLY the raw POSIX sed script (e.g. `s/foo/bar/g` — no `sed` command prefix, no outer quotes, no markdown fences, no explanations)."

# (prompt, extra_flags, stdin_text, expected_stdout)
SED_TRAIN_8: List[Tuple[str, List[str], str, str]] = [
    ("Replace all occurrences of `foo` with `bar` on each line.", [], "foo 1 foo\nfoo 2\n", "bar 1 bar\nbar 2"),
    ("Replace only the FIRST occurrence of `a` with `b` on each line.", [], "a a a\nxa\n", "b a a\nxb"),
    ("Delete all blank (empty) lines.", [], "one\n\ntwo\n\nthree\n", "one\ntwo\nthree"),
    ("Delete lines 2 through 3.", [], "L1\nL2\nL3\nL4\n", "L1\nL4"),
    ("Using `-n`, print ONLY lines 2 through 3.", ["-n"], "L1\nL2\nL3\nL4\n", "L2\nL3"),
    ("Delete all lines starting with `#`.", [], "# comment\nkeep1\n# c2\nkeep2\n", "keep1\nkeep2"),
    ("Replace all commas `,` with tabs or colons `:`.", [], "a,b,c\n1,2,3\n", "a:b:c\n1:2:3"),
    ("Delete the first line (line 1).", [], "hdr\nval1\nval2\n", "val1\nval2"),
]

SED_UNSEEN_10: List[Tuple[str, List[str], str, str]] = [
    ("Replace all occurrences of `cat` with `dog` on every line.", [], "cat and cat\nmy cat\n", "dog and dog\nmy dog"),
    ("Using `-n`, print ONLY lines containing `ERR` (`/ERR/p`).", ["-n"], "OK 1\nERR 2\nOK 3\nERR 4\n", "ERR 2\nERR 4"),
    ("Delete all lines containing `DEBUG` (`/DEBUG/d`).", [], "INFO a\nDEBUG b\nWARN c\n", "INFO a\nWARN c"),
    ("Remove all leading spaces (`s/^ *//`) on each line.", [], "  hello\n   world\nok\n", "hello\nworld\nok"),
    ("Remove all trailing spaces (`s/ *$//`) on each line.", [], "hello  \nworld   \nok\n", "hello\nworld\nok"),
    ("Replace all digits `[0-9]` with `#` on each line.", [], "a1b23\n45\n", "a#b##\n##"),
    ("Delete line 1 AND delete empty lines (`1d; /^$/d`).", [], "header\n\nrow1\n\nrow2\n", "row1\nrow2"),
    ("Using `-n`, print ONLY line 3 (`3p`).", ["-n"], "first\nsecond\nthird\nfourth\n", "third"),
    ("Prefix every line with `> ` (`s/^/> /`).", [], "alpha\nbeta\n", "> alpha\n> beta"),
    ("Delete all HTML/XML-like `<...>` tags (`s/<[^>]*>//g`).", [], "<b>hi</b> <i>there</i>\n", "hi there"),
]


def run_sed_test(raw_prog: str, flags: List[str], stdin_txt: str, expected: str, allow_strip: bool = False) -> Tuple[bool, str]:
    txt = raw_prog.strip()
    if not txt:
        return False, "empty"
    if "```" in txt:
        if not allow_strip:
            return False, "markdown_fence"
        txt = "\n".join(ln for ln in txt.splitlines() if not ln.strip().startswith("```")).strip()
    if txt.startswith("sed "):
        return False, "no_sed_prefix_allowed"
    if (txt.startswith("'") and txt.endswith("'")) or (txt.startswith('"') and txt.endswith('"')):
        txt = txt[1:-1].strip()
    try:
        res = subprocess.run(["sed", *flags, txt], input=stdin_txt, capture_output=True, text=True, timeout=4)
        if res.returncode != 0:
            return False, (res.stderr or res.stdout).strip()[:120]
        got = "\n".join(ln.rstrip("\n") for ln in res.stdout.strip().splitlines())
        exp = "\n".join(ln.rstrip("\n") for ln in expected.strip().splitlines())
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
    print(f"WAVE 102 `MB-262` ZERO-TEACHER POSIX `sed` STREAM-EDITOR RSI on {hw}")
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
        return tok.apply_chat_template([{"role": "system", "content": SED_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_sed10(tag: str) -> int:
        ok = 0
        for prompt, flags, sin, exp in SED_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_sed_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), flags, sin, exp)[0]:
                ok += 1
        print(f"  [{tag} SED_UNSEEN_10] {ok}/10 ({ok*10:.0f}%)", flush=True)
        return ok

    b_s = eval_sed10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, flags, sin, exp) in enumerate(SED_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            ok, err = run_sed_test(rg, flags, sin, exp)
            neg = f"```sed\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(f"{prompt}\n# Error: {err}\n# Output ONLY raw sed script like `s/a/b/g` with zero fences or `sed` prefix."), return_tensors="pt").to(device)
                for k_i in range(5):
                    si = id_p if k_i == 0 else inp
                    oc = host.generate(**si, max_new_tokens=64, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1]:], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if cand.startswith("sed "):
                        cand = cand[4:].strip()
                    if run_sed_test(cand, flags, sin, exp)[0]:
                        win = cand
                        break
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```sed\n{win}\n```"))

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.54, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-sed-gen1-r4.soma_cart")
    apply_svd_guarded_hive(host, base_weights, [load_soma_cart("/tmp/rsi-sed-gen1-r4.soma_cart", device)[0]], orthogonal=True)

    drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    a_s = eval_sed10("Gen1")
    keep = (a_s >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave102_sed_stream_cli_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "core_drift_pct": round(drift, 4),
        "gen0_sed_unseen_10": b_s,
        "gen1_sed_unseen_10": a_s,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave102_sed_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 102 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | SED={b_s}/10 -> {a_s}/10 | Drift={drift:+.4f}% | {out['elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
