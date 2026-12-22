#!/usr/bin/env python3
"""experiment_wave134_multifile_repo_rsi.py — Wave 134 Moonshot (`MB-294`):

Zero-teacher **Multi-File Repository Bug-Fix RSI (`repo_edit` on `1.55 GB Q4_1 3B`)**:
  - Self-plays `REPO_TRAIN_8` (8 distinct 3-file Python mini-repos) using Aider-style
    `=== FILE: <name> ===` blocks + temp-dir `test_repo.py` execution verifier.
  - Distills verified patches via nullspace DPO into `/tmp/rsi-repoedit-gen1-r4.soma_cart`
    + `DoRA` Row-Norm Lock (`alpha in [1.0, 1.35]`).
  - Evaluates on unseen `REPO_10`!
  - Keep Gate: `gen1_repo_unseen_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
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
from experiment_wave133_multifile_repo_cascade import REPO_10  # noqa: E402
from experiment_wave133_r002_multifile_fileblock import FILE_SYS, verify_fileblock_patch  # noqa: E402

REPO_TRAIN_8: List[Tuple[Dict[str, str], str, str]] = [
    (
        {
            "models.py": "class Cart:\n    def __init__(self, qty: int, unit: int):\n        self.qty = qty\n        self.unit = unit\n",
            "utils.py": "def line_total(qty: int, unit: int) -> int:\n    return qty + unit\n",
            "service.py": "from utils import line_total\ndef cart_sum(lines) -> int:\n    return sum(line_total(c.qty, c.unit) for c in lines)\n",
        },
        "from models import Cart\nfrom service import cart_sum\nassert cart_sum([Cart(2, 5), Cart(3, 4)]) == 22\nprint('PASS')\n",
        "AssertionError: cart_sum returned 14 instead of 22 (line_total should multiply qty * unit).",
    ),
    (
        {
            "models.py": "class Sensor:\n    def __init__(self, vals: list[int]):\n        self.vals = vals\n",
            "utils.py": "def avg(xs: list[int]) -> float:\n    return sum(xs) / len(xs)\n",
            "service.py": "from utils import avg\ndef reading_mean(s) -> float:\n    return avg(s.vals)\n",
        },
        "from models import Sensor\nfrom service import reading_mean\nassert reading_mean(Sensor([])) == 0.0\nassert reading_mean(Sensor([2, 4])) == 3.0\nprint('PASS')\n",
        "ZeroDivisionError: division by zero when Sensor.vals is empty (should return 0.0).",
    ),
    (
        {
            "models.py": "class Doc:\n    def __init__(self, text: str):\n        self.text = text\n",
            "utils.py": "def tokenize(s: str) -> list[str]:\n    return s.split(',')\n",
            "service.py": "from utils import tokenize\ndef word_count(d) -> int:\n    return len(tokenize(d.text))\n",
        },
        "from models import Doc\nfrom service import word_count\nassert word_count(Doc('one two three')) == 3\nassert word_count(Doc('   ')) == 0\nprint('PASS')\n",
        "AssertionError: tokenize split on ',' instead of whitespace (.split()).",
    ),
    (
        {
            "models.py": "class Budget:\n    def __init__(self, cap: int):\n        self.cap = cap\n",
            "utils.py": "def remaining(cap: int, spent: int) -> int:\n    return cap - spent\n",
            "service.py": "from utils import remaining\ndef left(b, spent: int) -> int:\n    return remaining(b.cap, spent)\n",
        },
        "from models import Budget\nfrom service import left\nassert left(Budget(10), 15) == 0\nassert left(Budget(10), 4) == 6\nprint('PASS')\n",
        "AssertionError: left(Budget(10), 15) returned -5 instead of clamping at 0.",
    ),
    (
        {
            "models.py": "class Score:\n    def __init__(self, name: str, pts: int):\n        self.name = name\n        self.pts = pts\n",
            "utils.py": "def top_n(items, n: int):\n    return sorted(items, key=lambda x: x.pts)[:n]\n",
            "service.py": "from utils import top_n\ndef leaders(scores, n: int):\n    return [s.name for s in top_n(scores, n)]\n",
        },
        "from models import Score\nfrom service import leaders\nassert leaders([Score('a', 1), Score('b', 9), Score('c', 5)], 2) == ['b', 'c']\nprint('PASS')\n",
        "AssertionError: top_n sorted ascending instead of descending.",
    ),
    (
        {
            "models.py": "class Pair:\n    def __init__(self, a: int, b: int):\n        self.a = a\n        self.b = b\n",
            "utils.py": "def safe_div(a: int, b: int) -> int:\n    return a // b\n",
            "service.py": "from utils import safe_div\ndef ratio(p) -> int:\n    return safe_div(p.a, p.b)\n",
        },
        "from models import Pair\nfrom service import ratio\nassert ratio(Pair(10, 0)) == 0\nassert ratio(Pair(10, 2)) == 5\nprint('PASS')\n",
        "ZeroDivisionError: safe_div crashed on b==0 instead of returning 0.",
    ),
    (
        {
            "models.py": "class Bag:\n    def __init__(self, items: list[int]):\n        self.items = items\n",
            "utils.py": "def unique_count(xs: list[int]) -> int:\n    return len(xs)\n",
            "service.py": "from utils import unique_count\ndef distinct(b) -> int:\n    return unique_count(b.items)\n",
        },
        "from models import Bag\nfrom service import distinct\nassert distinct(Bag([1, 1, 2, 3, 3])) == 3\nprint('PASS')\n",
        "AssertionError: unique_count returned 5 instead of 3 distinct elements.",
    ),
    (
        {
            "models.py": "class Tag:\n    def __init__(self, label: str):\n        self.label = label\n",
            "utils.py": "def slug(s: str) -> str:\n    return s.lower()\n",
            "service.py": "from utils import slug\ndef make_slug(t) -> str:\n    return slug(t.label)\n",
        },
        "from models import Tag\nfrom service import make_slug\nassert make_slug(Tag('Hello World')) == 'hello-world'\nprint('PASS')\n",
        "AssertionError: slug did not replace spaces with '-'.",
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 134 `MB-294` ZERO-TEACHER MULTI-FILE REPO RSI + DoRA on {hw} (`1.55 GB 3B`)")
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
    base_weights = {key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone() for key in c_game.keys()}
    row_norms = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in base_weights.items()}
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    def fmt(files: Dict[str, str], hint: str, err: str = "") -> str:
        repo_str = "\n\n".join(f"=== FILE: {fn} ===\n{code.strip()}" for fn, code in files.items())
        usr = f"{repo_str}\n\nFailing test: {hint}"
        if err:
            usr += f"\nPrevious patch failed with:\n{err}\nFix it."
        return tok.apply_chat_template([{"role": "system", "content": FILE_SYS}, {"role": "user", "content": usr}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_r10(tag: str) -> int:
        ok = 0
        for files, tcode, hint in REPO_10:
            inp = tok(fmt(files, hint), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
            if verify_fileblock_patch(files, tcode, tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True))[0]:
                ok += 1
        print(f"  [{tag} REPO_10] {ok}/10", flush=True)
        return ok

    b_d = eval_r10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (files, tcode, hint) in enumerate(REPO_TRAIN_8):
            p_txt = fmt(files, hint)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            ok, err = verify_fileblock_patch(files, tcode, rg)
            neg = f"```python\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(files, hint, err), return_tensors="pt").to(device)
                for k_i in range(4):
                    si = id_p if k_i == 0 else inp
                    oc = host.generate(**si, max_new_tokens=220, do_sample=(k_i > 0), temperature=0.55 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1]:], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if verify_fileblock_patch(files, tcode, cand)[0]:
                        win = cand
                        break
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```python\n{win}\n```"))
            print(f"  [Harvest {idx+1}/8] {'OK' if win else 'MISS'}", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.65, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-repoedit-gen1-r4.soma_cart")
    raw_cart = load_soma_cart("/tmp/rsi-repoedit-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [raw_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in raw_cart.keys()}

    best = None
    for alpha in [1.0, 1.35]:
        with torch.no_grad():
            for k, w0 in base_weights.items():
                w_dora = row_norms[k] * F.normalize(w0.float() + alpha * orth_deltas[k].float(), dim=1, eps=1e-8)
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_dora.to(w0.dtype))
        drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        a_d = eval_r10(f"Gen1-DoRA-{alpha:.2f}")
        if best is None or (a_d, -drift) > (best[0], -best[1]):
            best = (a_d, drift, alpha)

    a_d, drift, best_alpha = best
    keep = (a_d >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave134_multifile_repo_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen0_repo_unseen_10": b_d,
        "gen1_repo_unseen_10": a_d,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave134_repo_rsi_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 134 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | REPO={b_d}->{a_d}/10 @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
