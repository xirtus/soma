#!/usr/bin/env python3
"""experiment_wave73_csv_pipeline_rsi.py — Wave 73 Colab Local Fast RSI Breakthrough:

Tests **MB-233 (Zero-Teacher Tabular CSV / ETL Data-Pipeline Python RSI on `1.55 GB Q4_1 3B`, `0` Human Labels!)**:
  - Uses deterministic `python3` stdlib (`csv`, `io`, `collections`, `datetime`) execution + `assert`
    harnesses (`0` markdown fences, `0` prose) to self-play `CSV_TRAIN_8` -> `/tmp/rsi-csv-gen1-r4.soma_cart` (`124 KB`).
  - Evaluates on `CSV_UNSEEN_10` (CSV inner-join, quoted fields, group median, weighted avg, running sum,
    missing-cell imputation, percentage share, dense rank, ISO date windowing, outlier filter).
  - Keep Gate: `csv_unseen_10 >= 8/10 (80%+)` AND `core_drift_pct <= +0.15%`!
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

CSV_SYS = "Write ONLY the requested Python function (using Python stdlib only, no markdown fences, no explanations)."

CSV_TRAIN_8: List[Tuple[str, str]] = [
    (
        "Write `def sum_by_cat(csv_text: str) -> dict:` reading a CSV with headers `cat,val` and returning `{cat: total_int}`.",
        "assert sum_by_cat('cat,val\\na,3\\nb,4\\na,5\\n') == {'a': 8, 'b': 4}",
    ),
    (
        "Write `def filter_gt(csv_text: str, thresh: int) -> list:` returning list of `name` strings where `score > thresh` from CSV `name,score`.",
        "assert filter_gt('name,score\\nalice,90\\nbob,50\\ncara,75\\n', 70) == ['alice', 'cara']",
    ),
    (
        "Write `def dedup_first(csv_text: str) -> list:` returning unique `id` strings in first-seen order from CSV `id,val`.",
        "assert dedup_first('id,val\\nx,1\\ny,2\\nx,9\\nz,3\\n') == ['x', 'y', 'z']",
    ),
    (
        "Write `def top_k_names(csv_text: str, k: int) -> list:` returning top `k` `name` strings sorted descending by integer `score` from CSV `name,score`.",
        "assert top_k_names('name,score\\na,10\\nb,30\\nc,20\\n', 2) == ['b', 'c']",
    ),
    (
        "Write `def count_rows(csv_text: str) -> int:` counting non-empty data rows (excluding header) in a CSV string.",
        "assert count_rows('a,b\\n1,2\\n\\n3,4\\n') == 2",
    ),
    (
        "Write `def safe_sum_col(csv_text: str) -> float:` summing `amount` in CSV `item,amount`, treating empty/missing `amount` as `0.0`.",
        "assert abs(safe_sum_col('item,amount\\na,1.5\\nb,\\nc,2.5\\n') - 4.0) < 1e-6",
    ),
    (
        "Write `def dates_after(csv_text: str, cutoff: str) -> list:` returning `id`s where ISO date `dt >= cutoff` from CSV `id,dt`.",
        "assert dates_after('id,dt\\n1,2026-01-01\\n2,2026-03-15\\n3,2026-02-10\\n', '2026-02-01') == ['2', '3']",
    ),
    (
        "Write `def avg_by_dept(csv_text: str) -> dict:` returning `{dept: round(avg, 2)}` from CSV `dept,sal`.",
        "assert avg_by_dept('dept,sal\\neng,100\\neng,200\\nhr,90\\n') == {'eng': 150.0, 'hr': 90.0}",
    ),
]

CSV_UNSEEN_10: List[Tuple[str, str]] = [
    (
        "Write `def join_on_id(left_csv: str, right_csv: str) -> dict:` performing an inner join on `id` between `id,name` and `id,role`, returning `{id: (name, role)}`.",
        "assert join_on_id('id,name\\n1,Ada\\n2,Bob\\n', 'id,role\\n2,Ops\\n1,Eng\\n3,QA\\n') == {'1': ('Ada', 'Eng'), '2': ('Bob', 'Ops')}",
    ),
    (
        "Write `def parse_quoted_sum(csv_text: str) -> int:` summing integer `qty` from CSV `desc,qty` where `desc` may contain quoted commas like `\"a, b\"`.",
        "assert parse_quoted_sum('desc,qty\\n\"bolt, 4mm\",10\\n\"nut, hex\",5\\n') == 15",
    ),
    (
        "Write `def running_total(csv_text: str) -> list:` returning cumulative sums of integer `val` from CSV `t,val`.",
        "assert running_total('t,val\\n1,3\\n2,5\\n3,2\\n') == [3, 8, 10]",
    ),
    (
        "Write `def weighted_avg_by_grp(csv_text: str) -> dict:` returning `{grp: round(sum(val*w)/sum(w), 2)}` from CSV `grp,val,w`.",
        "assert weighted_avg_by_grp('grp,val,w\\na,10,1\\na,20,3\\nb,5,2\\n') == {'a': 17.5, 'b': 5.0}",
    ),
    (
        "Write `def pct_share(csv_text: str) -> dict:` returning `{k: round(100.0 * v / total, 1)}` from CSV `k,v`.",
        "assert pct_share('k,v\\na,1\\nb,3\\n') == {'a': 25.0, 'b': 75.0}",
    ),
    (
        "Write `def median_by_cat(csv_text: str) -> dict:` returning `{cat: float_median}` from CSV `cat,val`.",
        "assert median_by_cat('cat,val\\na,10\\na,30\\na,20\\nb,4\\nb,8\\n') == {'a': 20.0, 'b': 6.0}",
    ),
    (
        "Write `def strip_and_map(csv_text: str) -> dict:` stripping whitespace from keys/values in CSV `k,v` (skipping blank lines) and returning `{k: int(v)}`.",
        "assert strip_and_map('k , v\\n foo , 12 \\n\\n bar , 7 \\n') == {'foo': 12, 'bar': 7}",
    ),
    (
        "Write `def dense_rank_scores(csv_text: str) -> dict:` assigning 1-based dense rank (highest score = 1) to `name` in CSV `name,score`.",
        "assert dense_rank_scores('name,score\\na,100\\nb,90\\nc,100\\nd,80\\n') == {'a': 1, 'c': 1, 'b': 2, 'd': 3}",
    ),
    (
        "Write `def window_sum_3(csv_text: str) -> list:` returning 3-row sliding window sums (starting at index 2) of integer `x` from CSV `i,x`.",
        "assert window_sum_3('i,x\\n0,1\\n1,2\\n2,3\\n3,4\\n4,5\\n') == [6, 9, 12]",
    ),
    (
        "Write `def above_twice_mean(csv_text: str) -> list:` returning `id`s where float `val > 2.0 * mean(val)` from CSV `id,val`.",
        "assert above_twice_mean('id,val\\na,1\\nb,1\\nc,1\\nd,9\\n') == ['d']",
    ),
]


def run_csv_test(raw_code: str, harness: str, allow_strip: bool = False) -> Tuple[bool, str]:
    txt = raw_code.strip()
    if not txt:
        return False, "empty"
    if "```" in txt:
        if not allow_strip:
            return False, "markdown_fence"
        txt = "\n".join(ln for ln in txt.splitlines() if not ln.strip().startswith("```")).strip()
    script = f"import csv, io, math, statistics, collections, datetime\n{txt}\n{harness}\n"
    try:
        res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=5)
        if res.returncode == 0:
            return True, ""
        return False, (res.stderr or res.stdout).strip()[:120]
    except Exception as exc:
        return False, str(exc)[:120]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 73 `MB-233` ZERO-TEACHER TABULAR CSV / ETL PIPELINE RSI on {hw}")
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
        return tok.apply_chat_template([{"role": "system", "content": CSV_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_csv10(tag: str) -> int:
        ok = 0
        for prompt, harn in CSV_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=180, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_csv_test(tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), harn)[0]:
                ok += 1
        print(f"  [{tag} CSV_UNSEEN_10] {ok}/10 ({ok*10:.0f}%)", flush=True)
        return ok

    b_csv = eval_csv10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, harn) in enumerate(CSV_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=180, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            ok, err = run_csv_test(rg, harn)
            neg = f"```python\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(f"{prompt}\n# Error: {err}\n# Output ONLY raw Python code with zero markdown fences."), return_tensors="pt").to(device)
                for k_i in range(4):
                    si = id_p if k_i == 0 else inp
                    oc = host.generate(**si, max_new_tokens=180, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1] :], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_csv_test(cand, harn)[0]:
                        win = cand
                        break
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```python\n{win}\n```"))

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.72, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-csv-gen1-r4.soma_cart")
    apply_svd_guarded_hive(host, base_weights, [load_soma_cart("/tmp/rsi-csv-gen1-r4.soma_cart", device)[0]], orthogonal=True)

    drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    a_csv = eval_csv10("Gen1")
    keep = (a_csv >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave73_csv_pipeline_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "core_drift_pct": round(drift, 4),
        "gen0_csv_unseen_10": b_csv,
        "gen1_csv_unseen_10": a_csv,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave73_csv_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\nWAVE 73 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | CSV={b_csv}/10 -> {a_csv}/10 | "
        f"Drift={drift:+.4f}% | {out['elapsed_s']:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
