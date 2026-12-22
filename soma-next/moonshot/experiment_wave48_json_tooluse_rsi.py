#!/usr/bin/env python3
"""experiment_wave48_json_tooluse_rsi.py — Wave 48 Colab Local Fast RSI Breakthrough:

Tests **MB-208 (Zero-Teacher Strict JSON-Schema & Tool-Call RSI on `1.55 GB Q4_1 3B`, `0` Human Labels!)**:
  - Uses deterministic `json.loads(...)` + exact schema/type/value verification (`0` markdown fences,
    `0` prose) to self-play `JSON_TRAIN_8` -> `/tmp/rsi-json-gen1-r4.soma_cart` (`124 KB`).
  - Evaluates on `JSON_UNSEEN_10` (nested objects, tool calls, typed arrays, booleans, nulls, escaping).
  - Keep Gate: `json_unseen_10 >= 9/10 (90%+)` AND `core_drift_pct <= +0.15%`!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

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

JSON_SYS = "Output ONLY a single valid JSON object matching the requested schema. Zero markdown fences, zero comments, zero extra text."

JSON_TRAIN_8: List[Tuple[str, Callable[[dict], bool]]] = [
    ('Emit JSON {"tool": "read_file", "path": string, "start": int, "end": int} for reading lines 10 to 50 of "/src/main.rs".',
     lambda d: d == {"tool": "read_file", "path": "/src/main.rs", "start": 10, "end": 50}),
    ('Emit JSON {"ok": bool, "count": int, "tags": list[str]} for ok=true, count=3, tags=["rust", "rsi"].',
     lambda d: d == {"ok": True, "count": 3, "tags": ["rust", "rsi"]}),
    ('Emit JSON {"user": {"id": int, "admin": bool}, "note": null} for id=42, admin=false.',
     lambda d: d == {"user": {"id": 42, "admin": False}, "note": None}),
    ('Emit JSON {"sum": int, "product": int} for numbers 7 and 8.',
     lambda d: d == {"sum": 15, "product": 56}),
    ('Emit JSON {"tool": "run_sql", "query": string, "readonly": bool} for running "SELECT count(*) FROM emp;" in readonly mode.',
     lambda d: d == {"tool": "run_sql", "query": "SELECT count(*) FROM emp;", "readonly": True}),
    ('Emit JSON {"items": [{"name": str, "qty": int}]} for 2 apples and 5 pears.',
     lambda d: d == {"items": [{"name": "apples", "qty": 2}, {"name": "pears", "qty": 5}]}),
    ('Emit JSON {"status": int, "headers": {"content_type": str}} for HTTP 200 with "application/json".',
     lambda d: d == {"status": 200, "headers": {"content_type": "application/json"}}),
    ('Emit JSON {"primes": list[int]} for the first 5 prime numbers.',
     lambda d: d == {"primes": [2, 3, 5, 7, 11]}),
]

JSON_UNSEEN_10: List[Tuple[str, Callable[[dict], bool]]] = [
    ('Emit JSON {"tool": "edit_file", "path": str, "line": int, "text": str} to replace line 18 of "lib.rs" with "return 0;".',
     lambda d: d == {"tool": "edit_file", "path": "lib.rs", "line": 18, "text": "return 0;"}),
    ('Emit JSON {"metrics": {"acc": float, "passed": bool}, "errors": list} for acc=0.95, passed=true, empty errors.',
     lambda d: isinstance(d.get("metrics"), dict) and abs(d["metrics"].get("acc", 0) - 0.95) < 1e-6 and d["metrics"].get("passed") is True and d.get("errors") == []),
    ('Emit JSON {"fib": list[int]} for the first 6 Fibonacci numbers starting at 1, 1.',
     lambda d: d == {"fib": [1, 1, 2, 3, 5, 8]}),
    ('Emit JSON {"host": str, "port": int, "tls": bool, "ca": null} for host "127.0.0.1", port 8443, tls true.',
     lambda d: d == {"host": "127.0.0.1", "port": 8443, "tls": True, "ca": None}),
    ('Emit JSON {"tool": "search", "filters": {"lang": str, "min_stars": int}} for lang="python", min_stars=100.',
     lambda d: d == {"tool": "search", "filters": {"lang": "python", "min_stars": 100}}),
    ('Emit JSON {"min": int, "max": int, "len": int} for list [9, 2, 7, 4].',
     lambda d: d == {"min": 2, "max": 9, "len": 4}),
    ('Emit JSON {"msg": str} containing the exact text: he said "hi".',
     lambda d: d == {"msg": 'he said "hi"'}),
    ('Emit JSON {"env": {"DEBUG": bool, "WORKERS": int}} for DEBUG=false, WORKERS=4.',
     lambda d: d == {"env": {"DEBUG": False, "WORKERS": 4}}),
    ('Emit JSON {"steps": [{"id": int, "done": bool}]} for step 1 done=true and step 2 done=false.',
     lambda d: d == {"steps": [{"id": 1, "done": True}, {"id": 2, "done": False}]}),
    ('Emit JSON {"area": int, "perim": int} for a 6x4 rectangle.',
     lambda d: d == {"area": 24, "perim": 20}),
]


def run_json_test(raw: str, check_fn: Callable[[dict], bool]) -> Tuple[bool, str]:
    if "```" in raw:
        return False, "markdown_fence_violation"
    s = raw.strip()
    if not (s.startswith("{") and s.endswith("}")):
        return False, "not_pure_json_object"
    try:
        obj = json.loads(s)
        if not isinstance(obj, dict):
            return False, "not_dict"
        if check_fn(obj):
            return True, ""
        return False, f"schema_mismatch: {s[:100]}"
    except Exception as exc:
        return False, str(exc)[:120]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 48 `MB-208` ZERO-TEACHER JSON-SCHEMA / TOOL-USE RSI on {hw}")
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
        return tok.apply_chat_template([{"role": "system", "content": JSON_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_json10(tag: str) -> int:
        ok = 0
        for prompt, chk in JSON_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=128, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_json_test(tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), chk)[0]:
                ok += 1
        print(f"  [{tag} JSON_UNSEEN_10] {ok}/10 ({ok*10:.0f}%)", flush=True)
        return ok

    b_js = eval_json10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, chk) in enumerate(JSON_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=128, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            ok, err = run_json_test(rg, chk)
            neg = f"```json\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(f"{prompt}\nError: {err}. Output ONLY raw JSON."), return_tensors="pt").to(device)
                for k_i in range(4):
                    si = id_p if k_i == 0 else inp
                    oc = host.generate(**si, max_new_tokens=128, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1] :], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_json_test(cand, chk)[0]:
                        win = cand
                        break
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```json\n{win}\n```"))

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.72, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-json-gen1-r4.soma_cart")
    apply_svd_guarded_hive(host, base_weights, [load_soma_cart("/tmp/rsi-json-gen1-r4.soma_cart", device)[0]], orthogonal=True)

    drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    a_js = eval_json10("Gen1")
    keep = (a_js >= 9) and (drift <= 0.15)
    out = {
        "wave": "wave48_json_tooluse_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "base_json_10": b_js,
        "after_json_10": a_js,
        "core_drift_pct": round(drift, 4),
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave48_json_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 48 VERDICT: {out['verdict']} | JSON={b_js}->{a_js}/10 | Drift={drift:+.4f}% | {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
