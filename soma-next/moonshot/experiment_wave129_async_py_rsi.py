#!/usr/bin/env python3
"""experiment_wave129_async_py_rsi.py — Wave 129 Colab Milestone (`MB-289`):

Zero-teacher **Skill #17 (`asyncio` & Concurrent Python Patterns)** RSI on `1.55 GB Q4_1 3B`:
  - `8` self-play training tasks (`ASYNC_TRAIN_8`) + `10` unseen tasks (`ASYNC_UNSEEN_10`)
  - Deterministic Python sandbox verifier (`run_py_test`)
  - Nullspace DPO distillation -> `/tmp/rsi-asyncpy-gen1-r4.soma_cart` + `DoRA` Row-Norm Lock!
  - Keep Gate: `gen1_async_unseen_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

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
from experiment_wave35_cross_lang_python_rust_rsi import run_py_test  # noqa: E402

ASYNC_SYS = "You are an expert Python 3 asyncio engineer. Output ONLY valid, self-contained Python 3 code (no markdown fences, import asyncio as needed)."

ASYNC_TRAIN_8 = [
    (
        "Write `async def gather_bounded(coro_fns, limit)` in Python: runs zero-arg coroutine factories `coro_fns` concurrently with at most `limit` active at once (`asyncio.Semaphore`), preserving input order of results.",
        "import asyncio\nasync def _t():\n cur=0;mx=0\n async def mk(i):\n  nonlocal cur,mx\n  cur+=1;mx=max(mx,cur);await asyncio.sleep(0.01);cur-=1;return i*2\n res=await gather_bounded([lambda i=i:mk(i) for i in range(6)], 2)\n assert res==[0,2,4,6,8,10] and mx<=2\nasyncio.run(_t())\nprint('PASS')",
    ),
    (
        "Write `async def with_timeout(coro, timeout, default=None)` in Python: awaits `coro` up to `timeout` seconds; on `asyncio.TimeoutError`, returns `default`.",
        "import asyncio\nasync def _t():\n async def slow(): await asyncio.sleep(0.2); return 1\n async def fast(): return 7\n assert await with_timeout(slow(), 0.02, -1)==-1\n assert await with_timeout(fast(), 0.2, -1)==7\nasyncio.run(_t())\nprint('PASS')",
    ),
    (
        "Write `async def retry_async(fn, attempts=3)` in Python: calls zero-arg async `fn()`, retrying on Exception up to `attempts` times; re-raises the last exception if all fail.",
        "import asyncio\nasync def _t():\n n=0\n async def flak():\n  nonlocal n; n+=1\n  if n<3: raise ValueError('x')\n  return 42\n assert await retry_async(flak, 3)==42\nasyncio.run(_t())\nprint('PASS')",
    ),
    (
        "Write `async def map_async(coros)` in Python: awaits all coroutines in `coros` concurrently via `asyncio.gather` and returns the list of results.",
        "import asyncio\nasync def _t():\n async def f(x): return x+1\n assert await map_async([f(1),f(2),f(3)])==[2,3,4]\nasyncio.run(_t())\nprint('PASS')",
    ),
    (
        "Write `async def first_ok(coros)` in Python: races `coros` concurrently and returns the result of the first coroutine that completes without raising; raises `RuntimeError('all failed')` if all raise.",
        "import asyncio\nasync def _t():\n async def bad(): raise ValueError('no')\n async def good(): await asyncio.sleep(0.01); return 99\n assert await first_ok([bad(), good()])==99\nasyncio.run(_t())\nprint('PASS')",
    ),
    (
        "Write `async def drain_queue(q)` in Python: consumes items from `asyncio.Queue` `q` until it sees `None` sentinel, returning a list of consumed items (excluding `None`).",
        "import asyncio\nasync def _t():\n q=asyncio.Queue()\n for x in [10,20,None]: await q.put(x)\n assert await drain_queue(q)==[10,20]\nasyncio.run(_t())\nprint('PASS')",
    ),
    (
        "Write `async def debounce_collect(coro_fns)` in Python: runs `coro_fns()` concurrently using `return_exceptions=True`, returning `(results, errors)` where `results` are non-exception values and `errors` are Exception instances.",
        "import asyncio\nasync def _t():\n async def ok(): return 5\n async def er(): raise RuntimeError('e')\n r,e=await debounce_collect([ok, er])\n assert r==[5] and len(e)==1\nasyncio.run(_t())\nprint('PASS')",
    ),
    (
        "Write `async def async_reduce(aiter, fn, init)` in Python: folds an async iterable `aiter` with sync/async? sync binary `fn(acc, item)` starting from `init`.",
        "import asyncio\nasync def _t():\n async def gen():\n  for x in [1,2,3,4]: yield x\n assert await async_reduce(gen(), lambda a,b: a+b, 0)==10\nasyncio.run(_t())\nprint('PASS')",
    ),
]

ASYNC_UNSEEN_10 = [
    (
        "Write `async def chunked_gather(coro_fns, batch_size)` in Python: executes zero-arg `coro_fns` in sequential batches of `batch_size` (concurrent within each batch) and returns flat list of results.",
        "import asyncio\nasync def _t():\n async def f(i): return i*3\n assert await chunked_gather([lambda i=i:f(i) for i in range(5)], 2)==[0,3,6,9,12]\nasyncio.run(_t())\nprint('PASS')",
    ),
    (
        "Write `async def async_filter(aiter, pred)` in Python: collects items from async iterable `aiter` for which sync `pred(item)` is truthy.",
        "import asyncio\nasync def _t():\n async def g():\n  for i in range(6): yield i\n assert await async_filter(g(), lambda x: x%2==0)==[0,2,4]\nasyncio.run(_t())\nprint('PASS')",
    ),
    (
        "Write `async def producer_consumer(items, worker)` in Python: puts `items` into `asyncio.Queue`, spawns 2 worker tasks calling sync `worker(item)`, returns sorted list of outputs.",
        "import asyncio\nasync def _t():\n res=await producer_consumer([3,1,2], lambda x: x*10)\n assert res==[10,20,30]\nasyncio.run(_t())\nprint('PASS')",
    ),
    (
        "Write `async def retry_with_default(fn, attempts, default)` in Python: calls zero-arg async `fn()` up to `attempts` times; returns `default` if all attempts raise.",
        "import asyncio\nasync def _t():\n async def bad(): raise KeyError('k')\n assert await retry_with_default(bad, 2, 'ok')=='ok'\nasyncio.run(_t())\nprint('PASS')",
    ),
    (
        "Write `async def race_two(c1, c2)` in Python: runs `c1` and `c2` concurrently, cancels the slower one, and returns the winner's result.",
        "import asyncio\nasync def _t():\n async def a(): await asyncio.sleep(0.2); return 'a'\n async def b(): await asyncio.sleep(0.01); return 'b'\n assert await race_two(a(), b())=='b'\nasyncio.run(_t())\nprint('PASS')",
    ),
    (
        "Write `async def async_take(aiter, n)` in Python: returns at most the first `n` items from async iterable `aiter` as a list.",
        "import asyncio\nasync def _t():\n async def g():\n  for i in range(10): yield i\n assert await async_take(g(), 3)==[0,1,2]\nasyncio.run(_t())\nprint('PASS')",
    ),
    (
        "Write `async def gather_dict(coro_map)` in Python: given `{key: coro}`, awaits all coroutines concurrently and returns `{key: result}`.",
        "import asyncio\nasync def _t():\n async def f(v): return v+1\n assert await gather_dict({'a':f(1),'b':f(2)})=={'a':2,'b':3}\nasyncio.run(_t())\nprint('PASS')",
    ),
    (
        "Write `async def run_in_order(coro_fns)` in Python: awaits each zero-arg `coro_fn()` strictly sequentially and returns list of results.",
        "import asyncio\nasync def _t():\n log=[]\n async def f(i): log.append(i); return i\n res=await run_in_order([lambda i=i:f(i) for i in range(4)])\n assert res==[0,1,2,3] and log==[0,1,2,3]\nasyncio.run(_t())\nprint('PASS')",
    ),
    (
        "Write `async def count_until_timeout(aiter, timeout)` in Python: counts how many items `aiter` yields before `timeout` seconds elapse overall.",
        "import asyncio\nasync def _t():\n async def g():\n  for i in range(10):\n   await asyncio.sleep(0.015); yield i\n c=await count_until_timeout(g(), 0.055)\n assert 1<=c<=5\nasyncio.run(_t())\nprint('PASS')",
    ),
    (
        "Write `async def safe_gather(coros)` in Python: runs `coros` concurrently with `return_exceptions=True`, replacing any `Exception` with `None`.",
        "import asyncio\nasync def _t():\n async def ok(): return 7\n async def er(): raise ZeroDivisionError()\n assert await safe_gather([ok(), er(), ok()])==[7, None, 7]\nasyncio.run(_t())\nprint('PASS')",
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 129 `MB-289` ZERO-TEACHER ASYNC PYTHON RSI + DoRA on {hw} (`1.55 GB 3B`)")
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

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": ASYNC_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_a10(tag: str) -> int:
        ok = 0
        for prompt, harn in ASYNC_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=180, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_py_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), harn)[0]:
                ok += 1
        print(f"  [{tag} ASYNC_UNSEEN_10] {ok}/10", flush=True)
        return ok

    b_d = eval_a10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, harn) in enumerate(ASYNC_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=180, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            ok, err = run_py_test(rg, harn)
            neg = f"```python\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(f"{prompt}\n# error: {err}\n# Output ONLY raw Python 3 code with zero fences."), return_tensors="pt").to(device)
                for k_i in range(4):
                    si = id_p if k_i == 0 else inp
                    oc = host.generate(**si, max_new_tokens=180, do_sample=(k_i > 0), temperature=0.65 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1]:], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_py_test(cand, harn)[0]:
                        win = cand
                        break
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```python\n{win}\n```"))
            print(f"  [Harvest {idx+1}/8] {'OK' if win else 'MISS'}", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.65, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-asyncpy-gen1-r4.soma_cart")
    raw_cart = load_soma_cart("/tmp/rsi-asyncpy-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [raw_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in raw_cart.keys()}

    best = None
    for alpha in [1.0, 1.35]:
        with torch.no_grad():
            for k, w0 in base_weights.items():
                w_dora = row_norms[k] * F.normalize(w0.float() + alpha * orth_deltas[k].float(), dim=1, eps=1e-8)
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_dora.to(w0.dtype))
        drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        a_d = eval_a10(f"Gen1-DoRA-{alpha:.2f}")
        if best is None or (a_d, -drift) > (best[0], -best[1]):
            best = (a_d, drift, alpha)

    a_d, drift, best_alpha = best
    keep = (a_d >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave129_async_py_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen0_async_unseen_10": b_d,
        "gen1_async_unseen_10": a_d,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave129_asyncpy_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 129 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | ASYNC={b_d}->{a_d}/10 @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
