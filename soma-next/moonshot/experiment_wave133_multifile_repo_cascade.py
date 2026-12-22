#!/usr/bin/env python3
"""experiment_wave133_multifile_repo_cascade.py — Wave 133 Moonshot #45+#47 (`MB-293`):

Tests **Wall #4 (Multi-File Repo-Scale Generalization)** via a **10-task 3-file Python Repository
Bug-Fix Suite (`REPO_10`)** on our `0.80 GB 1.5B (Stiefel-OSRM py_alg+graph_dp) -> 1.55 GB 3B` Cascade:
  - Each task provides a compact AST/call-graph RepoMap + 3 source files (`models.py`, `utils.py`, `service.py`)
    with cross-file bugs (signature mismatch, missing clamp, stale cache, wrong sort key, etc.).
  - Model outputs JSON `{ "file": "...", "code": "..." }` (or `{"files": {...}}`) which is written
    to a real temp repo directory and verified against an independent `test_repo.py` suite!
  - Keep Gate: `cascade_total_10 >= 8/10 (80%+)` across multi-file repos!
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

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

REPO_SYS = (
    "You are an expert multi-file Python engineer. Given a 3-file repo and failing test error, "
    "output ONLY a JSON object mapping changed filename(s) to their complete fixed file contents, e.g. "
    '{"utils.py": "...", "service.py": "..."}. Zero markdown fences or prose.'
)

# Each item: (files_dict, test_code, failing_hint)
REPO_10: List[Tuple[Dict[str, str], str, str]] = [
    (
        {
            "models.py": "class Item:\n    def __init__(self, name: str, price: float):\n        self.name = name\n        self.price = price\n",
            "utils.py": "def apply_discount(price: float, pct: float) -> float:\n    return price * pct\n",
            "service.py": "from models import Item\nfrom utils import apply_discount\ndef checkout(items: list[Item], pct: float) -> float:\n    return round(sum(apply_discount(x.price, pct) for x in items), 2)\n",
        },
        "from models import Item\nfrom service import checkout\nassert checkout([Item('a', 100.0), Item('b', 50.0)], 0.2) == 120.0\nprint('PASS')\n",
        "AssertionError: checkout returned 30.0 instead of 120.0 (discount should subtract pct).",
    ),
    (
        {
            "models.py": "class Account:\n    def __init__(self, bal: int):\n        self.bal = bal\n",
            "utils.py": "def can_withdraw(bal: int, amt: int) -> bool:\n    return amt > 0 and bal > amt\n",
            "service.py": "from models import Account\nfrom utils import can_withdraw\ndef withdraw(acc: Account, amt: int) -> bool:\n    if can_withdraw(acc.bal, amt):\n        acc.bal -= amt\n        return True\n    return False\n",
        },
        "from models import Account\nfrom service import withdraw\na = Account(50)\nassert withdraw(a, 50) is True and a.bal == 0\nassert withdraw(a, 1) is False\nprint('PASS')\n",
        "AssertionError: exact-balance withdrawal withdraw(Account(50), 50) returned False.",
    ),
    (
        {
            "models.py": "class Task:\n    def __init__(self, tid: int, prio: int):\n        self.tid = tid\n        self.prio = prio\n",
            "utils.py": "def sort_tasks(tasks):\n    return sorted(tasks, key=lambda t: t.prio)\n",
            "service.py": "from utils import sort_tasks\ndef next_task_id(tasks):\n    return sort_tasks(tasks)[0].tid\n",
        },
        "from models import Task\nfrom service import next_task_id\nassert next_task_id([Task(1, 2), Task(2, 10), Task(3, 5)]) == 2\nprint('PASS')\n",
        "AssertionError: next_task_id returned lowest priority (1) instead of highest priority (2).",
    ),
    (
        {
            "models.py": "class Config:\n    def __init__(self, retries: int = 3):\n        self.retries = retries\n",
            "utils.py": "def clamp_retries(n: int) -> int:\n    return min(n, 5)\n",
            "service.py": "from models import Config\nfrom utils import clamp_retries\ndef make_cfg(n: int) -> Config:\n    return Config(clamp_retries(n))\n",
        },
        "from service import make_cfg\nassert make_cfg(-2).retries == 0\nassert make_cfg(9).retries == 5\nprint('PASS')\n",
        "AssertionError: make_cfg(-2).retries was -2 instead of clamped to [0, 5].",
    ),
    (
        {
            "models.py": "class Edge:\n    def __init__(self, u: int, v: int):\n        self.u = u\n        self.v = v\n",
            "utils.py": "def build_adj(edges):\n    g = {}\n    for e in edges:\n        g.setdefault(e.u, []).append(e.v)\n    return g\n",
            "service.py": "from utils import build_adj\ndef degree(edges, node: int) -> int:\n    return len(build_adj(edges).get(node, []))\n",
        },
        "from models import Edge\nfrom service import degree\nes = [Edge(0, 1), Edge(1, 2)]\nassert degree(es, 1) == 2 and degree(es, 2) == 1\nprint('PASS')\n",
        "AssertionError: undirected degree(es, 1) returned 1 instead of 2 (build_adj only added directed u->v).",
    ),
    (
        {
            "models.py": "class User:\n    def __init__(self, email: str):\n        self.email = email\n",
            "utils.py": "def norm_email(s: str) -> str:\n    return s.strip()\n",
            "service.py": "from models import User\nfrom utils import norm_email\ndef same_user(a: User, b: User) -> bool:\n    return norm_email(a.email) == norm_email(b.email)\n",
        },
        "from models import User\nfrom service import same_user\nassert same_user(User(' Alice@Ex.com '), User('alice@ex.com')) is True\nprint('PASS')\n",
        "AssertionError: same_user is case-sensitive.",
    ),
    (
        {
            "models.py": "class Box:\n    def __init__(self, w: int, h: int):\n        self.w = w\n        self.h = h\n",
            "utils.py": "def area(b):\n    return b.w + b.h\n",
            "service.py": "from utils import area\ndef total_area(boxes) -> int:\n    return sum(area(b) for b in boxes)\n",
        },
        "from models import Box\nfrom service import total_area\nassert total_area([Box(3, 4), Box(2, 5)]) == 22\nprint('PASS')\n",
        "AssertionError: total_area returned 14 instead of 22.",
    ),
    (
        {
            "models.py": "class Event:\n    def __init__(self, ts: int, val: int):\n        self.ts = ts\n        self.val = val\n",
            "utils.py": "def in_window(ts: int, start: int, end: int) -> bool:\n    return start < ts < end\n",
            "service.py": "from utils import in_window\ndef sum_window(events, start: int, end: int) -> int:\n    return sum(e.val for e in events if in_window(e.ts, start, end))\n",
        },
        "from models import Event\nfrom service import sum_window\nevs = [Event(10, 1), Event(15, 2), Event(20, 4)]\nassert sum_window(evs, 10, 20) == 7\nprint('PASS')\n",
        "AssertionError: boundary timestamps 10 and 20 were excluded (inclusive [start, end] expected).",
    ),
    (
        {
            "models.py": "class Node:\n    def __init__(self, val: int, nxt=None):\n        self.val = val\n        self.nxt = nxt\n",
            "utils.py": "def length(head) -> int:\n    c = 0\n    while head:\n        c += 1\n        head = head.next\n    return c\n",
            "service.py": "from utils import length\ndef is_empty(head) -> bool:\n    return length(head) == 0\n",
        },
        "from models import Node\nfrom service import is_empty\nfrom utils import length\nh = Node(1, Node(2))\nassert length(h) == 2 and not is_empty(h)\nprint('PASS')\n",
        "AttributeError: 'Node' object has no attribute 'next' (Node uses .nxt).",
    ),
    (
        {
            "models.py": "class Cache:\n    def __init__(self):\n        self.data = {}\n",
            "utils.py": "def put_if_absent(d: dict, k: str, v: int) -> None:\n    d[k] = v\n",
            "service.py": "from utils import put_if_absent\ndef record(c, k: str, v: int) -> int:\n    put_if_absent(c.data, k, v)\n    return c.data[k]\n",
        },
        "from models import Cache\nfrom service import record\nc = Cache()\nassert record(c, 'k', 1) == 1\nassert record(c, 'k', 99) == 1\nprint('PASS')\n",
        "AssertionError: second record(c, 'k', 99) overwrote existing key (should be put_if_absent).",
    ),
]


def verify_repo_patch(files: Dict[str, str], test_code: str, raw: str) -> Tuple[bool, str]:
    txt = raw.strip()
    m = re.search(r"\{.*\}", txt, re.DOTALL)
    if not m:
        return False, "No JSON object found in output."
    try:
        patch = json.loads(m.group(0))
        if not isinstance(patch, dict):
            return False, "JSON root must be an object mapping filename -> code."
    except Exception as exc:
        return False, f"Invalid JSON: {exc}"

    merged = dict(files)
    for fn, code in patch.items():
        if fn in merged and isinstance(code, str):
            merged[fn] = code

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
    print(f"WAVE 133 `MB-293` MULTI-FILE 3-FILE REPO BUG-FIX CASCADE on {hw}")
    print("=" * 94, flush=True)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)

    def fmt(files: Dict[str, str], hint: str, err: str = "") -> str:
        repo_str = "\n\n".join(f"=== {fn} ===\n{code.strip()}" for fn, code in files.items())
        usr = f"{repo_str}\n\nFailing test: {hint}"
        if err:
            usr += f"\nPrevious patch failed with:\n{err}\nFix it."
        return tok.apply_chat_template([{"role": "system", "content": REPO_SYS}, {"role": "user", "content": usr}], tokenize=False, add_generation_prompt=True)

    # Stage 1: 0.80 GB 1.5B with Stiefel-merged py_alg + graph_dp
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
            out = m15.generate(ids, max_new_tokens=240, do_sample=False, pad_token_id=tok.eos_token_id)
            ok, err = verify_repo_patch(files, tcode, tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True))
            if ok:
                s1_ok += 1
            else:
                ids2 = tok(fmt(files, hint, err), return_tensors="pt").input_ids.to(device)
                out2 = m15.generate(ids2, max_new_tokens=240, do_sample=True, temperature=0.45, top_p=0.92, pad_token_id=tok.eos_token_id)
                ok2, err2 = verify_repo_patch(files, tcode, tok.decode(out2[0][ids2.shape[1]:], skip_special_tokens=True))
                if ok2:
                    s1_ok += 1
                else:
                    escalated.append((idx, err2))
    print(f"  [Stage 1: 0.80 GB 1.5B] {s1_ok}/10 | Escalating={len(escalated)}", flush=True)
    del m15, bw15, c_py
    torch.cuda.empty_cache()

    # Stage 2: 1.55 GB 3B Rescue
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
                    out = m3.generate(ids, max_new_tokens=240, do_sample=(turn > 1), temperature=0.55 if turn > 1 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    ok, cur_err = verify_repo_patch(files, tcode, tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True))
                    if ok:
                        s2_ok += 1
                        break

    tot = s1_ok + s2_ok
    keep = tot >= 8
    out = {
        "wave": "wave133_multifile_repo_cascade",
        "hardware": hw,
        "stage1_1p5b_10": s1_ok,
        "stage2_3b_rescued": s2_ok,
        "cascade_total_10": tot,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave133_repo_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 133 VERDICT: {out['verdict']} | 1.5B={s1_ok}/10 | 3B_rescued={s2_ok}/{len(escalated)} | Total={tot}/10 | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
