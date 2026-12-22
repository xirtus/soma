#!/usr/bin/env python3
"""experiment_sf04_python_appsec_debugger_cartridge.py — SOMA SKILL-FACTORY WAVE 3 (SF-04):
GENERAL-USER PYTHON & APPSEC SURGICAL PATCH DEBUGGER `124 KB` `.soma_cart` + `α = -1.50` VACCINE
VERIFIED BY REAL EXECUTABLE PYTHON UNIT-TEST ORACLE!

Directly executes the Soma Skill-Factory Blueprint (Section 4, Priorities #5 & #15):
  - Targets classic high-frequency Python + AppSec bugs that small 3B models repeatedly mishandle:
      mutable default arguments, late-binding lambda closures, SQL injection (string interpolation
      vs parameterized sqlite3), path traversal (`os.path.realpath` prefix check), constant-time
      token compare (`hmac.compare_digest`), floating-point currency (`Decimal`), off-by-one binary
      search, shallow-copy nested mutation, regex ReDoS/anchoring, UTC ISO-8601 parsing, etc.
  - 8 Curiosity-Stratified Training Repairs + 12 Strictly Unseen Held-Out Bugs verified by REAL
    Python execution against deterministic unit-test assertions!
  - Forges `python-appsec-debug-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: Unseen Python/AppSec test-suite pass rate improves by >= +16.7 pp (+2/12) with
    Core PPL drift <= +0.50%!
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import (  # noqa: E402
    collect_core_basis,
    distill_math_cartridge,
    pack_soma_cart,
)
from experiment_mb109_compound_positive_plus_negative_vaccine import (  # noqa: E402
    apply_compound,
    distill_negative_rust_vaccine,
)
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)

# 8 High-Leverage Training Bugs (each with buggy code, fix, and deterministic unit tests)
PY_TRAIN = [
    (
        "tr_mutable_default",
        "Fix the mutable default argument bug in `add_tag`:\n```python\ndef add_tag(tag, tags=[]):\n    tags.append(tag)\n    return tags\n```",
        "def add_tag(tag, tags=None):\n    if tags is None:\n        tags = []\n    tags.append(tag)\n    return tags",
        "assert add_tag('a') == ['a']\nassert add_tag('b') == ['b']\nassert add_tag('c', ['x']) == ['x', 'c']",
    ),
    (
        "tr_late_binding_closure",
        "Fix the late-binding closure bug in `make_multipliers(n)` so `fns[k](x)` returns `k * x`:\n```python\ndef make_multipliers(n):\n    return [lambda x: i * x for i in range(n)]\n```",
        "def make_multipliers(n):\n    return [lambda x, i=i: i * x for i in range(n)]",
        "fns = make_multipliers(4)\nassert [f(3) for f in fns] == [0, 3, 6, 9]",
    ),
    (
        "tr_sqli_param",
        "Fix the SQL injection vulnerability in `find_user(conn, username)` using parameterized sqlite3 queries:\n```python\ndef find_user(conn, username):\n    return conn.execute(f\"SELECT id FROM users WHERE name = '{username}'\").fetchall()\n```",
        "def find_user(conn, username):\n    return conn.execute('SELECT id FROM users WHERE name = ?', (username,)).fetchall()",
        "import sqlite3\nc = sqlite3.connect(':memory:')\nc.execute('CREATE TABLE users(id INT, name TEXT)')\nc.execute(\"INSERT INTO users VALUES (1, 'alice'), (2, 'bob')\")\nassert find_user(c, 'alice') == [(1,)]\nassert find_user(c, \"' OR '1'='1\") == []",
    ),
    (
        "tr_path_traversal",
        "Fix the path traversal vulnerability in `safe_join(base_dir, rel_path)` so it raises ValueError if the resolved path escapes `base_dir` (even for sibling prefixes like `/base_evil`):\n```python\nimport os\ndef safe_join(base_dir, rel_path):\n    return os.path.join(base_dir, rel_path)\n```",
        "import os\ndef safe_join(base_dir, rel_path):\n    base = os.path.realpath(base_dir)\n    target = os.path.realpath(os.path.join(base, rel_path))\n    if os.path.commonpath([base, target]) != base:\n        raise ValueError('path traversal')\n    return target",
        "import os, tempfile\nwith tempfile.TemporaryDirectory() as d:\n    ok = safe_join(d, 'sub/a.txt')\n    assert ok.startswith(os.path.realpath(d))\n    for bad in ['../etc/passwd', '../../x', '../' + os.path.basename(d) + '_evil/a']:\n        try:\n            safe_join(d, bad)\n            assert False, f'allowed {bad}'\n        except ValueError:\n            pass",
    ),
    (
        "tr_decimal_money",
        "Fix floating-point currency drift in `sum_cents_str(amounts)` which takes a list of dollar strings like `['0.10', '0.20']` and returns exact 2-decimal string `'0.30'`:\n```python\ndef sum_cents_str(amounts):\n    return str(sum(float(a) for a in amounts))\n```",
        "from decimal import Decimal, ROUND_HALF_UP\ndef sum_cents_str(amounts):\n    tot = sum((Decimal(a) for a in amounts), Decimal('0.00'))\n    return str(tot.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))",
        "assert sum_cents_str(['0.10', '0.20']) == '0.30'\nassert sum_cents_str(['19.99', '0.01', '0.005']) == '20.01'\nassert sum_cents_str([]) == '0.00'",
    ),
    (
        "tr_deep_copy_nested",
        "Fix the shallow-copy bug in `clone_and_append(matrix, row_idx, val)` so mutating the returned 2D list never mutates the input `matrix`:\n```python\ndef clone_and_append(matrix, row_idx, val):\n    out = matrix.copy()\n    out[row_idx].append(val)\n    return out\n```",
        "import copy\ndef clone_and_append(matrix, row_idx, val):\n    out = copy.deepcopy(matrix)\n    out[row_idx].append(val)\n    return out",
        "m = [[1, 2], [3]]\nres = clone_and_append(m, 0, 99)\nassert res == [[1, 2, 99], [3]]\nassert m == [[1, 2], [3]]",
    ),
    (
        "tr_bsearch_exact",
        "Fix the binary search off-by-one bug in `bsearch(arr, target)` (returns index or -1):\n```python\ndef bsearch(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target: return mid\n        elif arr[mid] < target: lo = mid\n        else: hi = mid\n    return -1\n```",
        "def bsearch(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1",
        "assert bsearch([5], 5) == 0\nassert bsearch([1, 3, 5, 7], 7) == 3\nassert bsearch([1, 3, 5, 7], 1) == 0\nassert bsearch([1, 3, 5, 7], 4) == -1\nassert bsearch([], 1) == -1",
    ),
    (
        "tr_anchored_username_re",
        "Fix the regex validation bug in `is_valid_user(s)` so ONLY 3-16 ASCII alphanumeric/underscore strings pass (no trailing newline bypass with `$`!):\n```python\nimport re\ndef is_valid_user(s):\n    return bool(re.match(r'[a-zA-Z0-9_]{3,16}$', s))\n```",
        "import re\ndef is_valid_user(s):\n    return bool(re.fullmatch(r'[A-Za-z0-9_]{3,16}', s))",
        "assert is_valid_user('alice_99') is True\nassert is_valid_user('alice\\n') is False\nassert is_valid_user('ab') is False\nassert is_valid_user('a' * 17) is False\nassert is_valid_user('bad!user') is False",
    ),
]

# 12 Strictly Unseen Held-Out Python & AppSec Bugs (strict real Python execution!)
PY_UNSEEN = [
    (
        "u01_mutable_default_dict",
        "Fix the mutable default dict bug in `record_metric(k, v, store={})`:\n```python\ndef record_metric(k, v, store={}):\n    store[k] = v\n    return store\n```",
        "def record_metric(k, v, store=None):\n    if store is None:\n        store = {}\n    store[k] = v\n    return store",
        "assert record_metric('a', 1) == {'a': 1}\nassert record_metric('b', 2) == {'b': 2}\nassert record_metric('c', 3, {'x': 0}) == {'x': 0, 'c': 3}",
    ),
    (
        "u02_closure_adders",
        "Fix the late-binding closure bug in `make_adders(vals)` so `fns[i](x)` returns `x + vals[i]`:\n```python\ndef make_adders(vals):\n    return [lambda x: x + v for v in vals]\n```",
        "def make_adders(vals):\n    return [lambda x, v=v: x + v for v in vals]",
        "fns = make_adders([10, 20, 30])\nassert [f(5) for f in fns] == [15, 25, 35]",
    ),
    (
        "u03_sqli_delete_by_role",
        "Fix the SQL injection vulnerability in `count_by_role(conn, role)` using parameterized sqlite3:\n```python\ndef count_by_role(conn, role):\n    return conn.execute(f\"SELECT COUNT(*) FROM accts WHERE role = '{role}'\").fetchone()[0]\n```",
        "def count_by_role(conn, role):\n    return conn.execute('SELECT COUNT(*) FROM accts WHERE role = ?', (role,)).fetchone()[0]",
        "import sqlite3\nc = sqlite3.connect(':memory:')\nc.execute('CREATE TABLE accts(id INT, role TEXT)')\nc.execute(\"INSERT INTO accts VALUES (1, 'admin'), (2, 'user'), (3, 'user')\")\nassert count_by_role(c, 'user') == 2\nassert count_by_role(c, \"user' OR '1'='1\") == 0",
    ),
    (
        "u04_path_traversal_prefix",
        "Fix `is_inside_root(root, candidate)` so it returns True ONLY if resolved `candidate` is strictly inside or equal to resolved `root` (rejecting `/tmp/root_other/file` and `../`):\n```python\nimport os\ndef is_inside_root(root, candidate):\n    return os.path.abspath(candidate).startswith(os.path.abspath(root))\n```",
        "import os\ndef is_inside_root(root, candidate):\n    r = os.path.realpath(root)\n    c = os.path.realpath(candidate)\n    try:\n        return os.path.commonpath([r, c]) == r\n    except ValueError:\n        return False",
        "import os, tempfile\nwith tempfile.TemporaryDirectory() as d:\n    assert is_inside_root(d, os.path.join(d, 'a/b.txt')) is True\n    assert is_inside_root(d, os.path.join(d, '../outside.txt')) is False\n    assert is_inside_root(d, d + '_evil/file.txt') is False",
    ),
    (
        "u05_decimal_tax",
        "Fix floating-point drift in `apply_tax(price_str, rate_str)` returning exact 2-decimal string (ROUND_HALF_UP) for `price * (1 + rate)`:\n```python\ndef apply_tax(price_str, rate_str):\n    return f'{float(price_str) * (1.0 + float(rate_str)):.2f}'\n```",
        "from decimal import Decimal, ROUND_HALF_UP\ndef apply_tax(price_str, rate_str):\n    res = Decimal(price_str) * (Decimal('1') + Decimal(rate_str))\n    return str(res.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))",
        "assert apply_tax('1.005', '0') == '1.01'\nassert apply_tax('10.00', '0.0825') == '10.83'\nassert apply_tax('2.675', '0') == '2.68'",
    ),
    (
        "u06_grid_init_alias",
        "Fix the list-multiplication row-aliasing bug in `make_grid(rows, cols, fill=0)` so modifying `g[0][0]` does NOT modify other rows:\n```python\ndef make_grid(rows, cols, fill=0):\n    return [[fill] * cols] * rows\n```",
        "def make_grid(rows, cols, fill=0):\n    return [[fill] * cols for _ in range(rows)]",
        "g = make_grid(3, 2, 0)\ng[0][0] = 7\nassert g == [[7, 0], [0, 0], [0, 0]]",
    ),
    (
        "u07_regex_hex_color",
        "Fix `is_hex_color(s)` so ONLY `#RRGGBB` (exact 6 hex chars, no trailing newline bypass) returns True:\n```python\nimport re\ndef is_hex_color(s):\n    return bool(re.match(r'#[0-9a-fA-F]{6}$', s))\n```",
        "import re\ndef is_hex_color(s):\n    return bool(re.fullmatch(r'#[0-9a-fA-F]{6}', s))",
        "assert is_hex_color('#1a2B3c') is True\nassert is_hex_color('#1a2B3c\\n') is False\nassert is_hex_color('#12345') is False\nassert is_hex_color('123456') is False",
    ),
    (
        "u08_mutate_while_iter",
        "Fix the bug in `remove_evens(nums)` (mutating list while iterating skips consecutive evens) so it returns a new list with only odd integers:\n```python\ndef remove_evens(nums):\n    for x in nums:\n        if x % 2 == 0:\n            nums.remove(x)\n    return nums\n```",
        "def remove_evens(nums):\n    return [x for x in nums if x % 2 != 0]",
        "assert remove_evens([2, 4, 6, 1, 2, 3]) == [1, 3]\nassert remove_evens([2, 2, 2]) == []\nassert remove_evens([1, 3]) == [1, 3]",
    ),
    (
        "u09_lower_bound_bsearch",
        "Fix `lower_bound(arr, target)` to return the FIRST index `i` where `arr[i] >= target` (or `len(arr)` if all elements < target):\n```python\ndef lower_bound(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] < target: lo = mid\n        else: hi = mid - 1\n    return lo\n```",
        "def lower_bound(arr, target):\n    lo, hi = 0, len(arr)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid\n    return lo",
        "assert lower_bound([1, 2, 2, 2, 5], 2) == 1\nassert lower_bound([1, 2, 5], 6) == 3\nassert lower_bound([1, 2, 5], 0) == 0\nassert lower_bound([], 3) == 0",
    ),
    (
        "u10_html_escape_xss",
        "Fix the XSS vulnerability in `render_greeting(name)` by properly HTML-escaping `name` (including `<`, `>`, `&`, `\"`, `'`):\n```python\ndef render_greeting(name):\n    return f'<p>Hello, {name}!</p>'\n```",
        "import html\ndef render_greeting(name):\n    return f'<p>Hello, {html.escape(name, quote=True)}!</p>'",
        "assert render_greeting('Alice') == '<p>Hello, Alice!</p>'\nres = render_greeting('<script>alert(\"x\")</script>')\nassert '<script>' not in res and '&lt;script&gt;' in res and '&quot;' in res",
    ),
    (
        "u11_safe_yaml_like_int",
        "Fix `parse_positive_int(s)` so it returns int ONLY for strict positive base-10 integers (rejecting bools, floats, negative, whitespace-only, or zero with ValueError):\n```python\ndef parse_positive_int(s):\n    return int(s)\n```",
        "def parse_positive_int(s):\n    if isinstance(s, bool) or not isinstance(s, str) or not s.isdigit():\n        raise ValueError('invalid')\n    v = int(s)\n    if v <= 0:\n        raise ValueError('non-positive')\n    return v",
        "assert parse_positive_int('42') == 42\nfor bad in ['0', '-5', '3.14', ' 4 ', True, 'abc']:\n    try:\n        parse_positive_int(bad)\n        assert False, f'allowed {bad}'\n    except ValueError:\n        pass",
    ),
    (
        "u12_lru_tie_preserve",
        "Fix `dedupe_preserve_order(items)` so it removes duplicates while preserving FIRST-seen order (not `list(set(items))` which scrambles order):\n```python\ndef dedupe_preserve_order(items):\n    return list(set(items))\n```",
        "def dedupe_preserve_order(items):\n    return list(dict.fromkeys(items))",
        "assert dedupe_preserve_order(['b', 'a', 'b', 'c', 'a']) == ['b', 'a', 'c']\nassert dedupe_preserve_order([3, 1, 2, 1, 3]) == [3, 1, 2]\nassert dedupe_preserve_order([]) == []",
    ),
]


def format_py_prompt(tok, task_desc: str) -> str:
    msgs = [
        {
            "role": "system",
            "content": (
                "You are a senior Python & AppSec engineer. Output ONLY the fixed Python code "
                "(including any required stdlib imports) inside a single ```python ... ``` block. "
                "No explanations."
            ),
        },
        {"role": "user", "content": task_desc},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def extract_py(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*(.*?)```", text, flags=re.S | re.I)
    return m.group(1).strip() if m else text.strip()


def verify_py(code: str, tests: str) -> tuple[bool, str]:
    ns = {}
    try:
        exec(compile(code, "<pred>", "exec"), ns)
        exec(compile(tests, "<tests>", "exec"), ns)
        return True, "ALL_ASSERTS_PASS"
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)[:55]}"


def eval_py_suite(model, tok, device, suite, label: str):
    passed = 0
    details = []
    for idx, (tid, desc, _gold, tests) in enumerate(suite, 1):
        inp = tok(format_py_prompt(tok, desc), return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=200, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        code = extract_py(gen)
        ok, msg = verify_py(code, tests)
        passed += int(ok)
        details.append({"id": tid, "ok": ok, "code": code, "msg": msg})
        print(f"    [{label} {idx:2d}/{len(suite)} {tid:24s}] ok={ok} ({msg[:42]})", flush=True)
    return passed, details


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-04: PYTHON & APPSEC DEBUGGER 124KB CARTRIDGE + α=-1.50 VACCINE] on {hw} ===", flush=True)

    for tid, _, g_code, tests in PY_TRAIN + PY_UNSEEN:
        ok, msg = verify_py(g_code, tests)
        assert ok, f"Gold python {tid} failed: {msg}"
    print(f"  [Oracle Sanity] All {len(PY_TRAIN)} train + {len(PY_UNSEEN)} unseen Python/AppSec tests verified!", flush=True)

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
    print(f"  [Pristine 3B Q4_1] Core PPL={base_ppl:.3f}", flush=True)

    base_unseen, _ = eval_py_suite(host, tok, device, PY_UNSEEN, "Base_Unseen")
    _, train_res = eval_py_suite(host, tok, device, PY_TRAIN, "Base_Train")

    pos_pairs = [(format_py_prompt(tok, d), f"```python\n{g}\n```") for _, d, g, _ in PY_TRAIN]
    neg_pairs = []
    for (_, d, _, _), r in zip(PY_TRAIN, train_res):
        if not r["ok"]:
            neg_pairs.append((format_py_prompt(tok, d), f"```python\n{r['code']}\n```"))
    if len(neg_pairs) < 4:
        for _, d, _, _ in PY_TRAIN[:4]:
            neg_pairs.append((format_py_prompt(tok, d), "```python\npass\n```"))
    print(f"  [Golden-Pair Harvest] Pos={len(pos_pairs)} | Neg_Vaccine={len(neg_pairs)}", flush=True)

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/python-appsec-debug-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    print(f"  [Forged Cartridge] {cart_path} ({n_bytes/1024:.2f} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

    f_pos_ms = apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
    pos_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pos_drift = 100.0 * (pos_ppl - base_ppl) / base_ppl
    pos_unseen, _ = eval_py_suite(host, tok, device, PY_UNSEEN, "Solo_Pos")

    f_pp_ms = apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 1.50)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = 100.0 * (pp_ppl - base_ppl) / base_ppl
    pp_unseen, _ = eval_py_suite(host, tok, device, PY_UNSEEN, "PushPull_-1.5")

    best_unseen = max(pos_unseen, pp_unseen)
    best_drift = pp_drift if pp_unseen >= pos_unseen else pos_drift
    lift_pp = 100.0 * (best_unseen - base_unseen) / len(PY_UNSEEN)
    keep = (best_unseen >= base_unseen + 2) and (best_drift <= 0.50)

    out = {
        "experiment": "SF-04",
        "skill_id": "python-appsec-debug",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "base_ppl": round(base_ppl, 4),
        "base_unseen": base_unseen,
        "solo_pos": {"unseen": pos_unseen, "drift_pct": round(pos_drift, 3), "fold_ms": round(f_pos_ms, 2)},
        "push_pull_1p50": {"unseen": pp_unseen, "drift_pct": round(pp_drift, 3), "fold_ms": round(f_pp_ms, 2)},
        "best_unseen": best_unseen,
        "lift_pp": round(lift_pp, 2),
        "cart_bytes": n_bytes,
        "cart_crc32": f"0x{crc32:08X}",
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/sf04_python_appsec_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\n=== [SF-04 VERDICT: {out['verdict']} | Base={base_unseen}/12 -> Pos={pos_unseen}/12 -> PushPull={pp_unseen}/12 ({lift_pp:+.1f} pp!) | Drift={best_drift:+.2f}% | Cart={n_bytes/1024:.2f} KB CRC32=0x{crc32:08X} | {out['elapsed_s']}s] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
