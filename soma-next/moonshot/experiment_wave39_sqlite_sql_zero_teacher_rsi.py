#!/usr/bin/env python3
"""experiment_wave39_sqlite_sql_zero_teacher_rsi.py — Wave 39 Colab Local Fast RSI Breakthrough:

Tests **MB-199 (Zero-Teacher `sqlite3` SQL Query RSI on `1.55 GB Q4_1 3B`, `0` Human Labels!)**:
  - Uses Python's deterministic in-memory `sqlite3` engine as a zero-teacher execution verifier
    (checking exact row/value equivalence + zero markdown fences).
  - Self-plays `SQL_TRAIN_8` -> distills `124 KB` `k=160 Null-Space DPO` `.soma_cart` (`/tmp/rsi-sql-gen1-r4.soma_cart`).
  - Evaluates on `SQL_UNSEEN_10` (JOINs, anti-joins, CTEs, window functions, `GROUP BY HAVING`, aggregations).
  - Keep Gate: `sql_unseen_10 >= 8/10 (80%+)` AND `core_drift_pct <= +0.15%`!
"""
from __future__ import annotations

import json
import sqlite3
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

SQL_SYS = "Write a single valid SQLite SQL SELECT query answering the question. Output ONLY the raw SQL query with zero markdown fences and zero explanations."

SCHEMA_SQL = """
CREATE TABLE dept (id INT, name TEXT);
INSERT INTO dept VALUES (1, 'Eng'), (2, 'Sales'), (3, 'Ops');
CREATE TABLE emp (id INT, name TEXT, dept_id INT, salary INT, mgr_id INT);
INSERT INTO emp VALUES
  (1, 'Alice', 1, 150, NULL),
  (2, 'Bob', 1, 120, 1),
  (3, 'Cara', 2, 110, 1),
  (4, 'Dan', 2, 90, 3),
  (5, 'Eve', 1, 140, 1);
CREATE TABLE proj (id INT, emp_id INT, hours INT);
INSERT INTO proj VALUES (10, 1, 20), (11, 2, 35), (12, 2, 15), (13, 5, 40);
"""

SQL_TRAIN_8: List[Tuple[str, List[Tuple]]] = [
    ("Tables: emp(id, name, dept_id, salary, mgr_id). Return names of employees with salary > 125 ordered by name ASC.", [("Alice",), ("Eve",)]),
    ("Tables: emp(id, name, dept_id, salary, mgr_id), dept(id, name). Return dept.name and count of employees per dept for depts with >= 2 employees, ordered by dept.name ASC.", [("Eng", 3), ("Sales", 2)]),
    ("Tables: emp(id, name, dept_id, salary, mgr_id). Return total salary per dept_id ordered by dept_id ASC.", [(1, 410), (2, 200)]),
    ("Tables: emp(id, name, dept_id, salary, mgr_id), proj(id, emp_id, hours). Return emp.name for employees with NO rows in proj, ordered by emp.name ASC.", [("Cara",), ("Dan",)]),
    ("Tables: emp(id, name, dept_id, salary, mgr_id). Return top 2 highest paid employee names ordered by salary DESC.", [("Alice",), ("Eve",)]),
    ("Tables: emp(id, name, dept_id, salary, mgr_id), proj(id, emp_id, hours). Return emp.name and total hours for employees with total hours > 20, ordered by emp.name ASC.", [("Bob", 50), ("Eve", 40)]),
    ("Tables: emp(id, name, dept_id, salary, mgr_id). Return names of employees who earn more than their manager (mgr_id = manager.id), ordered by name ASC.", []),
    ("Tables: dept(id, name), emp(id, name, dept_id, salary, mgr_id). Return dept.name for departments with 0 employees.", [("Ops",)]),
]

SQL_UNSEEN_10: List[Tuple[str, List[Tuple]]] = [
    ("Tables: emp(id, name, dept_id, salary, mgr_id), dept(id, name). Return dept.name and MAX(salary) per non-empty dept ordered by dept.name ASC.", [("Eng", 150), ("Sales", 110)]),
    ("Tables: emp(id, name, dept_id, salary, mgr_id), proj(id, emp_id, hours). Return emp.name and COALESCE(SUM(hours), 0) for ALL employees ordered by emp.name ASC.", [("Alice", 20), ("Bob", 50), ("Cara", 0), ("Dan", 0), ("Eve", 40)]),
    ("Tables: emp(id, name, dept_id, salary, mgr_id). Return name of the second highest paid employee.", [("Eve",)]),
    ("Tables: emp(id, name, dept_id, salary, mgr_id), dept(id, name). Return emp.name and dept.name for employees in 'Sales' ordered by emp.salary DESC.", [("Cara", "Sales"), ("Dan", "Sales")]),
    ("Tables: emp(id, name, dept_id, salary, mgr_id), proj(id, emp_id, hours). Return COUNT(DISTINCT emp_id) who have at least 1 project.", [(3,)]),
    ("Tables: emp(id, name, dept_id, salary, mgr_id). Return emp.name for employees whose salary is strictly above the overall average salary, ordered by emp.name ASC.", [("Alice",), ("Eve",)]),
    ("Tables: emp(id, name, dept_id, salary, mgr_id). Return manager name and count of direct reports for managers with >= 2 direct reports.", [("Alice", 3)]),
    ("Tables: emp(id, name, dept_id, salary, mgr_id), dept(id, name). Return dept.name and SUM(hours) across projects of its employees (only depts with > 0 project hours), ordered by dept.name ASC.", [("Eng", 110)]),
    ("Tables: emp(id, name, dept_id, salary, mgr_id). Using a window function or subquery, return (name, salary) of the highest-paid employee in each dept_id ordered by dept_id ASC.", [("Alice", 150), ("Cara", 110)]),
    ("Tables: proj(id, emp_id, hours). Return emp_id with the highest single-project hours.", [(5,)]),
]


def run_sql_test(raw_sql: str, expected: List[Tuple]) -> Tuple[bool, str]:
    if "```" in raw_sql:
        return False, "markdown_fence_violation"
    q = raw_sql.strip()
    if not q:
        return False, "empty_query"
    try:
        con = sqlite3.connect(":memory:")
        con.executescript(SCHEMA_SQL)
        rows = con.execute(q).fetchall()
        con.close()
        if rows == expected:
            return True, ""
        return False, f"expected={expected}, got={rows[:4]}"
    except Exception as exc:
        return False, str(exc)[:140]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 39 `MB-199` ZERO-TEACHER `sqlite3` SQL QUERY RSI on {hw}")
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
        return tok.apply_chat_template([{"role": "system", "content": SQL_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_sql10(tag: str) -> int:
        ok = 0
        for prompt, exp in SQL_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_sql_test(tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), exp)[0]:
                ok += 1
        print(f"  [{tag} SQL_UNSEEN_10] {ok}/10 ({ok*10:.0f}%)", flush=True)
        return ok

    b_sql = eval_sql10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, exp) in enumerate(SQL_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            ok, err = run_sql_test(rg, exp)
            neg = f"```sql\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(f"{prompt}\n-- Previous attempt failed: {err}\n-- Output ONLY raw SQL with zero markdown fences."), return_tensors="pt").to(device)
                for k_i in range(4):
                    si = id_p if k_i == 0 else inp
                    oc = host.generate(**si, max_new_tokens=160, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1] :], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_sql_test(cand, exp)[0]:
                        win = cand
                        break
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```sql\n{win}\n```"))

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.5e-3)
    nb, crc = pack_soma_cart({k: (A * 0.80, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-sql-gen1-r4.soma_cart")
    apply_svd_guarded_hive(host, base_weights, [load_soma_cart("/tmp/rsi-sql-gen1-r4.soma_cart", device)[0]], orthogonal=True)

    drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    a_sql = eval_sql10("Gen1")
    keep = (a_sql >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave39_sqlite_sql_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "base_sql_10": b_sql,
        "after_sql_10": a_sql,
        "core_drift_pct": round(drift, 4),
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave39_sql_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 39 VERDICT: {out['verdict']} | SQL={b_sql}->{a_sql}/10 | Drift={drift:+.4f}% | {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
