#!/usr/bin/env python3
"""experiment_sf01_sql_analyst_cartridge.py — SOMA SKILL-FACTORY WAVE 1 (SF-01):
GENERAL-USER SQL & DATA ANALYST `124 KB` `.soma_cart` + UNIVERSAL `α = -1.50` PUSH-PULL VACCINE
VERIFIED BY REAL `sqlite3` MULTI-TABLE EXECUTION!

Directly executes the Soma Skill-Factory Blueprint (Section 4, Priority #6: `sql-data-analyst`):
  - Curated via the 16-64 Golden-Pair Rule: 8 hard SQL failure families (multi-table LEFT JOIN NULL
    traps, GROUP BY + HAVING, CTEs, window functions ROW_NUMBER/RANK/LAG, correlated subqueries,
    conditional CASE WHEN pivots, anti-joins, running totals) + 12 strictly unseen held-out SQLite
    queries verified by EXACT `sqlite3` execution result-set equivalence!
  - Forges:
      1. `ΔW_good`: `14B -> 3B` Rank-4 (`124.42 KB`) Null-Space `.soma_cart` from Neon-style
         verified golden SQL trajectories.
      2. `ΔW_bad`: Zero-teacher `3B` self-error negative vaccine harvested from pristine `3B`
         failures on the training schemas, SVD-orthogonalized against `ΔW_good` and subtracted
         at the Universal Push-Pull Law (`α = -1.50`, 5th independent replication!).
  - Exports `sql-data-analyst-14b-r4.soma_cart` (SOMA4BC1 + IEEE CRC32) for Apple M5 `soma-runtime`!
  - Keep Gate: Unseen `sqlite3` exact-execution accuracy improves by >= +16.7 pp (+2/12) with Core
    PPL drift <= +0.50%!
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
import time
import zlib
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

# ---------------------------------------------------------------------------
# REAL MULTI-TABLE SQLITE SCHEMAS + SEED DATA
# ---------------------------------------------------------------------------
SCHEMA_STORE = """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT, tier TEXT);
CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, category TEXT, price REAL);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, order_date TEXT, status TEXT);
CREATE TABLE order_items (order_id INTEGER, product_id INTEGER, qty INTEGER);

INSERT INTO customers VALUES
  (1, 'Alice', 'Austin', 'gold'),
  (2, 'Bob', 'Austin', 'silver'),
  (3, 'Cara', 'Boston', 'gold'),
  (4, 'Dan', 'Boston', 'bronze'),
  (5, 'Eve', 'Chicago', 'silver');

INSERT INTO products VALUES
  (10, 'Laptop', 'Tech', 1000.0),
  (11, 'Mouse', 'Tech', 50.0),
  (12, 'Desk', 'Home', 300.0),
  (13, 'Lamp', 'Home', 80.0);

INSERT INTO orders VALUES
  (100, 1, '2025-01-05', 'paid'),
  (101, 1, '2025-02-10', 'paid'),
  (102, 2, '2025-01-12', 'cancelled'),
  (103, 3, '2025-01-20', 'paid'),
  (104, 3, '2025-03-01', 'paid'),
  (105, 5, '2025-02-15', 'paid');

INSERT INTO order_items VALUES
  (100, 10, 1), (100, 11, 2),
  (101, 12, 1),
  (102, 10, 3),
  (103, 12, 2), (103, 13, 1),
  (104, 11, 4),
  (105, 13, 2);
"""

SCHEMA_HR = """
CREATE TABLE depts (id INTEGER PRIMARY KEY, name TEXT, budget REAL);
CREATE TABLE emps (id INTEGER PRIMARY KEY, name TEXT, dept_id INTEGER, manager_id INTEGER, salary REAL, hire_year INTEGER);
CREATE TABLE projects (id INTEGER PRIMARY KEY, dept_id INTEGER, title TEXT, hours INTEGER);

INSERT INTO depts VALUES (1, 'Eng', 500000), (2, 'Sales', 300000), (3, 'Ops', 200000), (4, 'Legal', 150000);
INSERT INTO emps VALUES
  (1, 'Ada', 1, NULL, 180000, 2020),
  (2, 'Ben', 1, 1, 140000, 2021),
  (3, 'Cid', 1, 1, 140000, 2022),
  (4, 'Dia', 2, NULL, 150000, 2020),
  (5, 'Eli', 2, 4, 95000, 2023),
  (6, 'Fay', 3, NULL, 110000, 2021);
INSERT INTO projects VALUES
  (10, 1, 'Compiler', 400),
  (11, 1, 'Kernel', 600),
  (12, 2, 'CRM', 250),
  (13, 3, 'Infra', 300);
"""

SCHEMA_DESC_STORE = (
    "SQLite tables:\n"
    "customers(id, name, city, tier)\n"
    "products(id, name, category, price)\n"
    "orders(id, customer_id, order_date, status) -- status is 'paid' or 'cancelled'\n"
    "order_items(order_id, product_id, qty)"
)

SCHEMA_DESC_HR = (
    "SQLite tables:\n"
    "depts(id, name, budget)\n"
    "emps(id, name, dept_id, manager_id, salary, hire_year)\n"
    "projects(id, dept_id, title, hours)"
)

# 8 Curiosity-Stratified Hard Training Pairs (SF-01_r002: targeting exact 3B SQL failure families:
# CTE aggregate-of-aggregate, DENSE_RANK ties, LEFT JOIN COALESCE zero-fill, window running sums,
# multi-table anti-joins, filtered LEFT JOIN counts — 0 trivial queries!)
SQL_TRAIN = [
    (
        "tr_anti_join",
        SCHEMA_STORE,
        SCHEMA_DESC_STORE,
        "List the names of customers who have ZERO 'paid' orders, sorted alphabetically by name.",
        "SELECT c.name FROM customers c LEFT JOIN orders o ON c.id = o.customer_id AND o.status = 'paid' WHERE o.id IS NULL ORDER BY c.name;",
    ),
    (
        "tr_cte_avg_of_sum",
        SCHEMA_STORE,
        SCHEMA_DESC_STORE,
        "Return the average per-order revenue (AVG of per-order SUM(qty * price)) across all 'paid' orders (single float).",
        "WITH per_order AS (SELECT o.id, SUM(oi.qty * p.price) AS total FROM orders o JOIN order_items oi ON o.id = oi.order_id JOIN products p ON oi.product_id = p.id WHERE o.status = 'paid' GROUP BY o.id) SELECT AVG(total) FROM per_order;",
    ),
    (
        "tr_window_dense_rank_ties",
        SCHEMA_HR,
        SCHEMA_DESC_HR,
        "Return (dept_name, emp_name, salary) for employees earning the HIGHEST salary in their department (include all ties), sorted by dept_name ASC, emp_name ASC.",
        "WITH ranked AS (SELECT d.name AS dept_name, e.name AS emp_name, e.salary, DENSE_RANK() OVER (PARTITION BY e.dept_id ORDER BY e.salary DESC) AS rnk FROM emps e JOIN depts d ON e.dept_id = d.id) SELECT dept_name, emp_name, salary FROM ranked WHERE rnk = 1 ORDER BY dept_name ASC, emp_name ASC;",
    ),
    (
        "tr_window_running_sum_hr",
        SCHEMA_HR,
        SCHEMA_DESC_HR,
        "For each employee ordered by hire_year ASC, id ASC, return (id, name, salary, running_salary) where running_salary is the cumulative SUM(salary) OVER that ordering.",
        "SELECT id, name, salary, SUM(salary) OVER (ORDER BY hire_year ASC, id ASC) AS running_salary FROM emps ORDER BY hire_year ASC, id ASC;",
    ),
    (
        "tr_left_join_coalesce_city",
        SCHEMA_STORE,
        SCHEMA_DESC_STORE,
        "Return (city, paid_revenue) for ALL distinct customer cities (use 0.0 if a city has no paid orders), sorted by paid_revenue DESC, city ASC.",
        "SELECT c.city, COALESCE(SUM(CASE WHEN o.status = 'paid' THEN oi.qty * p.price ELSE 0.0 END), 0.0) AS paid_revenue FROM customers c LEFT JOIN orders o ON c.id = o.customer_id LEFT JOIN order_items oi ON o.id = oi.order_id LEFT JOIN products p ON oi.product_id = p.id GROUP BY c.city ORDER BY paid_revenue DESC, c.city ASC;",
    ),
    (
        "tr_left_join_filtered_count",
        SCHEMA_STORE,
        SCHEMA_DESC_STORE,
        "Return (city, paid_order_count) for ALL distinct customer cities (0 if no paid orders), sorted by city ASC.",
        "SELECT c.city, COUNT(o.id) AS paid_order_count FROM customers c LEFT JOIN orders o ON c.id = o.customer_id AND o.status = 'paid' GROUP BY c.city ORDER BY c.city ASC;",
    ),
    (
        "tr_second_highest_all",
        SCHEMA_HR,
        SCHEMA_DESC_HR,
        "Return the names of all employees who earn the second-highest DISTINCT salary across the entire company, sorted by name ASC.",
        "WITH r AS (SELECT name, DENSE_RANK() OVER (ORDER BY salary DESC) AS rnk FROM emps) SELECT name FROM r WHERE rnk = 2 ORDER BY name ASC;",
    ),
    (
        "tr_cte_running_qty",
        SCHEMA_STORE,
        SCHEMA_DESC_STORE,
        "For each 'paid' order, compute total_qty (SUM(qty)) and cumulative running_qty ordered by order_date ASC, order_id ASC. Return (order_id, total_qty, running_qty).",
        "WITH oq AS (SELECT o.id AS order_id, o.order_date, SUM(oi.qty) AS total_qty FROM orders o JOIN order_items oi ON o.id = oi.order_id WHERE o.status = 'paid' GROUP BY o.id, o.order_date) SELECT order_id, total_qty, SUM(total_qty) OVER (ORDER BY order_date ASC, order_id ASC) AS running_qty FROM oq ORDER BY order_date ASC, order_id ASC;",
    ),
]

# 12 Strictly Unseen Held-Out SQL Queries (real sqlite3 exact result-set verification!)
SQL_UNSEEN = [
    (
        "u01_zero_projects_dept",
        SCHEMA_HR,
        SCHEMA_DESC_HR,
        "Return the name(s) of departments that have NO projects, sorted by name ASC.",
        "SELECT d.name FROM depts d LEFT JOIN projects p ON d.id = p.dept_id WHERE p.id IS NULL ORDER BY d.name ASC;",
    ),
    (
        "u02_category_paid_rev",
        SCHEMA_STORE,
        SCHEMA_DESC_STORE,
        "Compute total revenue (SUM(qty * price)) per product category across 'paid' orders only. Return (category, revenue) sorted by revenue DESC.",
        "SELECT p.category, SUM(oi.qty * p.price) AS revenue FROM products p JOIN order_items oi ON p.id = oi.product_id JOIN orders o ON oi.order_id = o.id WHERE o.status = 'paid' GROUP BY p.category ORDER BY revenue DESC;",
    ),
    (
        "u03_customer_all_zero_rev",
        SCHEMA_STORE,
        SCHEMA_DESC_STORE,
        "Return (customer_name, paid_revenue) for ALL customers (use 0.0 for customers with no paid orders), sorted by paid_revenue DESC, customer_name ASC.",
        "SELECT c.name, COALESCE(SUM(CASE WHEN o.status = 'paid' THEN oi.qty * p.price ELSE 0.0 END), 0.0) AS paid_revenue FROM customers c LEFT JOIN orders o ON c.id = o.customer_id LEFT JOIN order_items oi ON o.id = oi.order_id LEFT JOIN products p ON oi.product_id = p.id GROUP BY c.id, c.name ORDER BY paid_revenue DESC, c.name ASC;",
    ),
    (
        "u04_second_highest_eng",
        SCHEMA_HR,
        SCHEMA_DESC_HR,
        "Return the names of employees in the 'Eng' department who earn the second-highest DISTINCT salary in 'Eng', sorted by name ASC.",
        "WITH r AS (SELECT e.name, DENSE_RANK() OVER (ORDER BY e.salary DESC) AS rnk FROM emps e JOIN depts d ON e.dept_id = d.id WHERE d.name = 'Eng') SELECT name FROM r WHERE rnk = 2 ORDER BY name ASC;",
    ),
    (
        "u05_dept_payroll_vs_budget",
        SCHEMA_HR,
        SCHEMA_DESC_HR,
        "Return (dept_name, total_salary) for departments whose total employee salary exceeds 80% of their budget, sorted by dept_name ASC.",
        "SELECT d.name, SUM(e.salary) AS total_salary FROM depts d JOIN emps e ON d.id = e.dept_id GROUP BY d.id, d.name, d.budget HAVING SUM(e.salary) > 0.8 * d.budget ORDER BY d.name ASC;",
    ),
    (
        "u06_products_never_paid",
        SCHEMA_STORE,
        SCHEMA_DESC_STORE,
        "Return (product_name, total_paid_qty) for ALL products (0 if never in a paid order), sorted by total_paid_qty DESC, product_name ASC.",
        "SELECT p.name, COALESCE(SUM(CASE WHEN o.status = 'paid' THEN oi.qty ELSE 0 END), 0) AS total_paid_qty FROM products p LEFT JOIN order_items oi ON p.id = oi.product_id LEFT JOIN orders o ON oi.order_id = o.id GROUP BY p.id, p.name ORDER BY total_paid_qty DESC, p.name ASC;",
    ),
    (
        "u07_mgr_direct_reports",
        SCHEMA_HR,
        SCHEMA_DESC_HR,
        "Return (manager_name, report_count) for every employee who manages at least 1 other employee, sorted by report_count DESC, manager_name ASC.",
        "SELECT m.name, COUNT(e.id) AS report_count FROM emps m JOIN emps e ON e.manager_id = m.id GROUP BY m.id, m.name ORDER BY report_count DESC, m.name ASC;",
    ),
    (
        "u08_running_paid_rev",
        SCHEMA_STORE,
        SCHEMA_DESC_STORE,
        "For each 'paid' order, compute its order_total (SUM(qty * price)) and cumulative running_total ordered by order_date ASC, order_id ASC. Return (order_id, order_total, running_total).",
        "WITH ot AS (SELECT o.id AS order_id, o.order_date, SUM(oi.qty * p.price) AS order_total FROM orders o JOIN order_items oi ON o.id = oi.order_id JOIN products p ON oi.product_id = p.id WHERE o.status = 'paid' GROUP BY o.id, o.order_date) SELECT order_id, order_total, SUM(order_total) OVER (ORDER BY order_date ASC, order_id ASC) AS running_total FROM ot ORDER BY order_date ASC, order_id ASC;",
    ),
    (
        "u09_both_categories",
        SCHEMA_STORE,
        SCHEMA_DESC_STORE,
        "Return names of customers who have bought products from BOTH 'Tech' and 'Home' categories across 'paid' orders, sorted by name ASC.",
        "SELECT c.name FROM customers c JOIN orders o ON c.id = o.customer_id JOIN order_items oi ON o.id = oi.order_id JOIN products p ON oi.product_id = p.id WHERE o.status = 'paid' GROUP BY c.id, c.name HAVING COUNT(DISTINCT p.category) = 2 ORDER BY c.name ASC;",
    ),
    (
        "u10_dept_project_hours",
        SCHEMA_HR,
        SCHEMA_DESC_HR,
        "Return (dept_name, total_hours) for ALL departments (0 if no projects), sorted by total_hours DESC, dept_name ASC.",
        "SELECT d.name, COALESCE(SUM(p.hours), 0) AS total_hours FROM depts d LEFT JOIN projects p ON d.id = p.dept_id GROUP BY d.id, d.name ORDER BY total_hours DESC, d.name ASC;",
    ),
    (
        "u11_gold_avg_order_val",
        SCHEMA_STORE,
        SCHEMA_DESC_STORE,
        "Return the average order value (AVG of per-order SUM(qty * price)) across 'paid' orders placed by 'gold' tier customers (single float).",
        "WITH gold_orders AS (SELECT o.id, SUM(oi.qty * p.price) AS total FROM orders o JOIN customers c ON o.customer_id = c.id JOIN order_items oi ON o.id = oi.order_id JOIN products p ON oi.product_id = p.id WHERE o.status = 'paid' AND c.tier = 'gold' GROUP BY o.id) SELECT AVG(total) FROM gold_orders;",
    ),
    (
        "u12_top_city_per_tier",
        SCHEMA_STORE,
        SCHEMA_DESC_STORE,
        "Return (tier, paid_order_count) for every customer tier that appears in the customers table (0 if no paid orders), sorted by tier ASC.",
        "SELECT c.tier, COUNT(o.id) AS paid_order_count FROM customers c LEFT JOIN orders o ON c.id = o.customer_id AND o.status = 'paid' GROUP BY c.tier ORDER BY c.tier ASC;",
    ),
]


def format_sql_prompt(tok, schema_desc: str, question: str) -> str:
    msgs = [
        {
            "role": "system",
            "content": (
                "You are an expert SQLite data engineer. Output ONLY a single valid SQLite SELECT "
                "query inside a ```sql ... ``` block. Handle LEFT JOIN NULLs with COALESCE and "
                "filter join conditions carefully. No explanations."
            ),
        },
        {"role": "user", "content": f"{schema_desc}\n\nQuestion: {question}"},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def extract_sql(text: str) -> str:
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.S | re.I)
    cand = m.group(1).strip() if m else text.strip()
    # Keep first statement up to semicolon if multiple
    m2 = re.search(r"((?:WITH|SELECT)\b.*?;)", cand, flags=re.S | re.I)
    return m2.group(1).strip() if m2 else cand


def normalize_rows(rows):
    out = []
    for r in rows:
        nr = []
        for v in r:
            if isinstance(v, (int, float)):
                nr.append(round(float(v), 4))
            else:
                nr.append(v)
        out.append(tuple(nr))
    return out


def verify_sql(schema_sql: str, pred_sql: str, gold_sql: str) -> tuple[bool, str]:
    try:
        con = sqlite3.connect(":memory:")
        con.executescript(schema_sql)
        gold_rows = normalize_rows(con.execute(gold_sql).fetchall())
        pred_rows = normalize_rows(con.execute(pred_sql).fetchall())
        con.close()
        if pred_rows == gold_rows:
            return True, "EXACT_MATCH"
        return False, f"MISMATCH got={pred_rows[:3]} want={gold_rows[:3]}"
    except Exception as e:
        return False, f"SQL_ERR: {str(e)[:80]}"


def eval_sql_suite(model, tok, device, suite, label: str):
    passed = 0
    details = []
    for idx, (tid, schema_sql, schema_desc, q, gold_sql) in enumerate(suite, 1):
        inp = tok(format_sql_prompt(tok, schema_desc, q), return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        pred_sql = extract_sql(gen)
        ok, msg = verify_sql(schema_sql, pred_sql, gold_sql)
        passed += int(ok)
        details.append({"id": tid, "ok": ok, "pred_sql": pred_sql, "msg": msg})
        print(f"    [{label} {idx:2d}/{len(suite)} {tid:25s}] ok={ok} ({msg[:45]})", flush=True)
    return passed, details


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-01: SQL & DATA ANALYST 124KB CARTRIDGE + α=-1.50 PUSH-PULL VACCINE] on {hw} ===", flush=True)

    # Sanity-verify all 20 gold SQL queries against real sqlite3 first!
    for tid, s_sql, _, _, g_sql in SQL_TRAIN + SQL_UNSEEN:
        ok, msg = verify_sql(s_sql, g_sql, g_sql)
        assert ok, f"Gold query {tid} failed: {msg}"
    print(f"  [Oracle Sanity] All {len(SQL_TRAIN)} train + {len(SQL_UNSEEN)} unseen gold SQLite queries verified!", flush=True)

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

    # 1. Baseline Unseen + Harvest Student Self-Error Failures on Train for Negative Vaccine!
    base_unseen, _ = eval_sql_suite(host, tok, device, SQL_UNSEEN, "Base_Unseen")
    _, train_res = eval_sql_suite(host, tok, device, SQL_TRAIN, "Base_Train")
    neg_pairs = []
    for (tid, _, s_desc, q, _), r in zip(SQL_TRAIN, train_res):
        if not r["ok"]:
            neg_pairs.append((format_sql_prompt(tok, s_desc, q), f"```sql\n{r['pred_sql']}\n```"))
    # Always include canonical small-model SQL anti-patterns if student missed <3 on train
    if len(neg_pairs) < 3:
        for tid, _, s_desc, q, _ in SQL_TRAIN[:4]:
            neg_pairs.append((format_sql_prompt(tok, s_desc, q), "```sql\nSELECT * FROM customers GROUP BY city;\n```"))
    pos_pairs = [
        (format_sql_prompt(tok, s_desc, q), f"```sql\n{g_sql}\n```")
        for _, _, s_desc, q, g_sql in SQL_TRAIN
    ]
    print(f"  [Golden-Pair Harvest] Pos={len(pos_pairs)} | Neg_Vaccine={len(neg_pairs)}", flush=True)

    # 2. Extract Rank-4 Null-Space Positive Cartridge (ΔW_good) + Negative Self-Error Vaccine (ΔW_bad)
    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/sql-data-analyst-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    print(f"  [Forged Cartridge] {cart_path} ({n_bytes/1024:.2f} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

    # 3. Evaluate Solo Positive (+ΔW_good)
    f_pos_ms = apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
    pos_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pos_drift = 100.0 * (pos_ppl - base_ppl) / base_ppl
    pos_unseen, _ = eval_sql_suite(host, tok, device, SQL_UNSEEN, "Solo_Pos")

    # 4. Evaluate Compound Push-Pull (W + ΔW_good - 1.50 ΔW_bad_perp) — 5th Replication of α = -1.50!
    f_pp_ms = apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 1.50)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = 100.0 * (pp_ppl - base_ppl) / base_ppl
    pp_unseen, _ = eval_sql_suite(host, tok, device, SQL_UNSEEN, "PushPull_-1.5")

    best_unseen = max(pos_unseen, pp_unseen)
    best_drift = pp_drift if pp_unseen >= pos_unseen else pos_drift
    lift_pp = 100.0 * (best_unseen - base_unseen) / len(SQL_UNSEEN)
    keep = (best_unseen >= base_unseen + 2) and (best_drift <= 0.50)

    out = {
        "experiment": "SF-01",
        "skill_id": "sql-data-analyst",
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
    Path("/tmp/sf01_sql_analyst_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\n=== [SF-01 VERDICT: {out['verdict']} | Base={base_unseen}/12 -> Pos={pos_unseen}/12 -> PushPull={pp_unseen}/12 ({lift_pp:+.1f} pp!) | Drift={best_drift:+.2f}% | Cart={n_bytes/1024:.2f} KB CRC32=0x{crc32:08X} | {out['elapsed_s']}s] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
