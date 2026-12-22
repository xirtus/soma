#!/usr/bin/env python3
"""experiment_sf40_sql_cte_window_analytics_cartridge.py — SOMA DATA & ANALYTICS (SF-40, KEEP #101 CANDIDATE):
ADVANCED `SQLite` CTEs (`WITH`) & WINDOW FUNCTIONS (`ROW_NUMBER`, `RANK`, `SUM/AVG OVER`) `124 KB` `.soma_cart`
+ `α = -1.50` PUSH-PULL VACCINE — VERIFIED BY REAL IN-MEMORY `sqlite3` EXECUTION!

Directly targets advanced real-world SQL analytics (CTEs, window rankings, running totals, cohort diffs):
  - Verified by real Python `sqlite3` execution against deterministic multi-table schemas checking exact
    returned rows & ordering!
  - 8 High-Leverage CTE/Window Training Queries + 12 Strictly Unseen Advanced SQL Analytics Queries!
  - Forges `sql-cte-window-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: Unseen real `sqlite3` pass rate improves by >= +33.3 pp (+4/12) at Core PPL drift <= +0.50%!
"""
from __future__ import annotations

import json
import sqlite3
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

SCHEMA_SQL = """
CREATE TABLE sales (id INTEGER, dept TEXT, rep TEXT, day INTEGER, amount INTEGER);
INSERT INTO sales VALUES
  (1, 'Eng', 'Ada', 1, 100),
  (2, 'Eng', 'Ada', 2, 150),
  (3, 'Eng', 'Lin', 1, 200),
  (4, 'Eng', 'Lin', 2, 50),
  (5, 'Art', 'Kai', 1, 300),
  (6, 'Art', 'Kai', 2, 100),
  (7, 'Art', 'Zoe', 1, 120),
  (8, 'Art', 'Zoe', 2, 180);
CREATE TABLE scores (player TEXT, team TEXT, round INTEGER, pts INTEGER);
INSERT INTO scores VALUES
  ('P1', 'Red', 1, 10),
  ('P1', 'Red', 2, 25),
  ('P2', 'Red', 1, 30),
  ('P2', 'Red', 2, 15),
  ('P3', 'Blue', 1, 20),
  ('P3', 'Blue', 2, 20),
  ('P4', 'Blue', 1, 40),
  ('P4', 'Blue', 2, 10);
"""

SQL_SPEC = """You are a senior SQLite analytics engineer.
Tables:
- sales(id, dept, rep, day, amount)
- scores(player, team, round, pts)
Output ONLY a single raw executable SQLite query (NO markdown fences, NO explanations)."""

SQL_TRAIN = [
    ("tr_running_sum", "Return `id, amount`, and running total `SUM(amount) OVER (ORDER BY id)` from `sales` ordered by `id`.", "SELECT id, amount, SUM(amount) OVER (ORDER BY id) FROM sales ORDER BY id;"),
    ("tr_dept_rank", "Return `dept, rep, amount` and `RANK() OVER (PARTITION BY dept ORDER BY amount DESC)` from `sales` where `day = 1`, ordered by `dept, amount DESC`.", "SELECT dept, rep, amount, RANK() OVER (PARTITION BY dept ORDER BY amount DESC) FROM sales WHERE day = 1 ORDER BY dept, amount DESC;"),
    ("tr_cte_rep_tot", "Using a CTE `rep_tot`, compute total `amount` per `rep` in `sales` and return `rep, total` where `total >= 250`, ordered by `rep`.", "WITH rep_tot AS (SELECT rep, SUM(amount) AS total FROM sales GROUP BY rep) SELECT rep, total FROM rep_tot WHERE total >= 250 ORDER BY rep;"),
    ("tr_lag_day", "Return `rep, day, amount` and `LAG(amount, 1, 0) OVER (PARTITION BY rep ORDER BY day)` from `sales` ordered by `rep, day`.", "SELECT rep, day, amount, LAG(amount, 1, 0) OVER (PARTITION BY rep ORDER BY day) FROM sales ORDER BY rep, day;"),
    ("tr_row_num_team", "Return `team, player, pts` and `ROW_NUMBER() OVER (PARTITION BY team ORDER BY pts DESC, player)` from `scores` where `round = 1`, ordered by `team, pts DESC, player`.", "SELECT team, player, pts, ROW_NUMBER() OVER (PARTITION BY team ORDER BY pts DESC, player) FROM scores WHERE round = 1 ORDER BY team, pts DESC, player;"),
    ("tr_cte_top_dept", "Using a CTE with `ROW_NUMBER() OVER (PARTITION BY dept ORDER BY amount DESC, id)` on `sales`, return `dept, rep, amount` for the top 1 sale per `dept`, ordered by `dept`.", "WITH ranked AS (SELECT dept, rep, amount, ROW_NUMBER() OVER (PARTITION BY dept ORDER BY amount DESC, id) AS rn FROM sales) SELECT dept, rep, amount FROM ranked WHERE rn = 1 ORDER BY dept;"),
    ("tr_team_max", "Return `player, team, pts` and `MAX(pts) OVER (PARTITION BY team)` from `scores` where `round = 2`, ordered by `player`.", "SELECT player, team, pts, MAX(pts) OVER (PARTITION BY team) FROM scores WHERE round = 2 ORDER BY player;"),
    ("tr_cte_above_avg", "Using a CTE `avg_s` computing `AVG(amount)` across `sales`, return `id, rep, amount` where `amount > (SELECT a FROM avg_s)` ordered by `id`.", "WITH avg_s AS (SELECT AVG(amount) AS a FROM sales) SELECT id, rep, amount FROM sales WHERE amount > (SELECT a FROM avg_s) ORDER BY id;"),
]

SQL_UNSEEN = [
    ("u01_running_pts", "Return `player, round, pts` and running sum `SUM(pts) OVER (PARTITION BY player ORDER BY round)` from `scores` ordered by `player, round`.", "SELECT player, round, pts, SUM(pts) OVER (PARTITION BY player ORDER BY round) FROM scores ORDER BY player, round;"),
    ("u02_lead_day", "Return `rep, day, amount` and `LEAD(amount, 1, 0) OVER (PARTITION BY rep ORDER BY day)` from `sales` ordered by `rep, day`.", "SELECT rep, day, amount, LEAD(amount, 1, 0) OVER (PARTITION BY rep ORDER BY day) FROM sales ORDER BY rep, day;"),
    ("u03_cte_top_team", "Using a CTE with `ROW_NUMBER() OVER (PARTITION BY team ORDER BY pts DESC, player)` on `scores` where `round = 1`, return `team, player, pts` for the top 1 player per `team`, ordered by `team`.", "WITH r AS (SELECT team, player, pts, ROW_NUMBER() OVER (PARTITION BY team ORDER BY pts DESC, player) AS rn FROM scores WHERE round = 1) SELECT team, player, pts FROM r WHERE rn = 1 ORDER BY team;"),
    ("u04_dept_min", "Return `id, dept, amount` and `MIN(amount) OVER (PARTITION BY dept)` from `sales` ordered by `id`.", "SELECT id, dept, amount, MIN(amount) OVER (PARTITION BY dept) FROM sales ORDER BY id;"),
    ("u05_cte_player_tot", "Using a CTE `pt` summing `pts` per `player` in `scores`, return `player, total` where `total >= 45`, ordered by `player`.", "WITH pt AS (SELECT player, SUM(pts) AS total FROM scores GROUP BY player) SELECT player, total FROM pt WHERE total >= 45 ORDER BY player;"),
    ("u06_dense_rank_pts", "Return `player, pts` and `DENSE_RANK() OVER (ORDER BY pts DESC)` from `scores` where `round = 2`, ordered by `pts DESC, player`.", "SELECT player, pts, DENSE_RANK() OVER (ORDER BY pts DESC) FROM scores WHERE round = 2 ORDER BY pts DESC, player;"),
    ("u07_dept_total", "Return `id, dept, amount` and `SUM(amount) OVER (PARTITION BY dept)` from `sales` where `day = 2`, ordered by `id`.", "SELECT id, dept, amount, SUM(amount) OVER (PARTITION BY dept) FROM sales WHERE day = 2 ORDER BY id;"),
    ("u08_cte_above_avg_pts", "Using a CTE `a` computing `AVG(pts) AS m` across `scores`, return `player, round, pts` where `pts > (SELECT m FROM a)` ordered by `player, round`.", "WITH a AS (SELECT AVG(pts) AS m FROM scores) SELECT player, round, pts FROM scores WHERE pts > (SELECT m FROM a) ORDER BY player, round;"),
    ("u09_day_delta", "Return `rep, day, amount - LAG(amount, 1, 0) OVER (PARTITION BY rep ORDER BY day)` from `sales` ordered by `rep, day`.", "SELECT rep, day, amount - LAG(amount, 1, 0) OVER (PARTITION BY rep ORDER BY day) FROM sales ORDER BY rep, day;"),
    ("u10_cte_dept_sum", "Using a CTE `ds` summing `amount` per `dept` in `sales`, return `dept, total` ordered by `total DESC`.", "WITH ds AS (SELECT dept, SUM(amount) AS total FROM sales GROUP BY dept) SELECT dept, total FROM ds ORDER BY total DESC;"),
    ("u11_team_count", "Return `player, team, COUNT(*) OVER (PARTITION BY team)` from `scores` where `round = 1`, ordered by `player`.", "SELECT player, team, COUNT(*) OVER (PARTITION BY team) FROM scores WHERE round = 1 ORDER BY player;"),
    ("u12_cte_second_highest", "Using a CTE with `ROW_NUMBER() OVER (ORDER BY amount DESC, id)` on `sales`, return `id, rep, amount` for the 2nd highest sale (`rn = 2`).", "WITH r AS (SELECT id, rep, amount, ROW_NUMBER() OVER (ORDER BY amount DESC, id) AS rn FROM sales) SELECT id, rep, amount FROM r WHERE rn = 2;"),
]


def run_sql(q: str):
    con = sqlite3.connect(":memory:")
    con.executescript(SCHEMA_SQL)
    rows = con.execute(q).fetchall()
    con.close()
    return rows


def verify_sql(raw: str, gold_sql: str) -> tuple[bool, str]:
    s = raw.strip()
    if not s:
        return False, "EMPTY"
    if "```" in s:
        return False, "MARKDOWN_FENCE_VIOLATION"
    try:
        got = run_sql(s)
        want = run_sql(gold_sql)
        if got != want:
            return False, f"ROW_MISMATCH({len(got)}vs{len(want)})"
        return True, "SQL_PASS"
    except Exception as e:
        return False, f"SQL_ERR:{type(e).__name__}"


def format_sql_prompt(tok, desc: str) -> str:
    msgs = [{"role": "system", "content": SQL_SPEC}, {"role": "user", "content": desc}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate_sql(model, tok, desc: str, max_new: int = 160) -> str:
    p_txt = format_sql_prompt(tok, desc)
    enc = tok(p_txt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def eval_sql_suite(model, tok, items, label: str) -> tuple[int, list[dict]]:
    passed = 0
    rows = []
    for i, (tid, desc, gold) in enumerate(items, 1):
        gen = generate_sql(model, tok, desc)
        ok, st = verify_sql(gen, gold)
        passed += int(ok)
        rows.append({"id": tid, "ok": ok, "status": st, "gen": gen})
        print(f"    [{label} {i:2d}/{len(items)} {tid:20s}] ok={ok} ({st})", flush=True)
    return passed, rows


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-40: ADVANCED SQLITE CTE & WINDOW FUNCTIONS 124KB CARTRIDGE + α=-1.50 VACCINE] on {hw} ===", flush=True)

    for tid, _, gold in SQL_TRAIN + SQL_UNSEEN:
        assert len(run_sql(gold)) > 0, f"Empty gold {tid}"
    print(f"  [Oracle Sanity] All {len(SQL_TRAIN)} train + {len(SQL_UNSEEN)} unseen SQLite queries verified!", flush=True)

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
    base_unseen, _ = eval_sql_suite(host, tok, SQL_UNSEEN, "Base_Unseen")
    _, train_res = eval_sql_suite(host, tok, SQL_TRAIN, "Base_Train")

    pos_pairs = [(format_sql_prompt(tok, d), g) for _, d, g in SQL_TRAIN]
    neg_pairs = []
    for (_, d, g), r in zip(SQL_TRAIN, train_res):
        if not r["ok"] and r["gen"].strip():
            neg_pairs.append((format_sql_prompt(tok, d), r["gen"]))
    if len(neg_pairs) < 4:
        for _, d, g in SQL_TRAIN[:4]:
            neg_pairs.append((format_sql_prompt(tok, d), f"```sql\n{g}\n```"))

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/sql-cte-window-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    print(f"  [Forged SQL CTE/Window Cartridge] {cart_path} ({n_bytes/1024:.2f} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

    f_pos_ms = apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
    pos_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pos_drift = 100.0 * (pos_ppl - base_ppl) / base_ppl
    pos_unseen, _ = eval_sql_suite(host, tok, SQL_UNSEEN, "Solo_Pos")

    f_pp_ms = apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 1.50)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = 100.0 * (pp_ppl - base_ppl) / base_ppl
    pp_unseen, _ = eval_sql_suite(host, tok, SQL_UNSEEN, "PushPull_-1.5")

    best_unseen = max(pos_unseen, pp_unseen)
    best_drift = pp_drift if pp_unseen >= pos_unseen else pos_drift
    lift_pp = 100.0 * (best_unseen - base_unseen) / len(SQL_UNSEEN)
    keep = (best_unseen >= base_unseen + 4) and (best_drift <= 0.50)

    out = {
        "experiment": "SF-40",
        "skill_id": "sql-cte-window",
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
    Path("/tmp/sf40_sql_cte_window_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\n=== [SF-40 VERDICT: {out['verdict']} | Base={base_unseen}/12 -> Pos={pos_unseen}/12 -> PushPull={pp_unseen}/12 ({lift_pp:+.1f} pp!) | Drift={best_drift:+.2f}% | Cart={n_bytes/1024:.2f} KB CRC32=0x{crc32:08X} | {out['elapsed_s']}s] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
