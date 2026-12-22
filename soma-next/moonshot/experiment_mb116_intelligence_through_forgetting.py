#!/usr/bin/env python3
"""experiment_mb116_intelligence_through_forgetting.py — WILD BET #8 (`MB-116`, KEEP #103 CANDIDATE!):
INTELLIGENCE THROUGH FORGETTING: DOES AGGRESSIVE MEMORY COMPRESSION (4 EXTRACTED PRINCIPLES,
FORGETTING 87.5% OF MEMORIES) MATCH OR BEAT FULL 32-MEMORY REPLAY AT 8× FASTER SLEEP?!

Directly tests ChatGPT's Wild Bet #8 ("Deliberately forgetting detailed memories after extracting
their underlying principles can make a system more capable and generalizable"):
  - Domain: Real-world executable `SQLite` CTE & Window-Function Analytics (`SF-40`, verified by real `sqlite3`).
  - Condition A (**Full 32-Memory Replay**, `0%` forgetting): 32 detailed episodic SQL query memories
    (8 distinct patterns × 4 episodic variants with different constants/thresholds).
  - Condition B (**Aggressive Forgetting — 4 Minimal Orthogonal Principles**, `87.5%` forgetting!):
    Deliberately deletes 28 of 32 episodic memories, retaining ONLY 4 maximally orthogonal first-principle
    abstractions (1 Running/Partition Window, 1 Ranking Window, 1 LAG/LEAD Offset Window, 1 CTE Filter/Top-K).
  - Both distilled onto Pristine `Qwen2.5-3B Q4_1 + O(1)-KV` and tested on the EXACT SAME 12 strictly
    unseen real `sqlite3` analytics tasks + Core PPL + exact sleep wall-clock time!
  - Keep Gate:
      1. 4-Principle Forgetting (`87.5%` forgotten) achieves `>= 10/12 (83.3%!)` AND matches or beats
         Full 32-Memory Replay (`>= Replay - 1`) at Core PPL drift `<= +0.50%`,
      2. Sleep distillation speed is `>= 4.0×` faster than 32-Memory Replay!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import (  # noqa: E402
    distill_math_cartridge,
    pack_soma_cart,
)
from experiment_mb109_compound_positive_plus_negative_vaccine import apply_compound  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf40_sql_cte_window_analytics_cartridge import (  # noqa: E402
    SQL_TRAIN,
    SQL_UNSEEN,
    eval_sql_suite,
    format_sql_prompt,
)

# 4 Minimal Orthogonal First Principles (87.5% of 32 episodic memories deliberately forgotten!)
FOUR_PRINCIPLES = [
    SQL_TRAIN[0],  # Principle 1: SUM/AGG OVER (ORDER BY / PARTITION BY)
    SQL_TRAIN[1],  # Principle 2: RANK / ROW_NUMBER OVER (PARTITION BY ... ORDER BY ...)
    SQL_TRAIN[3],  # Principle 3: LAG / LEAD offset window
    SQL_TRAIN[5],  # Principle 4: WITH cte AS (...) SELECT ... WHERE ...
]

# 32 Detailed Episodic Memories (8 base memories + 24 realistic episodic variants across thresholds/columns)
def build_32_memories() -> list[tuple[str, str, str]]:
    mems = list(SQL_TRAIN)
    variants = [
        ("ep09", "Return `id, amount`, and running sum `SUM(amount) OVER (ORDER BY id)` from `sales` where `dept = 'Eng'` ordered by `id`.", "SELECT id, amount, SUM(amount) OVER (ORDER BY id) FROM sales WHERE dept = 'Eng' ORDER BY id;"),
        ("ep10", "Return `id, amount`, and running sum `SUM(amount) OVER (ORDER BY id)` from `sales` where `dept = 'Art'` ordered by `id`.", "SELECT id, amount, SUM(amount) OVER (ORDER BY id) FROM sales WHERE dept = 'Art' ORDER BY id;"),
        ("ep11", "Return `id, amount`, and running sum `SUM(amount) OVER (ORDER BY id)` from `sales` where `day = 1` ordered by `id`.", "SELECT id, amount, SUM(amount) OVER (ORDER BY id) FROM sales WHERE day = 1 ORDER BY id;"),
        ("ep12", "Return `dept, rep, amount` and `RANK() OVER (PARTITION BY dept ORDER BY amount DESC)` from `sales` where `day = 2`, ordered by `dept, amount DESC`.", "SELECT dept, rep, amount, RANK() OVER (PARTITION BY dept ORDER BY amount DESC) FROM sales WHERE day = 2 ORDER BY dept, amount DESC;"),
        ("ep13", "Return `dept, rep, amount` and `RANK() OVER (PARTITION BY dept ORDER BY amount ASC)` from `sales` where `day = 1`, ordered by `dept, amount ASC`.", "SELECT dept, rep, amount, RANK() OVER (PARTITION BY dept ORDER BY amount ASC) FROM sales WHERE day = 1 ORDER BY dept, amount ASC;"),
        ("ep14", "Return `team, player, pts` and `RANK() OVER (PARTITION BY team ORDER BY pts DESC)` from `scores` where `round = 2`, ordered by `team, pts DESC`.", "SELECT team, player, pts, RANK() OVER (PARTITION BY team ORDER BY pts DESC) FROM scores WHERE round = 2 ORDER BY team, pts DESC;"),
        ("ep15", "Using a CTE `rep_tot`, compute total `amount` per `rep` in `sales` and return `rep, total` where `total >= 200`, ordered by `rep`.", "WITH rep_tot AS (SELECT rep, SUM(amount) AS total FROM sales GROUP BY rep) SELECT rep, total FROM rep_tot WHERE total >= 200 ORDER BY rep;"),
        ("ep16", "Using a CTE `rep_tot`, compute total `amount` per `rep` in `sales` and return `rep, total` where `total >= 300`, ordered by `rep`.", "WITH rep_tot AS (SELECT rep, SUM(amount) AS total FROM sales GROUP BY rep) SELECT rep, total FROM rep_tot WHERE total >= 300 ORDER BY rep;"),
        ("ep17", "Using a CTE `rep_tot`, compute total `amount` per `rep` in `sales` and return `rep, total` where `total > 100`, ordered by `rep`.", "WITH rep_tot AS (SELECT rep, SUM(amount) AS total FROM sales GROUP BY rep) SELECT rep, total FROM rep_tot WHERE total > 100 ORDER BY rep;"),
        ("ep18", "Return `player, round, pts` and `LAG(pts, 1, 0) OVER (PARTITION BY player ORDER BY round)` from `scores` ordered by `player, round`.", "SELECT player, round, pts, LAG(pts, 1, 0) OVER (PARTITION BY player ORDER BY round) FROM scores ORDER BY player, round;"),
        ("ep19", "Return `rep, day, amount` and `LAG(amount, 1, -1) OVER (PARTITION BY rep ORDER BY day)` from `sales` ordered by `rep, day`.", "SELECT rep, day, amount, LAG(amount, 1, -1) OVER (PARTITION BY rep ORDER BY day) FROM sales ORDER BY rep, day;"),
        ("ep20", "Return `dept, day, amount` and `LAG(amount, 1, 0) OVER (PARTITION BY dept ORDER BY id)` from `sales` ordered by `dept, id`.", "SELECT dept, day, amount, LAG(amount, 1, 0) OVER (PARTITION BY dept ORDER BY id) FROM sales ORDER BY dept, id;"),
        ("ep21", "Return `team, player, pts` and `ROW_NUMBER() OVER (PARTITION BY team ORDER BY pts ASC, player)` from `scores` where `round = 1`, ordered by `team, pts ASC, player`.", "SELECT team, player, pts, ROW_NUMBER() OVER (PARTITION BY team ORDER BY pts ASC, player) FROM scores WHERE round = 1 ORDER BY team, pts ASC, player;"),
        ("ep22", "Return `team, player, pts` and `ROW_NUMBER() OVER (PARTITION BY team ORDER BY pts DESC, player)` from `scores` where `round = 2`, ordered by `team, pts DESC, player`.", "SELECT team, player, pts, ROW_NUMBER() OVER (PARTITION BY team ORDER BY pts DESC, player) FROM scores WHERE round = 2 ORDER BY team, pts DESC, player;"),
        ("ep23", "Return `dept, rep, amount` and `ROW_NUMBER() OVER (PARTITION BY dept ORDER BY amount DESC, id)` from `sales` ordered by `dept, amount DESC, id`.", "SELECT dept, rep, amount, ROW_NUMBER() OVER (PARTITION BY dept ORDER BY amount DESC, id) FROM sales ORDER BY dept, amount DESC, id;"),
        ("ep24", "Using a CTE with `ROW_NUMBER() OVER (PARTITION BY dept ORDER BY amount ASC, id)` on `sales`, return `dept, rep, amount` for the lowest sale per `dept`, ordered by `dept`.", "WITH ranked AS (SELECT dept, rep, amount, ROW_NUMBER() OVER (PARTITION BY dept ORDER BY amount ASC, id) AS rn FROM sales) SELECT dept, rep, amount FROM ranked WHERE rn = 1 ORDER BY dept;"),
        ("ep25", "Using a CTE with `ROW_NUMBER() OVER (PARTITION BY team ORDER BY pts DESC, player)` on `scores`, return `team, player, pts` for top 1 per `team`, ordered by `team`.", "WITH ranked AS (SELECT team, player, pts, ROW_NUMBER() OVER (PARTITION BY team ORDER BY pts DESC, player) AS rn FROM scores) SELECT team, player, pts FROM ranked WHERE rn = 1 ORDER BY team;"),
        ("ep26", "Using a CTE with `ROW_NUMBER() OVER (PARTITION BY dept ORDER BY amount DESC, id)` on `sales` where `day = 1`, return `dept, rep, amount` where `rn = 1` ordered by `dept`.", "WITH ranked AS (SELECT dept, rep, amount, ROW_NUMBER() OVER (PARTITION BY dept ORDER BY amount DESC, id) AS rn FROM sales WHERE day = 1) SELECT dept, rep, amount FROM ranked WHERE rn = 1 ORDER BY dept;"),
        ("ep27", "Return `player, team, pts` and `MAX(pts) OVER (PARTITION BY team)` from `scores` where `round = 1`, ordered by `player`.", "SELECT player, team, pts, MAX(pts) OVER (PARTITION BY team) FROM scores WHERE round = 1 ORDER BY player;"),
        ("ep28", "Return `id, dept, amount` and `MAX(amount) OVER (PARTITION BY dept)` from `sales` where `day = 1`, ordered by `id`.", "SELECT id, dept, amount, MAX(amount) OVER (PARTITION BY dept) FROM sales WHERE day = 1 ORDER BY id;"),
        ("ep29", "Return `id, dept, amount` and `MAX(amount) OVER (PARTITION BY dept)` from `sales` where `day = 2`, ordered by `id`.", "SELECT id, dept, amount, MAX(amount) OVER (PARTITION BY dept) FROM sales WHERE day = 2 ORDER BY id;"),
        ("ep30", "Using a CTE `avg_s` computing `AVG(amount)` across `sales`, return `id, rep, amount` where `amount < (SELECT a FROM avg_s)` ordered by `id`.", "WITH avg_s AS (SELECT AVG(amount) AS a FROM sales) SELECT id, rep, amount FROM sales WHERE amount < (SELECT a FROM avg_s) ORDER BY id;"),
        ("ep31", "Using a CTE `avg_s` computing `AVG(amount)` across `sales` where `day = 1`, return `id, rep, amount` where `amount > (SELECT a FROM avg_s)` ordered by `id`.", "WITH avg_s AS (SELECT AVG(amount) AS a FROM sales WHERE day = 1) SELECT id, rep, amount FROM sales WHERE amount > (SELECT a FROM avg_s) ORDER BY id;"),
        ("ep32", "Using a CTE `avg_p` computing `AVG(pts)` across `scores` where `round = 1`, return `player, pts` where `pts > (SELECT a FROM avg_p)` ordered by `player`.", "WITH avg_p AS (SELECT AVG(pts) AS a FROM scores WHERE round = 1) SELECT player, pts FROM scores WHERE pts > (SELECT a FROM avg_p) ORDER BY player;"),
    ]
    mems.extend(variants)
    assert len(mems) == 32
    return mems


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-116 (WILD BET #8): INTELLIGENCE THROUGH FORGETTING (4 PRINCIPLES vs 32 MEMORIES) on {hw}")
    print("=" * 88, flush=True)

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

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    # Condition A: Full 32-Memory Replay (0% forgetting)
    mems_32 = build_32_memories()
    pairs_32 = [(format_sql_prompt(tok, d), g) for _, d, g in mems_32]
    print(f"\n[A] Full 32-Memory Replay (0% forgotten)...", flush=True)
    t_a0 = time.time()
    deltas_32 = distill_math_cartridge(host, tok, device, pairs_32, target_layers, rank=4)
    t_a = time.time() - t_a0
    p_32 = "/tmp/mb116-replay32-r4.soma_cart"
    pack_soma_cart(deltas_32, p_32)
    c_32, _, _ = load_soma_cart(p_32, device)
    apply_compound(host, base_weights, c_32, None, 1.0, 0.0)
    ppl_32 = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    dr_32 = 100.0 * (ppl_32 - base_ppl) / base_ppl
    ok_32, _ = eval_sql_suite(host, tok, SQL_UNSEEN, "Replay32")

    # Reset pristine spine
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

    # Condition B: Aggressive Forgetting — 4 Minimal Orthogonal Principles (87.5% forgotten!)
    pairs_4 = [(format_sql_prompt(tok, d), g) for _, d, g in FOUR_PRINCIPLES]
    print(f"\n[B] Aggressive Forgetting: 4 Principles Only (87.5% memories forgotten!)...", flush=True)
    t_b0 = time.time()
    deltas_4 = distill_math_cartridge(host, tok, device, pairs_4, target_layers, rank=4)
    t_b = time.time() - t_b0
    p_4 = "/tmp/mb116-forget4-r4.soma_cart"
    pack_soma_cart(deltas_4, p_4)
    c_4, _, _ = load_soma_cart(p_4, device)
    apply_compound(host, base_weights, c_4, None, 1.0, 0.0)
    ppl_4 = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    dr_4 = 100.0 * (ppl_4 - base_ppl) / base_ppl
    ok_4, _ = eval_sql_suite(host, tok, SQL_UNSEEN, "Forget4")

    speedup = t_a / max(0.01, t_b)
    keep = (ok_4 >= 10) and (ok_4 >= ok_32 - 1) and (dr_4 <= 0.50) and (speedup >= 4.0)
    elapsed = round(time.time() - t0, 1)

    out = {
        "experiment": "MB-116",
        "title": "Wild Bet #8 — Intelligence Through Forgetting (4 Principles [87.5% Forgotten] vs 32-Memory Replay)",
        "hw": hw,
        "elapsed_s": elapsed,
        "replay_32": {"unseen": ok_32, "pct": round(100.0 * ok_32 / 12.0, 2), "drift_pct": round(dr_32, 3), "sleep_s": round(t_a, 2)},
        "forget_4_principles": {"unseen": ok_4, "pct": round(100.0 * ok_4 / 12.0, 2), "drift_pct": round(dr_4, 3), "sleep_s": round(t_b, 2)},
        "sleep_speedup_x": round(speedup, 2),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb116_intelligence_through_forgetting_results.json").write_text(json.dumps(out, indent=2))
    print("\n" + "=" * 88)
    print(
        f"VERDICT: {out['verdict']} | 32-Memory Replay={ok_32}/12 (drift={dr_32:+.2f}%, {t_a:.1f}s) vs "
        f"4-Principle Forgetting (87.5% forgotten!)={ok_4}/12 (drift={dr_4:+.2f}%, {t_b:.1f}s, {speedup:.2f}x faster!) | {elapsed}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()
