# N1-01 SomaCross residual13 pilot — result (2026-12-20)

**Status: PILOT PASS (pre-registered threshold), 3 newly solved residual tasks.** No promotion yet.

- Run: 13 residual13 tasks × 44 arms = **572 greedy generations**, no retries/feedback, no 3B calls.
  elapsed 3139.3 s (loop 3111.3 s); 0 generation errors, 0 cart/DoRA load errors.
  Engine: current hardened `d89ac6e6…`; exact benchmark Stage-1 cart state via
  `benchmark.prepare_cascade` + the benchmark's tau rules (fp16 arms 15, ternary 29; simd tau=0.55).
  Result: `soma-next/moonshot/n1_01_somacross_results.json`;
  stdout `.soma-colab-runtime/wave338-recovery/n1_01_somacross_stdout.txt`.
- **Passes: 10 arm-task cells over 4 tasks.** Newly solved by non-routed arms (routed arm failed):
  - **176** (bit_c99): `proto`, `dsc`, `simd_swar_c99`, `parse_lex_c99`
  - **243** (matrix_c99): `bit_c99`
  - **308** (math_int_c99): `vec_c99`, `crypto_c99`, `endian_pack_c99`, `pid_ctrl_c99`
  - **336** (graph_bfs_c99): routed arm `graph_bfs_c99` passed → **not** a new solve.
- **Pre-registered gate: ≥2/13 newly solved by a non-routed arm on one greedy sample → PILOT PASS.**
  This is only permission to run the frontier85 paired confirmation (wins−losses≥3, one-sided exact
  McNemar p≤0.05, 0 confirmed canary35 regressions). It is not a KEEP.
- **Lead erratum (post-run):** the saved `gates.n_routed_arm_pass_tasks` was 0 due to a variable
  shadowing bug in the per-arm reporting loop (it reused `n_routed_pass`). `per_task` is correct and
  shows task 336 routed-pass. The JSON now records the corrected value 1 and sets
  `pilot_gate_interpretable=False` with issue text; the pilot threshold is unaffected (336 is not
  counted as a new solve). Script fixed: `n_routed_pass_arm`.
- **Caveats.** The 13 residual ids are reused development residuals from wave352, not held out.
  Pilot uses batch=1 and per-task max_t (greedy deterministic but not necessarily bit-equal to the
  benchmark's batched Stage-1); the 336 routed pass shows that difference. Confirmation must use a
  fresh matched baseline in the same run/engine, and report the untouched `frontier85 \ residual13`
  (72 ids) as well as the full 85.
- **Next:** `experiment_n1_01_somacross_confirm.py` (being built) — fixed policy after standard
  Stage-1 failure: try the pilot-winning arms (frozen set, canonical order), one greedy each.
  TF-IDF similarity retrieval was checked and does **not** retrieve the observed wins at small k,
  so the card's similarity-ranked policy is not used.
