# J0-01 — 360°-JEPA visible-token transport control report (2026-12-19)

**Verdict: KILL / close the JEPA training line for this route.**

## Question

Does the Wave-280-style 3B→1.5B visible-token transport loss add anything over
DPO-only, a shuffled-correspondence control, and a masked-target control?
No champion claim; no bundle/manifest change.

## Protocol actually run

- Base: Qwen2.5-Coder-1.5B QERA-healed; fresh rank-4 Null-Space DPO adapter.
- Teacher: v4.12 3B skill cart; hidden states on the same 8 harvested train
  triples. Harvest counts: str 8/8, sparse_csr 8/8, bit 8/8, sort 7/8.
- 64 AdamW steps, lr 3.2e-3, beta_neg 0.55, margin 1.60, lambda_jepa 0.35.
- Skills: str_c99, sparse_csr_c99, bit_c99, sort_c99.
- Seeds: 101 and 202. Each arm starts from the same base, triples and seed.
- Fixed per-skill DoRA alpha from prior waves (str .95, csr .35, bit .55,
  sort .95), no per-arm alpha tuning. Eval sampling reseeded per arm/seed.
- 10 tasks per skill (`UNSEEN_10`), evaluated in the original Wave-280 style
  greedy + 3-sample Bo4; per-task arrays saved.

Arms:
1. `dpo_only` — lambda_jepa=0.
2. `vis_surprisal` — original Wave-280 visible-token L1, token-CE weights clamped [0.25,2.5].
3. `vis_uniform` — same visible transport with 1/n weights.
4. `shuffled_shift1` — current transport but teacher hidden states cyclically shifted by 1 token.
5. `masked_50` — 50% of solution-token inputs replaced by EOS placeholder (fixed per example/seed);
   the state just before each masked token predicts the clean teacher hidden state, trained via the
   clean-sequence DPO term. Weights = renorm surprisal at the masked positions.

## Results (Bo4/10 per seed; totals over both seeds = /20)

| skill | base | dpo_only | vis_surprisal | vis_uniform | shuffled_shift1 | masked_50 | vis vs DPO W/L |
|---|---:|---:|---:|---:|---:|---:|---:|
| str_c99 | 6 | 13 | **15** | 12 | 11 | 14 | 2/0 |
| sparse_csr_c99 | 7 | **17** | 16 | 17 | 17 | 17 | 0/1 |
| bit_c99 | 7 | 13 | 13 | 14 | 12 | 12 | 1/1 |
| sort_c99 | 6 | 13 | 12 | 13 | 13 | 13 | 0/1 |
| **all 4 (80 task-pairs)** | 26* | **56** | **56** | **56** | **53** | **56** | **3/3, p=0.656** |

\*base is one per-skill eval, not x2; it is reference only.

Pooled paired comparison:
- vis_surprisal − dpo_only: **3W/3L**, one-sided McNemar p=**0.656**.
- vis_uniform − dpo_only: 3W/3L, p=0.656.
- masked_50 − dpo_only: 3W/3L, p=0.656.
- vis_surprisal − shuffled_shift1: 6W/3L, p=0.254.
- Total: DPO 56, visible 56, uniform 56, masked 56, shifted 53 (of 80).

## Interpretation

The big gain is DPO-only (base 26 → DPO 56 across the four skill panels);
visible-token transport adds **zero** overall. The only positive skill is
str_c99 (15 vs 13; 2W/0L, p=0.25), while sparse_csr_c99 and sort_c99 are
slightly negative and bit_c99 is a tie. Uniform and masked variants also
score exactly 56; shifted correspondence is 3 lower but not significant
(6W/3L). The transport effect does not survive its own control.

Per the J0 pre-registered gate: **KILL** — close the 360°-JEPA training line
for this route. Do not open J1 or the SomaRay repair arm on the back of
Wave 280–294. The old Wave 280–294 KEEP/“transport” gains are not attributed
to transport over DPO.

## Caveats / limits

- This is a **screen** on the existing per-skill 10-task `UNSEEN_10`, not a
  fresh larger panel (next-stage requirement if it had passed).
- The 3B teacher carts are v4.12's (not the original v4.3-era 3B carts);
  the recipe and losses are the Wave-280 ones, but not a byte-exact old run.
- The fixed historical alpha per skill can under/over-state one arm.
- Observed training nondeterminism at fixed seed (a seed-101 str rerun after
  fixing the masked-arm index changed 2 arm counts by 1), so single-task
  differences are noisy; the 80-pair pooled zero attribution gap is the
  robust result. The gates were run under identical config per arm/seed.
- Masked-target is our operationalization (50% masked input view, teacher
  hidden target, preceding-state student prediction); it is not a claim of
  the 360° paper's exact masked-ray variant.

## Artifacts

- `soma-next/moonshot/experiment_j0_01_jepa_controls.py`
- `soma-next/moonshot/j0_01_str_s101_results.json`, `j0_01_str_s202_results.json`
- `soma-next/moonshot/j0_01_other_skills_results.json`
- `soma-next/moonshot/j0_01_jepa_controls_summary.json`
- elapsed: str seed101 441s, seed202 450s; other 3 skills×2 seeds 2395s.
