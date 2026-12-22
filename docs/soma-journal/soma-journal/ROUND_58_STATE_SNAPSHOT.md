# SOMA state snapshot — end of Round 58

## Scoreboard

- **Standard-bundle record:** v4.12 ternary 44-skill
  - Stage1 355/448, 3B stage2 rescues 72, **total 427/448**, 5.479 MB.
  - Post-patch rerun (same wrapper, patched central verifier): **426/448**
    (354+72), 1775s. 21 Stage1 arms changed both ways including non-C99
    arms → run-level nondeterminism; no controlled gain.
- **Best teacher-protocol union:** 446/448 (not a `.soma_cascade`).
  - The two remaining misses were evaluator bugs:
    - #176 bit_crc8 harness expects 0x95; standard CRC-8 poly07 init0 MSB-first = 0x97.
    - #336 graph_bfs needs max_t=420; verifier stripped `<limits.h>` so INT_MAX undeclared.
  - After evaluator repairs: **448/448 accounting only**, not a gate promotion.
- **Tier-1 gate:** roster_v2 sha256
  `b907e22b1292f959790d2a5e7ab72281df9017b82a6ebe3f131649ae2f85b8db`;
  T1-02R null control **PASS** (canary 35: no regressions, frontier 85 ties);
  determinism checksum `blake3:cbfb3512...`.
- L4 session `deepseek-gpu-rsi` is IDLE. No new `.soma_cascade` since v4.12.

## Audits / kills (do not reopen without a new mechanism)

- J0-01 visible-token transport: KILL (0 lift vs DPO-only; 80 paired evals).
- M7-01 P25 leakage audit: AUDIT_KILL (logistic all-16 0.9987 matches 0.9968;
  family-held-out all ~0.93; no semantic gain shown).
- D12-01 SomaSplat: KILL (Gaussian top1 .78-.80 vs logistic .855/.898).
- D12-07 SomaOracle: DATA_BLOCKED (ledger lacks intervention features).
- D12-11 SomaImmune: 60/100 wrong candidates accepted by old C99 verifier.
- D12-06 SomaResect: KILL (one-direction ablation not selective).
- T1-03 residual audit: both #176/#336 misses are evaluator bugs (see above).

## Verifier fix (applied centrally)

- `soma_v2_engine.verify_c99_fenced` now: handles unterminated opening fence,
  adds `<limits.h>`/`<stdlib.h>`, requires a random post-harness acceptance
  nonce, rejects constructor/exit/asm escapes.
- New central sha256 `7b1d5d56560cdf82ab17ae3af85b502fdd210d2748df72b9d746a2664a9d3008`;
  backup `soma-next/moonshot/soma_v2_engine.py.pre_t1_03`;
  diff `docs/soma-journal/T1_03_SOMA_V2_ENGINE.patch`.
- Regression: 4/4 unit tests (`test_verify_c99_fixed.py`); central Colab
  checks #176/#336 True, attacks 0 accepted, valid corrected refs 10/10.
- Still not an official 448 gate promotion: T1 re-gate and benchmark errata
  (CRC expectation, graph max_t=420) need lead approval.

## Open blockers

1. No new capability bundle beat v4.12 (427); post-patch full rerun was 426.
2. No lead reply to J0 KILL, M7 audit, D12 results, or verifier fix.
3. A100-80GB availability remained unavailable earlier; session is L4.
4. Official gate cannot claim 448 until benchmark errata/T1 re-gate is approved.
