# Soma AI-evolution strategy · 2026-12-15

This note synthesizes the 2026-12-14/15 A100 program, the drained backlog audit,
and the next generation of moonshots. It is a planning document, not a claim of
promotion. Every positive result still needs a sealed protocol, paired controls,
independent replay, and a fresh powered confirmation panel.

## What the current program has actually learned

- Exactness and charged-cost discipline are the main asset. Recent examples:
  059 graph B8 cut warm service 24.4–26.0% over B4 but failed strict token/native
  parity on one face ordering; 034/039 cached-choice substitutions were killed;
  width and graph changes repeatedly passed speed while failing exactness.
- Deterministic geometry/incidence/CPU solvers reach 72/72–84/84 on several
  synthetic mesh panels while the best 14B adapters remain far below that.
  Those panels are controls and information-ceiling measurements, not the main
  place to look for model capability gains.
- The strongest recent capability-adjacent result is 060: a public-discrepancy
  instruction raised verified stateful Rust repairs from 1/20 to 8/20 on a
  retrospective panel, with all clean controls kept. It is small, retrospective,
  and needs a fresh family-disjoint replication.
- Most reliable speed gains so far are engineering-scale (1.2–1.7x): graph
  dispatch, crop, two-thread checkpoint hashing, observer summaries, B4/B8
  scheduling. They are useful but not 100x capability jumps.

## Main risks / traps

- Tiny panels (12–84 cases) and many KEEPs without multiplicity or power control.
- Reused or previously inspected cohorts being described as fresh holdout.
- Synthetic-panel ceilings making deterministic solvers look like model wins.
- Proxy metrics (PPL drift, parameter ratio, warm service, token counts) presented
  as capability, deployment cost, or wall-time gains.
- Cache/fallback policies hiding wrong answers; verify exact tokens, not only
  decision agreement.
- Treating a designed 12-task DSL cartridge as general intelligence or learning.

## Where 10x–100,000x could come from

Realistic near-term 10x:

1. **Verified skill compilation**: compile verified LLM traces into deterministic
   typed programs and amortize over repeated tasks (target >=5–10x charged cost
   per exact, zero GPU at serve time, same or better verified accuracy).
2. **Verifier-guided best-of-K / retry at matched compute**: use executable public
   tests to select candidates; require >=2x verified answers per GPU-second and
   <=1% verifier false-positive rate.
3. **Shared-prefix/cache-aware serving with exact-token audit**: realistic agentic
   traces with long common prefixes; target >=5x charged cost and 2x throughput.
4. **Verifier-filtered teacher-trace distillation**: 14B teacher -> 3B/1.5B at
   fixed compute, family-disjoint train/eval, matched self-play and unfiltered
   controls.

Speculative high-ceiling bets:

- O(1) memory with near-oracle long-context recall (Titans/fast weights + external
  store) on 16–32K multi-hop/code tasks, not 2K PPL or single-needle recall.
- Online within-session test-time learning with no replay and measured retention.
- Compositional neuro-symbolic programs over typed DSL VMs (GEO/GAME/DSP/IR/SDF).
- Autonomous discovery of new verifiable algorithms/libraries with independent
  specification and proof; otherwise this is just test memorization.

Deployment efficiency: compiled skills + exact prefix cache + KV compression +
graph/batching + cascade can plausibly yield 5–100x on repeated narrow workloads.
Report **fully charged seconds per verified exact** as the primary metric; warm
service is secondary.

## Priority experiments

All require preregistration, frozen model/tokenizer/seed/panel/verifier, paired
per-case outcomes with confidence intervals or McNemar, no hidden-test selection
in deployable arms, and fresh-panel replication before KEEP.

1. **E7 replication + power gate (do first, 40GB/80GB):** re-evaluate 060, 059
   graph B8, graph dispatch, static width, and one cartridge claim on
   independently generated 200–500 family-disjoint cases. Demote unreplicated KEEPs.
2. **E1 verified-skill compiler transfer gate:** 200+ fresh programs across >=6
   families; compare compiled programs vs LLM arm and ablated trace compiler;
   target >=5–10x charged cost at >= LLM accuracy, verifier FP <=1%.
3. **E2 verifier-guided best-of-K vs matched compute:** 200+ fresh stateful Rust
   tasks, K=1..16 curve, K=1 greedy, self-consistency and oracle-selection controls.
4. **E5 verifier-filtered teacher-trace distillation:** 14B->3B/1.5B, matched
   tokens, self-play/unfiltered/full-rank controls, held-out canary retention.
5. **E3 exact shared-prefix cache-aware serving:** >=100 realistic long-prefix
   requests, exact tokens on every request, eviction/miss costs charged.
6. **E4 compressed KV + retention policy at 16–32K task accuracy:** full-KV,
   compression-only, retention-only, random-eviction controls; >=95% full-KV
   exact accuracy at >=8x KV memory reduction.
7. **E6 within-session online test-time learning vs retry:** family-disjoint
   stream; forward-transfer >=+10 pp or >=2x efficiency, early retention >=95%.
8. **E8 typed-DSL composition vs neural CoT:** unseen compositions of SOMA GEOM /
   GAME / DSP / IR / SDF domains; matched token/FLOP budget; deterministic VM
   scoring; target >=2x tokens-per-exact first, then >=10x.

## Current backlog and lane state (2026-12-15)

- 158 archived lane jobs and 168 scoped decisions were verified after 059/060.
- No sealed GPU experiment was waiting. The only sealed-but-unrun bundle is
  `055-mb181-b1-bridge14`, explicitly held because its 054 prerequisite failed.
- All five old high-memory bundles have equivalent verified 40GB receipts; do not restore.
- Remaining unrun moonshot scripts found by audit: MB-029_r002 (Omni-3B math,
  40GB), P5-4 (Qwen2.5-3B -> Qwen3-1.7B cross-family cartridge, 40GB), MB-005
  (32B NF4 teacher -> borrow-checker cartridge; needs bitsandbytes, likely 40GB
  fit, 32B download), and P10-1 (32B BF16 teacher; strictly 80GB).
- MB-024's half in the wave21 script is deferred: its fixed KV formula yields
  ~14.7x while its preregistered gate demands >=28x; recalibrate before running.
- 80GB high-memory A100 allocation returned HTTP 503; a periodic ordinary retry
  is running in the background. Use it for P10-1 and other genuinely 80GB work,
  not for already-answered 14B runs.
