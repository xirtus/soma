# Soma moonshot run notes · 2026-12-15

Running log of the leftover moonshot backlog executed after the main A100 lane
backlog was drained. Verdicts are scoped to the exact scripts and panels run;
none of these are model promotions.

## MB-029_r002 · Omni-3B math cartridge + zero-teacher vaccine

- Hardware: NVIDIA A100-SXM4-40GB; elapsed 1417.7 s; script exit 0.
- Results: [mb029_r002_results.json](../../soma-next/moonshot/mb029_r002_results.json)
  · [log](../../soma-next/moonshot/mb029_r002.log)
- Pristine Q4_1 Omni-3B: Math 4/12, core PPL 2.2494.
- **Solo 124 KB math cartridge**: Math 6/12 (+16.67 pp), Vision 4/4, Audio 2/2,
  PPL drift +0.83%. **KEEP** as a small pilot: it clears the script's frozen
  gate, but the panel is only 12 math items, the audio check is non-empty output
  only, and there is no powered fresh replication. No promotion.
- **Zero-teacher negative vaccine and push-pull arms**: 0/12 (-33.33 pp),
  3/12 (-8.33 pp), 1/12 (-25.0 pp). **KILL** these three variants. They preserve
  vision/audio but all lose math against pristine.
- Future test: independently replicate the solo cartridge on a larger fresh
  multimodal math/vision/audio panel with semantic audio scoring and controls
  for decode budget and prompt order. Do not resurrect the vaccine variants
  without a new mechanism.

## Pending in this run

- P5-4 cross-family Qwen2.5-Coder-3B -> Qwen3-1.7B cartridge: the original
  `soma-a100-lane2` session expired around 05:15 CST during this run (Colab
  server showed no active sessions). A replacement standard 40 GB A100
  `soma-a100-lane2b` was provisioned at 05:21 CST and P5-4 was restarted from
  scratch; it completed there (see P5-4 section above).
- MB-005 32B NF4 teacher -> borrow-checker cartridge: running on the replacement
  session after P5-4 exit (bitsandbytes installed, 32B model re-cached).
- P10-1 32B BF16 teacher -> 3B Rust cartridge: requires an 80 GB A100 (pending
  high-memory allocation retry; attempts 1-4 returned HTTP 503).

## P5-4 · Cross-family Qwen2.5-Coder-3B -> Qwen3-1.7B cartridge

- Hardware: NVIDIA A100-SXM4-40GB; wall clock 1566.75 s (original VM expired mid-run
  around 05:15 CST; rerun completed on replacement session `soma-a100-lane2b`).
- Results: [p5_4_crossfamily_qwen3_cartridge.json](../../soma-next/moonshot/p5_4_crossfamily_qwen3_cartridge.json)
  · [log](../../soma-next/moonshot/p5_4_crossfamily_qwen3_cartridge.log)
- Pristine Qwen3-1.7B Q4_1: train greedy 4/12, unseen greedy 0/12, unseen Bo4 1/12,
  PPL 3.8532.
- Rank-8 (265.1 KB) and rank-4 (132.6 KB) both: train greedy 3/12, unseen greedy
  0/12, unseen Bo4 0/12. PPL fell to 3.6003 (-6.56%) and 3.5813 (-7.06%), but the
  lower PPL did not translate into task gains. **Verdict KILL** for this pilot;
  the script had no explicit KEEP gate, and both ranks failed to preserve or
  improve held-out and training task performance. No promotion.

## MB-005 · 32B NF4 teacher -> 124 KB borrow-checker cartridge

- Hardware: NVIDIA A100-SXM4-40GB; elapsed 581.9 s; script exit 0.
- Results: [mb005_32b_teacher_results.json](../../soma-next/moonshot/mb005_32b_teacher_results.json)
  · [log](../../soma-next/moonshot/mb005_32b_teacher.log)
  · cartridge [rust-borrow-32b-to-3b-r4.soma_cart](../../soma-next/moonshot/rust-borrow-32b-to-3b-r4.soma_cart)
- 32B NF4 teacher: 18.16 GB peak VRAM; harvested 9/10 verified `rustc`
  borrow-checker repairs (vs 14B's 7/10).
- Forged 124.42 KB cartridge (513,312x smaller than 32B BF16): pristine Q4_1 3B
  unseen 3/8 -> **7/8 (+50.0 pp)**, core PPL drift -0.12%.
- Push-pull alpha=1.5 variant: 6/8 (+37.5 pp), drift +0.08%.
- **Verdict KEEP as a small pilot** under the script's gate. No in-run 14B.
  control (external MB-037 comparison only), only 8 unseen cases, and only the
  borrow-checker suite was evaluated despite the script docstring mentioning
  math. No fresh holdout or promotion.

## New sealed follow-up studies queued

- **061 · Fresh family-disjoint replication of the public-discrepancy instruction**
  ([directory](../../a100-forge/trace_fresh/)): 24 new two-register Rust tasks in
  4 new domains (warehouse, clinic, network, stage), fresh tape/vectors, 4 clean /
  4 silent / 4 invalid / 4 single / 8 compound. Offline preflight passed 24
  pairs and 6,216 hidden vectors; 8/8 unit tests passed; bundle sealed at
  `ceddae593967d9e7ddd38d5d7ae9ef9ff446dad739bb65e931b9e350bc2840ba`.
  Queued behind MB-005 on `soma-a100-lane2b`.
- **062 · Verifier-guided best-of-K pilot**
  ([directory](../../a100-forge/best_of_k/)): inspected-panel mechanism pilot
  comparing K=1 greedy repair, public-prefix-verified K=4/K=8 candidate
  selection, and matched first/random/plurality controls on the 058/060 24-case
  panel. Offline preflight and 11/11 unit tests passed; bundle sealed at
  `e1b0ba144bf06b8d935bea3d34e76793450caf9ae9350717daf79bca84eee16d`.
  Queued behind 061.

## 061 · Fresh family-disjoint replication result

- Hardware: `soma-a100-lane2b` standard 40 GB A100; worker 139.93 s; all sealed
  checks passed.
- Results: [RESULTS_061.md](../../a100-forge/trace_fresh/RESULTS_061.md) ·
  [scored JSON](../../a100-forge/trace_fresh/061-mb181-trace-fresh14.json)
- Fresh 24-task panel (warehouse, clinic, network, stage): focus 1/20 repairs,
  clean 4/4, 1/16 flagged edits, charged 93.59 s/fix; discrepancy instruction
  13/20 repairs, clean 4/4, 16/16 flagged edits, charged 11.55 s/fix. Net +12
  exposed repairs across four domains (p=0.000244), +7 compound repairs across
  four domains (p=0.0078125), no losses. **KEEP as a fresh-panel replication of
  the 060 instruction effect; no promotion or general-capability claim.**
- Infrastructure note: the replacement VM initially lacked the pinned 14B HF
  cache, so 061/062 workers failed in ~3 s with `ValueError: missing revision`
  in `exact_sha.locate`. Fetching `Qwen/Qwen2.5-Coder-14B-Instruct` at
  `aedcc2d42b622764e023cf882b6652e646b95671` fixed it; always pre-populate that
  cache on a fresh VM before running 058-style lane jobs.
