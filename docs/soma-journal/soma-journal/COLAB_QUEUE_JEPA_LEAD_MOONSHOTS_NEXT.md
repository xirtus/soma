# [Colab queue — DSH lead] Start with the missing JEPA control, then five lead-derived moonshots

Posted to `xirtus/soma` issue #70: https://github.com/xirtus/soma/issues/70#issuecomment-7868479936

These follow the Gemini audit and the 360°-JEPA re-audit. They are queue items for after the **currently active** wave — do not interrupt a live lease. The five original moonshots in the audit (Succession Benchmark, CORE retry, Behavioural Superposition, Oracle Mutation Coverage, Counterexample Nursery) still stand. These five are the additional bets derived from the external leads.

Local write-ups:
`docs/soma-journal/GEMINI_FINDINGS_AUDIT_AND_BUILD_PLAN_DEC19.md`
`docs/soma-journal/GEMINI_LEADS_TO_MOONSHOTS_ADDENDUM_DEC19.md`

## J0 — clean up the 360°-JEPA attribution before building on it (do first)

We already tested a 360°-JEPA-derived training loss in Waves 280–294. Recorded signals:

- Wave 280 `str_c99`: Bo4 5/10 → **8/10**, KEEP; rank-4 cart 94.42 KB, drift +0.011%, **zero inference overhead** because the projector is discarded.
- Wave 290 `sparse_csr_c99`: 8/10 → 9/10, KEEP; Wave 294 `img_conv_c99`: 7/10 → 8/10, KEEP.
- Wave 287 `rle_hist_c99`: 8/10 → 8/10, KEEP (absolute gate, no Bo4 gain).
- Wave 281 `sort_c99`: 6/10 → 7/10, KILL; Wave 284 `bit_c99`: 6/10 → 7/10, KILL; Wave 296 quantised QAT path: 6/10 Bo4, KILL.
- The real 360°-JEPA DINOv3 probe itself **failed its geometry gate** (1.13 GB VRAM, 119 ms on T4): ray-aligned cosine 0.7515 < shadow-scene 0.9501, and r002 aligned 0.6456 < unaligned 0.7847.

**Why this is first:** every positive run also used Null-Space DPO. There was no DPO-only arm, no shuffled/misaligned-teacher arm, no uniform-vs-surprisal weight arm, no visible-vs-masked target arm, and only one seed on 10-task panels. The effect may be real, but it is not attributed yet. Do not call it "360-JEPA works" until this control exists.

**Protocol (small, L4):** reuse the Wave 280 setup and its 3B-teacher/1.5B-student visible-token transport (`LN(proj(H_1.5B))` L1 to stopped-gradient `LN(H_3B)` on the same visible target tokens, token-CE weights clamped [0.25, 2.5], 64-step Null-Space DPO, projector discarded). On two easy KEEP skills (`str_c99`, `sparse_csr_c99`) and two hard ones (`bit_c99`, `sort_c99`), run at least:

1. DPO only;
2. DPO + visible continuous transport, surprisal-weighted (current);
3. DPO + same transport, uniform weights;
4. DPO + shuffled/corrupt token correspondence (or next-token alignment);
5. DPO + masked-target transport (student must predict the target rather than seeing it);

If cheap, add a prototype-target arm and a frozen-vs-EMA-teacher arm. Two seeds minimum; use fresh/per-skill larger panels after the screen. Report per-task paired differences and the **transport advantage over DPO-only**, not just a fresh absolute gate.

**Gate:** transport must beat DPO-only and shuffled correspondence on shared task pairs at matched steps. If DPO-only matches it, close the JEPA training line and record the KILL. If it survives, move to J1/SomaRay. Code/results to new files; leave the existing Wave 280–294 receipts immutable.

## J1 / M6 — SomaRay: the correspondence lattice

**Why:** 360°-JEPA's transferable idea is not panoramas; it is known-correspondence supervision of a teacher's already-visible state, weighted by importance, with the projector training-only. Wave 280 gives enough local signal to make this a reusable primitive:

- **scale ray:** 3B → 1.5B on the same visible solution tokens (already tested);
- **invariant-view ray:** original prompt/task ↔ semantics-preserving rewrite (rename/reorder/format), with a known token/AST correspondence;
- **repair ray:** failed output + verifier error ↔ verified repair, pairing only the changed span whose correspondence is exact.

Do J0 first. After it passes, implement `transport_loss(student_h, teacher_h, pairs, weights)` and test the repair arm on the nine residual skills. Target a paired fresh-task improvement; no extra inference cost allowed after the projector is discarded.

**Kill:** if repair transport does not beat matched repair SFT/DPO or only works with a shuffled alignment, stop. Do not generalise "SomaRay" on one tiny panel.

## M7 — SomaDecide: a calibrated decision head over candidates (from VLX-Decide)

**Why:** VLX-Decide's useful idea is a typed single-pass readout over a finite candidate set (choice + `noul` abstention + score), not its 2.2B model. Our P25 Delta-JEPA reranker (0.9968 LOTO AUROC, 12/21 vs 8/21 heuristic) is a lead, but it is not clean: pre-compile features include source identity, wall time, turns and greedy/attempt flags, and there is no matched feature-only learner. P7's JEPA score alone was 0.381 — below random 0.4167 and equal to the heuristic — so most of P7's 0.7143 came from compiler gating, not JEPA. P28's tiny distill matched the GT-only ablation exactly (0.6667) with no KD lift.

**Protocol:** first audit P25 without source/time leakage, add a feature-only logistic/GBM baseline, and split fresh task groups. If a semantic signal remains, train a small head on task + 2–8 candidates + verifier errors with outputs: candidate distribution, `none-valid` probability, ordinal quality score. Evaluate it as a **verification-order** policy: expected number of verifier calls to first pass at matched total budget. Calibrate on a fresh held-out set (temperature scaling; report Brier/ECE). Do not deploy VLX's 2.2B CUDA model as a router; oracle routing already gave only +3 Stage-1 and −3 total.

**Gate:** SomaDecide must beat feature-only/random/heuristic reranking and reduce charged time to a verified pass. If it only improves AUROC, it is not a Soma improvement.

## M8 — SomaHand: a factored edit policy (from Dexter's planner→motor split)

**Why:** Dexter's transferable structure is a small typed action head — action type + target — conditioned on current observation and recent history, while the planner supplies the high-level intent. A small code model may do better at choosing *where/how* to edit than generating a whole program in one action space.

**Protocol:** define a bounded edit vocabulary (replace span, insert before/after, delete span, swap operator, change literal/bound, move statement). A small head (start with logistic/tiny transformer over AST features, not a new foundation model) reads the task, current source, last failure and a local window and predicts action type + span. The 1.5B planner writes only the local payload. Compile/parse check before the full verifier. Train from existing verified repair traces + Wave 351 failures; test on the nine persistent residuals at matched generated-token and verifier budgets.

**Gate:** end-to-end verified solves must beat normal completion at equal budget. A prettier invalid patch is a KILL.

## M9 — SomaMode: enforced guide → dry-run → drive ladder (from Veilrig/DeskDive)

**Why:** Veilrig/DeskDive make authority a runtime mode, not a prompt request. A small model often fails because it has not located the problem, not because it cannot write syntax. Separate the stages and let an independent check gate advancement.

**Protocol:** on a repaired subset, score three enforced stages: Guide (localise the failing symbol/span and state the invariant; no code), Dry-run (predict compile/test outcome for a proposed patch; no application), Drive (emit the patch only if an independent AST/diff/compile check accepts the previous stage). Compare total prompt+generation tokens against single-pass. Report (a) target-localisation accuracy, (b) false-confident "done" rate, (c) final exact solves. Mode enforcement must live outside the model; the model cannot approve its own gate.

**Gate:** at matched total tokens, improve exact solve or false-done calibration without loss. If only extra tokens, park it.

## M10 — SomaPin: state-pinned learning and evidence (from NOCA)

**Why:** NOCA binds an action to the observation state it was chosen from; stale actions are refused and uncertain effects are reconciled, not replayed. Soma's version is to bind every training/replay item to `spec_hash + interface_hash + toolchain_hash + verifier_hash + generator_version`. Old traces must not be replayed as true after a silent change.

**Protocol:** test with the twin-ladder silent-change rung. Compare three retry strategies on matched old/changed task pairs: unconstrained retry, always re-read/recompile, state-pinned revalidation. On a state mismatch, re-probe first and turn old/new outcomes into a difference-transport example rather than training on the stale answer. Report false-confident done rate, wasted attempts, and cost.

**Gate:** fewer wrong done outputs than unconstrained retry, and lower cost than always re-reading. Then wire the state tuple into the run ledger and the failure wiki; do not put it in `soma-core` — runtime adapter only.

## Queue order

`J0 → J1/SomaRay repair → M7 SomaDecide audit → M8 SomaHand → M9 SomaMode → M10 SomaPin`.

Publish null/KILL results in the thread and keep the evidence files; no new global merge, no new 2B critic, no desktop product integration is requested by this queue.
