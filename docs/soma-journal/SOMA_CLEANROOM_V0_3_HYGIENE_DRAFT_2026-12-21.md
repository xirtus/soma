# DRAFT (not executed): C-hygiene preflight test on a fresh seed — 2026-12-21

Status: **design draft only; no candidate, no GPU probe.** Capability program remains closed.
The 7B greedy 8/16 is unreplicated and cannot be used as evidence.

Hypothesis H1 (post-hoc from `SOMA_CLEANROOM_V0_2_FAILURE_ANALYSIS_2026-12-21.md`): a small
C-hygiene preflight rubric (strict C99 compile contract: include needed headers, don't write
through const pointers, initialize all state, check boundary/wrap conditions) reduces the
6/8 strict-compile + uninitialized-state defects. This is a hypothesis only.

Any test needs a **fresh seed** (not v0.2):
1. Build & audit `SomaCleanroom v0.3` — 16 fresh tasks (new identities, not reused); same
   two-oracle boundary/property validation and blind audit as v0.2; hash-freeze before any run.
2. Pre-register candidate (Qwen2.5-Coder-7B-Instruct 4-bit, greedy) on v0.3; cheap-kill = same
   4-task fixed screen (≥3/4) then remaining-12 90-min run. Blind reviewers + 8 anchors.
3. Arm A = plain prompt (baseline); Arm B = same prompt + hygiene checklist (or an operator
   strict-compile preflight), settings frozen. Claim rule to be fixed before running, e.g.
   both arms pass cheap-kill and B full-16 exceeds A by ≥4/16 **with no losses on both-correct
   items**; KILL on <3/4 cheap-kill or no lift. No claim before a fresh replication.
4. Cost estimate: 2 arms × (16 tasks × 7B 4-bit) ~ few minutes generation each; one T4 slot.
5. Stop: no prompt re-tuning after outcomes, no candidate-shopping, no reuse of v0.2 labels.

Open questions before pre-reg: exact hygiene checklist wording, whether to make it prompt-side
or operator-side, and whether a v0.3 seed is justified (new independent authoring).
