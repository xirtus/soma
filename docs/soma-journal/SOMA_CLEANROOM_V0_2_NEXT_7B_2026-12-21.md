# SomaCleanroom v0.2 — next step: one pre-registered 7B candidate

**Pick (a), once.** Run a separately pre-registered Qwen2.5-Coder-7B-Instruct candidate
(4-bit if that is what fits) on the already audited, frozen 4-task SomaCleanroom v0.2 screen.
If it fails, stop this line; do not try another model or prompt.

**Why.** Two independent candidates (1.5B and 3B) both scored **1/4**, far below the frozen
3/4 gate, while both reviewer pairs classified anchors 8/8 and agreed. The task set therefore
survived its clean-room audit and is not obviously broken. The failures include both strict
C99 compile errors and real semantic mistakes. A prompt edit about compile flags could reduce
the first class, but cannot repair the semantic class, and after seeing these outputs it would
be a post-outcome prompt change. Model scale is the one clean untested axis.

**Pre-register before loading the model.**

- Freeze the same v0.2 prompt set, system message, greedy decode, one attempt/task,
  max_new_tokens 1200, 20-minute whole-screen clock, and threshold **≥3/4 CORRECT**. No edits
  to tasks, prompt, reviewers or anchors.
- Fresh blind reviewers and a new shuffle; both must classify anchors 8/8 before verdicts
  count. Clear the prior Qwen/kernel GPU tensors first (the recent 3B OOM is documented).
  Record model revision and 4-bit backend; a quantization result is not a general 7B claim.
- If ≥3/4: only then run the remaining 12 tasks under a separate run; still no capability
  claim without fresh replication. If <3/4: **STOP**, no remaining-12 run, no re-prompt, no
  second larger model.

**Not (b).** Compile-flag prompting changes the intervention after the screen was observed and
still leaves the real semantic bugs. **Not (c) yet.** One pre-registered model-capacity test
is cheap and resolves whether the benchmark is simply above this model class. It is a screen,
not a leaderboard; after this candidate, the line is closed either way.
