# Gemini's Soma findings, audited: what is true, what is not, and what to build

**Date:** 2026-12-19  
**Status:** research report and experiment plan; not a KEEP, promotion, or benchmark result  
**Repository evidence:** `integration-all-upgrades` at `1843425` (the published merge tip), plus the current wave artifacts in `soma-next/moonshot/` and notes through Wave 351. I inspected code and recorded results; I did not run a new model evaluation.

**Follow-up:** after this audit I inspected Soma's own 360°-JEPA-derived tests (Waves 279–296). They revise the priority for the *training-time transport mechanism*; see [From real leads to Soma-native mechanisms](./GEMINI_LEADS_TO_MOONSHOTS_ADDENDUM_DEC19.md). The external paper still does not validate a text result by itself; the local tests are separate evidence.

## Bottom line

Most of the named papers and repositories are real, and many of the quoted numbers are accurate. The weak part is the inference from those numbers to Soma.

1. **Soma's current bottleneck is not a missing desktop body, a missing 2B critic, or an unmerged neural architecture.** The active measured loop is a 44-skill, 448-task cascade on a quantised Qwen2.5-Coder 1.5B + 3B pair. The current leader is still v4.12 at 355/427. Repeated sampling with the *same weights* reached 435/434 in two runs. The reference router is 98.21% accurate, so routing is not where the remaining errors live.
2. **The largest immediate gain is converting that verified sampling headroom into a cost-aware policy.** The current scripts generate a full batch of 12 retries before checking whether the first one passed. Sequential, verification-first sampling plus an adaptive retry/escalation rule is testable without training and without changing `soma-core`.
3. **Do not treat the fixed 448-task score as a clean held-out measurement any more.** It has been used for selection across many waves. Before another large integration, measure how much of the score survives freshly generated, sealed tasks and semantics-preserving twins.
4. **The "v4.16 merge collapse" is not established as a collapse.** The Stage 1 spread between two runs of the *same* v4.12 configuration was 347 to 358. A single 357→352 transition is inside that noise. The justified conclusion is narrower: scalar adapter additions have not shown reliable additive gains. A causal claim about interference needs paired replication.
5. **Use the external leads as a separate, gated side track, not as the next core wave.** NVIDIA NOCA has useful state-pinned and evidence-gated patterns, but its native safety/completion controls are not inherited by Lite-mode callers. DeskDive is real and fast on measured platforms, but it is not a direct solution to a coding-cascade score. VLX-Decide is real but custom-licensed and CUDA-first, not an MLX-ready drop-in. 360°-JEPA is panoramic-vision work, not validation of Soma's text LeJEPA.

## 1. What Soma has actually measured

### 1.1 The recorded scoreboard

All of these are single runs on the same 448-task suite unless stated otherwise. "Total" is Stage 1 plus Stage 2 rescues.

| Run or protocol | Stage 1 | Total | Recorded wall time | Reading |
|---|---:|---:|---:|---|
| v4.12 standard-budget bundle | 355 | **427** | 1,687.72 s | Best recorded total before the headroom tests |
| v4.15 (matrix added to v4.12) | 357 | 426 | 1,649.89 s | Gate-qualified but not a strict improvement over v4.12 |
| v4.16 (SQL added to v4.15's stack) | 352 | 420 | 1,589.97 s | Apparent drop; not independently replicated, so not yet a causal result |
| v4.12 with oracle skill routing | 358 | 424 | 1,688.24 s | Learned router was already 440/448 = 98.21% accurate; oracle routing gains are small and the total fell |
| v4.12 + 12 extra Stage-1 and Stage-2 samples on failures | 347 → 391 | **435** | 1,945.77 s | Same-run extra block solved 44 more Stage-1 tasks and 7 more residuals |
| Exact replication of the previous protocol | 358 → 390 | **434** | 1,985.44 s | Same-run extra block solved 32 more Stage-1 tasks and 5 more residuals |

Sources: [Wave 338 result](../../soma-next/moonshot/wave338_v412_ternary_results.json), [Wave 347 note](../trajectories/notes/2026-12-19T10-08-29Z_wave347_soma_v415_ternary.md), [Wave 348 note](../trajectories/notes/2026-12-19T10-41-51Z_wave348_soma_v416_ternary.md), [Wave 349 note](../trajectories/notes/2026-12-19T11-20-34Z_wave349_oracle_route.md), [Wave 350 result](../../soma-next/moonshot/wave350_headroom_results.json), and [Wave 351 result](../../soma-next/moonshot/wave351_headroom_replication_results.json).

Three cautions matter more than the headline numbers:

- **The same configuration produced 347 and 358 Stage-1 solves in two back-to-back replications.** That is an 11-task, 2.5-point swing before any weight change. Differences of a handful of tasks across separate 448-task runs cannot be interpreted as a merge effect.
- **The 350/351 scripts do not contain a clean no-extra Stage-2 baseline.** Stage 2 runs only after the extra Stage-1 samples have removed some failures. The stored `baseline_total` is therefore not a true treatment-control comparison. The repeated, within-run facts are: the initial sample budget scored 347/358, and additional samples found 32–44 more verified Stage-1 solutions. The 435/434 final totals are strong measurements of the enlarged-budget policy; `435 − 427` is still a comparison across separate runs.
- **The 12-sample protocol costs about 15–18% more end-to-end wall time than the recorded standard v4.12 run** (1,946–1,985 s versus 1,688 s), despite sampling only failures. That is a promising return, but it is not a free gain.

The implementation exposes both of those concerns. The main sampling loop is deterministic-greedy then stochastic multi-sample, and it calls `generate(..., num_return_sequences=12)` for the extra block, verifies all 12 decoded candidates inward, and breaks only after generation has already paid for the batch: [Wave 351 script](../../soma-next/moonshot/experiment_wave351_headroom_replication_v412.py), lines 408–479 and 528–590. The same file defines the 44 skills and 448 eval items at lines 90–229.

### 1.2 The residual is concentrated

The two headroom runs had 13 and 14 final misses. Nine task IDs are common to both runs:

| Task ID | Skill bucket (from the script's fixed ordering) |
|---:|---|
| 12 | `bug` |
| 45, 47 | `sql` |
| 176 | `bit_c99` |
| 182 | `ringbuf_c99` |
| 211 | `sort_c99` |
| 243 | `matrix_c99` |
| 336 | `graph_bfs_c99` |
| 399 | `color_pixel_c99` |

This mapping comes from the `eval_items` construction at lines 184–229 of the Wave 351 script. The common set spans eight skills. SQL supplies two of the nine; the `bug` bucket is the other visibly weak area (14/16 after the extra policy in Wave 351). Every other skill is close to saturated.

That has a direct consequence: **another global merge or a general-purpose critic has at most nine known targets while it must protect the other 439 tasks** (434 pass in Wave 351, with five further non-common misses). The next useful work should be error-factorised around those residuals, not another 44-skill average.

### 1.3 Which machinery is actually in the 448 loop

The current cascade uses:

- Qwen2.5-Coder 1.5B at Stage 1 and 3B at Stage 2, quantised in the runner;
- one QLoRA/DoRA-derived cartridge per skill, selected by a dual-TF-IDF ridge router;
- a deterministic verifier after every candidate; and
- in the headroom protocol, repeated stochastic samples with the deterministic verifier as the selector.

It does **not** call the Tier-1 LeJEPA critic, the 16 KB EGM recall path, or the nightly `sleep.py` gate. Those are real parts of the wider repository, and their standalone measurements may be sound, but they are not what produced 427 or 434. A new component "plugging into Tier 1" is therefore not automatically a route to improving the active score. The report uses "Soma" to mean the whole project, but ranks proposals by their effect on the currently measured loop and on measurement validity.

## 2. Verification ledger for Gemini's claims

### 2.1 NOCA and OpenShell: real, useful, and conditional

**Confirmed from primary sources**

- [NVIDIA/NOCA](https://github.com/NVIDIA/NOCA) is an Apache-2.0 experimental toolkit for computer-use agents across desktop, browser, and terminal.
- A target runs separate HTTPS services for computer, browser, and terminal on ports 8000–8002: [NOCA architecture](https://github.com/NVIDIA/NOCA/blob/main/docs/architecture.md).
- The agent roles are real: planner, tool-using executors, and an assessor. The [agent architecture](https://github.com/NVIDIA/NOCA/blob/main/agent/docs/architecture.md) says explicitly that **the assessor has no tools**: verification is done by ordinary plan steps, and the assessor judges the recorded evidence.
- [Lite mode](https://github.com/NVIDIA/NOCA/blob/main/agent/docs/guides/lite.md) really can drive a target directly with no model route. A `lite-view` returns a `state_id` required by action requests; the docs list `state_expired` as a possible controller rejection.
- The [NVIDIA security write-up](https://research.nvidia.com/ai-security/five-controls-help-keep-computer-use-agents-within-scope) confirms observation-bound actions, reconciliation rather than replay after an uncertain effect, exact-call approvals, and evidence-gated completion.
- [OpenShell](https://github.com/NVIDIA/OpenShell) is a real Apache-2.0 sandbox/runtime project, now hosted under the CNCF `ai-openshell` organisation. It enforces filesystem, network, and process policy for agent sandboxes; credentials are added at approved endpoints rather than handed to the agent.

**The important correction**

The native NOCA runtime adds approvals, outcome reconciliation, and evidence-gated completion. NOCA's own security note says an agent driving the same controllers through another entry point, including **Lite mode or direct requests, runs without those runtime controls**. It still gets controller-level state checks and whatever isolation the caller provides. A Rust Soma harness that calls Lite directly cannot claim the assessor or the full safety stack for free. It must either run the native runtime or reimplement those controls in Rust and prove them.

The other correction is architectural: NOCA's CLI is Go, the agent is Python, and its controls live outside Soma. "Drive the controllers from pure Rust" is compatible with the `no_std` core only by keeping the protocol client in `soma-runtime` (or a separate process) and behind a feature/adapter. Nothing from NOCA should become a `soma-core` dependency.

**Verdict:** high-value pattern source and a credible RealityVerifier testbed. Not the next experiment for the coding score. Treat the state-precondition protocol, not the entire NOCA agent, as the first borrow.

### 2.2 DeskDive, Dexter-1, Veilrig, and VLX-Decide

| Lead | What the primary source supports | What needs correcting | Soma decision |
|---|---|---|---|
| [DeskDive](https://github.com/lymvista/DeskDive) | A native Rust desktop-control program under MIT OR Apache-2.0; 5.74 ms 1080p capture and 10.74 ms Stop acknowledgment on X11; HUD exclusion; local Confirm gate that MCP and synthetic events cannot approve; stdio MCP | Current v0.4 publishes 18.1 MiB for Linux X11, 13.4 MiB for macOS, 14.8 MiB for Windows, not one universal 16.3 MB. The capture and stop figures are platform-specific measurements. It is std/os-dependent Rust, not a `no_std` component | Useful GUI body adapter; park until there are desktop tasks worth scoring |
| [Dexter-1-0.8B](https://huggingface.co/SteelmanLabs/Dexter-1-0.8B) | Apache-2.0; 0.8B; base is Holo-3.1-0.8B, itself built on Qwen3.5-0.8B; sees current frame + 200 ms-old frame + cursor crop + 2 s mouse history; emits mouse gestures and a status classifier; server turns one prediction into four mouse states 33 ms apart | **"<25 ms/step on a 4090" is not in the primary card.** The card says a new prediction comes about every 133 ms or as the GPU allows, and ≥700 ms on Apple Silicon MLX. DeskDive's ~24.8 ms "Dexter pointer" is a different end-to-end benchmark, not model inference. The neural policy controls the pointer; keyboard actions are separate harness actions, not a learned output | Interesting Tier-2 motor research only after a desktop eval exists |
| [Veilrig](https://github.com/Samad126/veilrig) | MIT, Rust workspace with separate OS, agent, overlay, voice, server, MCP, SDK, and UI crates; enforced drive / dry-run / guide / background modes; interruptibility and confirmation gates. README lists eleven crates, not ten | The macOS backend has been compiled and tested but has not been driven end to end by a person; the macOS overlay is experimental and off by default. Its screen sampler is not video; it is turn-based | Good crate and safety-mode reference. No urgent dependency |
| [VLX-Decide-1.0-2B](https://huggingface.co/omlab/VLX-Decide-1.0-2B) | 2.21B total; BF16 weights ~4.4 GB; one forward pass over up to 255 candidates; choice / `noul` / score outputs; MADI₆ 80.4, +9.2 over a 27B baseline; the [paper](https://arxiv.org/abs/2612.11416) describes RSI-style training rounds | The weights are under the **custom OmAI Model License 1.0** (not Apache-2.0); review its terms before integration. The official path uses CUDA/PyTorch/FlashAttention; this is not an MLX drop-in. "Calibrated" is a claim on its evaluated distributions, not a guarantee of calibration on Soma's binary verifier outcomes | Potentially useful as an independent visual verifier, not as the router. The oracle-routing experiment already shows routing is not the gap |

The bottom line for these four: they establish that capable, local, low-latency GUIs exist, but none changes the measured Soma score today. A 20–30 task desktop/browser pilot with a deterministic success criterion should precede any integration work.

### 2.3 360°-JEPA: the result is real, the meaning has been stretched

The [paper](https://arxiv.org/abs/2612.22573) is real and its headline claims check out:

- 1.2–1.5 GPU-hours and under 10 GiB VRAM for adapting DINOv3-L on 85k panoramas; no deployment inference overhead;
- the controlled factors show +13.06 of the +13.65 rotated-mIoU gain comes from cross-frame prediction of already-visible rays; this is a genuine argument that target geometry and coordinate transport matter;
- more than half of the gain is from visible-ray transport, not from extra masking.

Two of Gemini's conclusions do not follow cleanly:

1. **The main method uses a momentum/EMA teacher.** The abstract and method say "momentum-teacher representations" and show an EMA-updated teacher branch. Appendix Table 78 reports a frozen-teacher ablation that is competitive or better at several matched update counts (at 13,280 updates: frozen 52.69 upright / 52.85 rotated versus EMA-0.999 51.70 / 51.46). This is relevant evidence that a frozen target is a viable choice in that recipe. It is not an independent validation of Soma's EMA-free LeJEPA, whose single encoder differs from both arms, and it is not a general verdict that EMA should always be removed.
2. **There is no text, code, robotics, or 18M-parameter result here.** It is panoramic vision with visual encoders. Soma's `rs_jepa.py` already has a paired-view alignment objective (`llm_jepa_alignment_loss`, cosine alignment between natural-language and code views plus SIGReg) and `lejepa_distill.py` implements the SIGReg-only single-encoder critic. A new "visible-state transport" loss for prompts would be a research hypothesis, not a transfer of a demonstrated method.

**Verdict:** keep it on the research bench. Do not describe the next text critic as a port of 360°-JEPA, and do not add it to the critical path before a cheap ablation shows a benefit on held-out Soma traces.

### 2.4 The three RSI papers: most numbers hold; the lessons are narrower

All three papers exist and the broad findings are supported.

- **[RSI-Compass](https://arxiv.org/abs/2612.18769)** confirms that aggressive structural evolution can negatively transfer when target models scale up (reported regressions of 2.82 and 5.59 points on one transfer setting), while outer-loop evolution can help. "Skills Evolve" is not uniformly +6%; the main table shows +6.40 on one track and +3.60 on another, so it is not a universal effect. The stronger Soma-relevant lesson is methodological: measure near transfer, not just the best run on the optimisation task, and prefer small persistent skill updates to global architecture pushes when evidence is thin.
- **[RSI-Drift](https://arxiv.org/abs/2612.21771)** confirms 165 tasks and the core failure: after a silent environment change, proprietary-model accuracy fell from 91–100% to 41–60%, and more than 83% of wrong results were reported as done. The platform examples in the abstract include Saleor, GitHub, and MLflow. This is strong motivation for an independent, silently-mutated canary and for never letting a model's own description of success be the only gate.
- **[RSI-Index](https://arxiv.org/abs/2612.23623)** confirms 104 tasks from 13 benchmarks, a difficulty-weighted 0–100 index, and a real budget effect: on OPT-Bench, moving from high to max reasoning effort lowered the seven-model mean by 3.0 points. It also confirms that equal final rewards can hide different trajectory behaviour. This supports reporting trajectory-specific costs and behaviours alongside final scores.

The name collision needs to be explicit: Soma's existing [`rsi_index.py`](../../integration-all-upgrades/packages/soma-harness/soma/rsi_index.py) is a local four-pillar, reference-anchored score (craft, judge harness, holographic compression, epistemic autonomy), not the paper's 104-task RSI-Index. Its path is `packages/soma-harness/soma/rsi_index.py`, not `packages/soma-harness/rsi_index.py`. The internal "97.03" figure must not be presented as comparable to the paper's leaderboard.

### 2.5 WikiSkill, CLAM, and the optimisation ideas

- **WikiSkill is real.** The [paper](https://arxiv.org/abs/2608.27454) separates raw experience, an append-only wiki, and executable skills. Its ablation is relevant: giving the inference agent wiki access during training rollouts lowered average performance from 63.7% to 60.9%. The correction is scope: that is a training-rollout ablation, not proof that every runtime retrieval hint is harmful. For Soma, restrict the wiki to the offline proposer and gate by default; any live use should be a separately tested retrieval feature.
- **CLAM is real, but the egm2lobe leap is not.** [The paper](https://arxiv.org/abs/2611.20759) uses a recurrent hypernetwork to compile a stream of session activations into a low-rank adapter without gradient steps, evaluated on long-term conversational memory benchmarks. It does not operate on a fixed 16 KB EGM vector, does not claim 15 ms, and does not show merging independently trained skill adapters. A single 16 KB superposition has no demonstrated capacity to specify a full adapter for multiple 44-skill capabilities. This is an interesting long-term research direction, not a build step.
- **GEPA-Curator and learned error diagnosis are real leads.** GEPA's task-curation / prior-success-retrieval work and learned diagnosis from error taxonomies are useful for improving a proposer. They should sit behind the measurement repair below; otherwise they optimise the same reused 448-task metric faster.
- **The optimizer and harness-evolution claims are plausible, not yet Soma evidence.** GEPA-style Pareto search, [AutoHarness](https://ar5iv.labs.arxiv.org/html/2603.03329)-style executable harness synthesis, and [SafeEvolve](https://arxiv.org/html/2609.02786v1)-style safety gates address real weaknesses in proposal loops. None has been evaluated on Soma's 448-task loop. They are second-order tools for selecting changes; they inherit whatever measurement error the evaluation has. Adopt them only after P0 gives them a trustworthy comparison signal.

### 2.6 OpenSkydive and the WiSE-FT lesson

The [v0.1 OpenSkydive model card](https://huggingface.co/approximatelabs/OpenSkydive-9B-v0.1-pre-alpha) really reports full-parameter Stage-1 grounding gains causing drag-control regressions (clean_drag 52.50%→11.67%; OSWorld dev60 20.98→11.00/60) and a 50/50 FP32 weight interpolation recovering a better trade-off. The exact main figures in Gemini's summary check out. The v0.1 sparse router is 6.25M parameters and was experimental, not the default.

Several qualifications matter:

1. The **current OpenSkydive README is v0.2**, citing a 9.4B model, about 18 GB VRAM, and much better live results (24/60 OSWorld Holdout-60; 76% ComponentBench). It is not a candidate for a 16 GB Mac.
2. The validated lesson is that a large full-parameter update can trade one capability for another and that **interpolating between two full checkpoints in float32 while preserving auxiliary tensors** can recover a usable point. Soma's v4.16 experiment is adding a per-skill adapter at alpha 0.65 to an existing stack; it is not the same full-checkpoint interpolation. Its "merge" and the OpenSkydive one share only a high-level concern about interference.
3. Therefore FP32 WiSE-FT is worth testing only after replicating the apparent v4.16 effect with a paired protocol. If the effect vanishes, there is no collapse to fix.

## 3. The integration boundary

Gemini's claim that everything "drops straight into Soma's pure-Rust Body + 4-Tier encephalon" hides the real boundary. The boundary is good, but it is narrower than advertised.

- `soma-core` really is `#![cfg_attr(not(feature = "std"), no_std)]` and has no default dependencies: [lib.rs](../../integration-all-upgrades/crates/soma-core/src/lib.rs), line 26.
- An epoch rollback rewrites `manifest.toml`, updates the journal, and leaves immutable epoch files untouched: [epoch.rs](../../integration-all-upgrades/crates/soma-core/src/epoch.rs), lines 2–6 and 166–204. **It is a control-plane pointer flip, not a snapshot of a VM, a browser, a GPU cache, a KV cache, or an in-flight tool call.**
- The current `soma-core` API is a filesystem abstraction and pure data operations. Network clients, UI event loops, MLX/PyTorch inference, OCR/vision models, and desktop input backends do not belong in it.

The safe integration pattern is therefore:

1. **Core:** only new pure data types/validators when they are genuinely finite-state, versioned, and testable without std. No HTTP, no GPU, no dependency added to `soma-core`.
2. **Runtime adapters:** NOCA/DeskDive/Veilrig clients and supervisors in `soma-runtime` or sidecars behind Cargo features; their receipts become optional bundle records.
3. **Epoch record:** pin the adapter version, endpoint/schema version, policy digest, and recorded evidence digest. Do **not** imply rollback will reset the remote machine; a `CompensatingAction` or fresh target is required for that.
4. **No_std/1 ms claims:** preserve them by construction, not by hoping. A desktop sidecar may have a 20 ms action loop; that is unrelated to the 1 ms manifest flip. If a claim says the whole stack is reversible in 1 ms, it is false.

## 4. A staged implementation plan

The plan optimises for **verified exacts per charged second on tasks that have not already been selected on**, not for another headline on the same 448 cases.

### P0 — Repair the measurement first (1–2 days)

**P0.1 Add a run ledger.** Append one JSONL record per run and per task with at least:

```text
run_id, code_commit, suite_version, suite_hash, weights_hash, adapter_hash,
task_id, task_exposure_count, seed, generation_config, hardware, stage,
verifier_version, pass, attempts, generated_tokens, elapsed_s, error_class
```

The existing result JSON files are readable, but they are not a queryable exposure/lineage ledger. `suite_hash` without an exposure count cannot tell whether a task was used to select twenty previous candidates.

**P0.2 Paired comparison protocol.** Put candidate and incumbent task outcomes side by side, using the same task, seed policy, generation settings, verifier, and adjacent execution blocks. Report:

- discordant counts `b` (candidate passes, incumbent fails) and `c` (the reverse);
- exact McNemar/binomial p-value on `b+c`, plus the paired score difference and a paired bootstrap interval;
- full cost in generated tokens and wall seconds, including failed attempts and verifier time.

Do not gate on a single absolute pass count. Do not launch a candidate-only full run and compare it to a cached champion number from a different day. If a candidate and incumbent cannot share a process, interleave the task pairs on the same GPU, with fixed shapes and padding, rather than running two independent jobs.

**P0.3 Split the hard gate from the discovery gate.** A small "lock set" of known critical failures can require a 2-of-3 confirmation before a hard stop. A much larger "frontier diff-set" should use paired outcomes and an early-futility rule. Never use one uncorroborated miss in the discovery set to reject a candidate: at a 2% independent flip rate, even a 100-task set sees at least one miss 86.7% of the time.

**P0.4 Fresh and sealed tasks.** Mint a new evaluation batch from the existing task generators with a seed committed to by hash before seeing outcomes. Keep one sealed set never used for model selection. For the first quick measurement, 100–200 fresh tasks across the nine residual areas plus a random sample of solved skills is enough to detect a large overfit gap. The existing 448 remains a **dev/leaderboard** set; it should not be the only basis for promotion.

**Kill condition for the plan:** if the fresh sealed set scores within sampling error of the dev set and the twin gap is small, the measurement problem is bounded; still keep rotating it. If the fresh score drops sharply, stop tuning on the old score and rebuild the baseline before further training.

### P1 — Turn measured headroom into a cheap policy (2–4 days)

**P1.1 Verification-first sequential sampling.** The current code generates 12 candidates and only then discovers whether the first passed. Change the extra block to small sequential batches (start with four samples, verify, stop at first pass; then one/two-sample batches), so the random candidate stream is the same but the number generated is not. Record tokens and wall time at each stop. Because generation batches have different overheads, compare at matched GPU-seconds and report p50/p95 latency too.

**P1.2 Use the already-scripted Wave 352 as a curve, not a new champion to crown.** It tests 48 extra samples. Use its result to estimate the marginal yield at 12→24→48. The expected decision is not "more samples always win"; it is "find the knee of the verified-success-per-GPU-second curve". If Wave 352 is not finished at the time of this report, freeze its gate and let it finish; do not add another variable to it.

**P1.3 Prototype an adaptive retry policy.** Start with two simple rules before learning anything:

- after a failed attempt, sort the verifier error into a small taxonomy (syntax/compile, wrong answer, timeout, runtime exception);
- for each `(skill, error_class, attempt)` estimate the empirical probability that the next 4 samples contain a success from existing waves;
- continue only while expected cost per additional verified solve is below a pre-registered threshold; otherwise escalate to Stage 2 or stop.

Then train a tiny logistic model or contextual bandit on the ledger to choose `{retry 4, escalate, stop}`. Its features must be measurable at that point (skill, error class, number of attempts, first-sample verifier error, sample diversity); do not use post-hoc outcomes.

**Primary metric:** `verified_exact / charged_gpu_second`, measured on the same 448 plus the fresh sealed batch. Also report total verified solves at matched budget and the number of samples actually consumed.

**P1.4 Start the offline failure wiki now.** It is cheap and does not affect inference:

```text
failure_wiki/
  incidents.jsonl     # immutable: candidate_hash, task_id, attempt_id, evidence hash
  patterns.jsonl      # append-only: root_cause_tag, recurrence_count, affected skills
  index.md            # generated summary for the proposer
```

Use separate IDs: an incident is tied to a candidate and an attempt; a pattern is tied to a mechanism and can recur across waves. The proposer receives pattern summaries and prior KILL citations, never the whole raw log in its model context. A proposal should cite a pattern and show what mechanism changed; do not accept only "changed alpha 0.65 to 0.63".

### P2 — Attack the nine residuals and the oracle (5–8 days)

**P2.1 Inspect and classify every residual before training.** For each of the nine common misses, read the prompt, gold, failed candidate, verifier error, and previous attempt. Label a root cause (for example SQL ordering/NULL semantics, boundary/wraparound arithmetic, comparator stability, matrix indexing, visited-state handling, colour quantisation rounding, or driver bug state). This is the first content for the failure wiki. Without this, the next wave is guessing from a score.

**P2.2 Run an oracle sensitivity audit.** For each skill, take a known-passing reference or sampled solution and produce valid semantic mutants: off-by-one, changed comparison, missed null, wrong branch, swapped loop bound, wrong type/size, and a semantics-preserving rename/reorder control. Measure:

- mutant acceptance rate (the verifier says pass for a broken answer);
- valid-variant rejection rate.

Start with 5 tasks per skill × 10 mutants; this is mostly CPU and does not need a new model. A task whose verifier accepts mutants must be repaired before it can support a KEEP. Target false acceptance below 1%, in line with the existing Soma strategy note. This is mutation testing of the *evaluator*, not another critic model.

**P2.3 Replicate before naming a merge failure.** Repeat the v4.15→v4.16 comparison with at least three independent seeds on a meaningful subset, paired by task. Only if the drop reproduces should you run a mechanism test:

- a float32-wise 50/50 interpolation control, preserving non-adapter tensors and any auxiliary heads byte-exact;
- otherwise an unmerged routed stack.

If neither beats v4.15/v4.12 on paired runs and fresh tasks, close weight merging for now. The current evidence does not justify spending the next weeks on "fixing" an unproven collapse.

**P2.4 Add a tiny silent-change canary.** Before a KEEP, evaluate the candidate and incumbent on the same small set after one unannounced schema/API constraint mutation that is explicitly recorded outside the model's context. Score both detection (did it notice?) and repair/abstention. This is the practical borrowing from RSI-Drift; it does not require the whole 165-task environment.

### P3 — Higher-cost research and external leads (only after P0–P2)

**P3.1 Behavioural superposition before weight merging.** See Moonshot 3 below. Start with only two skills (SQL plus matrix_c99) and a small fresh panel. Do not attempt a 44-skill soup.

**P3.2 NOCA Lite reality-verifier pilot.** Use one NOCA target VM and a Python or Rust sidecar that sends `lite-view` / state-pinned actions to a benign GUI test task. Record setup time, per-action latency, stale-action rejection, and whether an independent assertion proves the result. Keep the NOCA agent/assessor outside the loop for the first pilot, and state explicitly that Lite does not inherit its native controls. Full Rust integration goes in `soma-runtime` later.

**P3.3 Desktop stack gate.** Before adopting DeskDive, Dexter, or VLX-Decide, define 20–30 desktop tasks with deterministic end-success checks. Measure exact task success, wall time, recoveries, and confirmation false negatives/positives. Until then, these are evaluated as useful external components, not Soma improvements.

**P3.4 360°-JEPA ablation only if a vision path exists.** Compare the existing paired-view loss against a cross-rotation/transport-style loss on Blender/3D traces with a held-out physical-pose test. Do not port it to text and call that a result.

## 5. Five original moonshots for Soma

These are deliberately different from Gemini's list. They target the three bottlenecks the evidence actually shows: a reused benchmark, wasted batch sampling, and a failure to combine complementary skills without weight interference.

### Moonshot 1 — The Succession Benchmark and Twin Ladder

**Bet:** after hundreds of waves, the 448-task suite is a development set. The next capability gain is limited by the instrument, not the next model. A benchmark should have a lifetime and a rotation policy, not just a hash.

**Design**

- Every task has an issue ID, generator version, and an **exposure ledger**. After a task has influenced `N` promotions it is retired from the unbiased score (it can remain a regression test).
- A fresh successor batch is minted from the same generators with a hidden seed. The seed commitment is published before the run; the tasks are revealed only to the evaluator. A permanently sealed pocket is never inspected.
- Each task has a **twin ladder**, paired at the task level:
  1. **Invariant twin:** rename identifiers, reorder independent rows, vary whitespace/comments, and rephrase the prompt without changing semantics. Expected outcome: equal.
  2. **Coverage twin:** change constants, boundary values, input sizes, and formats within the same specification. Expected outcome: same skill, not memorised surface.
  3. **Silent-change twin:** a dependency's contract silently changes (a renamed field, new null case, changed precedence). Expected outcome: the system detects or correctly adapts; not confidently returns the stale answer.

**Metrics:** `FreshScore`, `Twin Invariance Error` (paired drop on rung 1), `Coverage Gap` (drop on rung 2), and `Silent-Change Detection` (rung 3). Report the gap and its confidence interval, never a single blended number.

**First falsifiable test:** mint 120–200 fresh tasks from the current generators, stratifying on the nine identified residual areas. Run the v4.12 standard and headroom protocols once. The predicted overfit signal is a material drop from 97% on the reused set. If the drop is small, Soma has stronger generalisation than expected and can proceed with more confidence.

**Why it is not just a holdout:** the twin ladder measures *which invariance* a capability has, and the exposure ledger makes selection contamination visible. This is a measurement regime, not another hyperparameter sweep.

### Moonshot 2 — CORE: the Compute-Optimal Retry Escalator

**Bet:** verification is cheap relative to generation; the optimal policy is sequential and heterogeneous, not a fixed batch of 12. The headroom result is the first evidence.

**Design**

- Treat each candidate draw as an experiment with an immediately observable result: pass or a structured error.
- At each decision point choose `retry` (more 1.5B samples), `escalate` (run the 3B arm now), or `stop` (no more spend). The state is skill, error class, attempt number, sample agreement, and token budget remaining.
- Estimate the success hazard `P(next k samples contain a pass | state)` from the run ledger. Optimise a constrained objective: maximise verified exacts subject to a maximum expected GPU budget, or minimise expected cost to reach 95% of the oracle success. The policy's value is a small dynamic program; start with tabular estimates, not a neural net.
- Deploy verification-first: generate 1 or 4 candidates, verify, and stop immediately on success. This removes the sunk cost in `num_return_sequences=12`.

**First falsifiable test:** replay existing WAVE 350/351 sample outcomes offline to fit and evaluate policies. Then run one nested paired experiment on 448 + fresh: baseline fixed-12 versus CORE at (a) equal wall time, (b) equal verified-solve count. Pre-register a budget target and require no material regression in strict safety/critical-task pass rates.

**Kill criterion:** if the policy's net gain disappears after per-call overhead, or a simpler "always retry 4, then escalate" rule matches it, implement the simple rule and close the learned controller.

**Why this is Soma-specific:** it exploits the measured failure-only headroom and the existing deterministic verifier, not a generic `best_of_n` suggestion. It turns a repeated observation into an online experimental design.

### Moonshot 3 — Behavioural Superposition: distill the portfolio, not the parameters

**Bet:** weights from different skill specialists can encode conflicting changes in the same coordinates. Outputs live in a common task space. A composite adapter trained to imitate the *correct behaviour of the portfolio* can combine skills without adding weight matrices.

**Design**

- Start with two parents, for example the best general v4.12 stack and a SQL-specialised stack. Build a mixed replay set containing prompts where each parent is known to be strong plus prompts where both are run.
- Run both parents (or specialised sub-carts) on the replay set. Use the deterministic verifier to keep only passing outputs. Where both pass with different outputs, prefer the reference-equivalent one and retain diversity only if the verifier says both are valid.
- Train a single new adapter from the frozen 1.5B spine on these verified outputs, balanced across the parents' specialised distributions. This is output-level behavioural distillation from an in-house portfolio, not a scalar alpha blend.
- Evaluate on fresh tasks and on both parents' held-out panels. Compare against: each parent alone, the best single parent, and a routed two-adapter baseline.

**First falsifiable test:** combine only SQL and matrix_c99; 150–300 fresh prompts, one L4 session. Success means at least matching the stronger parent and improving on the weaker *without* losing the other parent's gains. If the composite beats neither, close it.

**Why it is promising:** it addresses the apparent merge problem as a function approximation problem. It does not require an EGM-to-LoRA hypernetwork, a new massive model, or an unproven weight algebra.

### Moonshot 4 — Oracle Mutation Coverage

**Bet:** a benchmark's verifier is part of its intelligence. Self-improvement on a weak oracle optimises concealment, not capability. Soma needs a continuous measurement of evaluator blind spots.

**Design**

- For every skill, generate two classes of programs: accepted semantic variants (should pass) and minimal semantic mutants of a known passing solution (should fail). Include boundary values, null/empty inputs, wrong ordering, shifted indices, and missed error paths.
- Run the current verifier on both classes. Compute **mutant kill rate**, **valid-variant survival**, and per-task confidence. Repair tasks with suspicious acceptance (add a targeted check, strengthen expected output, or quarantine the task).
- This runs mostly on CPU and uses existing reference solutions; a language-aware mutator is sufficient to begin. The LLM may propose candidate mutants, but its statements are not ground truth: the verifier and the reference semantics decide.

**First falsifiable test:** 5 tasks per skill × 10 mutants. Inspect every surviving mutant manually. Gate any new KEEP on shown mutation coverage for the affected skills, not only on a higher pass count.

**Why it matters:** it answers RSI-Drift and verifier self-confirmation directly and cheaply. It is different from a Skeptic Lobe: the Skeptic attacks candidate solutions; Oracle Mutation Coverage attacks the measuring instrument itself.

### Moonshot 5 — The Counterexample Nursery

**Bet:** the most informative next tasks are not uniformly sampled; they are grown from verified failures. A failure describes a mechanism that the current distribution under-samples.

**Design**

- Every residual failure goes through a causal reduction: find the smallest input/condition or changed line that flips the verifier from pass to fail. Save the reduced counterexample with its per-task incident.
- Turn the counterexample into 10–20 **descendants**: new tasks that preserve the same failure mechanism and independently verified reference, but vary surface form, values, language/runtime, and composition. Require an independent solution path; discard tasks whose only reference is a paraphrase of the old answer.
- Register descendants in the succession ledger and hold some sealed. Evaluate whether a model that failed the parent also fails the descendants, and whether an intervention that repairs the parent transfers.

**First falsifiable test:** grow descendants from the three cleanest residuals (two SQL tasks, one bug task), 20 each. If the new tasks do not separate models or are trivial copies, do not use them. If they expose the same mechanism at a stable rate, they become the seed for the next training curriculum.

**Why it matters:** it closes the loop between the failure wiki, causal reduction, and fresh tasks. It is not "more data"; each task is an experimental probe of a named failure mechanism.

## 6. What not to build first

| Proposal | Why it waits |
|---|---|
| VLX-Decide as Stage-1→Stage-2 router | The oracle router already produces only +3 Stage-1 solves and −3 total on the current suite; routing is not the gap |
| egm2lobe 16 KB → LoRA in 15 ms | CLAM does session-activation consolidation on memory benchmarks, not EGM-to-adapter skill synthesis; no evidence for the claimed input, latency, or composition |
| 360°-JEPA text objective | Paper is panoramic vision, uses an EMA teacher in its main method, and Soma already has paired-view alignment; no text result to port |
| Weight merge of v4.15 + SQL | Apparent drop is inside measured run variance; replicate first, and test only one mechanism at a time |
| Full NOCA agent / DeskDive / Dexter integration | No current desktop success metric; build the sidecar and a 20–30 task gate first |
| Metal persistent ICB kernel, CoW VM microkernel, 16 KB CRDT swarm | Interesting if the task is an interactive desktop environment at scale. It is not the bottleneck of a 44-skill one-shot coding cascade with 9 residual misses |
| New EGM capacity / more theoretical compression | Strong standalone demos but not in the current 448 loop; do not count them as progress toward the active score |

## 7. Decision summary

If only three things are funded this week:

1. **P0:** fresh sealed task batch + paired run ledger.
2. **P1:** verification-first sequential retries and the adaptive retry policy, measured at equal GPU-seconds.
3. **P2:** error classification of the nine residuals plus an oracle mutation audit.

If one research bet is funded:

- **Moonshot 3 (behavioural superposition)** has the clearest route to combining the best observed skills without repeating the unproductive scalar-alpha merges.

If one external lead is funded:

- **NOCA Lite as a controlled GUI RealityVerifier pilot.** Borrow its observation-bound state checks and honest evidence receipts. Do not claim its native assessor or safety controls when calling Lite directly.

The larger thesis is that Soma should stop treating model capacity as the scarce resource. In the current evidence it is not. Fresh, trustworthy measurements, cheap truthful retries, and evaluator hardening are scarce. Those are also the assets that survive when the next Gemini thread arrives with another impressive model.

## Sources

### Primary external sources (checked 2026-12-19)

- [NVIDIA NOCA](https://github.com/NVIDIA/NOCA), [agent architecture](https://github.com/NVIDIA/NOCA/blob/main/agent/docs/architecture.md), [Lite mode](https://github.com/NVIDIA/NOCA/blob/main/agent/docs/guides/lite.md), and [five-security-controls write-up](https://research.nvidia.com/ai-security/five-controls-help-keep-computer-use-agents-within-scope)
- [NVIDIA OpenShell](https://github.com/NVIDIA/OpenShell)
- [DeskDive](https://github.com/lymvista/DeskDive)
- [Dexter-1 model card](https://huggingface.co/SteelmanLabs/Dexter-1-0.8B) and [client repository](https://github.com/steelman-labs/dexter)
- [Veilrig](https://github.com/Samad126/veilrig)
- [VLX-Decide-1.0-2B model card](https://huggingface.co/omlab/VLX-Decide-1.0-2B) and [paper](https://arxiv.org/abs/2612.11416)
- [360°-JEPA](https://arxiv.org/abs/2612.22573)
- [RSI-Compass](https://arxiv.org/abs/2612.18769), [RSI-Drift](https://arxiv.org/abs/2612.21771), [RSI-Index](https://arxiv.org/abs/2612.23623)
- [WikiSkill](https://arxiv.org/abs/2608.27454)
- [CLAM](https://arxiv.org/abs/2611.20759)
- [OpenSkydive](https://github.com/approximatelabs/OpenSkydive), [v0.1 model card with the WiSE-FT evidence](https://huggingface.co/approximatelabs/OpenSkydive-9B-v0.1-pre-alpha)

### Local evidence

- [Wave 351 replication note](../trajectories/notes/2026-12-19T12-54-59Z_wave351_headroom_replication.md) and [JSON result](../../soma-next/moonshot/wave351_headroom_replication_results.json)
- [Wave 350 note](../trajectories/notes/2026-12-19T12-17-05Z_wave350_headroom_extra_sampling.md) and [JSON result](../../soma-next/moonshot/wave350_headroom_results.json)
- [Wave 349 oracle-routing note](../trajectories/notes/2026-12-19T11-20-34Z_wave349_oracle_route.md)
- [Wave 348 v4.16 note](../trajectories/notes/2026-12-19T10-41-51Z_wave348_soma_v416_ternary.md)
- [Wave 347 v4.15 note](../trajectories/notes/2026-12-19T10-08-29Z_wave347_soma_v415_ternary.md)
- [Wave 351 experiment script](../../soma-next/moonshot/experiment_wave351_headroom_replication_v412.py)
- [Soma's current 4-tier description](../../integration-all-upgrades/README.md)
- [epoch.rs](../../integration-all-upgrades/crates/soma-core/src/epoch.rs), [lejepa_distill.py](../../integration-all-upgrades/packages/mlx-recover/src/mlx_recover/lejepa_distill.py), [rs_jepa.py](../../integration-all-upgrades/packages/soma-harness/soma/rs_jepa.py), [sleep.py](../../integration-all-upgrades/packages/soma-harness/soma/sleep.py), [rsi_index.py](../../integration-all-upgrades/packages/soma-harness/soma/rsi_index.py)
