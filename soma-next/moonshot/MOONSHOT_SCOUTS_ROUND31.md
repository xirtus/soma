# SOMA Moonshot Scout Synthesis — Round 31 (2026-12-19)

Eight read-only scouts searched arXiv/GitHub/Hugging Face and Chinese-language ecosystems for methods we have not tried. This is a synthesis, not independent verification of every cited claim.

## State and hard numbers

- v4.12 champion: Stage 1 355/448 (79.24%), total 427/448 (95.3%), 44 skill arms, 1.5B Qwen2.5-Coder-Instruct + 3B rescuer.
- 93 Stage-1 failures, 72 rescued, only 21 final misses.
- v4.9 repeats: Stage 1 360, 343, 356, 347, 353, 354 — mean 352.17, sample SD 6.18 tasks. A 355 score has only ~41% chance of clearing 354 on a fresh run if those six are same-protocol repeats.
- Therefore: stop treating ±1–4-task cascade deltas as reliable KEEP decisions; pair by task and seed, replicate, and keep an untouched holdout.
- **Code check:** v4.12 already selects the skill arm with a learned ridge classifier (`pred15 = (Xev_15 @ W15).argmax(1)`), not oracle labels. Oracle/learned-router headroom is therefore an untested lever.

## Ranked moonshot portfolio

### 1. Test-time headroom sweep (first, no weight changes)
Add 12 independent samples to each of the 93 Stage-1 failures; if still unresolved, add 12 samples to the residual 21 with 3B. Never replace an existing pass. Also add an equal-budget plain-resample control.
- Sources: Large Language Monkeys (arXiv:2407.21787), Snell et al. ICLR 2025 (arXiv:2408.03314).
- Cost: ~1,116 1.5B + <=252 3B completions, roughly one extra Stage-1-equivalent pass; likely tens of minutes on L4.
- Gate: net +5 or more on final total (>=432) plus exact paired test; otherwise stop.
- Related no-weight idea: static retrieval of top-3 verified training examples only for the 93 failures (cheap, <15 min) with a matched no-retrieval resample control.

### 2. Oracle-routing ceiling + routing upgrade
Evaluate the same 448 with the true skill label (oracle arm) vs the current learned classifier. If the ceiling is large, improve the router (embedding + TF-IDF ridge, top-2 candidate-answer fusion, pairwise calibration) rather than merging weights.
- Sources: LoraHub (arXiv:2307.13269), Twin-Merging (arXiv:2406.15479), MoLE (arXiv:2404.13628).
- Cost: one diagnostic replay; router training is minutes.
- Gate: learned router within 1–2 tasks of oracle at equal generation budget; verify on dev before freezing.

### 3. Verifier-feedback repair + better use of the verifier
On failures, give the compiler / SQLite / regex mismatch diagnostic and ask for a corrected output (max 2 rounds). Accept only when the unchanged verifier passes. Compare with an equal-budget second attempt without feedback.
- Sources: Self-Debug (arXiv:2304.05128), Reflexion (arXiv:2303.11366), critical self-repair survey (TACL 2024).
- Cost: 2×93 1.5B repairs plus <=42 3B repairs; very cheap.
- Constrained decoding is a narrower bet: XGrammar/Outlines/SynCode for SQL/regex only; do not try a C CFG first.

### 4. True weight-space skill composition
We have only tried swapping per-skill carts and per-alpha sweeps. Newer methods:
- SSR-Merge (arXiv:2606.10617): learn a small Kr×Kr signal-routing matrix between stacked adapters; training-free, 10–30 min.
- PGSB + TIES/DARE (arXiv:2610.14558): merge in a shared pretrained-coupled basis, not raw LoRA coordinates.
- TARA (arXiv:2603.26299): learned per-layer × skill × rank-1 coefficients with a minimax skill-preservation objective (0.5–3 h).
- CUSD (arXiv:2611.04108): split common vs task-specific subspaces before TIES.
First canonicalize each cart to a per-layer ΔW=B·A; never average raw LoRA A/B entries. Compare against tuned task arithmetic/TIES on a dev split. If a 44-way merge fails, merge only co-firing groups and route between them.

### 5. Verifier-gated self-improvement / online DPO
- Short-trace rejection SFT: generate 8–16 teacher traces on *training* questions, keep verified shortest traces, cap at 512–1024 tokens, mix 50–80% direct-answer replay, update only failing skill cartridges.
- Online verifier DPO: pool all 352 train prompts (8/skill is too small per skill); sample G=8, use verified chosen vs near-miss failing rejected; refresh once. At p=.9, G=8 has only ~4.6 mixed prompts per skill per round.
- Verifier-gated test-time LoRA (VDS-TTT, arXiv:2505.19475): only on held-out folds, after measuring mismatch; cap at 512–1024 tokens.
- Mutation hard negatives (West-of-N, arXiv:2401.12086) are cheap; full GRPO is lower priority given 352 prompts.
- Diagnostic first: sample G=8 at T≈0.9 on all 352 train prompts to measure mixed-group fraction before committing to DPO/GRPO.

### 6. Small-model swap screen (bigger risk, bigger upside)
Do not swap blindly: all 44 cartridges become invalid. Screen raw BF16 base on dev before any rebuild.
- MiniCPM5-2B (HF, Apache-2.0, standard Llama-style, vendor LCB 69.1) — cheapest high-upside candidate.
- Granite-4.2-3B (HF, Apache-2.0, vendor LCB 69.71) — strongest vendor number, 3B.
- Qwen3-1.7B / Qwen3.5-2B/4B — integration/thought-loop and hybrid-architecture risks; Qwen3.5 has no official code number.
- Avoid DeepSeek-R1-Distill-Qwen-1.5B for code (math base, weak code).
- Sources: Qwen3.5-2B HF, Qwen3-1.7B HF, MiniCPM5-2B HF, Granite-4.2-3B HF, Through the Valley (arXiv:2506.07712).

### 7. Prompt/skill-document optimization and wild cards
- SkillOpt (NeurIPS 2026, arXiv:2605.23904): optimize per-skill natural-language cards with bounded edits on validation; cheap text-only channel.
- GEPA (arXiv:2507.19457): reflective prompt evolution on 2–3 weakest families, 45–90 min.
- Dynamic Cheatsheet / ExpeL / Agent Workflow Memory: static verified recipe memory (especially cheap on the 93 failures).
- AZR-lite (arXiv:2505.03335) only on executable skills; 60–120 min for 2–3 skills; high risk of ambiguous synthetic tests.

### 8. Evaluation integrity (required before any promotion)
- Run an 88-task same-seed replay: 4 identical-seed repeats + 4 new-seed schedules; record raw output hashes; separate harness nondeterminism from seed sampling noise.
- Paired common-seed confirmation for finalists; exact McNemar/paired bootstrap, skill-cluster bootstrap; don't use 44 independent skills as if independent.
- Lock a fresh semantic-variant holdout for final promotion; current 448 have been selected on repeatedly.
- Sources: paired eval (arXiv:2411.00640), small-sample Bayesian eval (arXiv:2503.01747), etc.

## Suggested next three waves

| Wave | Experiment | Cost | Go/no-go |
|---|---|---|---|
| 349 | Failure-only 12-extra-sample sweep (1.5B, then residual 3B) + runtime/router diagnostic | <1–2 L4h | total >=432 (net +5) and paired test p<=0.05 |
| 350 | Oracle arm vs learned router + oracle ceiling | minutes–<1h | large ceiling (>+5 stage1) -> invest in router |
| 351 | Static verified-example retrieval on 93 Stage-1 misses, with matched plain-resample control | <15 min | >=+2 over control or >=+5 total |

Do not start TARA/NSC/GRPO/base-swap before the headroom and router measurements: they are 2–24h bets whose effect would be buried by the current 6-task run SD.

## Source highlights
- https://arxiv.org/abs/2407.21787 (Large Language Monkeys)
- https://arxiv.org/abs/2505.19475 (VDS-TTT)
- https://arxiv.org/abs/2606.10617 (SSR-Merge)
- https://arxiv.org/abs/2610.14558 (PGSB)
- https://arxiv.org/abs/2603.26299 (TARA)
- https://arxiv.org/abs/2605.23904 (SkillOpt)
- https://huggingface.co/openbmb/MiniCPM5-2B
- https://huggingface.co/ibm-granite/granite-4.2-3b
- https://arxiv.org/abs/2606.00920 (repeated-run eval noise)
