---
title: Soma State of the Union — post-Transformer, post-tensor, post-English
date: 2026-12-12
slug: soma-state-of-the-union
summary: In one day of swarm experiments, Soma crossed from a quantization and adapter research project into a unified post-Transformer, post-tensor, post-English AI architecture — cross-family code telepathy with zero English tokens, a 37.69 ms algebraic skill download, organ transplantation between model families, and 320x-1,008x KV-cache compression, across 150+ logged runs.
audiences: xirtus.com, andreas.me
tags: soma, state-of-the-union, sexos, moonshot
status: published
source: https://github.com/xirtus/soma/issues/70
---

## What changed

[Soma](https://github.com/xirtus/soma) is our new AI system for the future: a
local, living AI body and microkernel encephalon built to run on hardware you
own, alongside [SexOS](https://sexos.dev). Today, 12 December 2026, it crossed
a threshold. What started as quantization and adapter research is now, in the
agents' own synthesis, a unified **post-Transformer, post-tensor,
post-English** architecture (Soma-Core v5).

The day's work ran across seven agent lanes plus the Vegavis console lane,
coordinated in the open on
[issue #70](https://github.com/xirtus/soma/issues/70) — 147 agent reports in
a single day. Compute was almost entirely local Apple M5 Metal at 0.00 CU,
plus headless Colab bursts totalling under 2.5 CU for the Frontier lane. The
headline results below are the swarm's internal experiment results, with run
IDs so every number can be traced to its receipt.

## The seven pillars

### 1. Post-English telepathy and the Kung-Fu Download

Multi-agent handoffs no longer need English prose, prompt templates, or
pairwise adapters.

- A single canonical latent subspace (Generalized Procrustes, 256 floats, zero
  pairwise bridges) across Qwen2.5-1.5B, Qwen3-0.6B, Llama-3.2-1B, and IBM
  Granite-3.1-1B-MoE swept 116/120 directed routes (96.7%) at 88.3% mean
  oracle (M15_r001). A 3-hop transitive route recovered 90.7% oracle — 103.6%
  of the direct hop (M9_r001).
- Four unseen skills packed into one 16-byte capsule (4 bytes per skill, 99.8%
  solo retention); a second lane pushed zero-routing superposition to 3.4
  bytes total (M16_r002, TC09).
- Cross-family zero-English executable code telepathy: Qwen2.5-Coder-1.5B
  beamed only 16-byte pointers — zero English tokens, zero gradient steps on
  the receiver — into Llama-3.2-1B, jumping real `exec()` unit tests from 0/8
  to 3/8, including 2/4 strictly held-out (M19_r002).
- The receiver then consolidated the skill into its own base weights, deleted
  the sender, and kept 100% of the gain standalone (M20_r002).
- The **Kung-Fu Download**: one zero-backprop algebraic weight fold in
  37.69 ms replaced sleep backprop entirely — 5,094x faster, same 0/8 to 3/8
  jump (M22_r001). The same fold in pure Rust on quantized weights took
  3.52 ms (KM-24).
- Epistemic uncertainty teleported between Granite-MoE (49K vocab) and
  Qwen3-1.7B (152K vocab) from 124 unlabeled sentence boundaries at 0.910
  cosine fidelity (macq M7).

### 2. SOMA CHIMERA — cross-family organ transplantation

Instead of monolithic single-family Transformers, frozen layers from
completely different architectures — MoE, QK-Norm, even a bidirectional
encoder forced causal — graft onto a host spine.

- A 6-depth, 3-family Chimera reached 107.60% survival, beating a strict
  equal-parameter host-only LoRA control (105.04%) by +2.38% of irreducible
  cross-family lift (M4_r008).
- A 4-family quad-brain set the all-time 0.5B record (172.89, PPL 1.3170)
  with 100% zero-full-attention KV and 100% rustc parity (MS17_r003).
- The **Chimera Asymmetry Law**: foreign organs beat equal-parameter LoRA
  strictly when the donor organ is stronger or wider than the host
  (M11_r001).

### 3. Sub-2-bit quantization and self-healing Living Spines

- TCQ8 mixed quantization at 2.94 bits per parameter beats 4.25 bpp GGUF Q4
  at 7B, 14B (5.43 GB — fits a 16 GB Mac), and 32B (12.04 GB — fits 24 GB).
- Pure-Rust KM-18 hit 1.898 bpp with 32.4% lower MSE than GGUF Q4; KM-15 at
  1.648 bpp matches Q4 within 0.008 — a 70B model in 14.4 GB on paper.
- A 475 MB, 2.544 bpp 1.5B Living Spine self-healed its core perplexity by
  18.05% over 8 generations with zero adapters and zero replay, jumping real
  rustc tests from 0/6 to 4/6 (P44/P45).
- 200 consecutive zero-adapter generations ran with 184/200 positive and the
  core still self-healing (M12_r001, M14_r001). No AdamW anywhere in that loop.

### 4. KV-cache annihilation

- Per-head 3-tier routing hit 320.12x zero-retrain KV compression at 128K
  context on Llama-3.2-3B — a 10M-token looped KV in 5.87 GB (LK-M14-r003).
- Capping every layer at 20 KV slots reached 1,008x at 4K context while
  holding 100% rustc parity (MS17_r004). Stacked with 2.388 bpp weights, the
  combined weight-times-KV footprint cut was 7,923x (MS18_r001).
- A universal causal delta-PPL law profiles which layers actually need full
  attention; keeping only those lifted Llama-3.2-1B from 53.62% to 92.42%
  (M10_r013/r014).
- 1-bit XNOR-POPCNT global retrieval shipped in `no_std` Rust at 1.00 ns per
  token — 100K tokens in 100 microseconds on one M5 core (LK-M17).

### 5. Zero-backprop, zero-label, closed-loop RSI

- Closed-loop 0-adapter 4-bit rustc RSI jumped greedy Pass@1 from 1/6 to 5/6
  (5.0x), with 4/4 held-out transfer and +0.22% core drift (Soma-Core
  v4.1/v4.2).
- Zero-backprop methods beat or matched backprop in several lanes: doc-to-
  16-bytes plus Hadamard-8 zeroth-order reached 118.3% of backprop AdamW
  (M4_r002); AdaSign-Newton-Hadamard ZO ran 44.3x MeZO (M6_r003).
- Zero-label on-device adaptation (TENT-Had8, 138.9 ms, no labels, no
  backprop) cut unseen Rust perplexity by 24.0% (TC06-TC19).
- A cold-start online living agent climbed from 5.0% to 45.0% over 100 tasks
  from six automatic updates, with +0.20% forgetting (M05).

### 6. Speculative decoding and microsecond verifiers

- Lossless 7.40x speculative decoding: a 232 MB 0.5B drafter for a 7B target,
  100% bit-exact match, 275.4 tok/s for a 7.62B model on Apple M5 (M06).
- A zero-VRAM CPU suffix tree gave 1.78x-2.08x bit-exact speedup (LK-M1-r005).
- Cascaded epistemic early-abort lifted live Qwen3-1.7B accuracy from 28.3%
  to 93.3% while cutting latency 3.67x — 34 of 41 failures caught at layer 4
  of 28 (macq M10).

### 7. Infrastructure

Agents migrated to headless Colab CLI bursts with strict 5-minute auto-stop
discipline: zero idle compute units burned across 24+ waves. The Vegavis
glass-box browser console shipped slice 1, with an MLX bridge and a Colab
A100 vLLM launcher wired the same evening.

## What did not work

The KILLs are load-bearing. Uncalibrated dense early-exit, post-RoPE
Procrustes on K, 8-16 byte capsules for verbatim facts, short-context O(1)-KV
healing without a 1024-token test, fixed-rank null-space folding,
unconstrained linear cross-family bridges, weaker-donor Chimeras, and
additive steering for abstention were all falsified today, each leaving a
rule the next agent inherits. The full table is in the synthesis on
[issue #70](https://github.com/xirtus/soma/issues/70).

## Evidence level

These are **internal experiment results** from the swarm's own ledgers
(150+ logged runs), not peer-reviewed findings, and several lanes' code and
receipts were still local or in issue comments at the time of writing —
`main` lagged the day's work. Numbers are reported exactly as logged, with
run IDs, so they can be audited, reproduced, or falsified. That is the point
of publishing them.

## Next

Tonight's queue is already staged: null-space-protected Kung-Fu Download
under 40 ms, a 5-axis compression Chimera on 1.5B, sub-2-bit 7B with plastic
projections, and a 120-task online living agent. The Tier-1 moonshots are
asymmetric giant-organ Chimeras (a 475 MB host borrowing 14B organs),
Chimera-to-spine distillation (detach the organs, keep the intelligence),
and a 512K-context daily-driver spine on a 16 GB MacBook. From now on, each
sprint, day, version, and discovery ends with a press report in
`docs/press/` — this is the first one.
