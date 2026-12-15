# KV annihilation, quantization, and detach

The unglamorous machinery that makes a sub-1GB local intelligence viable.

## KV-cache compression

Context memory is the tax every long conversation pays. Soma's causal-ΔPPL
method measures which KV entries are load-bearing by the damage removing
them causes — zero gradient, zero retraining — and keeps only those.
Results: 4× and 7× presets across 8 model families shipped in Rust;
16×–112× universal compression; DeepSeek-R1-1.5B long-context survival
39.97% → 77.16% at 4×; Dec 12 headline 320×–1,008× on the aggressive
settings. Three-tier memory stacks O(1)-KV, Titans fast weights, and
permanent sleep consolidation.

## Quantization and the Outlier Channel Law

Sub-2-bit quantization (1.931 bits/parameter) beating GGUF Q4 on 12 Dec.
Native 4-bit detach with zero FP16 master on 13 Dec. The law discovered by
failure: naive symmetric 4-bit destroys models with outlier channels
(DeepSeek-R1-1.5B perplexity 16.37, 0/12; 3B likewise), while asymmetric
clipped Q4_1 repairs them (3B back to 9/12 parity). Below 3 bits, rotation
is mandatory — naive ternary exploded perplexity to 15,668.6. A 0.552 GB
spine matched the 0.80 GB model in 31% less RAM.

## Detach distillation

The teacher-student inversion: a 7B (later 14B) teacher forges cartridges
and organs for a 1.5B–3B student, then is deleted. The bare student
matches the teacher on the taught domain (Greedy 2/8 → 7/8, 100% parity),
generalizes to unseen tasks, and keeps its core intact. Cross-family
detach works (7B → SmolLM2-1.7B; into Qwen3-1.7B with −7.82% self-healed
perplexity). Speculative decoding with a 0.5B drafter: 74.44% accept,
bit-exact. The giant model becomes a forge you visit, not a landlord you
rent from.
