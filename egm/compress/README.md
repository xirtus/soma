# egm/compress: can a typed, weight-shared graph hold more per bit?

Study for the question "8x the data in 1/8 the space by storing information
in the relations of a graph". GPL-3.0-or-later like the rest of `egm/`.
Public data only (`Qwen/Qwen3-0.6B` from Hugging Face, `Salesforce/wikitext`
`wikitext-2-raw-v1`). The interim rows ran on 4 CPU cores in the cloud; the
remaining matrix rows completed on Colab High-RAM CPU (AMD EPYC 7B12, 4
physical cores / 8 threads) except `tucker 768x768 600 512 5e-4`, which ran
in pure IEEE fp32 on a Colab Tesla T4 GPU (`in_cov` and `Tucker` float64 init
verified against CPU: `init_fp16 ppl_ratio 485,183.5` vs `485,147.3`,
`kl 13.6720` vs `13.6723`). No local Mac job was needed.

| Script | Question | Output |
| --- | --- | --- |
| `structure.py` | Do the 84 MLP matrices share structure across layers? | `results/structure.json` |
| `methods.py` | One-shot re-expressions (4/3/2-bit, low-rank, shared basis, codebooks, layer tying): bits per weight vs perplexity ratio and KL | `results/oneshot.jsonl` |
| `distill.py` | Trained re-expressions at equal size: shared typed factor graph (`tucker`), milder sharing (`sharev`), unshared low-rank, narrower dense, low-bit STE | `results/distill.jsonl` (26 rows) |
| `capacity.py` | Bits stored per parameter, typed relational graph vs dense MLP, as facts go from rule-following to random | `results/capacity.jsonl` (52 rows) |
| `assoc.py` | Hopfield, modern Hopfield, holographic binding: bits per stored number; correlated vs random patterns | `results/assoc.json` |

Run order: `python prep.py` (caches teacher log-probs and activations, about
3 minutes), then any script. Paths come from `EGMC_WORK`, `EGMC_MODEL`,
`EGMC_DATA` (see `common.py`). Do not run two multi-threaded scripts at once
on a small machine: thread oversubscription made runs 5 to 10 times slower.
(`capacity.py` uses `torch.set_num_threads(1)`, so disjoint rows parallelize
cleanly at 1 process per core.) Note: on newer `huggingface_hub`, download
WikiText-2 from `Salesforce/wikitext` (`wikitext-2-raw-v1`).

## Status & Verdict (Matrix Complete)

All rows queued in the interim PR are now complete (26/26 `distill.jsonl` rows
and 52/52 `capacity.jsonl` rows, including the previously skipped `rho=1.0
dense [64,256]` and `rho=0.0 dense [24,96]/[32,128]/[64,256]` rows).

**Bottom line:**
- **KILL** cross-layer weight sharing (`tucker`, `sharev`) and unshared
  `lowrank` for LLM MLP compression. Qwen3-0.6B MLP layers share almost no
  basis beyond Gaussian noise (`structure.json`), so factored sharing loses
  decisively to both narrower dense pruning (`prune`) and dense quantization
  (`rtn4` / `rtn3`).
- **KEEP (sub-2-bit baseline only)** `prune` + post-train 4-bit RTN:
  `prune_1352_trained_q4` hits `ppl_ratio 2.59` at `1.98 bpw_mlp`, matching
  one-shot `rtn3` (`2.60` at `3.50 bpw_mlp`) and beating `ste_2` (`7.70` at
  `2.50 bpw_mlp`). **KILL vs `rtn4`** (`1.19` at `4.50 bpw_mlp`) when quality
  takes priority over extreme bit reduction.
- **KEEP (rule-dominated stores only)** typed relational graphs: at
  `rho >= 0.9` they store rule-structured facts with 2.2-8.1x fewer parameters
  than a dense MLP, tolerate 4-bit rounding without retraining (`96.5-99.99%`
  vs `44.9%`), and generalize to held-out facts (`86.3%` vs `1.5%` at 50%
  holdout). **KILL** for unstructured/random data (`rho <= 0.5`).

### 1. Trained MLP Compression vs One-Shot Quantization (`Qwen3-0.6B`, WikiText-2)

Float baseline: `nll=3.3399`, `ppl=28.22` (`16.0 bpw_mlp`).
Reference one-shot baselines (`results/oneshot.jsonl`):

| Method | `bpw_mlp` | `ppl_ratio` | `kl` | Verdict vs Q4/Q2 |
| --- | ---: | ---: | ---: | --- |
| `rtn8` | 8.500 | 1.002 | 0.001 | reference |
| `rtn4` | 4.500 | 1.194 | 0.202 | **Q4 baseline** |
| `vq_d2_k256` | 4.015 | 1.415 | 0.388 | reference |
| `rtn3` | 3.500 | 2.597 | 1.077 | **Q3 baseline** |
| `rtn2` | 2.500 | 5351.774 | 9.080 | **Q2 baseline (collapsed)** |
| `ste_2` (200 steps, `1e-4`) | 2.500 | 7.704 | 2.282 | **Q2 trained baseline** |

Trained re-expressions (`results/distill.jsonl`; MLP weights only, attention
and embeddings remain fp16):

| Budget | Method (steps, lr) | `params_frac` | fp16 `bpw` | fp16 `ppl_ratio` (`kl`) | q4 `bpw` | q4 `ppl_ratio` (`kl`) | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| ~22% | `tucker_768x768` (200, `1e-4`) | 0.2232 | 3.571 | 100.637 (5.108) | 1.004 | 192.467 (5.655) | **KILL** (under-trained) |
| ~22% | `tucker_768x768` (600, `5e-4`) | 0.2232 | 3.571 | 10.390 (2.722) | 1.004 | 28.860 (3.855) | **KILL** (9.7x better than 200 steps, still 2.2x worse than 200-step `prune_676`, 4.0x worse than `rtn3`, 8.7x worse than `rtn4`) |
| ~22% | `sharev_224` (200, `1e-4`) | 0.2214 | 3.542 | 485.133 (6.697) | 0.996 | 2163.702 (8.164) | **KILL** |
| ~22% | `lowrank_169` (200, `1e-4`) | 0.2201 | 3.521 | 10.516 (2.678) | 0.990 | 12.393 (2.843) | **KILL** |
| ~22% | `prune_676` (200, `1e-4`) | 0.2201 | 3.521 | 4.820 (1.854) | 0.990 | **5.399 (1.973)** | **KEEP** `< 1 bpw` vs `ste_2`; **KILL** vs `rtn4`/`rtn3` |
| ~44% | `tucker_1200x1024` (200, `1e-4`) | 0.4444 | 7.110 | 16.213 (3.200) | 2.000 | 46.431 (4.240) | **KILL** (8x worse fp16, 18x worse q4 than `prune_1352`) |
| ~44% | `lowrank_338` (200, `1e-4`) | 0.4401 | 7.042 | 3.708 (1.490) | 1.980 | 4.435 (1.666) | **KILL** (loses to `prune_1352`) |
| ~44% | `prune_1352` (200, `1e-4`) | 0.4401 | 7.042 | 2.040 (0.865) | 1.980 | **2.595 (1.085)** | **KEEP** sub-2-bit (matches `rtn3` at 3.5 bpw, 3.0x better than `ste_2` at 2.5 bpw); **KILL** vs `rtn4` |

Caveat: `tucker_768x768 (600, 5e-4)` received a 3x step / 5x LR budget not
rerun on `prune_676`, `lowrank_169`, `sharev_224`, or `tucker_1200x1024`.
Even with that extra budget, `tucker_768x768` did not beat 200-step
`prune_676` (and only matched 200-step `lowrank_169` in fp16 while losing
2.3x in q4).

### 2. Typed Relational Graph vs Dense MLP (`results/capacity.jsonl`, 52 rows)

World: `E=256` entities (`Z_4^4`), `R` typed offset rules, fraction `rho`
rule-following (rest random exceptions). Smallest model reaching `>= 99.9%`
recall at `R=64` (16,384 facts, 131,072 raw bits):

| `rho` | Smallest `graph` | Params (`bpp`) | Recall | Smallest `dense` | Params (`bpp`) | Recall | Verdict |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| 1.0 | `d=8` | **6,401 (20.46)** | 1.0000 | `[24, 96]` | 46,528 (2.82) | 1.0000 | **KEEP** (7.27x fewer params) |
| 0.9 | `d=16` | **20,737 (6.29)** | 0.9990 | `[24, 96]` | 46,528 (2.80) | 1.0000 | **KEEP** (2.24x fewer params) |
| 0.5 | `d=32` | 73,985 (1.77) | 1.0000 | `[32, 128]` | **68,096 (1.92)** | 1.0000 | **KILL** (no win) |
| 0.0 | `d=32` | 73,985 (1.77) | 1.0000 | `[32, 128]` | **68,096 (1.92)** | 1.0000 | **KILL** (no win) |

Low-bit post-training rounding (no retraining):

| Setting | Params | fp32 | 8-bit | 4-bit | 3-bit | 2-bit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rho=1.0 graph d=12` | 12,545 | 1.0000 | 1.0000 | **0.9651** | 0.6179 | 0.1151 |
| `rho=1.0 graph d=32` | 73,985 | 1.0000 | 1.0000 | **0.9999** | **0.9371** | 0.2975 |
| `rho=1.0 dense [24,96]` | 46,528 | 1.0000 | 1.0000 | 0.4489 | 0.1315 | 0.0168 |
| `rho=0.0 dense [64,256]` | 185,088 | 1.0000 | 1.0000 | 0.6833 | 0.1865 | 0.0134 |

Relation reuse (`rho=1.0`, `graph d=12` vs `dense [24,96]`, both 100% recall):

| `R` | Facts | `graph d=12` params (`bpp`) | `dense [24,96]` params (`bpp`) | Param ratio |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 4,096 | **5,633 (5.82)** | 45,376 (0.72) | 8.05x fewer |
| 64 | 16,384 | **12,545 (10.45)** | 46,528 (2.82) | 3.71x fewer |
| 256 | 65,536 | **40,193 (13.04)** | 51,136 (10.25) | 1.27x fewer (graph `M_r` scales as `R*d^2`) |

Held-out generalization (`rho=1.0`, `R=64`, `graph d=12` vs `dense [24,96]`):

| Holdout | Train facts | `graph` train / held-out | `dense` train / held-out |
| ---: | ---: | ---: | ---: |
| 0.5 | 8,250 | 1.0000 / **0.8630** | 1.0000 / 0.0155 |
| 0.8 | 3,289 | 1.0000 / 0.0643 | 1.0000 / 0.0020 |
