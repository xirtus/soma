# N1-03 SomaAngle — geometry of the 44 1.5B skill deltas

**Date:** 2026-12-20  
**Status:** CPU-only analysis complete; outcome gate **not evaluable** (0 pair-level merge labels).  
**Artifacts:** `soma-next/moonshot/experiment_n1_03_soma_angle.py`,
`soma-next/moonshot/n1_03_soma_angle_results.json`,
`soma-next/moonshot/n1_03_soma_angle_pairs.csv` (all 946 pairs).
All observations below are reproduced by one script invocation (see Reproduce).

## Bottom line

- **Not uniformly near-collinear.** For the 43 distinct 1.5B cart payloads
  (903 distinct pairs), the aggregate subspace overlap `O` runs from 0.01172 to
  0.13459 (11.5× range; median 0.02675, p95 0.08372), and the full-delta
  Frobenius cosine runs from -0.0054 to +0.3164. That is usable relative spread,
  concentrated in a c99-family cluster (sort/rle_hist/ringbuf/vec/dsu/math_int).
- **But not near-orthogonal either.** Every observed pair overlaps more than
  an independent random rank-4 subspace would: mean `O` = 0.03832 vs
  random-subspace expectation 0.004774 (7.8×; Monte-Carlo null max over 2000
  draws 0.006304, below the observed minimum 0.01172). The deltas share
  structure; 0 pairs fall below the null expectation or below 2× it.
- **Exact duplicate found:** `1p5b_json.tcart` and `1p5b_math.tcart` are
  byte-identical (same SHA-256 in both v4.12-reconstructed and v4.7 manifests).
  Their deltas are identical: full cosine 1.0, all canonical correlations 1.
  Effective distinct payload count is **43**, not 44. Say so in any D12-08
  accounting: `json` and `math` are not two independent skills.
- **No labelled merge pairs → no LOO AUC.** The ledger (490 rows) and all local
  merge-family receipts contain aggregate multi-skill merges, not pair-level
  retention outcomes. 0 < 8 required; the pre-registered AUC criterion is
  **untested, not passed and not failed**.
- **D12-08 SomaAtlas:** geometry mildly supports the *shared-dictionary
  premise* (subspaces overlap well above chance and are not one direction) but
  does not validate composition or predict retention. The card's fallback
  applies: use the shortlist for a cheap merge probe; do not treat geometry as
  a green light for a full 44-atom run.

## 1. What was parsed, and which bundle

Main input: `.soma-colab-runtime/wave338-recovery/soma_v412_reconstructed_ternary_44skill.soma_cascade`
(sha256 `048ce0ea81baafda3239af165842a7dd6f97ce8fdc049cffe078897a66b632f7`).
I use **v4.12 reconstructed** because it is the bundle named by the current
wave-338 recovery/benchmark; it parsed cleanly.

- gzip tar: 90 members = 89 manifest-listed payloads + `manifest.json`; all 89
  manifest SHA-256 digests re-verified (89/89), zero mismatches.
- 44 arms × 18 blocks = 792 factor pairs. Blocks are layers
  `[6,10,14,18,22,25]` × `{q_proj,v_proj,o_proj}`.
- 29 arms are `1p5b_*.tcart` (wave-127 2-bit ternary `pack_ternary_bytes`
  layout: 4 values/byte, low 2 bits first, codes 0→0, 1→−1, 2→+1, x per-factor
  scale). 15 arms are `1p5b_*.soma_cart` (SOMA4BC1 4-bit nibble layout, CRC32
  checked, same decoding as `p11_1.load_soma_cart`). No torch needed.
- Shapes after decode (loader convention `dW = A @ B`):
  `A:(d_out,4)`, `B:(4,d_in)`; `q_proj/o_proj: 1536→1536`, `v_proj:
  1536→256`. All 792 blocks have numerical rank 4 for both factors
  (`matrix_rank == 4`, 792/792).
- v4.7 `soma_v47_ternary_44skill.soma_cascade` was used **only as a sensitivity
  check**: 12/44 1p5b payload digests equal v4.12, 32 differ (v4.12 is the
  re-ternarized/reconstructed bundle). Primary-overlap rank correlation between
  versions is Spearman 0.971 (Pearson 0.935); full-delta cosine Spearman 0.979.
  Top-20 lowest-overlap Jaccard agreement 0.82. Headline numbers use v4.12.
  No teacher cart or 3B entry is used.

## 2. Basis-invariant geometry (what is actually computed)

For skill `s` and block `b=(layer,projection)` with `dW_s^b = A_s^b B_s^b`:

- **Column space:** `col(dW_s^b) = col(A_s^b)` in R^{d_out}; orthonormal basis
  `Q_A,s^b` from reduced QR of `A_s^b`.
- **Row space:** `row(dW_s^b) = row(B_s^b)` in R^{d_in}; basis `Q_B,s^b` from
  reduced QR of `B_s^{b,T}`.
- For a pair `(s,t)`, the 4 canonical correlations `c_1..c_4` are the singular
  values of `Q_A,s^T Q_A,t` (and separately `Q_B,s^T Q_B,t`); principal angles
  are `arccos(c_i)`. Per-block per-side overlap =
  `ρ = (1/4) Σ_i c_i²` (expected squared cosine of two random unit vectors
  drawn from the two subspaces).
- **Primary aggregate 44×44 matrix**
  `O(s,t) = (1/18) Σ_b ½(ρ_col^b(s,t) + ρ_row^b(s,t))`,
  i.e. mean squared canonical correlation over all 18 blocks and both spaces.
  `sqrt(O)` is the RMS canonical correlation quoted below.
- **Full-delta Frobenius cosine** (energy-weighted, sign-carrying, independent
  of the subspace metric): `C(s,t)=Σ_b <dW_s^b,dW_t^b>_F /
  sqrt(Σ_b||dW_s^b||_F² · Σ_b||dW_t^b||_F²)`.
- **Why not `BᵀB`:** factor covariances depend on the arbitrary coordinate
  gauge/representation. The column-space and row-space principal angles depend
  only on `col(A)` and `row(B)` and are invariant to the gauge
  `A→AG, B→G⁻¹B` for invertible `G`. The Frobenius cosine is computed with the
  actual `dW` in the fixed weight-space inner product (invariant to common
  orthogonal changes, not to arbitrary linear coordinate changes). Both are
  reported; neither is called a functional/activation overlap.
- **This is the raw low-rank addend only.** No DoRA magnitude normalisation,
  no per-skill alpha scale, no forward pass, no functional covariance (GX-02
  would require activations), no 3B tier. Ternary quantisation noise is part
  of the measured object. Layer-block overlap is not causation or a merge
  prediction by itself.

## 3. Headline geometry

### Distribution

Raw 946 pairs (44 arms): mean `O` 0.03831, median 0.02512, p95 0.08313,
max 1.000 (the JSON–math duplicate). Excluding that one duplicate pair: n=945,
mean 0.03729, median 0.02511, p95 0.08303, max 0.13459. After collapsing the
duplicate payload to 43 distinct arms (903 pairs): mean 0.03832, sd 0.02510,
min 0.01172, p05 0.01357, p25 0.01785, median 0.02675, p75 0.05867,
p95 0.08372, max 0.13459.

Full-delta Frobenius cosine on the 903 distinct pairs: mean 0.07243, sd 0.06665,
median 0.04265, p05 0.00338, p95 0.19503, min −0.00538, max 0.31641; 10 negative,
301 pairs > 0.1, 37 > 0.2. The two similarity views agree on the ranking
(Pearson 0.884 across the raw 946 pairs, computed during validation), so the headline
is not an artefact of one metric.

### How many are near-orthogonal?

The card gives no numeric cutoff, so all of the following are shown; none was
pre-registered. "Near-orthogonal" in the absolute sense `RMS < 0.20`
(`O < 0.04`) is a *loose* threshold (~8.4× the random-subspace expectation).

| cutoff on the 903 distinct pairs | pairs below |
|---|---:|
| `O < 1× random expectation` = 0.004774 (RMS < 0.0691) | **0** |
| `O < 1.5×` (RMS < 0.0847) | 0 |
| `O < 2×` (RMS < 0.0977) | **0** |
| `O < 3×` (RMS < 0.1197) | 84 |
| `O < 5×` (RMS < 0.1545) | 409 |
| absolute RMS < 0.20 (`O < 0.04`) | **543 / 903 = 60.1%** |
| absolute RMS < 0.15 (`O < 0.0225`) | 383 |
| absolute RMS < 0.10 (`O < 0.01`) | 0 |

On the raw 946 pairs (including the duplicate's 42 partner rows + the identity
pair), the absolute `RMS<0.20` count is 585/946 (61.8%) and the `<2×` count is
still 0. Reporting "≥10 low-overlap pairs" therefore depends entirely on the
cutoff convention: generous absolute RMS<0.20 passes many, but **no pair is
independent-like random and there are zero under a null-calibrated cutoff up
to 3×** (no pair is near-orthogonal by a random-subspace-standard).

### Per-layer structure (means over all pairs per layer; 3 projections)

| layer | mean col overlap | mean row overlap | mean full ΔW cos |
|---:|---:|---:|---:|
| 6  | 0.03291 | 0.04501 | 0.04543 |
| 10 | 0.02862 | 0.02811 | 0.02863 |
| 14 | 0.02976 | 0.04529 | 0.04622 |
| 18 | 0.02949 | 0.02905 | 0.03868 |
| 22 | 0.04140 | 0.03343 | 0.08235 |
| 25 | 0.06823 | 0.04844 | 0.13525 |

Layer 25 dominates, especially v_proj (mean col overlap 0.10345, full cosine
0.19497). Every block-side mean is 2.1–25.6× its random-subspace expectation;
the block count/ratios are in `geometry.block_stats` of the results JSON.

### Internal validity

- QR orthonormality error 4.6e-14; matrices symmetric; full-cosine diagonal
  deviation from 1 is 0.0; ranks 792/792 = 4.
- All 136,224 off-diagonal canonical correlations (946 pairs × 18 blocks × 2
  spaces × 4 modes) lie in [0,1]: mean 0.1345, median 0.0839, p95 0.4462,
  p99 0.6164, max 1.0 (the exact duplicate), 3.24% > 0.5, 0.13% > 0.8.
  The tail is real: e.g. sort_c99–rle_hist_c99 reaches a maximum canonical
  correlation 0.855 in one block. Distribution histogram is in the JSON.
- **Random-subspace baseline:** analytic expectation per mode `k/d` with k=4
  gives aggregate `E[O] = 0.0047743`; independent Haar-random 4-subspace
  Monte Carlo (2000 draws, seed 20261220, same block dimensions) gives mean
  0.0047717, sd 0.000391, max 0.0063039. Observed mean is 7.82× this null
  (one-sided p at the 1/2001 floor); observed min 0.01172 is 2.456× the null
  mean and 1.859× the largest of all 2000 null draws; 0/946 pairs are at or
  below the null maximum. (The 946 pairs share arms, so the Monte-Carlo
  quantiles are a calibration, not independent-sample p-values.)
- Direct-materialisation cross-check: recomputing `A@B` explicitly for
  `bug–sql`, `json–queue_stack`, `sort_c99–rle_hist_c99` reproduces the
  stored full-delta cosines to 10+ digits; one-block SVD column-space singular
  values match the QR cross-Gram values.

### Shortlists (43 distinct payload arms, duplicate collapsed)

Lowest overlap (all are still above the random-subspace null):

| skill A | skill B | O | RMS c | full ΔW cos | max c (any block) |
|---|---|---:|---:|---:|---:|
| json | queue_stack_c99 | 0.01172 | 0.108 | 0.0052 | 0.434 |
| awk | graph_bfs_c99 | 0.01181 | 0.109 | 0.0020 | 0.331 |
| json | physics_sim_c99 | 0.01186 | 0.109 | 0.0054 | 0.351 |
| awk | img_conv_c99 | 0.01204 | 0.110 | 0.0028 | 0.347 |
| json | codec_c99 | 0.01207 | 0.110 | 0.0073 | 0.463 |
| awk | simd_swar_c99 | 0.01218 | 0.110 | 0.0066 | 0.396 |
| sed | graph_bfs_c99 | 0.01218 | 0.110 | 0.0006 | 0.373 |
| json | img_conv_c99 | 0.01225 | 0.111 | 0.0079 | 0.482 |
| json | crypto_c99 | 0.01225 | 0.111 | 0.0068 | 0.394 |
| json | hash_bloom_c99 | 0.01227 | 0.111 | 0.0038 | 0.440 |

Highest overlap (c99-family cluster):

| skill A | skill B | O | RMS c | full ΔW cos | max c (any block) |
|---|---|---:|---:|---:|---:|
| sort_c99 | rle_hist_c99 | 0.13459 | 0.367 | 0.3164 | 0.855 |
| ringbuf_c99 | sort_c99 | 0.13432 | 0.366 | 0.3137 | 0.805 |
| ringbuf_c99 | vec_c99 | 0.12816 | 0.358 | 0.3107 | 0.773 |
| vec_c99 | sort_c99 | 0.12227 | 0.350 | 0.3144 | 0.843 |
| dsu_graph_c99 | rle_hist_c99 | 0.12047 | 0.347 | 0.2581 | 0.782 |
| vec_c99 | rle_hist_c99 | 0.11899 | 0.345 | 0.2892 | 0.830 |
| vec_c99 | dsu_graph_c99 | 0.11842 | 0.344 | 0.2736 | 0.778 |
| ringbuf_c99 | rle_hist_c99 | 0.11731 | 0.343 | 0.2487 | 0.774 |
| sort_c99 | dsu_graph_c99 | 0.11404 | 0.338 | 0.2404 | 0.758 |
| math_int_c99 | pid_ctrl_c99 | 0.10874 | 0.330 | 0.2497 | 0.836 |

**Cheap-probe candidates** (distinct payloads): `awk ↔ graph_bfs_c99`
(lowest O without the json duplicate; full cos 0.0020) and
`sed ↔ graph_bfs_c99` (lowest full-delta cosine 0.0006; O 0.01218). Neither
is random-subspace orthogonal (2.5× expected), so treat them as *relatively*
low-overlap. Avoid choosing `json` and `math` as two parents.

## 4. Labelled outcomes — what exists and what does not

Audited `soma-next/moonshot/experiment_ledger.jsonl` (490 rows) and every local
merge-family result JSON. The ledger keyword scan flagged 5 rows; the
merge receipts explicitly inspected are:

- `wave131_stiefel_results.json` — 6-skill Stiefel merge (aggregate totals +
  per-arm counts; KEEP).
- `wave137_stiefel10_results.json` — 10-skill merge (aggregate; KILL).
- `wave154_stiefel_c99_results.json` — 6-skill ternary variants (aggregate; KILL).
- `wave297_super_cart_results.json` — 4-skill super-cart (per-arm totals; KEEP),
  plus `wave298_super_8`, `wave299_super_16`, `wave300_super_32`,
  `wave312_dual_cluster_results.json` super-cart merges (aggregate).
- `p5_1_cartridge_hive_fusion.json` — a 2-cartridge Hive fusion, but those are
  freshly forged rank-8 cartridges on a different layer grid, **not members
  of this 44-skill rank-4 1.5B family**; only aggregate stage scores.
- `p8_3_3node_orthogonal_hive.json` — 3-node Hive, likewise not our pair family.

**Conclusion: 0 pair-level retention labels.** These receipts give per-arm
counts for a whole merged bundle (e.g. 6 skills together), not a pair's
retention independent of its partner set. No file had a pair-level label
schema. Therefore the required ≥8 labelled pairs do not exist, and I did **not**
compute or fabricate a LOO AUC for retention. The card's fallback applies.

### Exploratory secondary (not a merge outcome, not used for pass/fail)

The old 8×8 zero-shot adjacency probe (`skill_graph_v0_results.json`) provides
56 directed single-prior transfer effects (16 positive / 21 negative / 19 zero,
net +1 task). Against those effects, v4.7 primary overlap has Spearman
−0.026 (perm two-sided p 0.85; Pearson +0.049) and recomputed full-delta cosine
Spearman +0.0014 (p 0.99; Pearson +0.067). Unordered 28-pair averages are
equally null (−0.015 and −0.024). So this behavioural table also shows no
geometry ordering, but it is a single-skill adjacency table, not a merge.

Caveat found while checking: the stored `delta_cosine` field in that probe JSON
has diagonal 0.0105–0.0234 (not 1) and correlates only 0.26 with the actual
recomputed Frobenius cosines; the previously reported r=−0.29 is with that
field (I reproduce −0.288). It is not a cosine matrix and I did not use it.
The outcome conclusion (no signal) is unchanged either way.

## 5. Interpretation for composition / D12-08 SomaAtlas

- **Uniform collinearity: no.** Deltas are not all one direction; there is a
  11.5× spread in O and a 7× range in full cosine, with a clear c99-family
  high-overlap cluster. This does **not** kill the composition premise on the
  "all identical" argument.
- **Optional use of overlap to rank merges:** unsupported by labelled outcomes;
  no AUC evidence exists. The matrix is a cheap, reproducible prior for
  choosing a low-overlap probe, not a validated predictor.
- **Shared-dictionary premise:** mildly supported. Mean overlap is 7.8× and the
  minimum is 2.5× the independent-random-subspace expectation; 100% of pairs
  exceed the null. This says a shared-subspace/atom representation is more
  plausible than 44 independent directions. But absolute overlaps are modest
  (median RMS canonical correlation ~0.164; median full cosine 0.043), i.e.
  the shared fraction is partial, and one pair (json/math) is not distinct.
  D12-08 should exploit shared atoms but cannot assume pair-additivity is safe;
  I would call this **weak support for the premise, not a validated result**.
  The card's fallback (cheap merge probe first; 2–3-skill pilot before a full
  dictionary fit) is the appropriate next action.
- **What this cannot say:** weight-space angle is not functional overlap, not
  merge harm, and not retention. It also does not test alpha, routing, or
  inference-time ensembles. Ternary quantisation of 32/44 v4.12 payloads
  differs from v4.7, but the geometry ranking is highly stable (ρ≈0.97), so
  that limitation does not change the ranking conclusion.

## Reproduce

```text
cd /Users/xmacbookm5/Projects/soma
uv run --python 3.13 --with numpy python \
  soma-next/moonshot/experiment_n1_03_soma_angle.py
```

The script prints the digest and rewrites
`soma-next/moonshot/n1_03_soma_angle_results.json` and
`soma-next/moonshot/n1_03_soma_angle_pairs.csv`. Runtime ~23 s on CPU.
All matrices (`primary_overlap_matrix`, `col_overlap_matrix`,
`row_overlap_matrix`, `full_delta_frobenius_cosine_matrix`,
`max_canonical_cosine_matrix`), per-block/per-layer stats, canonical-cosine
distribution, null baseline, shortlists, v4.7 sensitivity and outcome audit are
in the results JSON; the CSV has all 946 pairs after the same rounding-free
computation.
