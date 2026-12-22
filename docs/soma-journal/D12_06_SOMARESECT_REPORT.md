# D12-06 SomaResect — causal skill-direction ablation on v4.7 carts: KILL

**Verdict: KILL_D12_06_ONE_DIRECTION_ABLATION.** The tested one-vs-rest
`h_mid` direction does not produce selective, reversible skill collapse on
the three required skills.

## Protocol

- Three v4.7 1.5B carts: `vec_c99`, `dsu_graph_c99`, `sparse_csr_c99`;
  10 UNSEEN tasks each, greedy generation, fixed seed, v4.7 DoRA α map.
- Host: Qwen2.5-Coder-1.5B, Q4_1 spine, O1 mask wrappers.
- Direction: layer-14 prompt-mean `h_mid` (from the D12-01 dump over 32
  skills), one-vs-rest mean difference for the target skill, normalized; the
  same direction is projected out of layer-14 activations via a forward hook.
- Conditions: bare base (no cart), intact cart, direction ablation, random
  orthogonal direction control, remount (hook removed + intact cart reapplied).

## Results (greedy passed/10)

| target cart | intact self | ablated self | self drop | collateral drops on other two | random-control self | remount self |
|---|---:|---:|---:|---|---:|---:|
| `vec_c99` | 10 | 9 | **1** | dsu 0, sparse 0 | 10 | 10 |
| `dsu_graph_c99` | 5 | 6 | **−1** | vec 0, sparse −1 | 5 | 5 |
| `sparse_csr_c99` | 8 | 5 | **3** | vec **5**, dsu **2** | 9 (better) | 8 |

Bare base (no cart): vec 7, dsu 4, sparse 7.

## Gate

- Requirement: ≥3-task drop on the canary subset and minimal collateral,
  then ≥80% remount recovery with a clean control.
- vec loses only 1; dsu *improves*; sparse loses 3 but with massive spillover
  (vec 5→0, dsu 6→4), and the random orthogonal control also drops vec 5→3.
- Remount returns exactly to intact (100% recovery) for all three — but that
  is just hook removal + same-cart reapply, and does not fix the selectivity
  failure.
- **Gate fails.** Do not claim causal modularity from this ablation.

Caveats: one direction only (mean difference from a bf16 QERA H-mid dump,
applied on the quantized host); deterministic greedy; not a test of every
possible ablation direction.

Artifacts: `soma-next/moonshot/experiment_d12_06_somaresect.py`,
`d12_06_somaresect_results.json`, `d12_06_somaresect_summary.json`.
