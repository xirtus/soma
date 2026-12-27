# egm/compress: can a typed, weight-shared graph hold more per bit?

Study for the question "8x the data in 1/8 the space by storing information
in the relations of a graph". GPL-3.0-or-later like the rest of `egm/`.
Public data only (Qwen/Qwen3-0.6B from Hugging Face, WikiText-2). Everything
ran on 4 CPU cores in the cloud; no Mac job was needed.

Full write-up (planned, not yet landed in this interim PR): `reports/egm-graph-compression-study.md`.

| Script | Question | Output |
| --- | --- | --- |
| `structure.py` | Do the 84 MLP matrices share structure across layers? | `results/structure.json` |
| `methods.py` | One-shot re-expressions (4/3/2-bit, low-rank, shared basis, codebooks, layer tying): bits per weight vs perplexity ratio and KL | `results/oneshot.jsonl` |
| `distill.py` | Trained re-expressions at equal size: shared typed factor graph (`tucker`), milder sharing (`sharev`), unshared low-rank, narrower dense, low-bit STE | `results/distill.jsonl` |
| `capacity.py` | Bits stored per parameter, typed relational graph vs dense MLP, as facts go from rule-following to random | `results/capacity.jsonl` |
| `assoc.py` | Hopfield, modern Hopfield, holographic binding: bits per stored number; correlated vs random patterns | `results/assoc.json` |

Run order: `python prep.py` (caches teacher log-probs and activations, about
3 minutes), then any script. Paths come from `EGMC_WORK`, `EGMC_MODEL`,
`EGMC_DATA` (see `common.py`). Do not run two of these at once on a small
machine: thread oversubscription made runs 5 to 10 times slower.

Status: interrupted before the queue finished. Not yet run: `distill.py`
`tucker 768x768 600 512 5e-4`, `sharev 224`, `prune 1352`, `tucker 1200x1024`,
`lowrank 338`; in `capacity.py` the rho 0.9 rows, low-bit rounding, held-out
facts and the 16/256-relation rows.
