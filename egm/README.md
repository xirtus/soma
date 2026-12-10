# EGM: Equilibrium Graph Machines (research side track)

Isolated experiment. Nothing here is imported by, or imports, the Soma runtime.

**Question.** Can a model built from *typed factors with ports*, run by *energy
minimisation* and trained by *local Equilibrium Propagation* (no backprop
through the graph), learn C struct layout from small structs and apply it
zero-shot to much larger ones, and pick up a new layout rule without
forgetting the old one?

**Short answer (this prototype, 3 seeds).**

1. *Size generalisation: partly, and it is not a win for EP.* Trained on
   16-32 byte `#[repr(C)]` structs, the EGM gets 99.5% of in-distribution
   structs fully right and 66% of 64-128 byte structs (98.2% of individual
   fields). That crushes the transformer (3.5%) and MLP (0.1%) baselines, but
   a plain GRU trained with backprop gets 79%, and **the identical EGM graph
   trained with backprop gets 94%**. The typed, weight-shared graph is what
   generalises; EP as the learning rule currently costs about 28 points and
   4x the wall clock compared with backprop on the same graph.
2. *New rule without forgetting: yes, but by construction.* Teaching
   `#[repr(packed)]` and `#[repr(packed(2))]` with no replay leaves
   `repr(C)` accuracy bit-for-bit unchanged, while every shared-weight model
   (GRU, transformers, MLP, and the EGM with shared factors) drops to roughly
   0-4%. This comes from hard routing to new factor types, not from EP: the
   backprop ablation gets the same result, and so would routed LoRA adapters.
   The EGM also learns the new rule *slower* than the GRU (about 300 steps
   versus about 10).

So the falsifiable test did not falsify the architecture idea, but round 1 gave
no evidence that EP is worth its cost. **Round 2 update:** swapping EP for
PC-ALM and capping factor weight norms lifts local learning from 66% to 93.6%
at 64-128 bytes, level with round-1 backprop and about 4 points behind
backprop given the same cap. **Round 3 update:** on nested structs a tree EGM
generalises to unseen nesting depth far better than a bidirectional GRU (85%
vs 42%) and ties it elsewhere. **Round 4 update:** a forward-only EGM run
backwards by energy settling recovers hidden field types that pass the layout
verifier 96-100% of the time, against 28-96% for a GRU trained directly on
that inverse task. **Round 5 update:** on N-Queens, the first truly loopy
graph, simple settling fails (0%) and a learned-energy version reaches only
18% single-pass on 10x10 after 25 CPU minutes. **Round 6 update:** 90 minutes
of training lifts that to 72% (97% with energy-picked best-of-16), but transfer
to 16x16 stays at 4% against about 63% published. **Round 7 update:** a line
factor whose input does not grow with board size makes accuracy flat from 10x10
to 16x16 (27% single pass, 92% best-of-16 with a verifier at 16x16), though its
training is unstable. **Round 8 update:** a lower learning rate removes the
instability; 16x16 is 35-43% single pass and 97% best-of-16 with a verifier,
against about 63% single pass published. See Rounds 2-8 below.

## What is in the box

```
egm/structs.py        layout rules (repr(C), packed, packed(2)), sampler, scoring
egm/model.py          the EGM: typed factor graph, energy, settling, EP (numpy)
egm/baselines.py      GRU, transformer, MLP, and the EGM graph trained by backprop (PyTorch)
egm/nested.py         nested-struct layout rules and sampler (round 3)
egm/tree.py           tree EGM and BiGRU baseline for nested structs (round 3)
nested_bench.py       nested-struct benchmark (round 3)
inverse_bench.py      two-way inference by settling (round 4)
egm/queens.py         N-Queens puzzles + loopy EGM v2 (round 5)
egm/queens_ebm.py     loopy EGM v3, learned factor energies (round 5)
queens_bench.py, queens_ebm_bench.py   N-Queens size-transfer benchmarks (round 5)
egm_struct_bench.py   the benchmark (--rule ep|alm|sweep, --wcap)
rule_delta_bench.py   new-rule adaptation: cloned factors vs low-rank deltas
report.py             results/*.json -> the tables below
tests/                layout vs a real C ABI (ctypes); EP vs backprop gradient; locality
results/              raw numbers behind the tables
```

Run it (CPU only, about 12 minutes per seed on one core, well under 1 GB RAM):

```
pip install -r requirements.txt
python -m pytest -q tests
python egm_struct_bench.py --quick                      # 1 minute smoke test
python egm_struct_bench.py --seeds 1 --out results/seed0.json
python report.py
```

`egm/model.py` uses only matmul, gather and concatenate, and switches to
`mlx.core` with `EGM_BACKEND=mlx` (`pip install mlx`). The tests run on both
backends in CI (`.github/workflows/egm.yml`): numpy and MLX on Linux, and MLX
on a macOS runner twice, on Metal and on the CPU device. Metal has no float64,
so there the EGM runs in float32 against the float64 PyTorch reference with
float32 tolerances; `EGM_MLX_DEVICE=cpu` keeps the strict float64 checks.
At d=64 numpy on a laptop CPU is already fast enough, so MLX is not needed at
this scale; the benchmarks have only been run on numpy.

### One file that trains and runs (`.egm.safetensors`)

`egm/format.py` writes the struct-layout EGM as a plain safetensors file with the graph (node
types, factor types and ports, settling, verifier id, vocabulary) in its metadata. Zebra runs
that file directly (`zebra serve --organ struct_layout=FILE.egm.safetensors`) and
`load_struct_egm` reads it back into the trainer, so there is no export step.
`learn_in_place.py FILE --repr packed` teaches a running organ a new rule in its file: on the
organ Zebra ships, `repr(packed)` and `repr(packed(2))` go from 0% to 100% of unseen 64-128 byte
structs in 60 steps each (under half a second), with every `repr(C)` tensor row bit-identical.
As in experiment 2 below, that is hard routing to new factor types, not a property of the
learning rule. Design and limits: `docs/soma-weights-v0.3-proposal.md`.

## The task

A struct is a list of fields drawn from `u8, u16, u32, u64, [u8;3], [u8;5],
[u16;3], [u32;3]` plus a repr. The model must output, per field, the padding
inserted before it (0-7), plus the struct's tail padding and alignment.
Offsets and total size follow by a fixed prefix sum, so "whole-struct exact
match" means every offset, the size and the alignment are right. The rules are
checked against the platform C ABI through `ctypes` in `tests/test_structs.py`.

Padding rather than absolute offset is the label for every model. An
absolute-offset classifier cannot emit an offset it never saw, which would make
size generalisation impossible for everyone by construction. The consequence
is worth stating plainly: with this parametrisation the task is a small
finite-state transduction (track offset mod 8 and the running max alignment),
and the size test is a length-generalisation test (3-8 fields typical in
training, 10-30 at 64-128 bytes).

## The model

- **Variable nodes:** a STATE node at every field boundary (R^64), a PAD node
  per field, and TAIL and ALIGN nodes per struct.
- **Typed factors:** one `FIELD<repr, type>` factor type per field type, with
  ports `(prev state, next state, pad)`, and one `END<repr>` factor with ports
  `(state, tail, align)`. All instances of a type share weights, so no
  parameter depends on struct size.
- **Energy:** the sum over factors of squared prediction errors on their
  ports (a predictive-coding energy), e.g. for a field factor
  `1/2 |h_i - W rho(h_{i-1}) - b|^2 + 1/2 |y_i - V rho(h_{i-1}) - c|^2`.
- **Inference:** minimise the energy with the field types clamped. On a chain
  the minimum is exactly zero and one sweep in port order reaches it. In other
  words **inference here is an RNN forward pass**; the energy view only does
  real work during learning.
- **Learning:** centered Equilibrium Propagation. Settle the states under
  `E + beta*C` and `E - beta*C`, then update each factor from the difference of
  its own local energy gradient at the two equilibria. Each update is a product
  of a prediction error and an activity on that factor's own ports.
  `tests/test_ep.py` checks that this estimate converges to the true backprop
  gradient (cosine > 0.999) as beta goes to 0 and settling completes, and that
  a factor type absent from a graph gets exactly zero update.

Training settings used for the tables: beta 0.05, 30 heavy-ball settling steps
per nudged phase, step size 1/L from the current weight norms, Adam on the EP
estimate, 3000 steps of batch 64 for `repr(C)`, then 1000 steps on the new
rules. All models see the same batches in the same order.

## Results

Seeds: 3. Cells are mean [min-max] in %.

### Experiment 1: size generalisation on #[repr(C)] (whole-struct exact match)

| model | params | 16-32B (train dist) | 33-63B | 64-128B | per-field pad acc @64-128B |
|---|---|---|---|---|---|
| EGM (EP, routed factors) | 114,660 | 99.5 [99.4-99.6] | 95.3 [94.8-95.9] | 65.9 [62.5-69.2] | 98.2 [98.1-98.5] |
| EGM (EP, shared factors + repr port) | 38,436 | 99.2 [98.8-99.6] | 95.5 [94.4-96.5] | 68.2 [62.8-72.6] | 98.3 [97.9-98.7] |
| EGM graph, backprop (ablation) | 114,660 | 99.9 [99.8-100.0] | 99.1 [98.0-99.8] | 93.7 [90.9-96.9] | 99.8 [99.7-99.8] |
| GRU (backprop) | 26,964 | 99.5 [99.4-99.8] | 96.5 [95.0-99.2] | 78.6 [70.4-90.5] | 99.1 [98.8-99.7] |
| Transformer, learned pos (backprop) | 112,788 | 91.8 [90.5-92.7] | 53.9 [51.6-56.9] | 3.5 [2.4-4.4] | 83.1 [82.2-84.0] |
| Transformer, no pos (backprop) | 102,548 | 84.2 [82.0-87.1] | 36.2 [35.4-36.8] | 1.9 [1.7-2.2] | 81.4 [80.5-81.9] |
| MLP (backprop) | 627,980 | 65.7 [65.2-66.5] | 10.3 [10.3-10.4] | 0.1 [0.1-0.1] | 61.5 [58.9-64.0] |

### Experiment 2: learn packed + packed(2) with no repr(C) replay (whole-struct exact match)

| model | repr(C) 16-32B before | repr(C) 16-32B after | repr(C) 64-128B before | repr(C) 64-128B after | packed 64-128B | packed(2) 16-32B | packed(2) 64-128B |
|---|---|---|---|---|---|---|---|
| EGM (EP, routed factors) | 99.5 [99.4-99.6] | 99.5 [99.4-99.6] | 65.9 [62.5-69.2] | 65.9 [62.5-69.2] | 99.9 [99.8-100.0] | 99.9 [99.8-100.0] | 100.0 [99.9-100.0] |
| EGM (EP, shared factors + repr port) | 99.2 [98.8-99.6] | 1.0 [0.6-1.6] | 68.2 [62.8-72.6] | 0.0 [0.0-0.0] | 99.9 [99.8-100.0] | 99.9 [99.9-100.0] | 99.8 [99.5-100.0] |
| EGM graph, backprop (ablation) | 99.9 [99.8-100.0] | 99.9 [99.8-100.0] | 93.7 [90.9-96.9] | 93.7 [90.9-96.9] | 100.0 [100.0-100.0] | 100.0 [100.0-100.0] | 100.0 [100.0-100.0] |
| GRU (backprop) | 99.5 [99.4-99.8] | 4.4 [3.8-5.0] | 78.6 [70.4-90.5] | 0.0 [0.0-0.0] | 100.0 [100.0-100.0] | 100.0 [100.0-100.0] | 100.0 [100.0-100.0] |
| Transformer, learned pos (backprop) | 91.8 [90.5-92.7] | 2.7 [1.3-4.9] | 3.5 [2.4-4.4] | 0.0 [0.0-0.1] | 100.0 [100.0-100.0] | 99.9 [99.8-99.9] | 16.1 [12.7-18.8] |
| Transformer, no pos (backprop) | 84.2 [82.0-87.1] | 3.6 [2.1-5.3] | 1.9 [1.7-2.2] | 0.0 [0.0-0.0] | 100.0 [100.0-100.0] | 94.5 [93.2-95.8] | 13.8 [10.5-15.9] |
| MLP (backprop) | 65.7 [65.2-66.5] | 1.1 [0.9-1.2] | 0.1 [0.1-0.1] | 0.0 [0.0-0.0] | 12.5 [10.1-16.1] | 93.7 [92.8-94.6] | 3.2 [2.7-3.6] |

### packed(2) exact match on 16-32B after k new-rule training steps (batch 64)

| model | k=0 | k=10 | k=30 | k=100 | k=300 |
|---|---|---|---|---|---|
| EGM (EP, routed factors) | 5.8 [5.5-6.0] | 9.2 [8.5-9.6] | 35.5 [34.0-37.9] | 83.9 [82.0-86.9] | 99.5 [99.2-99.8] |
| EGM (EP, shared factors + repr port) | 4.0 [3.5-4.7] | 19.0 [17.1-22.4] | 21.8 [19.1-24.6] | 80.0 [76.2-82.2] | 99.8 [99.7-99.8] |
| EGM graph, backprop (ablation) | 6.0 [5.7-6.1] | 7.9 [7.0-9.3] | 24.3 [21.9-26.9] | 78.2 [75.6-81.8] | 99.9 [99.8-100.0] |
| GRU (backprop) | 2.1 [1.8-2.2] | 98.7 [97.6-99.8] | 99.9 [99.8-100.0] | 99.9 [99.9-100.0] | 99.9 [99.9-100.0] |
| Transformer, learned pos (backprop) | 3.8 [2.5-4.9] | 66.7 [59.6-80.2] | 97.6 [96.2-99.6] | 99.7 [99.5-99.9] | 99.8 [99.6-99.9] |
| Transformer, no pos (backprop) | 2.3 [0.3-4.3] | 46.4 [30.5-55.0] | 70.0 [60.2-78.2] | 86.4 [82.0-91.2] | 91.1 [88.9-93.3] |
| MLP (backprop) | 3.9 [3.6-4.0] | 12.1 [8.4-17.1] | 43.8 [37.6-48.5] | 81.0 [78.6-83.2] | 86.5 [81.9-90.1] |

### Wall clock (single CPU thread, seconds for the whole run)

| model | seconds |
|---|---|
| EGM (EP, routed factors) | 289 |
| EGM (EP, shared factors + repr port) | 263 |
| EGM graph, backprop (ablation) | 72 |
| GRU (backprop) | 31 |
| Transformer, learned pos (backprop) | 72 |
| Transformer, no pos (backprop) | 71 |
| MLP (backprop) | 48 |

For Experiment 2 the routed EGM adds new `FIELD<packed,*>` and
`FIELD<packed(2),*>` factor types initialised as copies of the `repr(C)` ones.
The "shared factors + repr port" EGM instead keeps one factor per field type
and feeds the repr in through an extra additive port; it forgets like the
baselines do. Baselines receive the repr as an input embedding.

## Round 2: closing the gap on the chain (2026-12-05)

Three fixes were suggested after the first results. All numbers are
`repr(C)`, trained on 16-32B, whole-struct exact match at 64-128B, 3 seeds,
raw files in `results/round2/`.

**Why local learning was losing.** Not slow diffusion as such: as training
grows the factor weights (spectral norm about 1 at init, 5-6 at the end), the
settling problem becomes badly conditioned. With weights at 3x their initial
scale, 30 settling steps give a gradient with cosine 0.25-0.33 to the true one
for plain EP *and* for PC-ALM; even 480 steps reach only 0.37 and 0.62.

| learning rule on the EGM graph | 64-128B, mean [min-max] | phase-A seconds |
|---|---|---|
| EP, 30 steps (round 1) | 65.9 [62.5-69.2] | ~215 |
| PC-ALM, 30 steps | 73.7 [68.2-80.8] | ~135 |
| EP + spectral cap 2.5 on W | 82.7 [80.3-86.1] | ~240 |
| **PC-ALM + spectral cap 2.5** | **93.6 [92.7-94.6]** | ~140 |
| backprop (round 1 ablation) | 93.7 [90.9-96.9] | ~55 |
| backprop + spectral cap 2.5 | 97.4 [96.7-97.9] | ~70 |
| port-order error sweep | identical to backprop by construction | |

- **PC-ALM** (Sakana, arXiv 2605.31022; real, read, implemented as
  `EGM.alm_gradient`) adds one local Lagrange-multiplier update per settling
  step and needs one phase instead of EP's two. Alone it helps a little. It
  also limit-cycles at step size 1/L on some inputs in this nonlinear setting
  (the paper's convergence proof is linear-only); the test uses a smaller step.
- **A per-factor spectral-norm cap** (`--wcap 2.5`) is what actually fixes the
  conditioning. It stands in for the weight normalisation in Meta-PCN (ICLR
  2026); Meta-PCN itself was not implemented. One cap value was tried besides
  2.5: 1.5 did not help EP (64%, one seed), so this is sensitive.
- **PC-ALM + cap matches round-1 backprop (93.6 vs 93.7) with purely local
  updates and no global ordering.** The cap helps backprop too, so the fair
  remaining gap is about 4 points (93.6 vs 97.4) at about 2.5x the compute.
- **Port-order (Gauss-Seidel) sweeps** (`EGM.sweep_gradient`): one sweep from
  the END factor back to the start is exactly backprop on a chain
  (`test_port_order_sweep_is_backprop`, agreement to 1e-10). Each step is
  local but the visiting order is global, and it exists only because the graph
  is a DAG. It says nothing about loopy graphs.

**New-rule adaptation speed** (`rule_delta_bench.py`; phase A trained with the
sweep so gradient quality is not a confound; `packed(2)` exact match on 16-32B
after k steps of batch 64):

| new factors for packed / packed(2) | new matrix params | k=10 | k=30 | k=100 | 64-128B at end |
|---|---|---|---|---|---|
| full clone, lr 2e-3 (round 1 setting) | 73,728 | 6.3 | 17.5 | 78.5 | 100.0 |
| full clone, lr 1e-2 | 73,728 | 52.3 | 98.3 | 99.8 | 100.0 |
| frozen core + rank-8 delta, lr 1e-2 | 25,600 | 21.3 | 98.4 | 99.8 | 99.9 |
| frozen core + rank-2 delta, lr 1e-2 | 6,400 | 7.7 | 83.4 | 99.8 | 99.9 |

The 300-step slowness in round 1 was mostly a learning rate that was too low
for freshly cloned factors, not a need to relearn shared mechanics. A rank-8
delta on a frozen core reaches the same accuracy by 30 steps with about 3x fewer
new parameters, and rank-2 by 100 steps with about 12x fewer. `repr(C)` stays
bit-identical in every variant. The GRU's ~10 steps is still faster, but the
GRU forgets `repr(C)`.

**Still open.** Everything above is on a chain, where inference is a forward
pass. The next experiment is the non-chain one: nested structs and unions and
two-way inference (clamp offsets and size, infer a missing field type), with
noise-and-denoise training for the backprop ablation so energy settling gets
its best shot against the GRU.

## Round 3: off the chain, nested structs (2026-12-05)

The useful part of "inference is an RNN forward pass" is more general than a
chain: on any graph without loops, one sweep in dependency order answers and
one sweep back learns, each step local to a factor. Round 3 tests that on a
tree. Structs may now contain structs (`egm/nested.py`, checked against
`ctypes`), so the padding before a nested struct depends on what is inside it.

In the tree EGM (`egm/tree.py`) every struct is a chain; a nested struct's END
factor emits a summary over m learned "soft field types", and the parent's
NEST factor acts as that mixture of field factors. A leaf field is the
one-hot special case, so nesting to any depth reuses the same weights.
Baseline: a 2-layer bidirectional GRU over the bracketed token sequence
(bidirectional because the padding before `{` depends on tokens after it).
Trained on 16-48 byte structs with nesting depth at most 1. Whole-struct exact
match (every nested struct's paddings, tail and alignment), 3 seeds,
`python nested_bench.py --m 32 --steps 6000`:

| model | params | 16-48B depth<=1 (train dist) | 64-128B depth<=1 | 64-128B depth=2 (unseen) | first 99% in distribution |
|---|---|---|---|---|---|
| Tree EGM (sweep), 3000 steps, m=16 | 114,140 | 93.8 [91.8-94.9] | 69.2 [62.8-72.5] | 54.5 [49.8-58.1] | not reached |
| BiGRU (backprop), 3000 steps | 127,764 | 96.8 [96.2-97.4] | 77.5 [72.4-80.7] | 39.3 [38.3-40.9] | not reached |
| Tree EGM (sweep), 6000 steps, m=32 | 190,060 | 98.8 [98.4-99.1] | 92.2 [89.6-95.2] | 85.0 [78.1-90.3] | 4667 steps, 200s |
| BiGRU (backprop), 6000 steps | 127,764 | 99.1 [98.6-99.6] | 91.4 [90.5-93.0] | 42.3 [38.7-49.4] | 5000 steps, 159s |

- **Unseen nesting depth is the first clear win for the graph over a strong
  recurrent baseline:** 85% vs 42% on structs nested inside nested structs,
  after training only on depth 1.
- **Size generalisation at seen depth is a tie**, and so is learning speed in
  steps; the tree EGM costs about 30% more wall clock per step here.
- **Tuning caveat:** the first configuration (m=16, 3000 steps) had the EGM
  behind in distribution and at seen depth; m=32 and 6000 steps were chosen
  after seeing that. The BiGRU got the same extra steps but no tuning.
- **What was not done:** learning here is autograd, i.e. the port-order sweep
  (backprop-equivalent on a loop-free graph). EP and PC-ALM are not ported to
  the tree. Unions, two-way inference (clamp offsets, infer a field type) and
  anything with real loops are still untested, so energy settling has still
  not been exercised.

**What this means for a fast RSI loop.** On loop-free structure the cheap
recipe is: one forward sweep to answer, a verifier to check, one backward
sweep to update only the factors that took part. Round 2 showed a routed new
rule lands in about 30 such updates (about 2,000 verified examples) with old
rules bit-identical. Settling is only needed where the graph has loops.

## Round 4: running the model backwards by settling (2026-12-05)

`inverse_bench.py`. Hide k field types of a `#[repr(C)]` struct, show only the
observed layout (padding before each field, tail padding, alignment), and ask
for types that explain it. Several answers can be right, so the score is the
share of structs where the answer **reproduces the observed layout exactly
under the real rules** (a verifier check, not agreement with one label).

- **EGM + settling:** the chain EGM trained only on the forward task (types to
  layout; sweep learning, spectral cap). Clamp the observed outputs and settle
  the hidden types by coordinate descent on the energy, 3 random restarts. It
  never sees an inverse example.
- **GRU + settling:** the same search driven by a forward-trained causal GRU.
- **BiGRU (inverse-trained):** a bidirectional GRU trained directly on the
  inverse task with 1-3 hidden fields, answering in one shot.

Mean over 3 seeds, 1000 structs each, all models trained on 16-32B only:

| method | 16-32B, k=1 | 16-32B, k=2 | 16-32B, k=3 | 64-128B, k=1 | 64-128B, k=2 | 64-128B, k=3 |
|---|---|---|---|---|---|---|
| EGM + settling | 100.0 | 98.0 | 95.9 | 98.7 | 97.9 | 96.7 |
| GRU + settling | 99.7 | 98.2 | 97.1 | 93.6 | 91.4 | 88.6 |
| BiGRU (inverse-trained) | 96.0 | 82.9 | 66.3 | 63.0 | 43.5 | 28.5 |
| random | 19.1 | 5.5 | 2.2 | 16.1 | 3.8 | 1.1 |

- **Settling a forward model beats training a model for the inverse task**,
  by a wide margin and increasingly so with more unknowns and larger structs
  (96.7% vs 28.5% at 64-128B with three hidden fields). The one-shot model
  predicts each hidden field separately and cannot make them jointly
  consistent; the search can.
- **The search is not EGM-specific.** A forward GRU under the same search is
  equal on training-size structs and 5-10 points behind at 64-128B, which is
  the EGM's better size generalisation showing through, not a different
  inference idea.
- **This is settling over discrete unknowns** (8 candidates per hidden field,
  one forward sweep each), not continuous relaxation on a loopy graph. It
  costs up to about 100 forward sweeps per struct against one for the BiGRU.
  Unions and genuinely cyclic graphs are still untested.
- **Why it matters for the bigger design:** one forward model, trained once,
  answers questions it was never trained on when a verifier-style energy is
  clamped on its outputs. That is the "world model + constraint settling"
  role proposed for EGM inside Soma, shown here at toy scale.

## Round 5: the first truly loopy graph, N-Queens (2026-12-05)

Protocol from Tiny Recursive Message Passing (arXiv 2610.18649): boards with
all but 1-3 queens removed, any valid completion that keeps the clues counts,
train on 10x10 (solutions split by symmetry orbit), test zero-shot on larger
boards. Graph: a CELL node per square, a LINE factor per row, column and
diagonal, four ports per cell, no parameter depends on N. There is no sweep
order that finishes in one pass, so this is the first round where settling
has to do the work. **It mostly does not work yet.**

| design | learning | 10x10 solved |
|---|---|---|
| v1: bilinear (Hopfield) cell-line energy, `egm/queens.py` history | EP and backprop | 0% |
| v2: prediction-error line factors + learned cell sharpening (`egm/queens.py`, 377 params) | EP and backprop, 1500 steps | 0% |
| v2 with weights set by hand (Hopfield-Tank style) | none | about 3% |
| v3: a learned Deep Sets energy network per line type (`egm/queens_ebm.py`, 13,943 params) | backprop through descent, 4053 steps, 25 min CPU | see below |

- **v1 cannot represent the task.** With weights shared along a line, a
  bilinear coupling makes the energy a concave function of the line's summed
  activity, so queens on a line can only attract. "At most one" is not
  expressible.
- **v2 can represent it but descent gets stuck.** Squared prediction error on a
  box-constrained line state is a convex hinge on the line sum (repulsion), and
  a learned self-coupling pushes answers to 0/1. This is a Hopfield-Tank
  network with learned features, and like those it lands in invalid local
  minima almost every time, whether trained by EP or by backprop.
- **v3 learns, slowly and noisily.** One seed, one 25-minute CPU run, still
  improving when stopped (in-training 10x10 accuracy swung between 5% and 37%):

| board | single pass | best of 16 by lowest energy (no verifier) | best of 16 with verifier |
|---|---|---|---|
| 10x10 | 18.0 | 51.0 | 74.3 |
| 12x12 | 12.6 | 38.7 | 63.2 |
| 14x14 | 3.9 | 21.2 | 48.1 |
| 16x16 | 0.0 | 0.0 | 0.0 |

  For scale, the TRMP paper reports about 63% single-pass at 16x16 for a 16k
  parameter model, and an RRN baseline at 2-26%. v3 is far behind that, and its
  16x16 result is a total failure whose cause has not been diagnosed (settling
  length and step size were simply scaled with N).
- **One encouraging property:** picking the lowest-energy sample out of 16 lifts
  10x10 from 18% to 51% with no verifier, so the learned energy is a meaningful
  self-check.
- **v3 is not local learning.** It is trained by backprop through unrolled
  descent, as the published energy-based reasoners are. EP or PC-ALM on this
  energy family is untested.

**Takeaway.** The settling that was sufficient on structs (rounds 1-4) does not
transfer to hard constraint puzzles. Here the energy function itself has to be
a learned network, training needs many more steps, and the local learning rules
are unproven. This is where the published methods spend millions of parameters
and GPU days.

## Round 6: 90 minutes of N-Queens training (2026-12-05)

Same v3 learned-energy model (13,943 parameters, trained on 10x10 only), now
trained for 90 CPU minutes (17,500 steps) with averaged weights for evaluation
and a decaying learning rate. One seed. Evaluated on fresh puzzles with
`queens_ebm_eval.py`; checkpoint in `results/round6/`.

| board | single, 24 steps | single, 48 | single, 96 | single, 192 | best of 16 by energy (96 steps) | best of 16 with verifier (96 steps) |
|---|---|---|---|---|---|---|
| 10x10 | 50.4 | 63.9 | 69.2 | 71.8 | 96.6 | 98.1 |
| 12x12 | 24.1 | 24.8 | 28.1 | 27.8 | 61.5 | 95.2 |
| 14x14 | 3.6 | 9.3 | 10.0 | 12.5 | 16.1 | 71.0 |
| 16x16 | 0.0 | 0.0 | 2.1 | 3.9 | 6.4 | 29.9 |

- **In distribution it now works:** 72% of 10x10 boards in one pass with 192
  settling steps, and 97% when the lowest-energy of 16 samples is chosen with
  no verifier (98% with one). Round 5 had 18% and 51%.
- **Thinking longer helps:** single-pass 10x10 accuracy rises from 50% to 72% as
  settling goes from 24 to 192 steps, although training only ever unrolled 24.
- **Size transfer is still poor and got worse with training.** 16x16 is 4%
  single pass. A checkpoint from 20 minutes into this same run solved 31% of
  16x16 boards at 96 steps (different puzzle sample, 100 boards), so the model
  is specialising to the 10x10 board as it trains. The TRMP paper reports about
  63% single pass at 16x16.
- **The round-5 "16x16 collapse" was undertraining**, not a bug.
- Untried and likely to matter for size transfer: training on mixed board
  sizes, choosing the checkpoint by larger-board accuracy, and settling length
  that grows with N during training. Local learning on this model is still
  untested.

## Round 7: fixing N-Queens size transfer (2026-12-06)

Two changes to the round-6 model, one seed each. Fresh test puzzles;
`queens_ebm_eval.py`; files in `results/round7/`.

| model (single pass at 192 steps / best of 16 by energy / best of 16 with verifier, %) | 10x10 | 12x12 | 14x14 | 16x16 |
|---|---|---|---|---|
| sum pooling, trained on 10x10, 90 min (round 6) | 72 / 97 / 98 | 28 / 61 / 95 | 13 / 16 / 71 | 4 / 6 / 30 |
| sum pooling, trained on 8-10, 90 min, checkpoint picked on 12x12 | 61 / 62 / 96 | 43 / 47 / 97 | 10 / 20 / 61 | 2 / 3 / 21 |
| **top-2 pooling**, trained on 8-10, best checkpoint (about 10 min in) | 36 / 51 / 94 | 24 / 24 / 99 | 31 / 22 / 96 | 27 / 25 / 92 |

- **Mixed-size training alone barely helps.** Training on 8x8, 9x9 and 10x10
  and picking the checkpoint by held-out 12x12 accuracy lifts 12x12 from 28%
  to 43% single pass, but 14x14 and 16x16 stay near 10% and 2%.
- **The real problem was the line factor.** It fed the *sum* of its cells'
  features into the energy network, and that sum grows with the length of the
  line, so a 16-cell row drives the network outside anything it saw on 8-10
  cell rows. Replacing the sum with the largest and second-largest value per
  feature (`pool="top2"`, enough to tell "none", "one" and "more than one")
  makes the factor's input range independent of N.
- **With top-2 pooling accuracy is flat across board size:** 36 / 24 / 31 / 27%
  single pass on 10 / 12 / 14 / 16, and 92-99% best-of-16 with a verifier at
  every size including 16x16 (it was 30% there). 16x16 single pass went from
  2-4% to 27%. The TRMP paper reports about 63% single pass at 16x16, and
  near-perfect with a verifier.
- **Training the top-2 model is unstable.** Held-out 12x12 accuracy peaked at
  21% after about 10 minutes and then fell to 1-12% for the next 50; the run
  was stopped at 60 minutes and the numbers above are that early checkpoint
  (`queens_ebm_top2_train.log`). Checkpoint selection used 100 12x12 boards.
  So single-pass accuracy is limited by optimisation, not yet by the design.
- The energy-picked best-of-16 is much weaker than the verifier-picked one for
  this checkpoint (25% vs 92% at 16x16): the energy is not yet a reliable
  self-check for this model, unlike round 6 on 10x10.
- Still backprop through descent; local learning untested here.

## Round 8: stabilising the size-independent N-Queens model (2026-12-06)

Same top-2 model and mixed 8-10 training as round 7, with the learning rate cut
from 1e-3 to 3e-4, 60 CPU minutes, one seed per setting (`results/round8/`).

| board | single, 96 steps | single, 192 | single, 384 | single, 768 | best of 16 by energy (96) | best of 16 with verifier (96) |
|---|---|---|---|---|---|---|
| 10x10 | 40 | 47 | 50 | 50 | 59 | 97 |
| 12x12 | 21 | 30 |  |  | 25 | 97 |
| 14x14 | 30 | 39 |  |  | 27 | 99 |
| 16x16 | 22 | 35 | 40 | 43 | 27 | 97 |

- **The collapse is gone.** Held-out 12x12 accuracy rose to about 21% and stayed
  there for the full hour instead of falling to 1-2% (`top2_lr3e-4_train.log`).
  Freezing the settling step size as well made training less steady, not more.
- **16x16, never trained on, is now 35% single pass at 192 settling steps and 43%
  at 768**, and 97% for best-of-16 with a verifier. Round 6 had 4% and 30%. The
  TRMP paper reports about 63% single pass at 16x16.
- **Accuracy is still flat across board size** (10x10 is not better than 16x16),
  and still rises with settling length far beyond the 24 steps used in training.
- **It plateaued.** An hour at the lower learning rate ends where ten minutes at
  the higher one peaked, so stability was not what limits single-pass accuracy.
  Candidates not yet tried: unrolling more settling steps during training,
  restarts or noise schedules inside one pass, a larger model.
- The lowest-energy sample is still a poor pick for this model (27% vs 97% with
  a verifier at 16x16), so its energy is not a usable self-check yet.

## Round 9: Sudoku-hard against a published baseline (2026-12-06)

First run on a public benchmark with published numbers. Data: the Palm et al.
2018 "sudoku-hard" split (180k train / 18k valid / 18k test, 17 to 34 givens),
which is the split Circular Predictive Coding (arXiv 2611.27610) reports on.
Metric: all 81 cells right.

Model (`egm/sudoku_ebm.py`): the same learned-factor-energy family as the
N-Queens model. 81 cell states of width 32, three factor TYPES (row, column,
box) with one Deep Sets energy network each, shared by the nine factors of
that type, 81,838 parameters. Inference is descent on the energy from a random
start. Training is backprop through 8 unrolled segments of 4 descent steps
with a cross-entropy loss after each (not local learning), with Sudoku
symmetry augmentation. One seed, 150 minutes on 4 CPU cores, 7,250 updates of
batch 64 (about 2.6 passes over the training set). Checkpoint picked on 300
validation puzzles.

| Test set (whole-puzzle exact)                              | Score |
|---|---|
| EGM energy model, single pass, 64 settling steps, all 18,000   | 76.6% |
| EGM energy model, single pass, 256 settling steps, all 18,000  | 82.8% |
| EGM, 16 restarts, lowest energy wins, 256 steps, 1,800 subset  | 92.4% |
| EGM, 16 restarts, rule checker picks, 256 steps, 1,800 subset  | 94.4% |
| Circular PC (published), single view                           | 85.7% |
| Circular PC (published), 1024 views                            | 99.3% |

The 1,800 subset is the first 100 test puzzles for each givens count; single
pass on that subset is 83.1%, so it is representative. The rule checker needs
no answer key: it counts broken row/column/box/clue constraints.

By number of givens (single pass 64 steps / single pass 256 steps / 16 restarts
by energy / 16 restarts by rule checker):

| Givens | 64 steps | 256 steps | energy pick | checker pick |
|---|---|---|---|---|
| 17 | 6% | 30% | 62% | 65% |
| 18 | 18% | 39% | 73% | 77% |
| 19 | 30% | 51% | 81% | 85% |
| 20 | 50% | 64% | 84% | 88% |
| 22 | 73% | 81% | 91% | 95% |
| 24 | 85% | 89% | 98% | 99% |
| 26 | 92% | 94% | 99% | 100% |
| 30 | 99% | 99% | 99% | 100% |
| 34 | 100% | 100% | 100% | 100% |

What this shows, and what it does not:

- The factor-energy model that struggled on N-Queens works well here with no
  changes beyond the three factor types: 3 points under the published single
  view number after 2.5 CPU hours, and still improving slowly when the run
  stopped (validation 75% at 90 minutes, 77% at 125 minutes).
- Unlike on N-Queens, the learned energy is a usable judge: picking the
  lowest-energy restart recovers most of what the rule checker recovers
  (92.4% vs 94.4%).
- More settling helps the hard puzzles a lot (17 givens: 6% at 64 steps, 30%
  at 256), although training only ever unrolled 32 steps.
- It is **not** a win over Circular PC. Their single view is higher, their
  model learns with EP (local learning) while this one uses backprop, and
  16 restarts is not the same protocol as their 1024 views. The fair summary
  is "same league on a laptop budget, trained the non-local way".
- One seed. The 17 to 20 givens puzzles carry almost all of the remaining
  error.

Reproduce:

    python sudoku_ebm_bench.py --data <sudoku-hard-palm> --minutes 150 --val-every 250 --n-val 300 --ckpt best.pt
    python sudoku_ebm_eval.py best.pt --data <sudoku-hard-palm> --budgets 64,256
    python sudoku_ebm_eval.py best.pt --data <sudoku-hard-palm> --budgets 256 --samples 16 --per-givens 100

Raw output is in `results/round9/` (checkpoint `sudoku_best.pt` included).

## Round 10: local learning on the tree (PC-ALM), a negative result (2026-12-06)

Round 3's tree EGM was trained with autograd. This round ports the round 2
local rule (PC-ALM, arXiv 2605.31022) to it: `egm/tree_alm.py`. Free nodes are
every state node and every nested struct's summary node; each FIELD / NEST /
END factor gets a multiplier; a settling step is one dual step per factor and
one gradient step per node, all in parallel; a factor's weight update uses
only quantities on its own ports. No gradient passes through a node from one
factor to another.

The rule is correct: at the free equilibrium all residuals are zero, and the
update converges to the backprop gradient with more settling (cosine 0.99 at
30 steps and 0.9998 at 300 on a fresh model; `tests/test_tree_alm.py`).

Same benchmark as round 3 (`nested_bench.py --m 32 --steps 6000`, whole-struct
exact, 3 seeds, mean [min-max]):

| Tree EGM trained with | 16-48B depth<=1 (train dist) | 64-128B depth<=1 | 64-128B depth=2 (unseen) | train time |
|---|---|---|---|---|
| backprop (round 3) | 98.8 [98.4-99.1] | 92.2 [89.6-95.2] | 85.0 [78.1-90.3] | 4 min |
| PC-ALM, 30 settling steps | 96.5 [95.0-98.5] | 75.2 [63.8-88.4] | 46.2 [38.9-55.9] | 74 min |
| PC-ALM, 10 settling steps (1 seed) | 84.5 | 41.5 | 25.8 | 28 min |
| backprop, cap on output maps too | 98.1 [97.6-98.5] | 84.9 [83.6-87.3] | 73.6 [71.9-75.3] | 5 min |
| PC-ALM 30 steps, cap on output maps too, summary-node step x0.1, momentum 0.5 | 90.1 [87.3-94.3] | 57.6 [49.6-69.7] | 42.3 [39.3-44.7] | 74 min |
| BiGRU, backprop (round 3, for reference) | 99.1 | 91.4 | 42.3 | 3 min |

- **Local learning learns the training distribution (96.5%) but loses the
  generalisation that made the tree model interesting**: unseen nesting depth
  drops from 85% to 46%, level with the BiGRU, and it costs about 17x the
  wall clock.
- **Why.** As on the chain, settling gets harder as training goes on. On a
  model trained for 1,500 steps, 30 settling steps give an update only 0.6 to
  0.8 aligned with the true gradient, and more steps can make it worse: the
  nested-struct summary nodes go unstable at the step size that suits the
  state nodes (the mixture over soft field types is much stiffer in the
  summary than the chain bound assumes).
- **The fix that looked right in the gradient check did not help end to end.**
  Capping the output maps and giving summary nodes a 10x smaller step kept the
  update 0.9 to 0.95 aligned with backprop on a trained model, but the trained
  result is worse (90 / 58 / 42). The extra cap alone costs backprop about 11
  points on unseen depth, so part of the loss is capacity, and the gradient
  check was made on a backprop-trained model, not along the PC-ALM trajectory.
  Treat that check as a poor predictor.
- On the chain (round 2) PC-ALM plus a cap got within 4 points of backprop.
  The tree is where that stops being true with this recipe. Not tried: more
  settling steps late in training, node updates in dependency order (which is
  the sweep, i.e. backprop), per-node preconditioning, more seeds of each fix.

Reproduce:

    python nested_bench.py --m 32 --steps 6000 --only "Tree EGM (PC-ALM)" --alm-steps 30
    python nested_bench.py --m 32 --steps 6000 --only "Tree EGM (PC-ALM)" --alm-steps 30 --alm-mom 0.5 --alm-eta-u 0.1 --cap-outputs
    python nested_bench.py --m 32 --steps 6000 --only "Tree EGM (sweep)" --cap-outputs

Raw output is in `results/round10/`.

## Round 11: trying to get past 85.7% on Sudoku-hard (2026-12-06, stopped early)

Follow-ups on the round 9 model (82.8% single pass, 94.4% with 16 restarts and
the rule checker). Nothing here beat round 9; the session ended before the
second seed finished. All numbers are on validation or test subsets as stated.

| Experiment | Result |
|---|---|
| Longer settling at test time, round 9 model, 1,800 test subset | 83.1% at 256 steps, 83.4% at 512: saturated |
| Second seed from scratch (2 threads, cut off at 3 of 5 hours, lr still high) | 74% validation, on the same curve as seed 0; not test-scored |
| Continue seed 0 with a 48-step unroll, lr 3e-4 | fell from 77% to 72% validation, stopped |
| Same, lr 1e-4 | 74%, stopped |
| Plain fine-tune of seed 0, lr 5e-5 (control) | 76 to 77% single, 84% lowest-energy of 8, 85% checker pick of 8 |
| Verifier-shaped contrastive step, same step size as the supervised step | 72% single, 79% energy pick: hurts |
| Verifier-shaped contrastive step at 0.1x step size | 75% single, 83% energy pick: no gain over control |
| Large batch (192) fine-tune, cut off after 15 minutes | 77%, no change yet |
| Curiosity on restarts, 1,200 test puzzles with 17 to 22 givens, 8 restarts | plain 76.7%, eta 0.005 77.5%, eta 0.02 77.4%: inside noise |
| Curiosity on restarts, strong (eta 0.5 to 8), 200 hardest | 44 to 50% vs 68% plain: hurts badly |

- **Verifier-shaped contrastive energy** (`contrastive_step` in
  `egm/sudoku_ebm.py`): settle each puzzle 4 times with noise, count broken
  constraints with the rule checker, and rank the energies of the answers
  accordingly (softplus of the energy difference). It uses only the checker,
  no answer key. In 30 to 50 minute fine-tunes it did not improve single pass
  or lowest-energy pick. Only short fine-tunes on a converged model were
  tried, not training with it from scratch.
- **Curiosity on restarts** (`solve_restarts`): restarts stop per puzzle as
  soon as the checker passes (mean 3.1 of 8 restarts used on hard puzzles),
  and later restarts are pushed away from digits of rejected answers. A
  rejected answer is about 95% right, so a strong push moves the model away
  from mostly correct digits; a weak push is harmless and not measurably
  useful.
- **What moved the number in round 9 was the learning-rate decay** (62% to
  77% validation as lr fell). Restarting at a higher rate loses that, so
  resuming must use a low rate. The open question is whether the plateau is
  gradient noise (test: large batch, was cut off) or capacity (test: wider
  model, not run).

Papers Andreas listed on 2026-12-06, checked: Equilibrium Propagation (arXiv
1602.05179), Holomorphic EP (2209.00530, Laborieux and Zenke, MIT-licensed JAX
code), Sequence Learning Using EP (2209.09626, Bal and Sengupta), Deep
Equilibrium Models (1909.01377), TorchDEQ (2310.18605) are all real.
Holomorphic EP removes the bias of finite nudges; the tree failure in round 10
was settling stability under PC-ALM, which has no nudge, so it is not an
obvious fix for that. Implicit differentiation at the fixed point (DEQ) is the
more relevant idea for the Sudoku energy, as a replacement for unrolled
backprop; not tried.

Raw output is in `results/round11/`.

## What this does and does not show

- **The graph structure matters, the learning rule does not help (yet).** The
  cleanest comparison is row 1 against row 3: same graph, same parameters, same
  data. Backprop: 94% at 64-128 bytes. EP: 66%. EP is a correct but truncated
  and noisier gradient here; as weights grow during training the stable
  settling step shrinks, so 30 steps reach less far along the chain.
  Settling 4x longer (120 steps, seed 0, `results/ep_steps120.json`) lifts
  64-128 byte accuracy from 66% to 73% at 3.3x the compute: truncation is
  part of the gap, not all of it.
- **A GRU is the honest baseline, not the transformer.** Transformers are known
  to be poor at length generalisation on counting-style tasks; beating them
  says little. The GRU has the same recurrent inductive bias with a quarter of
  the parameters and beats the EP-trained EGM at 64-128 bytes (79% vs 66%,
  with wide seed spread: 70-91%).
- **Nobody solves the size test.** Even the best row misses 6% of large
  structs. Tail padding is the weakest single output (86-92% for the EP
  model at 64-128 bytes); it depends on state carried across the whole struct.
- **"No forgetting" is modularity, not magic.** It follows from giving the new
  rule its own factor types. That is the same mechanism as hard-routed LoRA
  adapters, and it needs the rule to be identified at inference time (here
  the repr is given). The cost showed up too: the routed EGM needed ~300 steps
  to learn `packed(2)` where the GRU needed ~10, because every new factor has
  to be relearned rather than sharing one small change.
- **The MLP baseline is undertrained** (66% in distribution after 3000 steps);
  it would lose the size test regardless because its slots past the training
  length never receive data.
- **This is a chain.** Flat struct layout gives a factor graph with no loops and
  no branching, the case where a factor graph has the least to offer over a
  sequence model. Nothing here tests settling on loopy graphs or clamping
  outputs to infer inputs.

## Papers Gemini cited: what checks out

All fetched and read on 2026-12-05.

- **Tiny Recursive Message Passing** (arXiv 2610.18649, Salvatori et al.). Real.
  Typed vertices with shared per-type modules on factor graphs, trained on
  small instances and run on larger ones (N-Queens, SAT). It is trained with
  **truncated backprop and deep supervision, not Equilibrium Propagation**.
  "TRMP" is "Tiny Recursive", not "typed relational".
- **Energy-Based Reasoners** (arXiv 2611.08977, Chen et al.). Real. Energy
  descent at inference, but training is **backprop through unrolled descent
  with second-order gradients**, not EP.
- **Circular Predictive Coding Unlocks Effective Depth** (arXiv 2611.27610,
  Salvatori and Forasassi). Real, and the only one that actually trains with
  centered EP on a predictive-coding energy, which is the recipe used here.
- **"CRAM"**: could not find a paper by that name. Treat as unverified.

So "factor graphs + energy settling + EP" as one system is this project's own
synthesis; no cited paper demonstrates that combination, and the two papers
with the headline reasoning results both use backprop.

## Suggested next steps

1. Make the graph non-trivial: nested structs (trees), unions, and a two-way
   task (clamp offsets, infer a missing field type). That is where energy
   settling could beat a forward pass, and where a GRU has no natural answer.
2. Close or explain the EP gap on the chain first (better settling: sweeps in
   port order, or more steps). If EP cannot match backprop on a chain, it will
   not on a harder graph.
3. Only if 1 and 2 succeed, package the solver as a craft with
   `kind="egm_solver"` under the Soma contract.
