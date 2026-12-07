# soma

A local, 4-tier living AI organism and self-improving agent harness for Apple Silicon, built so that
improvements are small verified weight deltas (`.craft`) and relational energy organs (`kind = "organ"`)
that can be shared and merged like pull requests.

## Start here

- [`ROADMAP.md`](ROADMAP.md): the unified 4-tier living AI architecture & master roadmap (Relativity-First EGM, Tier 1 World-Model Critic, Tier 3 Live Plasticity, Curiosity-Driven `soma sleep`, Fnord's Model Refinery, and Federated Craft Guilds).
- [`CONTRACT.md`](CONTRACT.md): the frozen v0.1 & v0.2 shared file formats (manifest, epoch, craft, organ, base lineage, eval report, receipt).

## Components

- `packages/soma-contract`: JSON schemas plus a Python library and CLI to validate, hash, and sign bundles and crafts.
- `packages/soma-harness`: the 4-tier Soma harness:
  - **Epochs & Gate:** immutable `epochs/epoch_NNNN.toml`, atomic `manifest.toml` flips, 1 ms rollback.
  - **Tier 1 World-Model Critic** (`soma/critic.py`): `<1 ms` latent outcome predictor, best-of-N reranking (`soma ask --best-of N`), and overnight calibration (`soma critic calibrate`).
  - **Tier 2 Crafts, Organs & Handbooks** (`soma/crafts.py`, `soma/handbook.py`): `router_trigger.vec` cosine + keyword/domain routing, `soma organs list`, exact non-parametric `.handbook` lookup.
  - **Tier 3 Live Plasticity** (`soma/plasticity.py`): Titans-style surprise-gated `FastWeightScratchpad`, post-KV `RelationalGraph` with tension propagation, and `surprise_replay.jsonl` (`soma plasticity status|graph|replay|reset`).
  - **Curiosity-Driven `soma sleep`** (`soma/sleep.py`): mines verified wins/failures + surprise replay, prioritizes highest-surprise blind spots, calibrates the critic, trains gated `.craft` deltas, and flips atomically.
  - **Live 4-Tier Demo:** `soma demo` runs the full wake → surprise → plasticity → sleep calibration → best-of-N → `.handbook`-clamped EGM organ loop.
- `egm/`: **Relativity-First Equilibrium Graph Machines**:
  - Typed factor-graph solvers, `.handbook` infinite-energy boundary clamping (`egm/handbook_clamp.py`), contrastive energy calibration & verified `soma.craft/0.2` (`kind = "organ"`) GGUF export (`egm/organ.py`), and **Meta-EGM + Counterfactual Dreaming** (`egm/meta_egm.py`).
- `packages/mlx-recover` & `crates/fnords-rs`: **Fnord's Model Agency** — MLX mixed-precision quantization, REAP MoE pruning, DWQ, unfused Recover-LoRA, Distillery, and the live **Model Refinery Web Studio** (`fnords ui`).
- `crates/soma-core` & `crates/soma-hub`: `no_std` Rust bundle/contract runtime and local community craft hub (`canary → beta → stable`).
- `evals/` & `data/`: deterministic compiler-verified Rust/SexOS eval suite + **QEMU hardware verifier** (`verify.type = "qemu"`), sandboxing, and hidden-split rotation.

Licensing is split by part: the formats and Fnords are Apache-2.0, the harness and eval tasks are GPL-3.0. See [`LICENSE.md`](LICENSE.md).
