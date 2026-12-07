# soma

Open-weight models that improve in small, checked steps, on hardware people own — evolving into a local, 4-tier living AI organism for Apple Silicon.

A Soma is a small base model (the spine) plus crafts: small verified weight deltas (`.craft`) and relational energy organs (`kind = "organ"`) that each passed a gate before they were allowed in. Crafts are files with hashes and receipts, so they can be shared, re-verified by someone else, and merged like pull requests. Everything here starts from open weights and runs on a 16 GB Mac; nothing depends on a closed model.

- **Roadmap & 4-Tier Living Architecture:** [`ROADMAP.md`](ROADMAP.md) (Relativity-First Holographic EGM, Tier 1 World-Model Critic, Tier 3 Live Plasticity, SIM/Dream-RSI, ApexLM Reporting, `soma serve`, `fnords ui`, and Sovereign Swarms).
- **Contract:** [`CONTRACT.md`](CONTRACT.md) (v0.1/v0.2 frozen, v0.3 draft, plus `soma.contract/1.0` living-state schemas & `v1_golden.json` Python↔Rust parity vectors).

**Start here: [docs/QUICKSTART.md](docs/QUICKSTART.md)** takes a 16 GB Apple Silicon Mac from a
clone to a compressed model, a verified `.craft`, and a chat with it.

## What is in this repository

| Part | What it does | State |
|---|---|---|
| [Fnords](packages/mlx-recover/README.md) (`packages/mlx-recover`, `crates/fnords-rs`) | Shrinks an MLX model and wins back the quality: 4-bit quantization, DWQ, an unfused LoRA, gates, `.craft` output. Python and Rust give the same runs. | Measured on Qwen3-0.6B and 1.7B on a 16 GB MacBook (below). |
| [The contract](CONTRACT.md) (`packages/soma-contract`, `crates/soma-core`) | The file formats: bundle, epoch, craft, eval report, receipt. Hashing, signing, validation. | v0.2 frozen. Python and Rust are checked against the same test vectors. |
| [The harness](packages/soma-harness/README.md) (`packages/soma-harness`) | Owns a `.soma` bundle: epochs with atomic flip and rollback, the gate, craft routing, memory, and `soma sleep`, the nightly loop that turns a day's verified work into a gated craft. | First real nights run on Llama 3.2 3B (below). |
| [The eval suite](evals/README.md) (`evals/`, `data/`) | 48 Rust coding tasks judged by a compiler and hidden tests. No judge model. | In use as the gate. Models under about 3B score near zero on it. |
| [The hub](crates/soma-hub/README.md) (`crates/soma-hub`) | Runs on one machine: takes a signed craft, re-measures it in a no-network sandbox, signs a hub receipt, publishes; clients pull only what verifies. | Works end to end in tests with stand-in servers; not yet run with a real model. |
| [EGM](egm/README.md) (`egm/`) | Research: Equilibrium Graph Machines, small energy-based solvers that can be mounted beside a language model. | Research results in `egm/results`. |
| [macq](tools/macq/README.md) (`tools/macq`) | Runs heavy jobs one at a time on a small Mac and pushes their results to a branch. | In daily use. |

Related repositories: [Zebra](https://github.com/xirtus/Zebra), the pure-Rust inference engine
that serves the models and mounts crafts per request, and
[Vegavis](https://github.com/xirtus/Vegavis), the app.

## What has been measured

All on one 16 GB M5 MacBook. Raw outputs are under [`docs/macq/`](docs/macq).

**Compression (Fnords).** Perplexity relative to the float model on held-out text (1.000 is no
loss); full tables in the [Fnords README](packages/mlx-recover/README.md).

| Model | Variant | Size | Perplexity ratio |
|---|---|---|---|
| Qwen3-0.6B | plain 4-bit | 336 MB | 1.132 |
| Qwen3-0.6B | 4-bit + DWQ + LoRA | 361 MB | 1.031 |
| Qwen3-1.7B | plain 4-bit | 968 MB | 1.050 |
| Qwen3-1.7B | 4-bit + DWQ + LoRA | 1008 MB | 1.002 |

The 1.7B run took 39 minutes. Perplexity ratio is not task quality; that is what the eval gate is
for. Things that did not work are written up too: hand-placed mixed bits lost to plain 4-bit,
and calibrating on code alone transferred worse than repository text.

**The nightly loop (`soma sleep`).** Llama 3.2 3B 4-bit, 24 held-out generated tasks, single runs:
the bare model passed 0 of 24, after night one 10 of 24, after night two 14 of 24. Night one
learned from the task generator's reference solutions, not from the model's own work, and all of
the gain is on two generated task families. It shows the loop closing (mine, practise, train,
gate, flip), not a model that got generally better.

## Install

```sh
git clone https://github.com/xirtus/soma && cd soma
python3 -m venv .venv && source .venv/bin/activate          # Python 3.11 or newer
pip install -e packages/soma-contract -e "packages/mlx-recover[mlx,hf,soma]" -e packages/soma-harness
```

On Linux (CPU only, for tests) install `"mlx[cpu]" mlx-lm` first and leave out the `mlx` extra.
The Rust crates build with `cargo build --release` from the repository root; `fnords-rs` needs
`--features mlx` for the model math.

## Licences

Split by part, and every part has its `LICENSE` file: the formats, Fnords, the hub, the eval
runner and macq are Apache-2.0; the harness and EGM are GPL-3.0-or-later; eval tasks taken from
SexOS keep its GPL. See [`LICENSE.md`](LICENSE.md).
