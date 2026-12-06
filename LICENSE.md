# Licensing

This repository holds several parts under different licences. Each part carries its own `LICENSE`
file; where a folder has its own `LICENSE`, that file governs everything below it.

| Part | Licence | Why |
|---|---|---|
| `CONTRACT.md` and `packages/soma-contract` (the `.craft`, epoch, receipt and eval report formats, schemas and reference library) | Apache-2.0 | The format should be adoptable by anyone, including other tools and companies, with a patent grant. |
| `crates/soma-core` (the same formats and bundle checks in Rust, for apps) and `crates/soma-hub` (the community craft hub) | Apache-2.0 | They implement the format; same reasoning. |
| `packages/mlx-recover` and `crates/fnords-rs` (Fnords) | Apache-2.0 | A tool that produces crafts should be usable everywhere. |
| `packages/soma-harness` (the Soma harness) | GPL-3.0-or-later | Improvements to the harness stay open. |
| `evals/` runner, verifiers and generators; `data/` harvesters | Apache-2.0 | See [`evals/LICENSING.md`](evals/LICENSING.md). |
| `evals/tasks/public/` task content harvested from SexOS | GPL-3.0-only (some tasks: GPL-2.0-or-later OR MIT) | The tasks contain SexOS source code and keep its licence. Each `task.toml` names its own. |
| `evals/tasks/public/` generated tasks (`struct-layout-*`, `frame-*`) | CC0-1.0 | Generator output, free to reuse. |
| `egm/` (Equilibrium Graph Machines research code) | GPL-3.0-or-later | What grows out of this work stays open and cannot be made anyone's property. |
| `tools/macq` (the Mac job queue) | Apache-2.0 | |
| `crates/third_party/mlx-sys` | MIT OR Apache-2.0 | Vendored from [oxiglade/mlx-rs](https://github.com/oxiglade/mlx-rs) with the patches listed in its `FNORDS-PATCHES.md`; `src/mlx-c` keeps its own `LICENSE`. |

Files at the top level and under `docs/` and `macq/` (documentation, measured results, job scripts)
are Apache-2.0.

Using the Apache-2.0 parts from the GPL-3.0 harness is permitted: Apache-2.0 code can be combined
into a GPL-3.0 work. The reverse is not: code from the harness cannot be copied into the Apache-2.0
parts. The eval runner never links task code; it runs `cargo` on a task's files as a separate
program, so the GPL tasks are data beside it.

Crafts, handbooks and model weights are not covered by these licences. Each craft declares its own
licence in `craft.toml`, and base models keep the licence of their publisher.

The related repositories [Zebra](https://github.com/xirtus/Zebra) (the inference engine) and
[Vegavis](https://github.com/xirtus/Vegavis) (the app) are GPL-3.0-only.
