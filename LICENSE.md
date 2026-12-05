# Licensing

This repository holds several parts under different licences. Each part carries its own `LICENSE`
file and SPDX headers; where a folder has its own `LICENSE`, that file governs.

| Part | Licence | Why |
|---|---|---|
| `CONTRACT.md` and `packages/soma-contract` (the `.craft`, epoch, receipt and eval report formats, schemas and reference library) | Apache-2.0 | The format should be adoptable by anyone, including other tools and companies, with a patent grant. |
| `packages/mlx-recover` (Fnords) | Apache-2.0 | Same reasoning: a tool that produces crafts should be usable everywhere. |
| `packages/soma-harness` (the Soma harness) | GPL-3.0-or-later | Improvements to the harness stay open. |
| `evals/` task content | GPL-3.0 | Eval tasks stay open. |

Using the Apache-2.0 contract library from the GPL-3.0 harness is permitted: Apache-2.0 code can be
combined into a GPL-3.0 work. The reverse is not: code from the harness cannot be copied into the
Apache-2.0 parts.

Crafts, handbooks and model weights are not covered by these licences. Each craft declares its own
licence in `craft.toml`, and base models keep the licence of their publisher.
