# soma

A local, self-improving agent harness for open-weight models on Apple Silicon, built so that
improvements are small verified weight deltas (`.craft`) that can be shared and merged like pull requests.

- [`CONTRACT.md`](CONTRACT.md): the shared file formats (manifest, epoch, craft, eval report, receipt). Start here.
- `packages/soma-contract`: schemas plus a small Python library and CLI to validate, hash and sign them.
- `packages/soma-harness`: the Soma harness (epochs with atomic flip and rollback, craft loader, memory, verifier gate, model router).
- `packages/mlx-recover`: Fnords, MLX model compression and recovery.
- `evals/`, `data/`: the eval suite and data harvesters.
- `egm/`: Equilibrium Graph Machines research.

Licensing is split by part: the formats and Fnords are Apache-2.0, the harness and eval tasks are GPL-3.0. See [`LICENSE.md`](LICENSE.md).
