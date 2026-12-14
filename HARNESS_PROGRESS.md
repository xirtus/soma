# Polyamour repair distillation

## Reproduce the gates

Use Python 3.11+ in a fresh environment at the Soma checkout root.

```sh
python -m pip install -e 'packages/soma-contract[dev]' -e 'packages/soma-harness[dev]'
PYTHON=python bash tools/modeling-gate.sh portable
```

For Colab, run the install with `%pip` and the second line with `!PYTHON=python bash tools/modeling-gate.sh portable`. This runs contract, adversarial eval, command verifier, promotion, indexing, trajectory and parity-vector tests. It needs neither model weights nor Cargo. The same command runs on Linux CI.

On Apple silicon install the additional backend and run with Cargo available.

```sh
python -m pip install -e 'packages/mlx-recover[mlx,dev]'
PYTHON=python bash tools/modeling-gate.sh metal
```

This checks Metal availability and runs Rust/Python parity, tiny-model recovery, an oracle-backed coding eval with hidden Cargo tests, and the portable suite. The oracle exercises acceptance and rejection paths. These numbers measure harness correctness, not coding ability. Both gate modes run offline after installation and Cargo dependency fetch.

## Ingest

```sh
soma ingest-polyamour ../polyamour/traces/failed-to-fixed.jsonl --out /tmp/repairs.jsonl
```

Only use exports from a trusted `polymour-mcp repairs` run. Each input line consists of a compact UTF-8 object ending in `,"blake3_receipt":"blake3:<64 lowercase hex>"}`. The digest covers the bytes before that comma plus the closing brace. Reformatting numbers changes it. The importer checks integrity and the reported failure → success transition. It cannot authenticate the producer or re-execute geometry checks.

The prompt contains the original mesh, goal, applied operation and failure diagnostic. The only assistant target is the corrective operation. The original file retains the diff, final mesh and passing diagnostics. Chat rows retain their source receipts as metadata. Identical prompt/answer pairs collapse before validation splitting. The CLI prints row counts, approximate tokens and a BLAKE3 dataset digest. An invalid input line aborts the whole import before atomic replacement. Use the result with `soma tune` and hold out entire mesh families before reporting generalization.

## Training efficiency experiments

* Compare full diagnostic prompts with structured defect-only prompts containing affected element IDs, operation and failed predicates. Measure training tokens per successful held-out repair, replay every prediction and require unchanged geometry and UV pass rates.
* Group siblings by initial mesh, cache each frozen mesh encoding once and train correction-only targets. Compare wall time, peak memory and exact tool arguments against independent forwards at equal seed and batch size. Invalidate caches on encoder or adapter updates.
* Mine one hard negative per unique failure signature. Compare deduplicated sampling against uniform replay with equal optimizer steps. Reject changes that regress the existing coding eval or any previously passing defect family.
