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

## Verification on 2026-12-14

* macOS arm64 with MLX 0.32.5 on Metal passed 60 Rust core tests, 6 cross-language parity tests, 21 recovery and coding-eval tests, and 162 portable tests.
* Linux arm64 in Colima passed the same 162 portable tests and all 6 parity tests including Ed25519 signatures and promotion. The runner used a cross-built static executable from this checkout. Set `SOMA_CORE_CLI=target/aarch64-unknown-linux-musl/debug/examples/soma-core-cli` and run `python -m pytest -q packages/soma-harness/tests/test_parity.py` with your matching binary. Hosted Colab was not run.
* An initial broad harness run passed 480 tests and failed two. The Python index fixture truncated the package at 50 files and now indexes the complete package. A server latency check exceeded its budget under concurrent builds. Both passed on a focused rerun without relaxing latency thresholds. The full post-edit harness rerun passed all 496 tests. The separate parity suite remained green.
* The three producer records took 27,010 bytes. The checked-in chat dataset takes 13,617 bytes, a 49.59% reduction in serialized bytes. Both systems produced `blake3:b0486800ebae3a3b67b593282eac9d73ec21ca696d4d88a17020fdbfd94681dd`. Every assistant answer matches the producer's second operation exactly, covering duplicate-face removal, winding reversal and UV2 packing. This small fixture measures storage only. No claim of training speed or model improvement follows.
