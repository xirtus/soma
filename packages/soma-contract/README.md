# soma-contract

Schemas and reference code for [`CONTRACT.md`](../../CONTRACT.md) v0.1.

```
pip install -e "packages/soma-contract[dev]"
pytest packages/soma-contract
```

```python
import soma_contract as sc

doc = sc.load("name.craft/craft.toml", "craft")     # parse + validate
sc.content_hash(doc)                                # craft hash
sc.tree_hash("models/base-mlx-4bit")                # value for [base].hash
sc.build_craft_files("name.craft")                  # the [[files]] array
sc.verify_craft_dir("name.craft", base_hash=...)    # full integrity check
sc.build_receipt(...)                               # baseline + candidate reports -> receipt
```

`schemas/*.schema.json` are the contract. `tools/gen_schemas.py` regenerates them and
`examples/make_example.py` regenerates `examples/demo.soma`.

## v0.2

`soma_contract.check(doc)` validates v0.1 and v0.2 documents: v0.2 against the schemas in
`soma_contract/schemas/v0.2/` and the v0.2 rules (`soma_contract/rules.py`, ids listed in CONTRACT.md).
A future draft version would need `allow_draft=True` (or `--draft` on the command line).

- `tools/gen_schemas.py` writes both versions' schemas; the v0.1 files must come out byte-identical.
- `tools/gen_vectors.py` writes `vectors/` (valid and invalid documents with the answer every reader must
  give) and `examples/struct-layout.craft` (an organ craft). `crates/soma-core/tests/contract.rs` runs
  the same vectors in Rust.
