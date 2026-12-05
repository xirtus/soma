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
