# soma-core

Soma's runtime half in Rust: open a `.soma` bundle and verify it is exactly what its
documents say, as [CONTRACT.md](../../CONTRACT.md) v0.1 defines. `no_std` over `alloc`,
no dependencies, so an app can link it anywhere, Vegavis on SexOS included. The Python
packages stay the workshop (training, evals, the promotion gate); this crate is what a
running app needs.

```rust
let bundle = soma_core::bundle::open(&soma_core::host::Dir::new("my.soma"))?;
for craft in &bundle.crafts {
    // craft.hash, craft.dir, craft.weights, craft.keywords ... all verified
}
```

`open` checks: the manifest's epoch and its hash; the link to the parent epoch; every
craft (its hash, that it was built for the epoch's base, exactly its declared files with
their sizes and hashes, nothing undeclared, no format that can carry code, no symbolic
links); every handbook's tree hash; every receipt file the epoch lists (its hash, its
base and subject, and that a gate it says passed does pass on its own numbers).

Inside: BLAKE3 written from the specification, RFC 8785 canonical JSON, a JSON reader and
a TOML reader. They are tested against the reference BLAKE3 digests and against what the
Python `soma-contract` package produces, including the example bundle in
`packages/soma-contract/examples/demo.soma`.

It also covers what a running app does with a bundle:

- `epoch::history` lists every epoch (hash, parent, reason, crafts, scores, whether its
  link to its parent holds) and which one is live; `epoch::journal` reads the flips.
- Each `Craft` carries the receipts in its `receipts/` folder, each checked on its own
  (base, subject, and that a gate it says passed does pass); a bad one is reported, not fatal.
- `epoch::activate` and `epoch::rollback` move the live pointer: the target epoch is
  verified in full first, then manifest.toml is replaced atomically and a journal line is
  added, under the same `.lock` the Python harness takes. Epoch files are never changed.
- `route::route` is a dry run of craft routing with the reason for each pick; its picks
  carry the craft hash Zebra takes as `"crafts": [{"id": hash, "scale": 1.0}]`.
- `experience` appends to and reads `experience/YYYY-MM-DD.jsonl`, the same records the
  Python harness writes.

Parity with the Python harness is tested both ways: `tests/data/route_cases.json` holds
routing cases the Python router answered, and `packages/soma-harness/tests/test_parity.py`
has the harness read a bundle soma-core rolled back and soma-core read an experience log
the harness wrote (through `examples/soma-core-cli.rs`).

Not yet: Ed25519 signatures, full JSON Schema validation (only the fields read are
checked), promoting a new epoch through the receipt gate (stays in the Python harness),
handbook lookup, the verifier runner.

```
cargo test -p soma-core --features std
```

Licence: Apache-2.0, like the contract it reads.
