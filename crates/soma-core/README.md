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

Not yet: Ed25519 signatures, full JSON Schema validation (only the fields read are
checked), writing bundles (epoch flips stay in the Python harness), craft routing, the
experience log.

```
cargo test -p soma-core --features std
```

Licence: Apache-2.0, like the contract it reads.
