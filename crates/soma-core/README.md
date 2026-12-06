# soma-core

Soma's runtime half in Rust: open a `.soma` bundle and verify it is exactly what its
documents say, as [CONTRACT.md](../../CONTRACT.md) v0.1 defines. `no_std` over `alloc`,
no dependencies by default, so an app can link it anywhere, Vegavis on SexOS included. The Python
packages stay the reference and the workshop (training, evals); this crate is what a
running app needs, promotion through the receipt gate included.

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

- `sig` checks Ed25519 signatures on contract documents (`verify_doc`, with an optional
  list of trusted keys) and signs them (`sign_doc`). Checking handles public data only,
  so SHA-512 and the curve are written here from RFC 6234 and RFC 8032, like BLAKE3,
  and the dependency-free build can do it; a signed craft.toml is checked wherever a
  craft is verified. Signing handles the private key, so it uses the audited
  `ed25519-dalek` crate behind the `sign` feature, which `std` turns on. A build
  without `sign` links nothing and cannot sign.
- `gate` is the receipt gate: `evaluate_gate` (the v0.1 rule, with the same reasons the
  harness gives), `build_receipt`, `check_receipt_matches`, and `run_gate`, which takes
  any `Verifier` and always writes a `self` receipt.
- `verifier::CommandVerifier` (with `std`) runs the eval suite as an external command
  from a template such as `python -m evals.run --endpoint {endpoint} --out {out}`, split
  as a POSIX shell would but run without one, with a timeout.
- `handbook::Handbook` loads a handbook folder, looks values up by dotted key
  (`sysv.registers.rdi.width`) and searches keys, values and text.
- `promote` makes new epochs: `stage_craft`, `propose`, and `promote`, which writes the
  epoch file and flips manifest.toml only when every new craft has a passing receipt for
  its exact hash on the exact base; `try_promote` does stage, gate and flip in one call.
  Stores that promote implement four more `FsMut` methods (`create`, `rename`,
  `remove_dir`, `exists`); `host::Dir` does.

Parity with the Python packages is the gate for all of it. `tests/data/*.json` are
vectors the Python side wrote (`packages/soma-harness/tests/gen_parity_vectors.py`):
routing cases, signatures OpenSSL made and judged (edge encodings included), gate
decisions and receipt hashes, verifier templates as `shlex` splits them, handbook
lookups and search hits, and promotion scenarios replayed step by step down to the
files on disk. `tests/parity.rs` holds Rust to them and
`packages/soma-harness/tests/test_parity.py` holds Python to them, and also runs the
round trips through `examples/soma-core-cli.rs`: each side reads the bundle the other
promoted or rolled back, the experience log the other wrote, and the signature the
other made.

Known differences from the Python side: validation covers the fields this crate reads,
not the whole JSON Schema, so some malformed documents are refused with a different
message (or, for fields it never reads, not refused); handbook list indexes are ASCII
digits; verifier templates take `{endpoint}`, `{model}`, `{out}`, `{seed}`, `{{` and
`}}` and refuse other `str.format` forms such as `{seed:04d}`; receipts and reports are
written as JSON with the same content hash but not byte for byte the same text.

```
cargo test -p soma-core --features std
```

Licence: Apache-2.0, like the contract it reads.
