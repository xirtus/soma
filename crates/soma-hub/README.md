# soma-hub: community craft hub v0

The hub that CONTRACT.md's "Community sharing" section specifies, built to run on one machine
with no hosted service. Anyone can run one: a kid's 16 GB laptop, a club's box, a datacenter.
Crafts are pull requests for weights; this is the CI and the merge button.

```
author                         hub (a folder)                        node (a .soma bundle)
------                         --------------                        ---------------------
keygen, sign-craft  ──submit──▶ intake: signature, craft hash,
                                every file, data-only, base hosted
                               verify: serve base bare + with craft,
                                run each suite in a no-network
                                sandbox, reproduce the author's
                                claim, sign hub receipts
                               publish to canary ─▶ public/ ──pull──▶ checks keys, hashes, receipts,
                               promote: canary → beta → stable          revocations, base; stages it
                               revoke: signed list           ──sync──▶ flags live crafts now revoked
                                                                      `soma promote`: the local gate
                                                                       still decides (rule 6)
```

## Try it

```
cargo build --release -p soma-hub
soma-hub keygen ~/.soma/author.key
soma-hub sign-craft my.craft --key ~/.soma/author.key
soma-hub init ~/hub --id my-hub                 # prints the hub's public key
$EDITOR ~/hub/hub.toml                          # base path + hash, serve command, suites
soma-hub submit ~/hub my.craft --verify
soma-hub serve ~/hub                            # read-only, http://127.0.0.1:7878/v0/
soma-hub list http://127.0.0.1:7878 --q rust --trust ed25519:<hub key>
soma-hub pull http://127.0.0.1:7878 my-craft --trust ed25519:<hub key> --channel canary --bundle me.soma
soma promote -C me.soma me.soma/staging/pulled/my-craft@0.1.0.craft --verifier '...' --candidate ...
```

The template `hub.toml` serves with Zebra (`zebra serve {base_path} --port {port} {crafts}`, with
`--craft {craft_hash}={craft_dir} --mount {craft_hash}` per craft, so the craft is on for every request) and measures with `evals/soma-eval run --smoke`
from this repo. Any OpenAI-compatible server and any runner that honours the verifier command
contract work.

## What it checks

**Intake** (`submit`): `craft.toml` is `soma.craft/0.1` or `soma.craft/0.2` (a 0.2 craft must pass the
frozen contract's schema and rules, so a LoRA aimed at `lm_head` or embeddings is refused) and signed by the author (pinned author keys
optional); the craft hash; every declared file's size and hash and no undeclared file; no
pickle-capable or executable format; a base the hub hosts; not revoked. The craft is copied into
`private/` and the copy is checked again.

**Base** (`verify`): the hub hashes the base folder before it measures. `[[bases]] path` is what the
serve command loads; when that is a converted copy (Zebra serves a `zebra import` of an MLX folder),
`source` names the folder the hash is of. A mismatch stops the run. Receipts record how the base was
known in `ext.hub.base_check`: `tree-hash`, or `declared` for a single file with no `source`.

**Measurement** (`verify`): for each `[[suites]]` entry the base is served bare (baseline, cached per
base and suite and re-run when the suite hash changes) and with the craft mounted (candidate). The
model server and the verifier run together in one sandbox job:

- Linux: own user and network namespace (`unshare -rn`), loopback brought up, nothing else reachable.
  The end-to-end test checks the eval cannot reach a listener on the host's loopback.
- macOS: `sandbox-exec` with a profile that denies all network except localhost. **Compiles, not yet
  run on a Mac.**
- `none` only with `allow_unsandboxed = true`; receipts then record `sandbox.kind = "none"`, `network = true`.
- A verifier may confine the code it runs once more, as the eval suite does (no network, writes only in
  its build folder). What it reported is kept as `ext.hub.verifier_sandbox` in the reports and the receipt.

Suite roles: `public` (the author's own claims for this suite must reproduce within
`max(k·SE, 1/n)` of the hub's measurement, k = 2, the CONTRACT v0.2 B5 working rule), `hidden`
(published reports lose their task rows; `{rotation}` is passed to the verifier) and `regression`
(other domains; `min_delta` defaults to −0.02). Every gate is the v0.1 rule.

Each suite gets a `soma.receipt/0.2` with `attestation.level = "hub"`, the sandbox, report hashes,
the reproduction check in `attestation.hub` (CONTRACT.md v0.2 E), signed with the hub key using the contract's Ed25519 scheme,
written to the craft's `receipts/hub-<suite>.json`. All gates pass and every claim reproduces:
status `verified`, channel `canary`, copied to `public/`. Otherwise `rejected` with reasons, not
published. A verifier crash or a server that never comes up decides nothing.

**Channels**: `promote` moves one step after `canary_hours` / `beta_hours`. **Revocation**: a signed
`public/revoked.json`; `pull` refuses revoked crafts and `sync` lists live crafts of a bundle that
have been revoked.

**Client** (`pull`): the hub key must be pinned with `--trust` (a valid signature from an unpinned key
proves nothing); `index.json` and `revoked.json` must be signed by it; the craft's files must hash to
the requested craft hash; with `--bundle` the craft must be built for the bundle's live base; every
hub receipt must be signed by a pinned key, be about this craft on this base, and pass on its own
numbers. Then it lands in `staging/pulled/`, never live.

## Layout

`public/` is static and self-verifying, so it can be mirrored by any file host (or later Hugging
Face, IPFS, X9) without trusting the host. `private/` holds the key, full reports (hidden suites
included), baselines and submissions, and is never served.

## Not yet

- Remote submission (submit is local; a node sends a craft folder by any means). HTTPS client.
- Hub writes are not locked: run one `submit`/`verify` at a time.
- Hidden task storage and rotation scheduling live in the eval suite (`SOMA_EVALS_HIDDEN_DIR`).
- A 0.2 craft's `[[compatible]]` bases: the hub measures on `base.hash` only, so a craft is not yet
  verified on the other members of its family (v0.2 A1 needs a receipt per base).
- Paired per-task test (v0.2 B6), sharded runs across machines (B8), merging crafts into new bases
  (v0.2 A2); the receipts this hub issues are what those steps consume.
- Running real Zebra + the real eval suite through it: the test uses a stand-in server and suite.

## Prior art checked

szl-holdings/szl-khipu-scholar (Apache-2.0) publishes signed receipts for LoRA training runs (DSSE,
via its `szl-mesh` library). Its README is candid that keys are fresh per boot and not pinned, so a
valid signature only shows which key signed. That is why `pull` refuses to run without `--trust`.
This hub keeps the contract's own signature format rather than DSSE envelopes; wrapping receipts
in DSSE for transport later is possible without changing them.
