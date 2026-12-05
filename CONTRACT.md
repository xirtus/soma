<!-- SPDX-License-Identifier: Apache-2.0 -->
# Soma shared contract v0.1

This is the boundary every part of the project builds against: the Soma harness, Fnords
(`packages/mlx-recover`), the eval suite (`evals/`, `data/`) and EGM (`egm/`). If your output
validates against these schemas, the others can consume it.

Status: **frozen at 0.1**. Changes go through a PR that touches this file. Additive, optional
fields bump to 0.2. Anything a 0.1 reader would misread bumps to 1.0. Readers reject documents
whose `schema` version they do not speak.

The machine-readable source of truth is `packages/soma-contract/soma_contract/schemas/*.schema.json`
(JSON Schema 2020-12). TOML documents are validated after parsing, against the same schemas.
Worked examples are in `packages/soma-contract/examples/`.

```
pip install -e packages/soma-contract
soma-contract validate path/to/craft.toml path/to/receipt.json
soma-contract verify-craft path/to/name.craft     # hashes, undeclared files, unsafe formats
soma-contract hash path/to/base-model-dir         # tree hash for [base].hash
```

## The five documents

| Document | Schema id | Written by | Says |
|---|---|---|---|
| `manifest.toml` | `soma.manifest/0.1` | harness | Which epoch is live. The only mutable file in a bundle. |
| `epochs/epoch_NNNN.toml` | `soma.epoch/0.1` | harness | One immutable state: base model + crafts + handbooks + the receipts that justified it. |
| `<name>.craft/craft.toml` | `soma.craft/0.1` | Fnords, nightly loop, EGM, anyone | An unfused weight delta pinned to one exact base model. |
| eval report (`.json`) | `soma.eval_report/0.1` | eval suite | One suite run against one model endpoint. |
| `receipts/*.json` | `soma.receipt/0.1` | harness or hub | A gate decision: candidate vs baseline on one suite, by one verifier. |

## Bundle layout

```
<name>.soma/
├── manifest.toml                 # atomic pointer: active epoch + its hash
├── epochs/
│   ├── epoch_0000.toml           # append-only, never edited
│   ├── epoch_0001.toml
│   └── journal.jsonl             # every flip and rollback
├── crafts/
│   └── <name>@<version>.craft/   # versions sit side by side so old epochs stay loadable
│       ├── craft.toml
│       ├── adapters/…            # payload: safetensors + json only
│       └── receipts/*.json       # not part of the craft hash; any number, from any verifier
├── handbooks/<name>.handbook/    # exact reference data, never trained into weights
├── identity/                     # SOUL.md, MEMORY.md, policy.toml (human-editable)
├── skills/                       # procedural memory (harness-owned)
├── experience/                   # append-only interaction log (harness-owned)
└── staging/                      # candidates under test; never read by the live path
```

A craft travels as a directory named `<name>.craft`. Inside a bundle the epoch's `path` field says where each
craft lives; the harness stores them as `crafts/<name>@<version>.craft`.

Base model weights live outside the bundle and are referenced by hash, so many bundles share one copy.

## Hashing and signing

- **Hash strings** are `blake3:` followed by 64 lowercase hex characters (BLAKE3-256).
- **Content hash of a document** (manifest, epoch, craft, report, receipt): parse it, drop the
  top-level `signature` table, serialise as RFC 8785 canonical JSON, hash the UTF-8 bytes.
  The TOML or JSON formatting on disk therefore does not matter.
- **Timestamps are strings** (`"2026-12-05T17:00:00Z"`), never native TOML datetimes, so every
  language parses a document to the same value.
- **File hash**: BLAKE3 of the file bytes.
- **Tree hash** (base model directories): canonical JSON of `[{path, size, hash}, …]` for every
  regular file under the directory, dotfiles excluded, sorted by path bytes, then hashed.
  `[base].hash` is the tree hash of the weights exactly as loaded, after quantization.
- **Craft hash** is the content hash of `craft.toml`. Because `craft.toml` lists every payload
  file with its size and hash, that one value commits to the whole craft. Receipts are excluded
  so a craft can collect receipts after it is published without changing identity.
- **Signatures** are Ed25519 over `"soma-sig-v0.1:" + <schema string> + ":" + <32 raw digest bytes>`,
  stored as `[signature] alg, public_key ("ed25519:<hex>"), value (<hex>)`. Signatures are
  optional locally and required by a hub.
- **Extensions**: unknown top-level keys are rejected. Put anything extra in the `[ext]` table,
  which is hashed but ignored by readers who do not know it.

## Rules the harness enforces

1. **Base pinning.** A craft mounts only if `craft.base.hash == epoch.spine.hash`. No fuzzy matching.
2. **Data only.** A craft never ships code. Pickle-capable or executable files (`.pkl`, `.pt`, `.bin`,
   `.py`, `.so`, …) are rejected. Non-LoRA kinds name a `[runtime]` the host already has.
3. **Exact contents.** Missing, changed or undeclared files fail verification.
4. **Epochs are immutable.** A new state is a new epoch with `parent` and `parent_hash`. Rollback is a
   pointer move back to an existing epoch, never an edit.
5. **Atomic flip.** `manifest.toml` is replaced by write-temp, fsync, rename. Readers see the old epoch
   or the new one, nothing in between.
6. **No promotion without a passing receipt** for the exact subject hash on the exact base hash.

## Eval reports and receipts

The eval runner knows nothing about crafts. It runs a suite against one OpenAI-compatible endpoint
and writes one `soma.eval_report/0.1`. The harness serves the bare base, gets a **baseline** report,
serves base + candidate, gets a **candidate** report, and composes the receipt. Baselines can be
cached per (base hash, suite hash).

Verifier command contract: the harness runs a configured command template with these placeholders,
and expects a report at `{out}`. Exit 0 means the suite ran (pass or fail is in the report);
non-zero means an infrastructure error and no decision.

```
{endpoint}   OpenAI-compatible base URL, e.g. http://127.0.0.1:8080/v1
{model}      model name to send
{out}        absolute path for the eval report
{seed}       integer seed
```

`metrics` is a flat map of numbers where higher is better; breakdowns use `/` in the name
(`pass_rate/compile`). The gate rule in v0.1 is fixed and deliberately simple:

- `candidate[primary] - baseline[primary] >= min_delta`, and
- no other baseline metric drops by more than `max_regression` (a metric missing from the candidate fails).

A receipt whose `gate.passed` contradicts its own numbers is invalid.

## Community sharing: crafts as pull requests for weights

A craft is a small delta (tens to hundreds of MB) that anyone can publish. The design assumes
publishers may be wrong or malicious.

**A self-issued receipt proves nothing.** `attestation.level = "self"` is a claim: the author
picked the suite, ran it on their own machine and could have trained on the test tasks. It is useful
as a reproducibility hint and as the local gate on your own box. It is never sufficient to merge
someone else's craft.

What a hub does with a submitted craft (`crates/soma-hub` is v0 of this, running locally; see its README for what it covers):

1. **Intake.** Verify the signature, the craft hash, every file hash, data-only formats, and that
   `base.hash` is a base the hub hosts.
2. **Sandbox.** Load in an isolated runner with no network. Tensors are loaded with a safe loader only.
3. **Reproduce.** Rerun the public suite named in the author's receipt. Scores must match within tolerance.
4. **Hidden evals.** Run a held-out split the author has never seen (`suite.visibility = "hidden"`),
   rotated on a schedule (`suite.rotation`) so it cannot be overfit over time. Hidden reports are
   published without per-task detail.
5. **Regression sweep.** Run the suites of other domains so a Rust craft cannot quietly damage Python.
6. **Attest.** Issue a signed receipt with `attestation.level = "hub"` into the craft's `receipts/`.
7. **Staged rollout.** Channels `canary → beta → stable`. Promotion needs time in the previous channel
   without revocation. A revocation list of craft hashes is checked on every sync.
8. **Local gate always wins.** A node that pulls a craft still runs its own gate and gets its own epoch
   with one-step rollback. Hub approval lowers risk; it does not bypass rule 6.

Merging several crafts into one produces a new craft with `provenance.method = "merge"` and
`provenance.parents` listing the inputs. It goes through the same pipeline as any other submission.
Training data never leaves the author's machine; `provenance.data` describes it and `recipe_hash`
lets a verifier check the recipe.

Not in v0.1: the hub service, transport (Hugging Face, IPFS, X9), merge algorithms, key
distribution, handbook schema, live fast-weights (`plasticity/`), world-model packaging.

## Who produces what

- **Eval suite** emits `soma.eval_report/0.1` and honours the verifier command contract.
- **Fnords** emits `<name>.craft/` directories and reports the tree hash of any base it quantizes.
  A quantized base is a base model, not a craft.
- **EGM** can ship a solver as a craft with `kind = "egm_solver"` and a `[runtime]`, once it earns a receipt.
- **Soma harness** owns bundles, epochs, flips, receipts and mounting.

---

# v0.2 draft: lineage and scale-neutral receipts

**Draft, not frozen.** Nothing below changes a v0.1 schema, and v0.1 readers ignore it. It records where
the contract is going so that today's crafts and reports are not a dead end. Field names may change
before 0.2 is frozen.

The goal: the same formats work on a 16 GB laptop and in a datacenter, and verified crafts can flow
upstream into new base models that everyone then builds on.

## A. Lineage: crafts flow into bases, and move between bases

### A1. Base families: one craft, many machine sizes

In v0.1 a base is one exact set of weight files, so the 4-bit and 8-bit builds of the same model are
different bases. v0.2 adds a family to relate them:

```toml
[base]
model_id = "org/model-mlx-4bit"
hash     = "blake3:…"      # these exact files, as loaded (unchanged from v0.1)
family   = "blake3:…"      # tree hash of the upstream full-precision release this was derived from
quantization = "mlx-4bit"
```

- A craft is still trained against one `base.hash`. It may additionally list other members of the same
  family it claims to work on: `[[compatible]] hash = "…", quantization = "…"`.
- **A claim of compatibility is not a receipt.** Mounting on a compatible base requires a passing
  receipt measured on that base hash. Rule 1 becomes: mount only if the epoch's spine hash is the
  craft's `base.hash`, or is listed under `compatible` and has its own receipt.
- This is what lets a craft trained on a laptop's 4-bit build be verified and used on a datacenter's
  full-precision build of the same family, and the reverse.

### A2. `base.toml`: a base that absorbed crafts says so

A base model built by merging, fusing or distilling crafts into a parent carries a `base.toml` next to
its weights. It is excluded from the tree hash, like receipts are excluded from a craft hash.

```toml
schema   = "soma.base/0.2"
model_id = "community/model-2027.01"
hash     = "blake3:…"            # tree hash of this base's weights
family   = "blake3:…"            # a new family if the full-precision weights changed
method   = "merge"               # merge | fuse | distill | retrain | quantize
recipe_hash = "blake3:…"

[parent]                         # absent only for an original upstream release
model_id = "org/model"
hash     = "blake3:…"

[[absorbed]]                     # every craft folded into the weights
name = "rust-nostd"
version = "0.3.1"
hash = "blake3:…"
receipts = ["blake3:…", "blake3:…"]   # the hub receipts that qualified it for absorption
```

- A new base is itself gated. Its receipt has `subject.kind = "base"` (already allowed in v0.1) and
  its **baseline is the parent base with the absorbed crafts mounted**, not the bare parent. The new
  base must hold what those crafts earned on their own suites and must not regress elsewhere.
- Only crafts with hub-level receipts may be listed under `absorbed`.
- Following `parent` links and `absorbed` lists gives the full history of any base: which upstream
  release it started from and whose verified work is inside it.
- Quantizing a base is `method = "quantize"` with a `parent` and no `absorbed`. Family is unchanged.

### A3. Moving a craft to a new base

Old weights deltas do not transfer by themselves. A craft on a new base is a new craft:

```toml
[provenance]
method = "rebase"                # or "retrain"
[provenance.rebased_from]
craft = "blake3:…"               # the craft on the old base
base  = "blake3:…"               # the old base hash
```

- Receipts never transfer. The rebased craft needs a fresh passing receipt on the new base.
- A craft that was absorbed into the new base is retired there: epochs on that base do not list it.
  The harness can detect this from `base.toml` and drop it during the base upgrade.
- A base upgrade is one epoch flip: new spine, absorbed crafts removed, surviving crafts replaced by
  their rebased versions, each with its receipt. If any piece fails its gate, the flip does not
  happen and the old epoch stays live. Rollback returns to the old base and old crafts as a unit.

## B. Scale-neutral receipts

A score must mean the same thing whatever machine produced it. The rules:

1. **Identity of a measurement.** Two eval reports are comparable when they share the comparison key
   `(suite.hash, target.base_hash, target.crafts, target.sampling)`. Everything in `environment` is
   information about the run and never part of the key.
2. **No speed in `metrics`.** Metrics measure correctness only. Tokens per second, wall time and memory
   go under `ext`. A slow machine and a fast one must be able to earn the same score.
3. **Budgets are counted where possible, and relative where timed.** Generation limits are expressed in
   tokens, steps or tool calls. Running model-written code needs a wall-clock limit, and hitting it is
   the model's failure (`failure: "timeout"`): a patch that loops forever must fail its task, not void
   the run. To keep that limit fair across machines it is defined as a multiple of the reference
   solution's time measured on the same machine at run start, with a generous floor. Only failing to
   reach the endpoint or to start the toolchain is an infrastructure failure.
4. **Fixed sampling.** A suite fixes temperature, seed, max tokens and sample count, and the report
   records them. Different sampling means a different comparison key. Tiers may fix different values,
   for example a smaller max tokens for small-context models.
5. **Agreement is statistical, not bit-exact.** The same weights give slightly different outputs on
   different hardware and runtimes. A hub that reproduces a claim accepts it when the scores agree
   within a tolerance derived from the number of tasks, not when they are equal. v0.2 will fix the
   formula; the working rule is two standard errors of a pass rate over `suite.tasks` tasks.
6. **Paired comparison.** Baseline and candidate run the same tasks, so the gate should compare task
   by task. v0.2 adds an optional paired test result to `gate` so a small suite cannot pass on noise.
   Until then, set `min_delta` above the noise for your suite size.
7. **Tiers are separate suites.** A suite may publish nested subsets, for example smoke, standard and
   full, each with its own `suite.hash`, a shared `suite.id` and a new `suite.tier` field. A laptop can run smoke in minutes and
   a datacenter can run full. Receipts are only compared within the same hash; a hub decides which
   tier it requires for which channel.
8. **Sharding.** A shard report carries the hash of the whole suite, lists only its own tasks, and
   says which shard it is. Reports for disjoint shards of one suite hash merge by concatenating
   `tasks` and recomputing `metrics` from the merged rows. Metrics are never averaged across shards.
   So a run split across many machines produces the same report as a run on one. Hidden-split shards
   are merged by the verifier from detailed reports, and task rows are stripped only afterwards.

## C. Hub documents (soma-hub v0, draft)

A hub's `public/` folder is static and self-verifying. Besides crafts and their receipts it has two
signed documents, using the contract signature scheme with these schema strings:

- `index.json`, `schema = "soma.hub_index/0.2-draft"`: `hub`, `issued_at`, `crafts` (one entry per
  published craft: hash, name, version, base, router domains and keywords, status, channel,
  channel_since, receipt file names, events).
- `revoked.json`, `schema = "soma.hub_revocations/0.2-draft"`: `hub`, `issued_at`, `revoked`
  (`{hash, reason}` list).

`hub.json` names the hub and its public key. A client pins hub keys itself; a signature from a key
it did not pin proves nothing. Hub receipts carry `ext.hub.role` (`public`, `hidden`, `regression`)
and `ext.hub.reproduced` (each author claim compared, with claimed, measured and tolerance).

## Still open for 0.2

- The exact tolerance and paired-test definitions in B5 and B6.
- Whether `compatible` belongs in `craft.toml` or in a separate signed statement, so compatibility can
  be added after a craft is published without changing its hash.
- How a hub selects and merges crafts into a base. The contract only records the result.
