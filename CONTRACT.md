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

What a hub does with a submitted craft (the hub is not built yet; the formats above are what it needs):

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
