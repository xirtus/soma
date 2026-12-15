<!-- SPDX-License-Identifier: Apache-2.0 -->
# Soma shared contract v0.1 and v0.2 (and the v0.3 draft)

This is the boundary every part of the project builds against: the Soma harness, Fnords
(`packages/mlx-recover`), the eval suite (`evals/`, `data/`) and EGM (`egm/`). If your output
validates against these schemas, the others can consume it.

Status: **0.1 and 0.2 are both frozen** (0.2 on 2026-12-06, signed off by Andreas). Readers read both;
every 0.1 document stays valid. The 0.2 additions are in the second half of this file. Changes go through a
PR that touches this file. Additive, optional fields bump the minor version. Anything a 0.1 reader would misread bumps to 1.0. Readers reject documents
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
  `[base].hash` is the tree hash of the weights exactly as loaded, after quantization, without the documents
  that describe the folder: `base.toml` (A2) and `weights.toml` (0.3 draft) at its top level are left out
  (`soma_contract.base_hash`, `soma_core::bundle::base_hash`, `soma-contract hash <dir>`). A folder with
  neither hashes exactly as a plain tree hash, so base hashes from before this was implemented are unchanged.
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
cached per (base hash, suite hash). Leave `target.base_hash` and `target.crafts` absent when
the verifier cannot observe them. The harness fills missing values from its serving configuration
and rejects conflicting declarations. In particular, an explicit empty mount list declares a bare
base. A candidate reporting it cannot justify promotion of a mounted adapter.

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

# v0.2: lineage and scale-neutral receipts

**Status: frozen (2026-12-06).** Nothing below changes a v0.1 schema: every v0.1 document stays valid and
is read as before. Producers may write either version; `soma-hub` writes 0.2 receipts.

- Schemas: `packages/soma-contract/soma_contract/schemas/v0.2/*.schema.json`, generated by
  `tools/gen_schemas.py` from the v0.1 schemas plus the additions below (rerunning it leaves v0.1 byte-identical).
  New document: `soma.base/0.2` (`base.toml`). Changed: `soma.{manifest,epoch,craft,eval_report,receipt}/0.2`.
- Rules a schema cannot say have ids (table at the end of this section). Python `soma_contract.check` and Rust
  `soma_core::contract::check` implement both; each reports `schema` or the rule id.
- Test vectors: `packages/soma-contract/vectors/{valid,invalid}/`, built by `tools/gen_vectors.py` from the demo
  bundle's real documents. Each says what a reader must answer (`valid`, `schema`, `version` or a rule id) and lists
  every rule the reference finds; Python and Rust must find exactly that set.
- **Drafts are opt-in.** A future draft version is listed in `DRAFT_VERSIONS` (`soma_contract/core.py`,
  `soma_core::contract`) and read only when the caller asks (`allow_draft=True`, `soma-contract --draft`,
  `soma_core::bundle::load_opts(.., true)`). 0.2 was a draft until its freeze; the list is empty now.
- Every reader validates a 0.2 document in full (schema and rules) when it loads it.
- Signatures keep the `soma-sig-v0.1:` domain: it names the signing scheme, not the document version.
- Timestamps in v0.2 documents must be RFC 3339 (`2026-12-05T17:00:00Z`); v0.1 only required a string.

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
method   = "merge"               # upstream | merge | fuse | distill | retrain | quantize
recipe_hash = "blake3:…"

[parent]                         # absent only when method = "upstream" (an original release)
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
2. **No speed in `metrics`** (rule `no-speed-metric`). Metrics measure correctness only. Tokens per second, wall time and memory
   go under `ext`. A slow machine and a fast one must be able to earn the same score.
3. **Budgets are counted where possible, and relative where timed** (`suite.budget`: `max_tokens`,
   `max_steps`, `max_tool_calls`, `timeout_multiple`, `timeout_floor_s`). Generation limits are expressed in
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
   within a tolerance derived from the number of tasks, not when they are equal:
   `tolerance = max(k * sqrt(p (1 - p) / n), 1 / n)`, with `p` the pass rate the hub measured, `n` the
   tasks behind it and `k = 2` unless the receipt says otherwise (`attestation.hub.k`). This is what
   `soma-hub` already computes. Agreement is `|claimed - measured| <= tolerance`.
6. **Paired comparison.** Baseline and candidate run the same tasks, so the gate can compare task
   by task. `gate.paired` records a one-sided exact sign test: `wins` = tasks the candidate passed and
   the baseline failed, `losses` = the reverse, `ties` = the rest, `p_value = P(X >= wins)` for
   `X ~ Binomial(wins + losses, 1/2)`, and `alpha`. A gate that reports a paired test passes only with
   `p_value <= alpha`. Verifiers recompute `p_value` from the counts (rule `paired-pvalue`; both
   implementations use the same summation order so they agree to the last bit). Optional in 0.2;
   without it, set `min_delta` above the noise for your suite size.
7. **Tiers are separate suites.** A suite may publish nested subsets, for example smoke, standard and
   full, each with its own `suite.hash`, a shared `suite.id` and a new `suite.tier` field. A laptop can run smoke in minutes and
   a datacenter can run full. Receipts are only compared within the same hash; a hub decides which
   tier it requires for which channel.
8. **Sharding.** A shard report carries the hash of the whole suite, lists only its own tasks, and
   says which shard it is (`suite.shard = {index, count}`, rule `shard-range`). Reports for disjoint shards of one suite hash merge by concatenating
   `tasks` and recomputing `metrics` from the merged rows. Metrics are never averaged across shards.
   So a run split across many machines produces the same report as a run on one. Hidden-split shards
   are merged by the verifier from detailed reports, and task rows are stripped only afterwards.

## C. Hub documents (soma-hub v0)

A hub's `public/` folder is static and self-verifying. Besides crafts and their receipts it has two
signed documents, using the contract signature scheme with these schema strings:

- `index.json`, `schema = "soma.hub_index/0.2-draft"`: `hub`, `issued_at`, `crafts` (one entry per
  published craft: hash, name, version, base, router domains and keywords, status, channel,
  channel_since, receipt file names, events).
- `revoked.json`, `schema = "soma.hub_revocations/0.2-draft"`: `hub`, `issued_at`, `revoked`
  (`{hash, reason}` list).

`hub.json` names the hub and its public key. A client pins hub keys itself; a signature from a key
it did not pin proves nothing. Hub receipts are `soma.receipt/0.2` with the hub attestation of section E.
`index.json` and `revoked.json` are hub-internal: they keep their `0.2-draft` schema strings and are not
part of the frozen contract.

## D. Organ crafts (`kind = "organ"`)

An organ is a small energy model (an EGM) that runs beside the LLM and settles the parts of an answer the
LLM was unsure of, with a hard verifier deciding at the end (Zebra: `zebra serve --organ NAME=PATH`, first
organ `struct_layout`). It ships as a craft like any other, so it is hashed, signed, gated and rolled back the
same way:

```toml
schema = "soma.craft/0.2"
name = "struct-layout"
kind = "organ"

[runtime]                       # required, as for every non-LoRA kind
id = "zebra-organ"
version = "1"

[organ]
name = "struct_layout"          # the organ id the runtime knows
format = "gguf"                 # only GGUF: data, no code
architecture = "egm"            # general.architecture inside the file
weights = "organ/struct_layout.gguf"   # listed in [[files]] with role weights (rule organ-weights)
verifier = "repr_c_layout"      # the runtime's own hard verifier; an organ never ships one
domains = ["rust", "c"]
```

- Its receipt is measured as LLM + organ against the bare LLM on the same base, like a LoRA, so `base.hash`
  pins it. On another base of the family it needs a receipt there (A1).
- Only `kind = "organ"` crafts have an `[organ]` table (rule `organ-kind`).
- Worked example: `packages/soma-contract/examples/struct-layout.craft` (the GGUF file is a stand-in header).
- `egm_solver` stays valid for compatibility; new EGM work should use `organ`.

## E. Hub attestation

A receipt with `attestation.level = "hub"` carries what the hub did, and must be signed by the hub key
(the client checks that key against the keys it pinned):

```json
"attestation": {
  "level": "hub", "verifier_id": "example-hub", "sandbox": {"kind": "container", "network": false},
  "hub": {
    "id": "example-hub", "role": "public", "channel": "canary", "k": 2,
    "reproduced": [{"claim": "blake3:…author receipt…", "metric": "pass_rate", "claimed": 0.625,
                    "measured": 0.625, "n": 8, "tolerance": 0.342, "agrees": true}]
  }
}
```

- `role`: `public` (the author's suite, rerun), `hidden` (a held-out split; needs `suite.visibility = "hidden"`,
  rule `hub-hidden`) or `regression` (another domain's suite).
- Every entry of `reproduced` must carry the B5 tolerance for its own `measured` and `n`, and `agrees` must
  follow from the numbers (rule `reproduce-tolerance`). One disagreement fails the gate (rule `reproduce-gate`).
- Only `level = "hub"` receipts carry `attestation.hub` (rule `hub-level`).
- This replaces `ext.hub` in the v0.1 receipts `soma-hub` wrote before the freeze; those stay valid and are
  still read. Claims a hub could not compare (another suite version, or no value for the primary metric)
  are listed under `ext.hub.not_compared`; one without a value also fails the gate.

## F. What a LoRA craft means (from the Zebra datacenter study)

- The delta is `y = W x + s * B (A x)`, `s = alpha / rank`, or `s = alpha / sqrt(rank)` with
  `adapter.scaling = "rslora"`. Fnords and the nightly loop already write `alpha = scale * rank`.
- `target_modules` entries end in one of `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj`
  (dotted paths allowed, rule `lora-targets`). No `lm_head` or embeddings: runtimes such as vLLM turn off
  prompt logprobs for those, and the eval suite needs them. Producers that write anything else (the nightly
  loop's `"default"` fallback) must fix it before they emit 0.2.
- `kind = "lora"` is plain LoRA. DoRA and other variants get kinds of their own.
- MoE expert LoRA names its layout: `adapter.expert_layout = "per-expert"` (2D A/B per expert) or `"fused"`
  (one 3D tensor per projection, expert index first).

## Rules (v0.2)

| Rule | Document | Says |
|---|---|---|
| `lora-targets` | craft | LoRA targets only the seven projections |
| `organ-kind` | craft | only organ crafts have `[organ]` |
| `organ-weights` | craft | `organ.weights` is a `.gguf` listed in `files` with role weights |
| `compatible-distinct` | craft | no compatible entry repeats `base.hash` or another entry |
| `trigger-in-files` | craft | `router.trigger_vec` is listed in `files` |
| `rebase-source` | craft | `method = "rebase"` has `rebased_from`, from a different base |
| `merge-parents` | craft | `method = "merge"` lists two or more parents |
| `base-parent` | base | a base is not its own parent |
| `absorbed-unique` | base | a craft is absorbed at most once |
| `epoch-receipt-listed` | epoch | a craft's compatibility receipt is listed under `receipts` |
| `no-speed-metric` | eval report, receipt | no time, speed or memory in metrics (B2) |
| `shard-range` | eval report, receipt | `shard.index < shard.count` |
| `gate-consistent` | receipt | `passed = true` satisfies the policy (the v0.1 rule) |
| `paired-pvalue` | receipt | `p_value` is the exact sign test of `wins`, `losses` |
| `paired-gate` | receipt | `passed = true` needs `p_value <= alpha` |
| `paired-count` | receipt | paired counts fit in `suite.tasks` |
| `hub-level` | receipt | only hub receipts carry `attestation.hub` |
| `hub-hidden` | receipt | hidden role, hidden suite |
| `reproduce-tolerance` | receipt | tolerance and `agrees` follow B5 |
| `reproduce-gate` | receipt | a claim that did not reproduce fails the gate |

Schema-level rules worth knowing: `kind = "organ"` needs `[organ]` and `[runtime]`; `base.toml` needs `parent`
unless `method = "upstream"`, `absorbed` and `recipe_hash` for `merge` and `fuse`, and no `absorbed` for
`quantize`; each absorbed craft lists at least one receipt; `level = "hub"` needs `attestation.hub` and a
`signature`.

## Settled at the freeze (Andreas signed off 2026-12-06)

- **B5 tolerance and B6 paired test**: the formulas above.
- **Where `compatible` lives**: `[[compatible]]` in `craft.toml` is only the author's claim at publish time.
  Compatibility added later needs no new statement: a passing receipt whose `subject` is the craft and whose
  `base.hash` is the other family member is the signed statement, and the epoch names it per craft
  (`crafts[].receipt`, rule `epoch-receipt-listed`). The craft hash never changes. This matters most for
  datacenter runtimes that cannot serve LoRA on 4-bit MLX or GGUF bases: their receipts arrive this way.
- **How a hub picks and merges crafts into a base**: not part of the contract. `base.toml` records the result.

Still not in 0.2: hub transport, key distribution, handbook schema, live fast-weights, world-model packaging.

---

# v0.3 draft: weights inside `.soma`

**Status: draft (Andreas approved the direction on 2026-12-06; not frozen).** Readers read 0.3 documents only
when asked (`allow_draft=True`, `soma-contract --draft`, `soma_core::bundle::load_opts(.., true)`), writers keep
writing 0.2, and nothing in 0.1 or 0.2 changes: the frozen schema files are byte-identical (a test pins them).
Design, measurements and what is proven: `docs/soma-weights-v0.3-proposal.md`.

- Schemas: `soma_contract/schemas/v0.3/`, generated from the 0.2 schemas plus the additions below.
  New documents: `soma.egm/0.3`, `soma.weights/0.3`. Changed: `soma.{craft,epoch,base}/0.3`. Unchanged apart
  from the version: `soma.{manifest,eval_report,receipt}/0.3`.
- Vectors: `vectors/` names `v03-*` and the four new rule ids; Python and Rust agree on every one.

## G. Organs as `.egm.safetensors`

`[organ].format` may be `"egm-safetensors"` besides `"gguf"`. The weights file is then a plain safetensors file
of full-precision tensors whose `__metadata__.egm` string is a `soma.egm/0.3` document: node types, factor types
with their ports and the tensors each port reads, settling methods, the verifier id, vocabularies, precision,
training history and the writer's own measurements. It is the file a trainer reads and writes, so an organ needs
no export step, and standard tools (torch, MLX, the `safetensors` library) open its tensors as they are.

- A tensor's first axis runs over the instances of its factor type, so weights are shared by every place the
  type appears in a graph.
- `settle` and `verifier` name things the runtime owns. A file never ships code (rule 2).
- `precision.role = "master"` is the trainable full-precision file; `"runtime"` is a derived smaller copy and
  must name its master's file hash.
- Training does not mutate a published file: it writes a new file, so a new craft version and hash.
- Reference writer and reader: `egm/egm/format.py`. Runtime: Zebra `StructOrgan::from_egm`.

## H. The spine inside the bundle, and `weights.toml`

- `[spine].path` (epoch): the folder of the spine's weights inside the bundle, relative to its root. Absent
  means outside the bundle and found by hash, as before, which stays the default so bundles share one copy.
  The folder is a standard model folder (safetensors shards, config, tokenizer); `[base].hash` is still its
  tree hash, so crafts and receipts are unaffected.
- `[[masters]]` (base.toml): where the full-precision release named by `family` can be fetched. A hint: what
  is fetched must hash to `family`.
- `weights.toml` (`soma.weights/0.3`), optional, beside the shards: one entry per tensor with its shard, byte
  range, BLAKE3, storage scheme (`affine` bits and group, `bf16`, ...), the hash of the same tensor in the
  masters, and what the quantizer measured for it (sensitivity, KL, calibration data hash). It lets a reader
  verify tensors as they stream, share unchanged tensors between builds, and see what each tensor lost.
- `kind = "predictor"` is reserved for a world model. It names a `[runtime]`; its own table is specified only
  once the first experiment says what it needs.

## Rules (v0.3 draft)

| Rule | Document | Says |
|---|---|---|
| `organ-weights` | craft | as in 0.2, with the file ending following `organ.format` (`.gguf` or `.egm.safetensors`) |
| `spine-path` | epoch | a packed spine's path is relative and stays inside the bundle |
| `egm-ports` | egm | node and factor types are unique; every port's node is declared; the first port reads no tensor, later ports name a weight; no tensor is named twice |
| `weights-unique` | weights | no tensor name twice |
| `weights-ranges` | weights | byte ranges inside one shard do not overlap |

## Open before 0.3 freezes

- A check that an organ file's metadata really parses as `soma.egm` belongs in `verify-craft` (it needs the
  file, not only `craft.toml`); not written yet.
- `<name>.soma.tar` as a transport form is described in the design doc and not specified here yet.
- The `soma.egm` energy names (`pc_affine`, later `lora_delta`, a predictor energy) need a registry once a
  second runtime implements them.
