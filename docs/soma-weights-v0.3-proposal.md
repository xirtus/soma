<!-- SPDX-License-Identifier: Apache-2.0 -->
# `.soma` weights: a trainable alternative to GGUF (proposal for contract v0.3)

Status: **draft. Andreas approved the format changes of section 9 on 2026-12-06; they are now the v0.3
draft in `CONTRACT.md` (schemas `soma_contract/schemas/v0.3/`, read only on request). Not frozen. No v0.2
document, schema, hash or receipt changes.** The prototype in section 8 is built and tested.

## 1. What this is for

GGUF is a good format for one job: running a finished, quantized transformer in llama.cpp. It is
the end of a pipeline. The tools that change a model (PEFT, Unsloth, mlx-lm, Fnords) read and
write safetensors and treat GGUF as an export. A system that is supposed to keep learning cannot
have its weights live in a format that learning tools cannot open.

`.soma` should therefore hold weights in a form where **the file that runs is the file that
trains**, for every kind of weight it carries:

| Part | What it is | Trains how | State today |
|---|---|---|---|
| EGM organs | small typed factor graphs with shared weights, settled by energy descent, checked by a hard verifier | in place, per factor type, seconds on a CPU | **built** (this proposal's prototype) |
| Crafts | LoRA deltas on a frozen quantized spine (that is QLoRA) | nightly loop, `soma tune`, `soma learn` | built (v0.2) |
| Spine | the transformer LLM | not live; re-quantized, recovered or re-based from masters | built outside the bundle; packing proposed here |
| World model | a JEPA-style predictor: from the state before an action, predict the state after it, in latent space | from the experience log, nightly | **does not exist yet**; part of v1, first experiment in section 4a |
| Loop state | epochs, receipts, experience, skills | by the harness | built (v0.2) |

These are meant as different parts of one mind, each learning at its own speed: the spine holds
language and general skill, crafts hold learned habits, organs hold exact structured reasoning,
the world model holds expectations about what an action will do, and handbooks hold facts that
must never be approximated.

The near-term step ("v1") is the archive: one `.soma` that packs all of these as ordinary,
trainable files. The research arc is the one Andreas named: an EGM that absorbs these parts until
the factor graph is the model. Section 7 says which steps of that arc are proven and which are
bets, with the experiment that would decide each.

## 2. Proven today, and not

| Claim | Evidence | Verdict |
|---|---|---|
| An EGM organ can live in a plain safetensors file with its graph in the metadata, and the same file trains (soma `egm/`) and runs (Zebra) | section 8: bit-identical logits against the GGUF organ in Zebra; torch and the `safetensors` library open and step it | proven |
| A running organ learns a new rule in its file without forgetting | section 8: `repr(packed)` 0% to 100% in 60 steps (0.4 s), `repr(C)` tensors bit-identical | proven, **by construction**: new rules get new factor types (hard routing). Routed LoRA would do the same. |
| Typed, weight-shared graphs generalise across size | egm rounds 1-4: train 16-32 B, 64-128 B unseen 94% (backprop on the graph) | proven on struct layout; Sudoku-hard 82.8% single pass, below the published 85.7% |
| An organ beside an LLM fixes its answers | Zebra docs/organs: Llama 3.2 3B 3-37% consistent to 98-100% with the organ | proven on one task; most of the gain is the organ alone |
| Local learning rules (EP, PC-ALM) match backprop | rounds 1, 2, 10 | **not shown**: 93.6% on the chain with a spectral cap, clearly worse on trees |
| An EGM can replace transformer blocks | nothing | research bet (section 7) |
| A JEPA-style world model helps | nothing built | research bet; first experiment in section 4a |
| "Compact without being lossy" for the LLM spine | none | **not possible as stated**: fewer bits lose information. What `.soma` can do is keep the masters reachable, record what each tensor lost, and move exact knowledge out of weights (handbooks, verifiers, weight-shared organs). A 0.46 MB organ that is right on structs of any size is compact because of weight sharing, not compression. |

## 3. The EGM layer: `.egm.safetensors`

One file. It is a valid safetensors file, so every training tool opens the tensors as they are.
The EGM part is one JSON document stored in the safetensors `__metadata__` table under `egm`
(`format` repeats the schema string):

```json
{
  "schema": "soma.egm/0.3",
  "task": "struct_layout",
  "topology": "chain",
  "nodes": [
    {"type": "STATE", "space": "real", "dim": 64, "activation": "tanh"},
    {"type": "PAD",   "space": "categorical", "dim": 8, "unit": "bytes"}
  ],
  "factors": [
    {"type": "FIELD", "index": ["repr", "field_type"], "count": 24, "energy": "pc_affine",
     "ports": [{"name": "prev", "node": "STATE"},
               {"name": "next", "node": "STATE", "weight": "W", "bias": "b"},
               {"name": "pad",  "node": "PAD",   "weight": "V", "bias": "c"}]}
  ],
  "settle":   {"hidden": "sweep", "free": "coordinate_descent", "restarts": 3, "rounds": 4},
  "verifier": {"id": "repr_c_layout"},
  "vocab":    {"field_type": {"names": ["u8", "u16"], "sizes": [1, 2], "aligns": [1, 2]}},
  "precision": {"role": "master", "dtype": "F32"},
  "train":    {"history": [{"rule": "sweep", "steps": 60, "data": "repr(packed) only, 16-32B"}]},
  "receipt":  {"forward_exact_64_128": 0.886}
}
```

- **Typed factors, shared weights.** A tensor's first axis runs over the instances of a factor
  type (`count`); every place that type appears in a graph uses the same row. That is why the
  file size does not depend on the size of the problems it solves.
- **Ports say which tensor each edge reads**, so a reader can check every shape from the graph
  alone. A file whose graph and tensors disagree is refused (tested in both readers).
- **Settling and verifier are metadata, not code.** `settle` names methods the runtime
  implements; `verifier.id` names a rule checker the runtime owns. A file never ships either
  (contract rule 2, data only).
- **Masters, always.** Tensors are full precision. A runtime may quantize on load or write a
  derived file whose `precision.role` is `runtime` and which names its master's hash.
- **Trainable in place means no conversion**, not mutation of a receipted file: training writes
  a new file (new hash, new craft version), appends to `train.history`, and the old version
  stays loadable for rollback. Optimiser moments are not stored yet.

Honest limit: Zebra does not interpret arbitrary graphs. It has one built-in organ runtime
(`struct_layout`, energy `pc_affine`, chain) and uses the graph to check that the file is that
organ. A generic interpreter of `nodes`/`factors` is the next step once a second organ (the
Sudoku or N-Queens energy) is exported.

## 4. The spine: LLM weights inside `.soma`

Today the base model lives outside the bundle and the epoch points at it by tree hash. v0.3 lets
a bundle also carry it, as a standard model folder so that nothing needs converting:

```
<name>.soma/
└── weights/<family-or-base-name>/
    ├── base.toml                          # soma.base/0.2, unchanged
    ├── weights.toml                       # new: per-tensor index (below)
    ├── config.json, tokenizer.json, ...
    └── model-00001-of-0000N.safetensors   # the MLX / Hugging Face layout as it is
```

- The folder **is** an mlx-lm / Hugging Face folder. mlx-lm, Fnords, PEFT and Unsloth load it
  with their normal loaders. `[base].hash` stays the v0.2 tree hash of these files, so every
  existing craft and receipt keeps working.
- **Two precisions, one family.** `runtime` shards are what a machine runs (for the laptop:
  Fnords mixed-bit MLX affine, which is already safetensors). `master` shards are the
  full-precision release. v0.2 already names the masters: `[base].family` is the tree hash of
  the upstream full-precision release. v0.3 only adds where to fetch them. A 16 GB laptop keeps
  masters only for small models (Qwen3-0.6B bf16 is about 1.2 GB); a big rig keeps them always.
- **`weights.toml`** (`soma.weights/0.3`) lists every tensor: name, shard, byte range, BLAKE3 of
  its bytes, its scheme (`affine` bits / group / scale dtype, `bf16`, `fp8`, ...), the hash of
  the same tensor in the master, and optionally what the quantizer measured for it (sensitivity,
  per-layer KL against the master, calibration data hash). This is the Fnords mixed-bit
  metadata, made part of the format. It buys:
  - verification tensor by tensor while streaming, and resumable HTTP range downloads;
  - dedupe: two builds that differ in the bits of ten tensors share the rest;
  - "weight PRs" below craft size: re-bit or replace one tensor without a new download;
  - an honest record of loss per tensor, instead of one label like "4-bit".
- **Quantized is still a new base.** Changing any tensor's bits changes `[base].hash`. Crafts
  move across by the v0.2 rule: a passing receipt on the other family member.

### QLoRA

QLoRA is LoRA trained on a frozen quantized base. The nightly loop already does this: mlx-lm
trains the adapter on the 4-bit MLX spine and the craft is pinned to that exact spine. What the
format must add is honesty about *which* quantized base: PEFT and Unsloth QLoRA quantize the
masters with bitsandbytes on load, which is a different member of the same family, so a craft
trained there needs its own receipt on the base that will run it (contract A1). The adapter
itself converts mechanically between MLX and PEFT layouts (transpose A and B, `alpha = scale x
rank`); that converter is specified in contract F and not built yet.

## 4a. The world model (the JEPA part)

A JEPA does not generate text. It learns an encoder and a predictor so that, from the latent
state before an action, it predicts the latent state after it, and it is trained on real
outcomes. In `.soma` its job is to say "this patch will probably not compile" or "this is not
what I expected" before a slow verifier runs, and to mark surprising experience for the nightly
loop. Nothing of it exists today, and the earlier project decision stands: it has to beat a
cheap baseline before anything depends on it.

In the archive it is a craft like any other (`kind = "predictor"`), stored as an
`.egm.safetensors` file: the predictor is a factor whose ports are (state before, action, state
after) and whose energy is the prediction error, which is the same `pc_affine` shape the organs
use. That is the first concrete place where the JEPA and EGM ideas are one object, and it
costs nothing to write it that way.

**First experiment (fits a 16 GB Mac, about a day of work, minutes of compute).**

- Data: the experience log and the eval suite's task rows. For each attempt: the model's
  hidden state at the end of the prompt (Zebra `/v1/embeddings`), the hidden state after the
  candidate patch, and the verifier result.
- Model: frozen spine as the encoder (a 3B model, already the one the eval gate uses), a
  predictor of at most a few million parameters trained to predict the after-state from the
  before-state and the patch embedding, plus a linear read-out of pass or fail from the
  prediction error. Train on the laptop in minutes; no backprop into the spine.
- Test: on held-out tasks with k = 4 sampled candidates each, pick one by lowest predicted
  energy. Baselines: pick by mean token log-probability (Zebra already returns it), and random.
- Success: verified pass rate of the pick beats the log-probability pick by more than the
  paired sign test's noise on the suite. Failure is also a result: then the world model stays
  out of v1 and the slot stays empty.
- Known risk: the eval suite has little signal under about 3B, and the experience log is still
  small, so the first run may be underpowered; say so in the result instead of tuning to it.

## 5. Unsloth "dynamic quantization": what the docs actually say

Checked on unsloth.ai on 2026-12-06 against the Gemini summary Andreas pasted.

| Claim in the paste | In Unsloth's docs | Verdict |
|---|---|---|
| Layers are analysed individually; sensitive ones keep higher precision | Dynamic 2.0: "dynamically adjust the quantization type of every possible layer", scheme "custom-tailored" per model, works on MoE and dense | real |
| Down to 1-bit or 1.58-bit for big MoEs | 1.58-bit was an older DeepSeek-R1 build; current pages list 1-bit `UD-IQ1_S`. The same page advises against 1-bit for agentic work and tool calling | real, with the docs' own warning |
| "10-15% higher accuracy in exported GGUFs" | The Dynamic 3.1 page claims "10-15% increased accuracy" against other quants of the same size, shown as top-1 token agreement at very low bit widths. It is about Unsloth's published GGUFs, not files a user exports, and I found no method or baseline for the range | overstated in the paste |
| "Recovers almost all accuracy lost in standard 4-bit QLoRA" | The fine-tuning guide says `unsloth-bnb-4bit` models use slightly more VRAM for "significantly higher accuracy" than plain bitsandbytes 4-bit. The blog post with numbers returned HTTP 403 to me | plausible, numbers not verified |
| NVFP4 | Real: Blackwell GPUs only, served by vLLM and SGLang, important layers kept FP8 or BF16. Not GGUF, not for Macs | real, datacenter only |
| It is a training-time method | It is post-training quantization with an imatrix calibration set (over 1.5M tokens), no QAT | corrected |

What is worth taking, and where it goes:

1. **Per-tensor precision chosen by measured sensitivity.** Fnords mixed-bit already does this
   on MLX. The format should carry the choice and the measurement per tensor (`weights.toml`).
2. **KL divergence against the master as the reported quantity**, per build, on a public
   calibration set whose hash is recorded. Fnords already measures held-out KL.
3. **A warning in the format, not the README**: a build records the eval tier it passed. The
   project's own finding matches Unsloth's caveat (very low bits break tool use first).

Not taken: 1-bit builds, NVFP4 (no hardware here), and any accuracy figure from the paste.

## 6. GGUF: import, export, and who loads what

| | `.soma` v0.3 (safetensors) | GGUF |
|---|---|---|
| Trained directly by PEFT, Unsloth, mlx-lm, Fnords | yes | no (export target) |
| Runs in llama.cpp, Ollama, LM Studio | no | yes |
| Runs in Zebra | organs: yes, directly (section 8). Spine: through `zebra import` today | yes |
| Runs in mlx-lm | yes (it is an MLX folder) | no |
| Runs in vLLM | masters, FP8, AWQ/GPTQ members of the family | not with LoRA |
| Carries EGM organs, crafts, receipts, lineage | yes | organs only as a private architecture llama.cpp cannot run |
| mmap | yes | yes |

- **Import GGUF.** A GGUF becomes a base with `quantization = "gguf:<type>"` and `method =
  "quantize"`. If its upstream release is known, `family` points at it and the masters are
  fetchable; if not, the base is run-only (LoRA through a runtime that supports it, no
  re-quantization).
- **Export GGUF** (for llama.cpp users): quantize the masters to llama.cpp's own types. MLX
  affine mixed-bit has no llama.cpp tensor type (Zebra reads it through its own `Affine` type),
  so an export is a different base in the same family and needs its own receipts. Crafts export
  as GGUF LoRA adapters. Organs do not export: llama.cpp has no runtime for them.
- **Zebra.** `zebra import` already turns a mixed-bit MLX folder into a GGUF it runs
  (text-identical to mlx-lm in float32). The target is to drop that step: Zebra's safetensors
  reader is now a shared module that borrows tensor bytes from the file, and its `Affine` type
  uses MLX's bit packing. Whether the shards can be mapped and run with no repacking has not
  been checked; that is the next Zebra step, after organs.

### mmap and streaming

Safetensors puts a JSON header first and raw little-endian tensors after it, so a reader maps
the file and uses tensors in place, and a downloader can fetch the header and then byte ranges.
Writer rules proposed for v0.3: shards of at most about 4 GiB; tensors of one layer adjacent, in
layer order, so a model can start loading before the download ends; header padded so data
starts on an 8-byte boundary. Safetensors does not allow gaps between tensors, so stronger
per-tensor alignment (GGUF aligns to 32 bytes) is not available; CPU kernels do not need it and
GPU upload copies anyway.

A bundle travels as a directory (canonical) or as `<name>.soma.tar`, an **uncompressed** tar
whose first entry is `manifest.toml`, so files inside can still be mapped by offset. Weights are
already dense; compressing them gains little and removes mmap.

### Hashing and receipts

Unchanged: BLAKE3, canonical JSON, tree hash for `[base].hash`, craft hash over `craft.toml`,
Ed25519 signatures, the gate, every v0.2 receipt. `weights.toml` is excluded from the tree hash
the same way `base.toml` is (it describes the files, it is not one of the weights). An organ is
hashed as a file listed in its `craft.toml`, as today.

## 7. From the archive to one EGM

How transformer weights relate to the EGM layer, in order of risk:

1. **Beside (proven).** The LLM proposes, the organ settles, the verifier decides. Built.
2. **Crafts as factors (formatting, low risk).** A LoRA is a typed edge on one projection with
   a router deciding where it applies. Writing it as a factor type (`energy: "lora_delta"`,
   ports residual-in and residual-out) puts crafts and organs in one file format and one
   routing table. Experiment E1: Zebra mounts a LoRA from an `.egm.safetensors` with logits
   identical to the craft folder. No new capability; one format.
3. **Frozen LLM blocks as opaque factors (compatibility layer).** A transformer layer becomes a
   factor with ports (residual in, residual out) whose "settling" is one forward sweep, exactly
   as on the chain organ. This alone changes nothing about what the model can do. It matters
   because it gives organs **ports on hidden states** instead of on text. Experiment E2: the
   struct organ reads the LLM's hidden state for each field rather than a parsed reply (27-93%
   of Llama's replies did not parse). Success: exact-type accuracy above today's 35-72% at k=3.
4. **A world-model factor (bet).** Section 4a: a JEPA-style predictor stored as a factor.
   Experiment E3 is the one described there. Kill if it does not beat log-probability ranking;
   `cargo check` is already fast.
5. **Live plasticity on organs (near).** Section 8's learning step, triggered by a verifier
   pass during a session, with a copy of the 0.46 MB file as the undo. Experiment E4: wire
   `learn_in_place` behind `soma learn`; measure tasks to first correct use of a new rule.
6. **Converting LLM parts into EGM factors (research bet, likely to lose at first).** Distil
   one MLP block or one MoE expert of Qwen3-0.6B into `pc_affine` factors and measure KL
   against the master and the eval suite. Local learning rules are currently behind backprop on
   everything but the chain, so train with backprop first and treat the local rule as a second
   question. Kill if the factor version needs more parameters than the block for the same KL.

Steps 1, 2 and 5 are engineering. Steps 3 and 4 are cheap experiments on a 16 GB laptop. Step 6
is the actual claim that an EGM can be "an alternative to GGUF and safetensors" in substance and
not only as a container; nothing measured so far supports it for language, and the format does
not depend on it.

## 8. Prototype (built with this proposal)

- soma `egm/egm/format.py`: the `.egm.safetensors` writer and reader (numpy only), and
  `egm/learn_in_place.py`. Tests in `egm/tests/test_format.py`: bit-exact round trip; training
  continues from the file; the `safetensors` library and torch open it, take a gradient step
  and save it back; mismatched graph refused; new rule learned with old rules untouched.
- Zebra (https://github.com/xirtus/Zebra/pull/41): `StructOrgan::from_egm`, a shared
  `safetensors` module, `zebra serve --organ ID=FILE.egm.safetensors`, the shipped organ
  converted with weights unchanged (`assets/organs/struct_layout.egm.safetensors`, 460,840
  bytes against 459,776 for the GGUF).

Measured in the cloud sandbox (1 CPU), on the organ Zebra ships (trained on `repr(C)` only):

| | `repr(C)` 64-128 B | `repr(packed)` 64-128 B | `repr(packed(2))` 64-128 B |
|---|---|---|---|
| shipped file | 89.8% | 0% | 0% |
| after `learn_in_place --repr packed` (60 steps, 0.43 s) | 89.8% | 100% | 0% |
| then `--repr "packed(2)"` (60 steps, 0.48 s) | 89.8% | 100% | 100% |

Whole-struct exact on 500 unseen structs per cell, one seed. After each step every tensor row
belonging to the other rules is bit-identical to before. Zebra then loads the new file directly
and its own prediction for a 16-field `packed(2)` struct matches the real rules (before: wrong
size and alignment). Zebra's logits from the `.egm.safetensors` file equal those from the GGUF
bit for bit on 50 random structs, as do the settle results.

What this does and does not show: the file format works end to end and a running organ can be
taught without an export step and without forgetting. The packed rules are easy, and
no-forgetting comes from giving the new rule its own factor types. It is a mechanism
demonstration, not evidence that EGMs learn better than LoRA.

## 9. Proposed v0.3 changes (need sign-off)

All additive. A v0.2 reader that does not speak 0.3 rejects 0.3 documents by version, as the
contract already requires; every 0.1 and 0.2 document stays valid.

1. `soma.craft/0.3`: `[organ].format` may be `"egm-safetensors"` besides `"gguf"`; rule
   `organ-weights` accepts a `.egm.safetensors` file listed with role `weights`. New rule
   `organ-graph`: the file's `egm` metadata parses and its schema is `soma.egm/0.3`.
2. New document `soma.egm/0.3`: the graph document of section 3, with a JSON Schema and
   vectors, in `soma-contract` (Apache-2.0) so any runtime can implement it.
3. New optional document `soma.weights/0.3` (`weights.toml`), excluded from the tree hash.
4. `soma.epoch/0.3`: `[spine].path` (optional) for a spine packed inside the bundle; absent
   means "outside, by hash" as today. `soma.base/0.3`: optional `[[masters]]` fetch hints.
5. `<name>.soma.tar` as a transport form of a bundle.
6. Reserved craft kind `predictor` for the world model (section 4a). Its schema is written only
   after the first experiment says what it needs.

Questions for Andreas:

- **Organ format.** Accept `.egm.safetensors` as the preferred organ format in 0.3, with GGUF
  organs still valid? (Recommended: yes.)
- **Packed spine.** Allow weights inside the bundle, keeping "outside, shared by hash" as the
  default so several bundles share one copy? (Recommended: yes, optional.)
- **Licence of the format.** `egm/` is GPL-3.0 and Zebra's reader is GPL-3.0-only. The format
  description and schema would go in the contract under Apache-2.0 so other runtimes may
  implement it without taking the GPL code. Is that the intent?

## Sources

- Unsloth Dynamic 2.0 GGUFs: https://unsloth.ai/docs/basics/unsloth-dynamic-2.0-ggufs
- Unsloth Dynamic 3.0 GGUFs: https://unsloth.ai/docs/basics/dynamic-3.0-ggufs
- Unsloth Dynamic NVFP4: https://unsloth.ai/docs/basics/dynamic-3.0-ggufs/nvfp4
- Unsloth fine-tuning guide: https://docs.unsloth.ai/get-started/fine-tuning-guide
- Unsloth dynamic 4-bit blog (HTTP 403 when fetched): https://unsloth.ai/blog/dynamic-4bit
- Project measurements: `egm/README.md`, Zebra `docs/organs/README.md`, `docs/DATACENTER.md`.
