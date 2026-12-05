# `fnords distillery` v0.1

Status: spec plus a tested skeleton (`src/mlx_recover/distillery/`). Run once for real, on a 16 GB
Mac with a local Llama-3.2-3B (4-bit) teacher: the plumbing works, and the results below show why
the checks matter.

## What it is for

A big open-weight model knows two different kinds of thing. Distillery separates them, because
they belong in different places in a `.soma` bundle:

| Stream | Holds | Lives in | How it gets in |
|---|---|---|---|
| A. `.handbook` | Exact facts: register offsets, struct layouts, constants, hard rules | Files on disk, read at use time, never trained into weights | Extracted, then **checked**, then hashed |
| B. `.craft` | Skill: how to approach a kind of problem | An unfused LoRA adapter | Distilled from the teacher, then **gated** and packaged |

Distillery is the part of Fnords that general fine-tuning tools do not do. It does not train
adapters itself: it prepares the data and hands training to `mlx_lm.lora` (or Unsloth Studio),
then reuses the existing `validate_gate` and `package` stages.

## Teachers: open weights only

A teacher is an open-weight model named by its Hugging Face repo. It runs either locally through
mlx-lm or on any OpenAI-compatible endpoint that serves that same model, which is what makes large
teachers usable from a 16 GB Mac. Closed, API-only models are not accepted: a teacher without an
`hf_repo` and a recorded licence does not load.

```toml
# teachers.toml
[teacher.deepseek]
hf_repo  = "deepseek-ai/DeepSeek-V4"      # example id: check the real repo name and licence yourself
license  = "MIT"                          # copied from the model card
revision = ""                             # pin a commit when you can
base_url = "https://<host>/v1"            # optional: a host serving this model
api_key_env = "TEACHER_API_KEY"

[teacher.small-local]
hf_repo = "Qwen/Qwen3-4B"
license = "Apache-2.0"                    # no base_url: runs locally through mlx-lm
```

Rules the code enforces:

- Building training data (`distillery craft`) requires a licence that plainly allows it
  (Apache-2.0, MIT, BSD, CC-BY-4.0, CC0). Any other licence needs `outputs_trainable = "yes"` and
  a `terms` note saying where that was read. Vendor "open model" licences vary, so they are not
  assumed to be fine.
- The teacher's `hf_repo`, `revision`, `license` and where it was served are written into
  `handbook.toml` and `distill.json`, so a receipt can name the teacher exactly.
- The licence check is about the model. The host has terms too. Read them once per host; for
  example Together's terms say you own the output and that a third-party model's own terms govern
  where they conflict ([terms](https://www.together.ai/terms-of-service)).

## Stream A: `.handbook`

### Where candidate facts come from

1. **Sources** (`--source`): repo files, datasheets converted to text, Ghidra or compiler output.
   The teacher only structures what is in front of it.
2. **The teacher's own knowledge** (`--ask`): a TSV of `key<TAB>question`. The teacher answers from
   its weights. This is where an open model's stored knowledge gets mined.

Neither is trusted. Every candidate carries its evidence, and its **level** is whatever its checks
earned:

| Level | Earned by | Sealed? |
|---|---|---|
| `verified` | The quote is verbatim in a hashed source file and contains the value; or a per-entry command (`--check-entry`: compile, probe, lookup) exits 0 | Yes |
| `consistent` | The teacher gave the same answer in at least 80% of independent samples | Only with `--min-level consistent`, and labelled |
| `unverified` | Anything else | Never. Written to `<name>.handbook.rejected.json` beside the handbook |

Agreement across samples is the weakest check. A model can be confidently and repeatably wrong,
most of all about exact numbers, so `consistent` facts stay out by default. The intended path for
teacher-proposed facts is promotion: a proposed fact that then passes `--check-entry` becomes
`verified`. One key gets one value: the best-supported candidate wins, and two equally supported
candidates that disagree are both rejected.

What `verified` by source match does and does not mean: the value really is in the cited file. It
does not mean the key is a sensible name for it. In the first real run (Llama-3.2-3B over this
repo's CONTRACT.md) both source facts that passed were of that kind: `canary = "beta"` from a list
of channel names, and an example URL sealed as if it were a rule. A small teacher makes poor keys;
a per-entry command, a stronger teacher, or a human pass over `evidence.json` is still needed
before a handbook is trusted.

A whole-handbook command (`--verify`, for example a `cargo check` on code generated from the
handbook) must exit 0 or nothing is written.

### On-disk format

The shared contract (v0.1) deliberately has no handbook schema: a handbook is a directory whose
tree hash is pinned by the epoch, and the harness reads `.json`/`.toml`/`.md` files by dotted key.
Distillery writes a directory that reader already understands:

```
amd-hda.handbook/
├── handbook.toml    # schema = "fnords.handbook/0.1", name, version, license, counts by level,
│                    # teacher record, and every source file with its BLAKE3 hash
├── facts.json       # nested by dotted key: harness lookup "facts.hda.gctl.offset" -> "0x08"
└── evidence.json    # per key: origin, level, quote, source file, every check and its result
```

The handbook's identity is `soma_contract.tree_hash(dir)`. Rejected candidates are outside the
directory, so they are never hashed or mounted. `fnords.handbook/0.1` is a proposal for the
contract's future handbook schema, not part of it.

```
fnords distillery handbook --teacher deepseek \
  --source ./docs/amd_hda_spec.md ./crates/sex-audio \
  --ask ./questions.tsv \
  --check-entry "python tools/probe_register.py {entry}" \
  --verify "cargo check --manifest-path gen/Cargo.toml" \
  --license Apache-2.0 --out ./handbooks/amd-hda.handbook
```

## Stream B: `.craft`

`--mode auto` picks one of three modes and prints why.

| Mode | When | What it does | v0.1 |
|---|---|---|---|
| `off_policy_replay` | Tokenizers differ, cannot be compared, or the teacher cannot score supplied tokens (every hosted chat endpoint) | The teacher writes answers to your prompts; a filter drops bad ones; replay examples of neighbouring skills are mixed in; an unfused LoRA is trained on the result | Dataset builder done; training is `mlx_lm.lora` |
| `on_policy` | Same tokenizer **and** a teacher that returns log-probabilities for text you supply (a local teacher) | The student writes; the teacher scores each token; train on reverse KL | Specified, not built |
| `self_privileged` | No external teacher | The student, shown the handbook entry or the compiler error, rescoring its own unaided attempt | Specified, not built |

On the 16 GB Mac the practical order is `off_policy_replay` with a hosted open-weight teacher
first, then `self_privileged`, which needs no teacher at all. `on_policy` needs teacher and student
on the same machine or an endpoint that scores arbitrary text, so it mostly waits for more memory
(the disk-backed dump in `teacher_dump` is its offline cousin and already works).

The flow for a craft:

```
fnords distillery craft --teacher deepseek --prompts prompts.jsonl \
  --replay general_rust_replay.jsonl --replay-ratio 0.25 --out runs/amd-hda
#   -> runs/amd-hda/train.jsonl (chat format), runs/amd-hda/distill.json (teacher record, counts)
mlx_lm.lora --model <student> --train --data runs/amd-hda ...
#   then a fnords recipe with validate_gate + package turns the adapter into a .craft
```

Facts stay out of the craft on purpose: prompts for a craft should supply the handbook entries in
context, so the adapter learns to use the handbook, not to memorise it.

## What the cited results do and do not show

- **Together AI, Kimi-K3.1-Pro into Qwen3.8-27B** ([post](https://www.together.ai/blog/distilling-kimi-into-qwen)).
  Real, and it supports the off-policy design: they chose off-policy because the tokenizers
  differ, trained a rank-64 LoRA on about 4,800 filtered teacher outputs, and reached 93% of the
  teacher's score for about $260 in total compute. Mixing in data for a neighbouring skill is
  what stopped the student losing it. Caveats: the task was English-to-Lao translation, not code
  or reasoning; teacher "thinking" made results worse there; and more data helped more than more
  epochs. Treat it as evidence for the recipe's shape, not for coding quality.
- **"On-policy distillation is 9 to 30 times cheaper than SFT."** Not verified. There is recent
  work arguing both ways, including papers titled "When Do We Need On-Policy Distillation?
  Distilling on Offline Student Rollouts Is Often Better" (arXiv 2610.11291) and "Unmasking
  On-Policy Distillation: Where It Helps, Where It Hurts, and Why" (arXiv 2605.10889). I have read
  the titles only. Do not plan around a fixed speed-up; measure it on the eval suite.
- **Privileged self-distillation** is specified here as a mode, with no claim about how well it
  works.

## Not in v0.1

- `on_policy` and `self_privileged` training.
- PDF and binary sources: convert to text first (`pdftotext`, Ghidra headless export).
- Structured values (tables, struct layouts as objects). v0.1 facts are scalars at dotted keys.
- Signing, and a contract-level handbook schema.
- Any automatic judgement of a host's terms.
