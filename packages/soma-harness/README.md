# soma-harness

The thin Soma harness. It owns a `.soma` bundle and does five things, and two loops (`soma learn`, `soma sleep`)
turn content and verified work into gated crafts:

1. **Epochs.** Immutable `epochs/epoch_NNNN.toml` files and one atomic `manifest.toml` pointer. Promote flips forward, rollback flips back; nothing is ever edited or deleted.
2. **Gate.** A craft is staged, scored against the bare base by an external verifier, and promoted only on a passing receipt for that exact craft on that exact base.
3. **Crafts and handbooks.** Hash-verified loading, hard routing of crafts by keyword and domain, exact lookups from handbooks.
4. **Memory.** An append-only experience log that ties each turn to the epoch and craft that produced it and to verifier verdicts, plus a file-based skills store.
5. **Models.** Routing to local OpenAI-compatible endpoints by role, with failover.

```
pip install -e packages/soma-contract -e "packages/soma-harness[dev]"
pytest packages/soma-harness

soma init my.soma --name my --base-id mlx-community/SomeModel-4bit --base-path ~/models/SomeModel-4bit
soma status -C my.soma
soma promote path/to/name.craft -C my.soma \
    --verifier "python -m evals.run --endpoint {endpoint} --model {model} --seed {seed} --out {out}" \
    --baseline http://127.0.0.1:8080/v1 --candidate http://127.0.0.1:8081/v1
soma rollback -C my.soma
```

Endpoints go in `<bundle>/models.toml`:

```toml
[[models]]
name = "local"
base_url = "http://127.0.0.1:8080/v1"
model = "default"
roles = ["chat", "code"]
kind = "zebra"               # zebra | mlx_lm | openai (default): how the server mounts a craft
```

- `zebra` (the default backend for crafts): crafts are mounted by hash. Start the server with each craft under its
  hash, `zebra serve BASE.gguf --craft <hash>=<craft dir>` (`soma.models.zebra_serve_args` builds the line), and the
  harness sends `"crafts": [{"id": "<hash>", "scale": 1.0}]`. It first checks `/v1/models` that the server holds
  that hash.
- `mlx_lm`: `mlx_lm.server`, the cross-check. The harness sends the craft's adapter folder in `"adapters"`.
- `openai`: any other server. Crafts are never sent to it.

## Learn this: `soma learn`

Drop content in, get a gated craft out, in minutes. The slow loop (`soma sleep`) learns from a day of verified
work; this one learns from documents, files or pasted text, right now.

```
soma learn --init --base-path ~/models/SomeModel -C my.soma     # once: writes learn.toml
soma learn notes.md docs/ -C my.soma                            # files and folders of text
soma learn --text "..." --name team-handbook -C my.soma         # or pasted text (--stdin reads it)
soma rollback -C my.soma                                        # undo
soma learn --serve -C my.soma                                   # local job service for a chat window
```

| Phase | What happens |
| --- | --- |
| read | The content is cut into passages of about `chunk_chars` characters. |
| ask | A local open-weight teacher (the base itself, or a stronger local model in `[teacher]`) writes question and answer pairs for each passage, twice, so that a fact is asked in more than one wording. A pair is kept only if its answer is a phrase of the passage, the question stands on its own, and the teacher, shown the passage, gives the answer back. No closed model is involved. |
| split | Facts are held out for the test. Most are `reworded`: trained under one wording, tested under another. The rest are `unseen`: in no training question at all, only in their passage. No test question is ever a training question. |
| anchor | The bare base answers a few everyday prompts, and its own replies join the training rows. This holds its general behaviour in place while it learns the content. |
| train | The nightly loop's trainer (`mlx_lm lora` by default) on the questions, the passages and the anchors. |
| gate | The held-out questions and a general-knowledge regression set, asked closed-book of the bare base and of base plus craft. An answer counts when it states the reference phrase. The two reports become a receipt: metric `learned` must rise by `min_delta` and `general` may fall by at most `max_regression`. |
| flip | On a passing receipt the craft becomes part of a new epoch, with the content's main words as router keywords. With `[zebra].url` set, the craft is handed to the running Zebra (`POST /v1/crafts`), so open chats can use it without a restart. Otherwise it is deleted and nothing changes. |

The craft is an ordinary `soma.craft/0.2` with a self receipt (`provenance.method = "soma-learn-sft"`), so
everything downstream works on it unchanged: rollback, the Vegavis Soma window, `soma-hub` for sharing. The
scorer and the trainer are both replaceable; an EGM organ or a checkpoint-selecting trainer (`soma tune`) can
take their place later without touching the gate.

Each run leaves `learn/runs/<time>/report.json` with the seconds each phase took, what the teacher proposed and
what was refused and why, and both gate results split by `reworded` and `unseen`. Exit code 0 means promoted,
3 means discarded. `--json` prints progress as JSON lines.

The job service (`soma learn --serve`, 127.0.0.1 only, one run at a time) is what a chat window talks to:
`POST /v1/learn {"text": "...", "name": "...", "files": [{"name", "text"}]}` starts a run, `GET /v1/learn/ID`
returns its progress events and final report, `POST /v1/learn/rollback` goes back one epoch.

### First real runs

Qwen3-0.6B as its own teacher, on `examples/learn/tarn-ridge.md` (a made-up handbook of 3,600 characters, so the
base cannot know it). These ran on four cloud CPU cores with a torch stand-in for the server and trainer, because
MLX has no fast CPU path on Linux; times on a Mac will be shorter and are the next measurement.

| Run | Verified questions | Held-out before | Held-out after | General before | General after | Outcome | Time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1: one teacher pass, lr 2e-4, no anchors, 60 steps | 17 of 20 | 0 of 6 | 0 of 6 | 34 of 40 | 21 of 40 | discarded | 8 min |
| 2: two passes, lr 1e-4, 24 anchors, 192 steps | 40 of 80 | 0 of 8 | 6 of 8 (reworded 6 of 6, unseen 0 of 2) | 35 of 40 | 29 of 40 | discarded | 12 min |

What they show. The loop works end to end and the gate does its job: run 1 was an overfit craft that answered
"Marrow Shed" to "What is the capital of Russia?", and it never went live. Run 2 learned every fact it was
trained on under a new wording, from nothing, but it still cost six general answers, so it was refused too.
A settings sweep on run 2's data (same rows, other seeds) gave reworded 5 of 6 with general between 31 and 35
of 40, so on a model this small the general score moves by a few questions from run to run; the default
`max_regression` is 0.10, which is two standard errors for 40 questions. Facts that appear in no training
question (`unseen`) were not recalled: on a 0.6B model, reading a passage is not enough, a fact has to be asked
about. A stronger local teacher that covers more facts per passage is the lever for that.

## The nightly loop: `soma sleep`

One command closes the loop from a day of verified work to a gated craft:

```
soma sleep -C my.soma --init --evals-dir ~/src/soma/evals --base-path ~/models/SomeModel-4bit   # once: writes sleep.toml
soma work  -C my.soma --gen struct-layout:10 --gen frame:10 --serve   # a day of verified tasks (or your own turns + verdicts)
soma sleep -C my.soma                                                  # the night
```

| Phase | What happens |
| --- | --- |
| mine | Reads the experience log since the last night. A turn whose verdict passed is a training row. A failed turn counts against its category (generator family or task kind). |
| practice | For every failure, fresh tasks of the same family are generated with new seeds. The model tries each one; an answer that passes the compiler and hidden tests is kept (`self`). Otherwise the generator's own solution, which the same verifier accepts, stands in (`reference`). Set `use_reference = false` to learn only from the model's own verified answers. |
| dataset | Tonight's rows plus a replay sample from every earlier night (`[replay].ratio`), so a new craft does not forget what older ones learned. |
| train | Any command that turns a chat `.jsonl` directory into an mlx-lm adapter. The default is `mlx_lm.lora`, given `[train].lora_keys` (the seven q/k/v/o and gate/up/down projections) through `-c {lora_config}`; an adapter with no keys or other targets fails the night. The result is packaged as a `soma.craft/0.2` pinned to the bundle's base hash. |
| gate | The held-out suite runs on the bare base (once, then cached) and on base plus candidate, through the eval suite's own runner. The two reports become a receipt. |
| flip | The epoch flips only if the receipt passes and, when a nightly craft is already active, the candidate also beats that craft by `min_delta`. Otherwise the candidate is deleted and nothing changes. |

Held-out means held out. The gate tasks are generator instances whose seeds come from a secret that is created
in the bundle and never leaves it (`sleep/gate.secret`). Mining, practice and `soma work` refuse any task whose
id, digest or seed is in the gate suite or in the public eval suite.

Everything a night makes is in `sleep/nights/<time>/`: the practice tasks, the dataset, the trainer log, raw model
replies for both gate runs, both eval reports and `report.json`. Exit code 0 means promoted, skipped (too little
new data) or stopped on request; 3 means the candidate was discarded.

The cycle starts and stops the model server itself, one model at a time: practice, then training with no server
up, then the baseline, then the candidate. On a 16 GB machine with a 3B 4-bit base, close other large apps first.

`--base-path` must be a real directory: a Hugging Face cache snapshot is made of symlinks, which the tree hash
refuses. Hard-link or copy the snapshot's files into a plain folder and point `soma init`, the server and the
trainer at that.

### First real run

16 GB M5 MacBook, `mlx-community/Llama-3.2-3B-Instruct-4bit`, mlx-lm 0.32.2, default `sleep.toml` except
`max_tasks = 48`. Gate: 24 held-out tasks (12 struct-layout, 12 frame), one run at temperature 0.

| | Day tasks passed | Training rows | Gate: all | frame | struct-layout | Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| Bare base | 0/20 | | 0/24 | 0/12 | 0/12 | epoch 0 |
| Night 1 | | 48 reference | 10/24 | 10/12 | 0/12 | promoted, epoch 1 |
| Day 2, night 2 | 10/20 | 38 reference, 10 wins, 2 self, 48 replayed | 14/24 | 11/12 | 3/12 | promoted, epoch 2 |

Read it for what it is. The model solved none of night 1's practice tasks, so that craft learned one generator
family's solution shape from 24 worked examples: real on unseen seeds, but not yet learning from its own work.
One task is 4.2 points, and each number is a single run. A night took 13 to 21 minutes on a busy machine.

What it does not do yet: practice for failures that have no generator (they are counted in the report and
otherwise ignored), more than one nightly craft, and mounting through Zebra (the eval runner cannot send a
per-request craft id, so the server must be started with the adapter).

## Fine-tuning jobs on your own machine: `soma tune`

Hand it a chat dataset and it trains a LoRA on the bundle's frozen base, scores a checkpoint on held-out rows at a
fixed interval, and packages the checkpoint with the lowest validation loss as a `soma.craft/0.2`. It is the job
workflow of hosted fine-tuning services, run locally, with a craft at the end instead of a hosted endpoint.

```
soma tune init -C my.soma --base-path ~/models/SomeModel-4bit --python ~/.venv-mlx/bin/python   # once: writes tune.toml
soma tune estimate data.jsonl -C my.soma                      # rows, steps, checkpoints; time and memory once a job has run here
soma tune run data.jsonl -C my.soma --name rust-help --set n_epochs=2 --set early_stopping_patience=3
soma tune serve -C my.soma                                    # the same thing behind /v1/files and /v1/fine_tuning/jobs
```

`data.jsonl` holds one `{"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}` object per line; only the
last assistant answer of each row is learned. Rows are checked before any model loads, and errors name the row.

Every setting is `auto` unless you set it (`--set KEY=VALUE`, or `hyperparameters` over HTTP):

| Setting | Auto | Meaning |
| --- | --- | --- |
| `n_epochs` | 3 | passes over the training rows (capped by `max_steps`, auto 1000) |
| `batch_size` | 1 up to 24 GB of RAM, else 4 | rows per step |
| `learning_rate`, `learning_rate_multiplier` | 1e-4, 1 | the rate used is their product |
| `lr_scheduler`, `warmup_ratio` | cosine, 0.05 | `cosine`, `linear`, `constant`, `constant_with_warmup` |
| `weight_decay` | 0 | above 0 switches Adam to AdamW |
| `eval_steps_per_epoch` | 4 | checkpoints (each one evaluated) per pass |
| `checkpoint_steps` | from the line above | set it to fix the interval in steps instead |
| `early_stopping_patience` | off | stop after this many evaluations without a new best |
| `overlong_row_behavior` | drop | `error`, `drop` or `truncate` rows longer than `max_seq_length` (auto 2048 tokens) |
| `lora_rank`, `lora_alpha`, `lora_dropout` | 8, strength 20, 0 | alpha on auto gives s = 20 in y = Wx + s·B(Ax) for either variant |
| `lora_variant` | lora | `lora` (s = alpha/rank) or `rslora` (s = alpha/√rank); recorded in the craft |
| `num_layers` | 8 | how many of the last blocks get adapters (-1: all) |

When no validation file is given, a tenth of the rows (at least one) is held out. Checkpoints land every
`checkpoint_steps` steps; the default trainer measures validation loss just before a step, so the checkpoint written
after step N carries the loss measured at step N-1, and the job says so (`val_step`). `soma tune show JOB` lists them;
`soma tune craft JOB --step N` packages a different one. Set `keep_checkpoints = "best"` in `tune.toml` on a small disk.

A finished job is a candidate, not a promotion. The craft has hashes of its data and recipe but no receipt, and the
bundle's live epoch is untouched. Validation loss picks a checkpoint; only a verifier says the model got better, so
gate the craft with `soma promote` before it goes live.

The HTTP service (`soma tune serve`, port 8092, localhost only, optional `SOMA_TUNE_API_KEY`) follows the common
files and fine-tuning routes, so existing clients and GUIs can drive it: `POST /v1/files`, `POST /v1/fine_tuning/jobs`,
`GET .../{id}`, `.../events`, `.../checkpoints`, `.../metrics`, `POST .../cancel`, `POST /v1/fine_tuning/jobs/estimate`.
Jobs run one at a time, so a 16 GB machine never trains two models at once. `model` must be the bundle's base.

The trainer is a command (`[train].command`); the default is `soma/trainers/mlx_lora.py`, a thin driver around mlx-lm
that reads one JSON spec and reports JSON lines. Anything that follows the short contract at the top of that file can
replace it.

First real run (cloud CPU, `HuggingFaceTB/SmolLM2-135M-Instruct`, 60 made-up rows, 2 epochs, last 4 blocks): held-out
loss 5.89 on the bare base, 0.28 at the best of nine checkpoints (step 104 of 108); the base answers the made-up
question with prose and the craft answers in the trained form, though not yet with the right word. Ten minutes on four
CPU cores. Not yet run on the Mac or on a 3B base, and `top_k_gating`, DoRA and preference methods are not there.

### Reward jobs: learning from a verifier's score

A fine-tuning job needs answers to copy. A reward job needs only tasks and a command that scores an answer, so the
model can learn things nobody wrote a solution for:

```
soma tune reward -C my.soma --gen struct-layout:20 --gen frame:20 --name layout-practice   # compiler + hidden tests score it
soma tune reward tasks.jsonl -C my.soma --reward-cmd "python score.py {rollouts} {rewards}"  # or any scorer of your own
```

Each step takes `prompts_per_step` tasks and samples `group_size` answers to each. The reward command gets a file of
`{"id", "task", "completion"}` lines and writes `{"id", "reward"}` lines, reward in 0..1. An answer's weight is its
reward minus the mean of its group (divided by the group's spread when `normalize_advantage` is on), and one update
makes better-than-average answers more likely and worse ones less. A group whose answers all scored the same teaches
nothing and is skipped; the events say how many groups had something to learn from. This is the group-relative policy
gradient known as GRPO, without a KL term or clipping: one update per fresh batch of samples, a low learning rate and
checkpoint selection do that job here.

Every `checkpoint_steps` steps the trainer answers the held-out tasks greedily and records the mean reward. The job
keeps the checkpoint with the best held-out reward, not the last one, and says when none beat the bare base. The
result is the same unreceipted `soma.craft/0.2` as a fine-tuning job, with `provenance.method = "lora-grpo"`; the gate
decides whether it goes live.

With `--gen`, tasks are fresh generator instances (never a gate task, a public eval task or one an earlier night used)
and the scorer is `python -m soma.reward`, which runs the eval suite's own verifier in its sandbox. Small models pass
almost nothing, so the score is a ladder: 0 for no patch, 0.1 for a patch that does not apply, 0.3 when it applies but
does not compile, 0.6 when it compiles and tests fail plus up to 0.3 for the share of expected tests that pass, and 1
when every hidden test passes. The scorer is a separate process: the model sees the number, never the hidden tests or
the verifier's log.

| Setting | Auto | |
| --- | --- | --- |
| `steps` | 30 | updates |
| `prompts_per_step` | 4 | tasks per update |
| `group_size` | 4 | answers sampled per task, at least 2 |
| `max_new_tokens` | 512 | answer budget; most of a step's time is sampling |
| `temperature` | 1.0 | sampling temperature for practice answers |
| `learning_rate` | 5e-5 | |
| `normalize_advantage` | true | divide by the group's reward spread |
| `checkpoint_steps` | 5 | also how often the held-out tasks are scored |
| `early_stopping_patience` | off | stop after this many held-out scores with no gain |

`lora_rank`, `lora_alpha`, `lora_dropout`, `lora_variant`, `num_layers`, `max_seq_length` and `seed` mean what they
mean for fine-tuning jobs. The trainer is `soma/trainers/mlx_grpo.py` (`[train].reward_command` replaces it); it keeps
one model in memory for sampling and training, and accumulates gradients one answer at a time. Set
`SOMA_TUNE_KEEP_ROLLOUTS=1` to keep every sampled answer and its score in the job's `rollouts/` folder.

First proof (cloud CPU, SmolLM2-135M-Instruct, one seed): 40 tasks of the form "Name a fruit. Answer with one
lowercase word." and a scorer that gives 1.0 for exactly that, 0.6 for one word in the wrong case, less for more words.
Twenty steps of 4 tasks x 4 answers, last 4 blocks, 35 minutes, peak memory 0.36 GB. Held-out greedy reward on 8
unseen tasks: 0.04 before training, then 0.06, 0.44, 0.56 and 0.59 at steps 5, 10, 15 and 20. Sampled reward rose
from 0.10 to 0.60. No held-out answer scored a full 1.0: the model learned "one word" and keeps a capital letter. With
the compiler scorer the same model gets 0 on every answer, so nothing is learned (two steps, run only to check the
path): a reward job needs a base that sometimes gets partway. Not yet run on the Mac or on a model that can write a
patch. Rewards are one number; a reward with several parts and weights that shift with the model's state is not built.

## Running across hardware targets (CPU, Apple Silicon, NVIDIA CUDA, cloud)

The harness never loads weights itself, so it runs anywhere (Linux x86-64/ARM64, macOS Apple Silicon or Intel). What needs memory is the model server you point it at — whether local MLX on Apple Silicon, Zebra on CPU/Metal/CUDA, or PyTorch/vLLM endpoints on NVIDIA A100/L4/T4 GPUs (as used in `colab-soma` sweeps).

- **Pick a small base as the spine.** Crafts are pinned to one base hash and only mount on a local server that holds that base, so choose a model that fits your RAM at 4-bit with room to spare. The bundle and every craft carry over unchanged to a bigger machine only if the base stays the same; a new base means new crafts.
- **Use cloud endpoints for heavy roles.** Any OpenAI-compatible API works. Give it its own role (for example `plan` or `teacher`) and keep the key in an environment variable. Crafts are never sent to an endpoint of kind `openai`.
- **Gate with one server at a time.** Serve the bare base, run a promotion once, and keep the baseline report it saves under `staging/reports/`. Later promotions reuse it with `--baseline-report`, so only the candidate server needs to be up. A baseline is valid for one base hash and one suite hash.

```toml
[[models]]
name = "local-small"
base_url = "http://127.0.0.1:8080/v1"
roles = ["chat", "code"]

[[models]]
name = "cloud"
base_url = "https://api.example.com/v1"
model = "some-large-model"
roles = ["plan", "teacher"]
api_key_env = "CLOUD_API_KEY"
```

## Limits in v0.1

- You start the model servers. For a gate you need two endpoints: the bare base, and the base with the candidate craft loaded.
- One LoRA per request. If no endpoint is of kind `zebra` or `mlx_lm`, requests run on the bare base and the log records which craft would have been routed.
- Craft routing is keyword and domain matching; embedding triggers are not used yet.
- No live fast-weights, no hub client.
