# Quickstart on a 16 GB Mac

From a clone to a compressed model, a verified `.craft`, and a chat with it. Written for an Apple
Silicon Mac with 16 GB of memory; everything here uses open weights and public data.

You need Python 3.11 or newer, about 6 GB of free disk, and for the Zebra steps a Rust toolchain
(`curl https://sh.rustup.rs -sSf | sh`).

## 1. Install

```sh
git clone https://github.com/xirtus/soma && cd soma
python3 -m venv .venv && source .venv/bin/activate
pip install -e packages/soma-contract -e "packages/mlx-recover[mlx,hf,soma]" -e packages/soma-harness
```

## 2. Compress a model and win the quality back

```sh
cd packages/mlx-recover
fnords plan    recipes/release-qwen3-0.6b.yaml     # shows the stages; loads nothing
fnords run     recipes/release-qwen3-0.6b.yaml     # downloads Qwen/Qwen3-0.6B (1.5 GB) on first run
fnords compare recipes/release-qwen3-0.6b.yaml     # size against quality, one row per gate
```

The recipe is the one the measurements point to: uniform 4-bit, then DWQ (tunes the quantization
scales against the float model's outputs), then a small LoRA that is kept beside the weights and
never merged into them. Calibration text is the first rows of a public dataset
(`allenai/tulu-3-sft-mixture`), fetched once. A stage that makes things worse is thrown away by
itself, and a finished stage is skipped when you run again.

When it ends you have, under `runs/release-qwen3-0.6b/`:

| Path | What it is |
|---|---|
| `stages/u4_dwq/model/` | The 4-bit model, a plain MLX folder. |
| `qwen3-0.6b-recover.craft/` | The adapter as a `.craft`: its manifest names the exact hash of that 4-bit model, every file's hash, the recipe and each gate's numbers. |
| `base.json` | The 4-bit model's tree hash, which the craft is pinned to. |

For a better model on the same machine, use `recipes/release-qwen3-1.7b.yaml` (a 3.4 GB download;
close other large apps first, scoring the float model needs about 12 GB for a few minutes).

## 3. Talk to it

With stock mlx-lm, straight from the run folder:

```sh
RUN=runs/release-qwen3-0.6b
mlx_lm.generate --model $RUN/stages/u4_dwq/model --adapter-path $RUN/qwen3-0.6b-recover.craft/adapters \
  --prompt "Explain what a mutex is in two sentences."
```

Or with [Zebra](https://github.com/xirtus/Zebra), which keeps the craft separate and lets each
request choose whether to use it:

```sh
git clone https://github.com/xirtus/Zebra ~/src/Zebra && (cd ~/src/Zebra && cargo build --release)
ZEBRA=~/src/Zebra/target/release/zebra

$ZEBRA import $RUN/stages/u4_dwq/model qwen3-0.6b.gguf
$ZEBRA serve qwen3-0.6b.gguf --port 8080 --no-think --craft recover=$RUN/qwen3-0.6b-recover.craft

curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "messages": [{"role": "user", "content": "Explain what a mutex is in two sentences."}],
  "crafts": ["recover"], "max_tokens": 120}'
```

Leave `"crafts"` out and the same server answers with the bare 4-bit model.

## 4. Check the craft like a stranger would

```sh
soma-contract verify-craft $RUN/qwen3-0.6b-recover.craft
```

This recomputes every hash from the files. Anyone who receives the craft can run the same check,
and the craft will only mount on the base whose hash it names.

## 5. Put it in a bundle that can roll back

```sh
soma init my.soma --name my --base-id local/qwen3-0.6b-4bit --base-path $RUN/stages/u4_dwq/model
soma status -C my.soma
```

A `.soma` bundle is a base plus the crafts that passed its gate, with an epoch history: promoting
a craft flips to a new epoch, `soma rollback` flips back, and nothing is edited in place. A craft
enters only through `soma promote`, which serves the base with and without the craft, runs a
verifier on both, and writes a receipt. See the [harness README](../packages/soma-harness/README.md)
for the gate and for `soma sleep`, the nightly loop that trains and gates a craft from a day of
verified work.

One honest limit: the gate that ships here is the Rust coding suite in [`evals/`](../evals/README.md),
and a 0.6B or 1.7B model solves almost none of it, so a recovery craft for a model this small
cannot be promoted on that suite. The nightly loop's first real run used Llama 3.2 3B and its own
generated tasks.

## 6. Share

The [hub](../crates/soma-hub/README.md) is a folder and a small program, not a service: it takes
a signed craft, measures it again in a sandbox with no network, signs what it measured, and
serves the result as static files that a client verifies before staging.

```sh
cargo build --release -p soma-hub
./target/release/soma-hub keygen ~/.soma/author.key
./target/release/soma-hub sign-craft $RUN/qwen3-0.6b-recover.craft --key ~/.soma/author.key
```

## 7. Publish a build

`fnords export` turns a finished run into two folders ready for Hugging Face: the 4-bit model with
a model card that carries the measured table, and the craft pinned to that model as published.

```sh
fnords export recipes/release-qwen3-0.6b.yaml --repo-id YOU/Qwen3-0.6B-4bit-fnords --out publish
hf upload YOU/Qwen3-0.6B-4bit-fnords       publish/Qwen3-0.6B-4bit-fnords
hf upload YOU/Qwen3-0.6B-4bit-fnords-craft publish/Qwen3-0.6B-4bit-fnords-craft
```

A craft names its base by a hash over every file of the base folder, the model card included.
That is why export writes the card first and only then pins the craft; a craft copied straight out
of the run folder would not match the model once a README is added to it.

## What was actually run

- Steps 1 to 3 with mlx-lm on a 16 GB M5 MacBook: by the job in `macq/release-qwen3-0.6b.sh`.
  Its output lands in `docs/macq/release-qwen3-0.6b/`.
- `zebra import` and a chat with the result, and `soma init` / `soma status`: on Linux, CPU only,
  with `mlx-community/Qwen3-0.6B-4bit`.
- `fnords export`: in the test suite, on the tiny model.
- `zebra serve --craft` with an adapter trained by this recipe's stages on a short run (Linux, CPU):
  the server lists the craft and answers with and without it. An adapter that also covers the
  embedding table is refused by Zebra, which is why the release recipes train the layer projections only.
- The hub's `keygen` and `sign-craft`: on the example craft in `packages/soma-contract/examples`, and
  the signed craft still verifies. The hub signs and takes in `soma.craft/0.1` documents (what
  Fnords writes) and does not yet accept the 0.2 crafts the nightly loop writes.
- Not yet: a hub measuring a craft with a real model behind it, and a craft from this recipe
  passing `soma promote`.
