# Eval reports

Real `soma-eval run --smoke` results (`soma.eval_report/0.1`), one folder per machine and model
family. Settings everywhere unless a folder says otherwise: `--smoke --jobs 1 --max-tokens 2048
--temperature 0`, one sample per task, served by Zebra's OpenAI API.

| folder | what | where |
|---|---|---|
| `cloud-qwen3-0.6b/` | Qwen3-0.6B bf16 (the Fnords teacher) | cloud, 4 x86 cores, Zebra CPU |
| `mac-qwen3-0.6b/` | Qwen3-0.6B bf16 and its Fnords 5.1 bpw output, plus loss on the reference fixes | MacBook M5 16 GB, Zebra Metal, via macq |
| `mac-llama32-3b/` | Llama 3.2 3B Instruct, MLX 4-bit | MacBook M5 16 GB, Zebra Metal, via macq |

## Thinking off for Qwen3

Qwen3 thinks by default. With thinking on and a 2048-token budget, Qwen3-0.6B spent the whole
budget thinking on the 2 tasks tried and wrote no patch (both `no_patch`), so Qwen3 runs here use
`zebra serve --no-think` (an empty think block after the assistant header, what the Qwen3 template
writes for `enable_thinking=false`). The report's `target` has no field for this, so it is recorded
here and in the file names (`.nothink`).

## Models too small to pass

Qwen3-0.6B passes 0 of 13 smoke tasks, so pass rate can't separate it from a compressed copy.
Two finer, non-gating views:

- `partial.py NAME=TRANSCRIPTS...`: failure class per task and hidden tests passed / run.
- `solution_nll.py`: teacher-forced loss (nats per token) of the reference fix, written in the
  runner's answer format, after the runner's own prompt. A compressed model's ratio to its teacher
  says how much worse it predicts a correct fix, even when neither writes one.

## How the GGUFs were made

- Qwen3-0.6B: `macq/hf_qwen3_to_gguf.py` on the Hugging Face folder (bf16 kept as BF16, norms F32).
- Fnords output: `mlx_lm fuse --dequantize` (or `convert -d` if the LoRA gate discarded the adapter),
  then the same converter. Zebra can't load MLX mixed-bit folders yet, so it serves the same
  function in float weights; size and speed numbers do not carry over, only quality.
- Llama 3.2 3B: `zebra import` of mlx-community/Llama-3.2-3B-Instruct-4bit (4-bit kept as is).
  It runs at 0.7 tok/s on the cloud's x86 CPU (no fast A4_64 path there), so it runs on the Mac.
