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
- Fnords output: `zebra import` of the mixed-bit DWQ folder (every layer keeps its bits), served
  with the recovery LoRA mounted for every request (`--craft fnords=ADAPTER --mount fnords`, Zebra
  PR 30). Size and speed carry over; `zebra-*.log` has per-request tok/s.
- Llama 3.2 3B: `zebra import` of mlx-community/Llama-3.2-3B-Instruct-4bit (4-bit kept as is).
  It runs at 0.7 tok/s on the cloud's x86 CPU (no fast A4_64 path there), so it runs on the Mac.

## Results so far (2026-12-05)

| model | where | smoke tasks | pass | build | hidden tests passed | loss on reference fixes |
|---|---|---|---|---|---|---|
| Qwen3-0.6B bf16 | cloud CPU | 13 | 0 | 5 | 5/63 | |
| Qwen3-0.6B bf16 | Mac Metal | 21 | 0 | 6 | 33/93 | 0.171 nats/token (ppl 1.187) |
| Qwen3-0.6B Fnords 5.1 bpw + DWQ + LoRA (362 MiB) | Mac Metal | 21 | 0 | 0 | 0/0 | 0.229 (ppl 1.258) |
| Llama 3.2 3B Instruct 4-bit, 2048 tokens | Mac Metal | 21 | 0 | 3 | 22/26 | |
| Llama 3.2 3B Instruct 4-bit, 4096 tokens | Mac Metal | 21 | 1 | 5 | 68/73 | |
| Qwen3-0.6B bf16, 4096 tokens, mlx_lm (gate_base) | Mac Metal | 21 | 0 | 6 | | 0.1711 |
| Qwen3-0.6B Fnords u4 + DWQ + LoRA (4.84 bpw, 361 MB), mlx_lm (gate_final) | Mac Metal | 21 | 0 | 0 | | 1.047x |

Fnords vs its teacher: loss on the reference fixes is 1.34x per token (1.06x in perplexity; worst
on struct-layout, about 2x), but its answers fall apart: 13 of 21 are broken search/replace blocks
or loops with no usable patch, against 3 for the teacher. It is the model, not Zebra: the same
model + adapter under mlx_lm.server also builds nothing (11 compile_error, 10 no_patch;
`mac-qwen3-0.6b-crosscheck-mlxlm/`), and Zebra without the adapter is no better (18 no_patch;
`mac-qwen3-0.6b-crosscheck/`). Verdict for the gate: the smoke-qwen3-0.6b recipe (3-bit MLPs) fails
on code; pass rate can't measure 0.6B models, so gate them on the reference-fix loss ratio and the
build count until bigger models are in reach.

Fnords gate run 2026-12-06 (`mac-qwen3-0.6b-u4-gate/`, recipe `eval-gate-qwen3-0.6b-u4`): the
round 2 winner (plain 4-bit + DWQ + LoRA on every layer) keeps calibration quality (ppl ratio 1.034,
KL 0.109, top-1 0.846) and its loss on the reference fixes is only 1.047x the teacher's, yet none of
its 21 patches compile (17 compile errors) where the teacher's 6 do. Unlike the 3-bit recipe it still
writes patches. The gate fails it on `build_rate dropped by 0.286 (max 0.05)`: perplexity and loss
alone would have passed it.
