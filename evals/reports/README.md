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

## Does a compressed model still write what its teacher writes? (`divergence.py`)

Perplexity and loss average over text the model did not write. The Qwen3-0.6B gate showed the cost: a
compressed model within 1.05x of its teacher on both, while none of its patches built. `divergence.py`
looks at the model's own output instead: both models answer 60 held-out prompts (`divergence_prompts.jsonl`:
code, tool calls, arithmetic, summaries, eight languages; written for this, used for no calibration or
training) greedily for 32 tokens, and it reports how often and how long they agree.

```
python evals/reports/divergence.py record  --endpoint http://127.0.0.1:8080/v1 --model NAME --label bf16 --out ref.json
python evals/reports/divergence.py compare --endpoint http://127.0.0.1:8080/v1 --model NAME --label 4bit --ref ref.json --out div.json --min-prefix 0.5
```

`match` is the share of prompts whose 32 tokens are all identical, `prefix` the mean share of tokens that
agree before the first difference, `first_token` the share whose first token agrees. Two phases, one server
at a time. It needs no model that can solve a task. Exit code 3 when below `--min-match` / `--min-prefix`.

First numbers (`cloud-smollm2-135m-divergence/`, 2026-12-06): `HuggingFaceTB/SmolLM2-135M-Instruct` under
`mlx_lm.server` on cloud CPU, against its own bf16 weights, plain `mlx_lm convert -q` with no recovery.
mlx_lm.server returned no token list, so agreement is counted in words and punctuation marks.

| model | size | match | prefix | first token | median first difference |
|---|---|---|---|---|---|
| bf16 again (same server) | 260 MB | 1.000 | 1.000 | 1.000 | |
| 8-bit | 140 MB | 0.617 | 0.797 | 0.967 | piece 14 |
| 4-bit | 76 MB | 0.033 | 0.219 | 0.617 | piece 4 |

Read it for what it is: one tiny model, one backend. The same weights twice agree fully on one server, but
8-bit, which nobody would call broken, already parts ways on 38% of prompts, usually late. So `match` is
strict and the number to watch is `prefix` against a measured floor (the same model on the other backend,
or 8-bit), not against 1.0. A 3-bit run was cut off and is not measured. Not yet run on the Fnords
outputs or wired into the Fnords gate; whether `prefix` tracks build rate is the open question.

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
| Qwen3-1.7B bf16, 4096 tokens, mlx_lm (teacher) | Mac Metal | 21 | 0 | 9 | | 0.2612 |
| Qwen3-1.7B Fnords u4 + DWQ + LoRA (4.84 bpw), mlx_lm | Mac Metal | 21 | 1 | 6 | | 0.895x |
| Qwen3-1.7B Fnords planned 3/4-bit + DWQ + LoRA (4.15 bpw), mlx_lm | Mac Metal | 21 | 0 | 5 | | 1.011x |
| Qwen3-1.7B Fnords u4 + DWQ + LoRA, clean calibration, mlx_lm | Mac Metal | 21 | 2 | 7 | | 0.874x |
| Qwen3-1.7B Fnords planned 3/4-bit + DWQ + LoRA, clean calibration, mlx_lm | Mac Metal | 21 | 0 | 2 | | 0.865x |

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

Same gate on Qwen3-1.7B 2026-12-06 (`mac-qwen3-1.7b-gate/`, job `macq/e2-gate-qwen3-1.7b.sh`, models
reused from the `fnords-compare-qwen3-1.7b` run, 36 min, peak RSS 3.7 GiB): both candidates FAIL on
build rate (teacher 9/21 build; u4 + DWQ + LoRA 6/21, dropped 0.143; planned 3/4-bit 5/21, dropped
0.190), and both pass the loss limit. The u4 candidate passes one task (sex-hid-touch-b2290f70) that
the teacher fails. Unlike at 0.6B, the lost builds are mostly patch-format failures, not broken code:
compile errors are 10 and 11 against the teacher's 11, while the candidates add 3 `apply_failed` each,
plus 2 `bad_path` (u4) or 2 `no_patch` (3/4-bit). Outcomes flip on 17 of 21 tasks between the three
models, so a 0.05 build-rate margin is 1 task of 21 and well inside run-to-run noise at this size;
the full suite or several seeds are needed before this gate can tell good from bad 1.7B crafts.
Caution on the loss column: the u4 candidate's loss on the reference fixes is below the teacher's
(0.895x). The compare run calibrated on `fnords calib ~/Projects`, which on the Mac likely includes
the SexOS sources and this repo's tasks, so DWQ/LoRA may have seen the fixed code. Until calibration
excludes eval sources, read code loss for these models as contaminated.

Clean rerun 2026-12-06 (`mac-qwen3-1.7b-gate-clean/`, job `macq/e2-gate-qwen3-1.7b-clean.sh`): the
compare run was rebuilt with `fnords calib --skip 'Sex*/*' 'sex*/*' 'soma/*' '*/evals/*'` (leak audit
in `docs/macq/fnords-compare-qwen3-1.7b-clean`), and the job refuses stages older than that rebuild.
The teacher's numbers repeat exactly (0/21, 9 build, 0.2612). Both candidates still FAIL on build rate:
u4 + DWQ + LoRA builds 7/21 (drop 0.095) but passes 2 tasks (denim-4f111b7b, sex-hid-touch-b2290f70)
the teacher fails; planned 3/4-bit builds 2/21 (drop 0.333, 13 compile errors). The loss on the
reference fixes stays below the teacher's for both (0.874x, 0.865x) with the eval sources removed, so
the earlier "contaminated" reading was wrong or incomplete: calibrating on the same author's other Rust
code lowers loss on these fixes by itself. And the lowest-loss model is the one that builds least, so
at 1.7B code loss does not predict working patches; build rate and pass rate are the signals to gate on.
