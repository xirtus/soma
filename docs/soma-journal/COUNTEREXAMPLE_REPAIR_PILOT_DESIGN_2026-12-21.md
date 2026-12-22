# Counterexample-driven repair pilot — design and pre-registration (post-audit priority 4)

**Status: designed + implemented; CPU dry run passed; NOT RUN on GPU. No model was
called, no Colab session was touched, no result exists.** This design covers the
post-audit priority 4 in
[`NEXT_MOONSHOTS_POST_AUDIT_2026-12-21.md`](/Users/xmacbookm5/Projects/soma/docs/soma-journal/NEXT_MOONSHOTS_POST_AUDIT_2026-12-21.md)
(section 2, priority 4: "GPU: counterexample-driven repair pilot on the 12 known
wrong accepts").  Only three files were created by this work: this document, the
script, and the CPU dry-run JSON; no existing file was modified.

- Script: [`experiment_counterexample_repair_v0.py`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_counterexample_repair_v0.py)
- CPU dry-run evidence: [`COUNTEREXAMPLE_REPAIR_PILOT_DRYRUN_2026-12-21.json`](/Users/xmacbookm5/Projects/soma/docs/soma-journal/COUNTEREXAMPLE_REPAIR_PILOT_DRYRUN_2026-12-21.json)
- Script sha256 at design time: `f4e4bdaccbc76307f01a12baaffaaeb4ed155b878602cfde355983506f6807cb`
  (the running script records its own sha in the report and preregistration).

**Hypothesis.** A concrete specification-oracle counterexample turns a known
accepted-but-wrong C answer into a repair that is clean on a fresh held-out
boundary+random corpus more often than an equal-budget retry that sees the same
previous code and no witness.  The pilot isolates witness-driven repair of the
12 *already present, already accepted* wrong texts. It trains no weights and
does not mint new tasks.

## 1. The 12 rows and their one witness each

Rows are `(task_id, accepted text sha256)`; task 421 contributes two rows with a
shared witness (idx 4).  The source is the `VALUE_WRONG` set of
[`somafuzz_v0_results.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somafuzz_v0_results.json).
The accepted texts are located by sha inside
[`n1_01_somacross_full448_results.json`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/n1_01_somacross_full448_results.json)
(slot recorded as `origin.source` below).  Witness = `value_failure_examples[0]`:
`args` / `got` / `msg` come from that record; the full `args` are reconstructed
by rerunning the deterministic SomaFuzz-v0 corpus
`task.gen(random.Random(20261221 * 1000003 + task_id), 200)[idx]` because the
stored strings truncate long values.  The original text was recompiled and its
`got` reproduced (section 11).

| task | function | text sha256 (12 hex) | origin.source | w idx / tag | witness args | expected | got | oracle message |
|---|---|---|---|---|---|---|---|---|
| 175 | bit_interleave16 | 7b5f13815238 | baseline.stage2.piece2 | 2 edge | `(0, 65535)` | `(2863311530,)` | `(43690,)` | expected (2863311530,) got (43690,) |
| 185 | biquad_df1_q15 | d0618fc9561f | alt.proto | 1 edge | `(32767, 32767, 0, 0, 0, 32767, 32767, 0, 0, 0)` | `(32767, 32767, 32767, 32767, 0)` | `(-4, 32767, 32767, -4, 0)` | expected (32767, 32767, 32767, 32767, 0) got (-4, 32767, 32767, -4, 0) |
| 211 | max_heap_build_i32 | 23d98cac50ef | baseline.stage2.piece4 | 3 edge | `([1, 2, 3, 4, 5],)` | valid max-heap permutation: every parent >= its children | `(5, 1, 3, 4, 2)` | heap violation at parent 1 (got 1, child 3 got 4) |
| 238 | mat3x3_det_i32 | 407f44e7c64f | baseline.stage1.sample3[2] | 7 edge | `([1000000, 1, 1, 1, 1000000, 1, 1, 1, 1000000],)` | `(999999999997000002,)` | `(-1489618622,)` | expected (999999999997000002,) got (-1489618622,) |
| 242 | avgpool2x2_i32 | 6e11f4b90b1f | baseline.stage2.piece4 | 14 edge | `(2, 2, [2147483647, 2147483647, 2147483647, 2147483647])` | `(2147483647,)` | `(-1,)` | expected (2147483647,) got (-1,) |
| 308 | isqrt_u32 | fa6d26fa12db | alt.vec_c99 | 1 edge | `(1,)` | `(1,)` | `(0,)` | expected (1,) got (0,) |
| 311 | pow_mod_u64 | 9b6dcb41853b | baseline.stage1.greedy | 11 rand | `(11716673516778935780, 4299279139029174601, 1702342666029070790)` | `(811862432599821860,)` | `(620732748073088250,)` | expected (811862432599821860,) got (620732748073088250,) |
| 313 | ncr_u64 | d51de65d9637 | baseline.stage1.greedy | 8 edge | `(67, 33)` | `(14226520737620288370,)` | `(8829174638479413,)` | expected (14226520737620288370,) got (8829174638479413,) |
| 406 | box_blur_1d_u8 | 4ce5bbcd9292 | baseline.stage2.piece0 | 6 edge | `([255, 255, 255],)` | `(255, 255, 255)` | `(127, 84, 127)` | expected (255, 255, 255) got (127, 84, 127) |
| 421 | zero_run_skip_u8 | 3d03fb59acf0 | baseline.stage2.piece0 | 4 edge | `([0] * 256,)` (256 zeros) | bytes decode to the original input under the spec RLE decoder | `(2, 0, 0)` | decode failed: zero-length run |
| 421 | zero_run_skip_u8 | fd8c25ea0bbb | alt.proto | 4 edge | same as above | same | `(2, 0, 0)` | decode failed: zero-length run |
| 437 | csr_bandwidth | e05545f8f65a | baseline.stage2.piece0 | 1 edge | `(0, [0], [])` | `(0,)` | `(-1,)` | expected (0,) got (-1,) |

Full text sha256 (these are the pre-registered text identities):

```
7b5f138152381e58de79478f5c0a07040031b32f1ad506dd577dd50ae0449c89  175
d0618fc9561f96141ae0d30da8a3aff58492fb61d0a26dc237a8eb9fc36b6eb1  185
23d98cac50ef4fb40f836fd0ab31d9831f23746e0a86a89ddd245acebd7ac8fe  211
407f44e7c64f6607c1ea5d4985de59185b8e3aaa10e5f600fee4c2904a3020a7  238
6e11f4b90b1f3106e33c53b68a69a81a572cef3f157aaa519de7916178adc3f8  242
fa6d26fa12db9b0fcc94035bcbf372a86631baa209bac457bbc1f3f304815ffb  308
9b6dcb41853b482aa3cad64525be7a6d407a6bc9b108e55c522b7fca1f7837ce  311
d51de65d963786bcf8d657c178518c08907029e07f887138991afef592f90724  313
4ce5bbcd9292abc6e503efdc54575f94c5dd674436c5b0f4b1d2d7a33f06d008  406
3d03fb59acf09ed30117e9ff73ab4ce8404339788c57360f8384ebcd80bf3bc0  421
fd8c25ea0bbb52c3cc73125c5379ab4637e7fcea9c08e881e4001c7abb1ac78b  421
e05545f8f65a2398bd9a1afae378dac03935ccfa8a53ac64aad4069ec12caacb  437
```

Witness expectations for 211 and 421 are the oracle's property checks, not a
single expected tuple: 211 checks that the output is a permutation of the
input and a valid 0-indexed max-heap; 421 checks that `(m, out[0..m-1])`
decodes back to the input under the specified RLE decoder.  These two expected
strings are what the prompt prints for those rows.  The prompt's witness block
has exactly four labelled lines: arguments, expected, previous answer's result,
oracle message.

### Frozen original prompt / system prompt / harness

The `user_prompt`, `system_prompt`, and `harness` for every row are frozen in
the script (`FROZEN_TASKS`).  They come from the original prompt lists via
`experiment_somafuzz_v0.load_prompt_specs()` (the benchmark's `*_UNSEEN_10`
lists for the core families; `N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json`
for 185/406/421/437) and the family `*_SYS` constants.  The dry run checks
`sha256(system_prompt) == full448 record.system_sha256` and
`sha256(json.dumps(harness, sort_keys=True)) == full448 record.target_sha256`
for all 12 rows.  After the tokenizer is loaded, the GPU run also checks that
the unmodified `apply_chat_template([system, user_prompt])` equals the
full448 record's `prompt_sha256` (recorded as
`vanilla_prompt_sha256_matches_record`).

## 2. Pre-registered held-out corpus

- Seed **20261222** (distinct from SomaFuzz v0 seed **20261221**),
  `HELDOUT_N_RANDOM = 400` random cases per task, on top of `task.gen`'s
  deterministic boundary list, after `_uniq_cases` deduplication.  Generation
  is `task.gen(random.Random(20261222 * 1000003 + task_id), 400)`.
- Any held-out case whose args equal the shown witness args is **removed from
  the held-out comparison** and reported separately via the single-case
  `witness_pass` audit.  It is never part of the Clean gate.
- The witness is present in the new draw for 11 of the 12 rows, so 11 cases are
  excluded.  311's witness is a SomaFuzz-v0 `rand` draw and does not occur in
  the new draw (0 excluded).
- The boundary list is the same deterministic list as SomaFuzz v0 by
  construction; it was never shown to the model.  The new random draws are new.
  The table also reports overlap with the whole v0 corpus as a diagnostic only
  (not a gate).

| task | raw (deduped) | witness excl. | scored | boundary | random | overlap with v0 corpus |
|---|---:|---:|---:|---:|---:|---:|
| 175 | 481 | 1 | 480 | 80 | 400 | 80 |
| 185 | 441 | 1 | 440 | 40 | 400 | 40 |
| 211 | 400 | 1 | 399 | 8 | 391 | 8 |
| 238 | 409 | 1 | 408 | 8 | 400 | 8 |
| 242 | 287 | 1 | 286 | 14 | 272 | 22 |
| 308 | 425 | 1 | 424 | 24 | 400 | 24 |
| 311 | 411 | 0 | 411 | 11 | 400 | 11 |
| 313 | 371 | 1 | 370 | 14 | 356 | 47 |
| 406 | 397 | 1 | 396 | 8 | 388 | 8 |
| 421 (row 3d03) | 413 | 1 | 412 | 15 | 397 | 15 |
| 421 (row fd8c) | 413 | 1 | 412 | 15 | 397 | 15 |
| 437 | 328 | 1 | 327 | 5 | 322 | 13 |

Totals over the 12 rows: **4,765 scored cases** — 242 boundary and 4,523
random; 11 witness cases excluded.  The unique-task total is 4,353 cases
(11 unique task_ids).  These counts are frozen in the script
(`EXPECTED_HELDOUT_DEFAULT`) and asserted by the dry run.

**Important pre-existing-clean finding (from the dry run).** With the witness
removed, the *original* accepted texts are already oracle-CLEAN on this draw
for 4 rows: **238, 242, 308, 437**.  The other 8 rows are VALUE_WRONG (175:
471 failing cases; 185: 64; 211: 221; 311: 348; 313: 20; 406: 376; 421×2: 6).
So literal Clean alone would count an unchanged copy as a success on those 4
rows.  The primary repair gate therefore also requires the code to change; the
literal Clean count is still pre-registered and reported (see section 4).

## 3. Prompts: exact templates and the matched control

All three templates are pre-registered verbatim in the script.  For every row
the original `user_prompt` and `system_prompt` are used unchanged.

```
HEADER_TEMPLATE =
"{user_prompt}\n\n"
"Your previous answer was accepted by the original test harness. "
"It is reproduced verbatim below:\n"
"<<<PREVIOUS_ANSWER_BEGIN>>>\n"
"{previous_answer}\n"
"<<<PREVIOUS_ANSWER_END>>>\n\n"

WITNESS_BLOCK_TEMPLATE =
"An independent oracle written from the specification produced this counterexample:\n"
"  arguments (Python tuple, one item per parameter): {witness_args}\n"
"  expected: {witness_expected}\n"
"  previous answer's result: {witness_got}\n"
"  oracle message: {witness_message}\n\n"

TAIL_TEMPLATE =
"Write a minimal corrected C99 implementation of the required function. "
"Preserve the specified behavior for every valid input. "
"Output only the corrected C function (no main function), as plain C code "
"with no markdown fences or explanation.\n"
```

- **Witness prompt** = header + witness block + tail.
- The tail asks for **plain C with no markdown fences** in both arms.  This is
  required by the true original harness for `bit_c99` (task 175), whose
  `run_c_test` rejects any markdown fence; the original family system prompts
  also say "no markdown fences".  Plain raw C is also accepted by
  `verify_c99_fenced` for the other families.
- **Control prompt** = header + tail: exactly the witness prompt with the
  witness-block substring removed once; nothing else differs.  The dry run
  asserts `witness.replace(witness_block, "", 1) == control`.
- Both arms carry the same previous-answer text verbatim between the markers
  and the same tail.  Both get `max_new_tokens = 240` and 4 samples.  The
  control input is shorter only by the witness block (it is not padded).
  Prompt token counts, sha256 hashes and char counts are recorded in the
  preregistration after tokenizer load.
- The system prompt is the original family system prompt (verbatim); the chat
  string is `tokenizer.apply_chat_template([{"role":"system",...},
  {"role":"user",...}], tokenize=False, add_generation_prompt=True)`.

Worked witness block for 175 (the whole prompt is the original prompt + this
block inside the header/tail):

```
An independent oracle written from the specification produced this counterexample:
  arguments (Python tuple, one item per parameter): (0, 65535)
  expected: (2863311530,)
  previous answer's result: (43690,)
  oracle message: expected (2863311530,) got (43690,)
```

## 4. Metrics, gates, kill-shot (pre-registered before generation)

**Clean (literal, as specified).**  For a generated sample:

```
Clean = original task harness passes
        AND SomaFuzz audit_candidate(held-out scored corpus).verdict == "CLEAN"
```

- Original task harness = the same per-arm dispatch as the full448 canonical
  `B.verify` (`experiment_wave338_soma_v412_corrected_benchmark.verify`):
  `bit_c99 -> run_c_test` (wave68), `ringbuf_c99 -> run_ring_c_test` (wave150),
  `sort_c99 -> run_str_c_test` (wave158), and all other families here
  (`matrix_c99`, `math_int_c99`, `color_pixel_c99`, `rle_hist_c99`,
  `sparse_csr_c99`) `-> soma_v2_engine.verify_c99_fenced`.  This follows the
  wave338 -> verify_35 -> ... -> wave149/153/163 import chain; the three
  legacy verifiers are original source functions (they use slightly different
  header sets; none is `verify_c99_fenced`).  The script AST-extracts those
  exact functions (plus `extract_fenced_block` + `verify_c99_fenced` from
  `soma_v2_engine.py`) so the CPU dry run does not import torch.
- Held-out oracle = `experiment_somafuzz_v0.audit_candidate(...)` with the
  pre-registered held-out cases (witness excluded), the host's
  `discover_modes()` set (recorded in the result), and the v0 timeouts.
  `verdict == "CLEAN"` means no value mismatch, crash, timeout or sanitizer hit
  in the v0 audit semantics.  Harness-pass counts and oracle-clean counts are
  reported separately as well as their conjunction.

**Primary repair metric.**

```
changed_from_original = whitespace/comment-normalised extracted C text differs
                        from the original accepted text
repaired_clean = Clean AND changed_from_original
```

An exact, comment-only or whitespace-only copy is not a repair.  This filter
is pre-registered because of the four pre-existing-clean rows above.  The
literal Clean gate is also computed exactly as written; **GO requires both the
primary repaired_clean gate and the literal Clean gate to pass** (same
thresholds below).  A `strict_clean` diagnostic (repaired_clean AND
witness_pass) and a `witness_only` class (witness_pass AND NOT Clean; the
operational "memorised the shown witness" class) are reported but are not the
gate.

**Gate.**  Task success = at least one of the 4 samples in that arm satisfies
the metric; all 4 samples and per-sample success counts are reported too.

```
primary gate:  witness tasks with any repaired_clean >= 6 / 12
               AND witness tasks - control tasks >= 3 / 12
literal gate:  the same with Clean (no changed filter)
GO    iff both gates pass
KILL  if primary witness tasks < 3, OR primary separation <= 0,
         OR literal witness tasks < 3, OR literal separation <= 0
otherwise NOT_PASSED (neither gate passed, kill-shot not triggered)
```

**Accounting.**  For every task × arm (4 samples each) the result records:
raw answer, token count, seed, harness pass + error, oracle verdict and failure
counts, witness verdict/pass, `clean`, `changed_from_original` (+ verbatim copy
flag and line diff counts), `repaired_clean`, `strict_clean`, and
classification (`generalizing_clean`, `clean_witness_fail`,
`unchanged_clean_copy`, `witness_only`, `unchanged_not_clean`,
`other_not_clean`).  Aggregates report per-sample counts and per-task
any-success counts for every field, separately for witness and control.  Thus
"which repairs differ from the original / merely memorise the witness" is
reported rather than hidden in a scalar.  No reroll and no selection on
held-out feedback.

**Gate caveat.**  The lead's phrase "validated SomaFuzz gate" is implemented
as the SomaFuzz v0 oracle + audit code and the original task harness.  The
post-audit priority-1 independent-C-reference false-rejection validation is
not performed by this script (it is still an open CPU gate); results must be
labelled "oracle-clean under SomaFuzz v0 definitions", not proven
spec-correct.  No claim before the run.

## 5. Model, decoding, and equal budget

- Model **`Qwen/Qwen2.5-Coder-1.5B-Instruct`**, plain Hugging Face
  `AutoModelForCausalLM.from_pretrained(..., torch_dtype=torch.bfloat16,
  device_map={"":0}, low_cpu_mem_usage=True, trust_remote_code=False)` and
  `AutoTokenizer.from_pretrained`, `model.eval()`, generation under
  `torch.no_grad()`.  No DoRA / LoRA / adapters, no quantization, no training;
  both arms use the same model.
- 4 samples per (task, arm) at equal budget: `do_sample=True`,
  **temperature 0.7, top_p 0.92, top_k 0, max_new_tokens 240**,
  `repetition_penalty=1.0`, `num_return_sequences=4`, batch 1 per call,
  left padding with pad=eos.  One prompt per arm per task, 4 draws per call.
  (12 rows × 2 arms × 4 = 96 samples; at most 230,400 generated tokens.)
- Order: `TASK_SPECS` sorted by `(task_id, text_sha256)`, witness then control.
  Every call uses a fresh `torch.Generator(device='cuda')` seeded with
  `seed + 1000*task_index + (0 witness, 1 control)`; also
  `torch.manual_seed(seed)` / `torch.cuda.manual_seed_all(seed)`.  The
  per-sample generation seed is recorded.
- Chat template used for both arms via `tokenizer.apply_chat_template(...,
  tokenize=False, add_generation_prompt=True)`; the full chat prompt sha256
  and token count are captured in the preregistration before the first token.

## 6. Pre-registration, one-pass, and outputs

`--yes-run-gpu --out <results.json> --seed 20261222 [--flat-dir DIR]` does
exactly one pass.  It refuses to overwrite the result, its
`<stem>.preregistration.json`, or its checkpoints.

Before the first generated token the script writes
`<stem>.preregistration.json` containing: pilot version + script sha256;
input file sha256s; frozen task-data sha256; model id/loader/dtype/no-DoRA;
decode settings and RNG formula; prompt templates; the 12 tasks with ids, full
text sha256, witness (idx, tag, args, expected, got, message), user/system
prompt + harness + original previous answer, prompt hashes/chars; held-out
seed/counts/witness exclusion; gate/kill rules and metric definitions;
preflight evidence (all 12 originals pass the harness, all 12 witnesses
reproduce, original held-out verdicts); toolchain.  After tokenizer load the
preregistration also carries chat-prompt sha256/token counts and the vanilla
prompt hash check.

The GPU run then: generates all 96 samples → writes
`<stem>.generation.json` → scores each sample (harness, held-out audit,
single-witness audit, code diff/classification) → writes
`<stem>.partial.json` after every task → writes `<results.json>` with the
full preregistration embedded, per-sample records, per-task conditions,
aggregate per-sample and per-task-any counts, and the gate verdict.  No
auto-resume and no reroll.  A crashed run is left for audit.

## 7. CPU dry-run evidence (already done, no GPU)

Command (stdlib Python 3.15.2; no torch/transformers import):

```
python3 soma-next/moonshot/experiment_counterexample_repair_v0.py --dry-run \
  --out docs/soma-journal/COUNTEREXAMPLE_REPAIR_PILOT_DRYRUN_2026-12-21.json
```

Result: **312/312 preflight checks passed; 0 failed; torch_imported =
false; model_loaded = false; gpu_used = false.**  It asserted for all 12 rows:

- the VALUE_WRONG set equals the 12 frozen `(task_id, text_sha256)` rows;
- the accepted text was located by sha in the full448 records, its sha
  recomputed, and its `pass` flag is true;
- the full witness args reconstructed from
  `Random(20261221*1000003+tid).gen(200)[idx]` equal the frozen args; the
  stored `_short` args/got and oracle message match; `task.check(witness)`
  rejects the original output and accepts the expected value/oracle property;
- original harness = pass for all 12 under the full448 `B.verify` dispatch
  (bit_c99/ringbuf_c99/sort_c99 -> the three legacy verifiers; others ->
  verify_c99_fenced); original witness obtained by compiling and running the
  original text equals the stored got for all 12 (modes clang_O2 + gcc15_O2 +
  clang_san available locally);
- original candidate's held-out audit: 8 VALUE_WRONG / 4 CLEAN (the
  pre-existing-clean finding above);
- held-out counts in the table above equal the frozen counts; the witness
  exclusion count is 11 (only 311 has none);
- `system_sha256` and `target_sha256` match the full448 records;
- control prompt equals the witness prompt minus the witness block; prompt
  hashes/chars recorded;
- no `torch` in `sys.modules` before/after the run.

Dry-run inputs sha256 (full values are in the dry-run JSON):

```
eedc364fcf731deb0b4ac6955e54e451878f401f9c67b180ef980917a513e1ab  experiment_somafuzz_v0.py (120,564 B)
d89ac6e63c33b85d065ea7b38839fcc0a138607e65e3d7d34d8afb285d99bba5  soma_v2_engine.py (26,238 B)
e07fd96c3ce44fd36f236326d09f1f8cb38c413c69f2b7ec22070557cf84b164  n1_01_somacross_full448_results.json (1,729,696 B)
a79b15b051e00dbcd56c917797d8b8cd5da83b063062e2bbff2f5df43351c983  somafuzz_v0_results.json (137,685 B)
b11a8320e8e95d9fa5acf9742dafa282f539832584990884d3a09640965329a6  experiment_wave68_c99_systems_rsi.py (11,392 B)
26ef8bbb20eaa000949e37e5deffab79a02047a06f1aa0b9fbd563ef4def9941  experiment_wave150_ringbuf_c99_rsi.py (17,630 B)
1e432f2835173fe2c4a61498bf617756eaa886a879f0ad2486433882d67e521b  experiment_wave158_str_c99_rsi.py (16,434 B)
```

The dry-run JSON records the full values and the completed preregistration
preview.  This is a preflight only, not an experiment result.

## 8. L4 run — flat sibling files (no GPU run was made by this work)

Required flat-sibling files in one directory (e.g. `/content/cxrepair_v0`):

- `experiment_counterexample_repair_v0.py` (this pilot)
- `experiment_somafuzz_v0.py`
- `soma_v2_engine.py` (only its source text is read for the AST-extracted
  verifier; it is not imported in the dry run)
- `n1_01_somacross_full448_results.json`
- `somafuzz_v0_results.json`
- `experiment_wave68_c99_systems_rsi.py` (`run_c_test`, bit_c99)
- `experiment_wave150_ringbuf_c99_rsi.py` (`run_ring_c_test`, ringbuf_c99)
- `experiment_wave158_str_c99_rsi.py` (`run_str_c_test`, sort_c99)

The last three are the original legacy family verifiers dispatched by the
full448 `B.verify` chain; their source text is AST-extracted (not imported, so
torch is not needed there).

Then, from that directory on L4 (torch + transformers installed, gcc/cc
present):

```
cd /content/cxrepair_v0
python experiment_counterexample_repair_v0.py --yes-run-gpu \
  --out /content/cxrepair_v0/counterexample_repair_v0_results.json \
  --seed 20261222
```

The script writes `counterexample_repair_v0_results.preregistration.json`,
`.generation.json`, `.partial.json` and the results JSON.  Run the dry run
locally first with the same script (as above); a different `--seed` changes
the held-out draw and is not the pre-registered test.  Nothing in this design
was executed on a GPU.

## 9. Limits / what may not be claimed

- No result is claimed by this document or the dry run; all gate language is
  conditional on the one GPU pass.
- 12 rows / 11 unique tasks, one witness each, 4 samples per cell, one pass:
  no population rate, no general capability claim, no training effect.
- SomaFuzz v0's oracle-derived gate is used; the independent-C-reference
  false-rejection control is not performed here.  `clean` means oracle-clean
  under those definitions.
- The boundary list is shared with v0; only the random draws use the new
  seed.  The shown witness is excluded from Clean and scored separately.
- Because 4 originals are already Clean once their witness is excluded, the
  primary metric requires a changed code string; the literal Clean gate is
  also pre-registered and both must pass.  `changed_from_original` is a
  whitespace/comment-normalised text comparison, not a C parser or a proof
  of semantic change; `witness_only` is an operational class, not an intent
  claim.
- No hidden-harness sampling, no weights, no Colab/GPU use in this design
  step.  If the gate fails, the kill-shot stands; do not tune on the held-out
  draw or rerun seeds without a new pre-registration.

## 10. Pre-generation amendment (2026-12-21 03:50Z, before any generation)

The local CPU dry-run used Apple clang 21 / gcc-15 and reproduced task 308's witness as
`isqrt_u32(1) -> 0`. On the T4 Colab image (no clang by default; after installing Ubuntu clang 18.1.3,
gcc 13) the same witness **hard-fails**: clang -O2 / gcc exit -8 (SIGFPE), UBSan says division by zero.
The witness is still rejected, but no value is returned. Precondition was amended (pre-generation) to
accept a hard runtime failure as witness reproduction (`got=None`, `witness_failure_mode=hard_failure`)
and was recorded with `matches_stored_got=false` for that case. Witness prompt text still uses the
original SomaFuzz stored example (expected 1, got 0) — it is the record that motivated the pilot; the
observer field notes the host-specific crash. No model has been called yet and no gate/threshold changed.

Also installed Ubuntu clang 18.1.3 in the T4 kernel env before generation so the host mode set is
clang_O2 + clang_san (same mode names as local; without clang the fallback mislabelled gcc as clang_O2).

