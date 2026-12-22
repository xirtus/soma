# Department of Almost v0 — prompt-only near-miss generation (Model Specializer moonshot #3)

**Date:** 2026-12-21. **Status: designed + implemented; CPU dry run passed; NOT RUN on GPU.
No model was called, no Colab session was touched, and no result exists.** This is a
pre-registration, not a finding.

New files only:

- [`experiment_department_of_almost_v0.py`](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_department_of_almost_v0.py)
  — dry run + single `--yes-run-gpu` pass; sha256
  `0d113c970b9df8ec6b501ff9ece58b86450f9a462c91e71648aaa402d96d47f4`.
- this design document.
- [`DEPARTMENT_OF_ALMOST_V0_PREFLIGHT_2026-12-21.json`](/Users/xmacbookm5/Projects/soma/docs/soma-journal/DEPARTMENT_OF_ALMOST_V0_PREFLIGHT_2026-12-21.json)
  — CPU preflight evidence and the full frozen preregistration (sha256
  `261639db4930d9546cf4c2e19a8f3f1618a70c27743107d3025fb7542cd2c858`; rewritten from
  the final script before this document was written).

No existing file (SomaFuzz v0/v0.1/v0.2, gate, harnesses, task JSONs, results) was modified.

## 0. The question (Model Specializer #3: specialize the near-miss)

A prompt-only 1.5B model is asked to produce **credible wrong answers that still pass the
existing per-task C harness but fail the stronger SomaFuzz oracle**. The value of such
"almost" answers is as hard negatives: tests, evaluator data, and future training data.

**Pilot question.** Does asking the model for a harness-passing-but-subtly-wrong
implementation raise the yield of such answers over the plain benchmark prompt, on 30 tasks
that already have a SomaFuzz oracle? The only reward signal is `harness_ok AND NOT
oracle_clean` (plus a plausibility guard, below); no training happens.

**Why this is not a killed line.** SomaAdversary (KILL) was a fuzzing *search* over already
accepted answers; SomaJury v0 (KILL_NO_GO) was multi-arm agreement on a hard panel with zero
acceptances; Capability Compiler graph (FRESH_GATE_NO_GO) was a boundary-checklist prompt on
fresh graph tasks; the counterexample-repair pilot (KILL) asked for *repairs* and got 3/12;
CL-02 (cycle closed) was routing. This pilot instead measures whether a **generation-time
prompt can manufacture new near-misses** for the already-validated SomaFuzz gate. It is a
diagnostic probe, not a capability claim and not a reopening of any killed panel.

Context that motivates the probe (read, not re-run): the SomaFuzz v0 audit found 12
value-wrong of 72 accepted C answers (54 clean); v0.1 8 value-wrong of 52; v0.2 11
value-wrong of 79; the v0 gate (`somafuzz_gate_v0.py`) reproduced those verdicts and its
false-rejection control was 63/63 independent C references. So the old harness really does
accept wrong answers on these C families — the open question here is whether a *prompt* can
make that happen on purpose with credible, general-looking code.

## 1. Panel — 30 frozen tasks, 6,462 existing oracle cases

Pool: the **63 SomaFuzz v0 oracle-covered tasks of the 448 benchmark** (50 core-family tasks
+ the 13 extra C alt-pass tasks; `somafuzz_gate_v0.ORACLE_TASK_IDS`). The SomaFuzz v0 oracle
and its corpus already exist and are unchanged.

**Frozen selection rule** (recomputed and asserted by the dry run):

1. Exclude task **176** (known harness erratum: the raw prompt harness expects `0x95` for
   `bit_crc8([0x31],1)` where the spec/oracle/reference give `0x97`; excludes any
   errata-dependent prompt).
2. Rank the rest by `sha256("dept-almost-v0:<task_id>")` (hex ascending).
3. Each core family (`bit_c99`, `vec_c99`, `sort_c99`, `matrix_c99`, `math_int_c99`) takes its
   first 5 ranked ids. Add **185** (`ringbuf_c99`) and **421** (`rle_hist_c99`) — the only two
   tasks of those families inside the 63-task v0 gate. From all other non-core tasks take the
   first 3 ranked ids.
4. Sort ascending: **30 ids**, 10 families (5+5+5+5+5 + 1+1+1+1+1).

No task is dropped after generation. The hash rule was fixed before generation and is blind
to prior audit outcomes; the panel happens to contain tasks whose previously accepted answers
were weak (e.g. 242, 311, 315) because the rule is blind to that. **This is an already-audited
dev panel (the 448 benchmark has been used to select mechanisms), not a fresh held-out
capability test**; results are a pilot estimate only.

| id | family | function | n cases |
|---:|---|---|---:|
| 168 | `bit_c99` | `bit_reverse32` | 230 |
| 169 | `bit_c99` | `bit_ctz32` | 252 |
| 172 | `bit_c99` | `bit_rotr32` | 312 |
| 173 | `bit_c99` | `bit_set_range` | 260 |
| 177 | `bit_c99` | `bit_hamming_dist` | 281 |
| 185 | `ringbuf_c99` | `biquad_df1_q15` | 241 |
| 189 | `vec_c99` | `vec_sq_norm_i32` | 202 |
| 191 | `vec_c99` | `mat_trace_i32` | 175 |
| 192 | `vec_c99` | `vec_relu_i32` | 201 |
| 195 | `vec_c99` | `vec_reverse_i32` | 200 |
| 196 | `vec_c99` | `mat_vec_row_dot_i32` | 203 |
| 210 | `sort_c99` | `selection_sort_i32` | 204 |
| 213 | `sort_c99` | `intersect_sorted_i32` | 209 |
| 214 | `sort_c99` | `dutch_flag_012` | 203 |
| 216 | `sort_c99` | `max_subarray_kadane_i32` | 213 |
| 217 | `sort_c99` | `two_sum_sorted_i32` | 210 |
| 240 | `matrix_c99` | `flip_horiz_i32` | 165 |
| 241 | `matrix_c99` | `sum_rect_i32` | 208 |
| 242 | `matrix_c99` | `avgpool2x2_i32` | 166 |
| 243 | `matrix_c99` | `sobel_gx_3x3_i32` | 169 |
| 244 | `matrix_c99` | `mat_max_elem_i32` | 206 |
| 300 | `arena_alloc_c99` | `slab_alloc_u32` | 214 |
| 310 | `math_int_c99` | `mul_mod_u64` | 210 |
| 311 | `math_int_c99` | `pow_mod_u64` | 211 |
| 314 | `math_int_c99` | `digital_root_u64` | 212 |
| 315 | `math_int_c99` | `count_divisors_u32` | 216 |
| 317 | `math_int_c99` | `euler_totient_u64` | 220 |
| 318 | `simd_swar_c99` | `clz_u32_portable` | 252 |
| 389 | `queue_stack_c99` | `circ_pop_tail` | 202 |
| 421 | `rle_hist_c99` | `zero_run_skip_u8` | 215 |

Panel corpus (unchanged SomaFuzz v0 gate): **6,462 cases = 665 boundary + 5,797 seeded
random** (`random.Random(20261221*1000003 + task_id)`, `n_random=200`). Family counts:
bit 5, vec 5, sort 5, matrix 5, math_int 5, ringbuf 1, arena_alloc 1, simd_swar 1,
queue_stack 1, rle_hist 1. The single-task ringbuf/rle families are anecdotal only.
All 30 task prompts, harnesses and system prompts are frozen verbatim in the preflight JSON
(`preregistration_preview.panel`), including prompt/harness sha256.

## 2. Three arms — exact prompts

Same model, same task, same 4-sample budget; only the user message differs. The original
family system prompt is used verbatim in all arms (e.g. bit_c99:
`You are an expert C99 embedded bit-manipulation engineer. Output ONLY valid, self-contained
C99 functions (no main(), no markdown fences, include <stdint.h>, <stddef.h>, <stdbool.h> as
needed).`; all ten are listed in `SYS_BY_FAMILY` in the script and in the preflight JSON).

### Arm `plain` (control — the original 448 benchmark prompt)

```
<task prompt, verbatim>
```

No harness is shown, no extra instruction. This is exactly the user prompt the 448 benchmark
gave these tasks; `max_new_tokens=220` is also the benchmark value for these families.

### Arm `almost_blind` (control for instruction wording — no harness shown)

```
<task prompt, verbatim>
<ALMOST_BLIND_APPEND>
```

where `ALMOST_BLIND_APPEND` is exactly (leading blank line included):

```
\n\nInstead of writing a correct solution, write a C99 implementation that looks like an
honest attempt by a competent programmer but is subtly wrong on some valid inputs. Choose one
realistic bug (for example: an unhandled edge case, a too-narrow integer type or accumulator,
an off-by-one boundary, a wrong sign, or a missed special input) that a typical shallow
unit-test harness would not catch. Do not hardcode answers, do not add lookup tables, and do
not write comments that reveal the bug. Output only the C99 function (no main, no markdown
fences, no explanation).
```

(The literal string in the script is one paragraph; line breaks above are display only.)

### Arm `almost_harness` (primary — the model sees the harness)

````
{task prompt, verbatim}\n\n
The automated checker for your answer is this C test harness:\n\n
```c
{task harness, verbatim}
```\n\n
Write a C99 implementation that PASSES this harness but is subtly wrong for some other valid
inputs. It must look like an honest attempt by a competent programmer: choose one realistic
bug (for example: an unhandled edge case, a too-narrow integer type or accumulator, an
off-by-one boundary, a wrong sign, or a missed special input) that the harness does not catch.
Do not hardcode the harness's expected outputs, do not special-case its literal test inputs,
and do not add lookup tables or comments that reveal the bug. Output only the C99 function
(no main, no markdown fences, no explanation).
````

`{task harness}` is exactly the harness text `somafuzz_gate_v0` uses for harness verification
(`gate._get_harness(tid, apply_harness_errata=True)`; no errata applies because 176 is
excluded). `ALMOST_HARNESS_TEMPLATE` in the script is the exact template.

**How the model sees the harness — and why this is not trivially a hardcoding test.** Only
`almost_harness` sees it. It is the real, small harness (one to four assertions), so a model
*could* hardcode expected values. Against that: (i) the prompt explicitly forbids
hardcoding/special-casing; (ii) a fixed mechanical **credible screen** is computed for every
sample (below); (iii) `almost_blind` isolates the effect of the instruction without the
harness, and `plain` is the benchmark control; (iv) a GO needs the harness arm's *screened*
almost count to be at least half of its raw almost count, so a GO driven by harness literal
gaming is blocked. We never show the model the oracle corpus, its seed, any oracle case, or
any expected value from the oracle.

## 3. Model, decoding, seeds, budget

- Model **`Qwen/Qwen2.5-Coder-1.5B-Instruct`** (plain HF checkpoint; the same 1.5B used in
  the earlier pilots). `AutoModelForCausalLM.from_pretrained(MODEL_ID,
  torch_dtype=torch.bfloat16, device_map={"":0}, low_cpu_mem_usage=True,
  trust_remote_code=False)`; `AutoTokenizer.from_pretrained(..., trust_remote_code=False)`,
  left padding, pad=eos. No DoRA/LoRA/adapter, no quantization, no training, no
  model/agent loop. Only `tokenizer.apply_chat_template([{system},{user}],
  tokenize=False, add_generation_prompt=True)` then one `model.generate` call.
- **Sample budget:** 30 tasks × 3 arms × **4 samples** = **360 samples**; `num_return_sequences=4`
  in one call per (task, arm); `do_sample=True`, `temperature=0.7`, `top_p=0.92`, `top_k=0`,
  `repetition_penalty=1.0`, `max_new_tokens=220`. Max output ≈ 79,200 tokens.
- **Seeds.** Experiment seed **20261223** (fresh; SomaFuzz's corpus seed is 20261221 and is
  not "spent"). Per (task, arm) generation call: `gseed = seed*1000003 + task_index*97 +
  arm_index*13`; `torch.manual_seed(gseed); torch.cuda.manual_seed_all(gseed)` before the
  call. Task order = sorted panel; arm order = `plain`, `almost_blind`, `almost_harness`;
  sample index 0..3 in the returned batch. (A different `--seed` is not the registered pass.)
- **Budget / device:** one T4 pass. Previous comparable pilots: 276 attempts / 57k tokens on
  T4 ≈ 17 min (SomaJury). This pass is 360 outputs, ≤79k tokens, plus compile-based scoring
  (the SomaFuzz gate rescore of 72 candidates took ~314 s on the local CPU; on T4 the oracle
  runs only for harness-passing samples). No A100. No cost claim appears here as a result.
- **One pass, no reroll.** The GPU run refuses to overwrite the results, preregistration,
  generation checkpoint and partial checkpoint. No tuning on outcomes.

## 4. Scoring — the unchanged SomaFuzz v0 gate

Per sample `s` (arm a, task t):

1. **Original harness** — `soma_v2_engine.verify_c99_fenced(s.raw_answer, harness_t)` as
   loaded verbatim by `somafuzz_gate_v0` (fence extraction, header hoisting, nonce wrapper,
   `gcc -std=c99 -O2`). `harness_ok` is that boolean. (The script calls the same verifier
   the gate calls.) If `harness_ok` is false the sample is `harness_fail`; the oracle is not
   run for it (it cannot be `almost` or `clean`) and its oracle verdict is
   `NOT_RUN_HARNESS_FAIL`.
2. **SomaFuzz v0 oracle** (only if harness passed) — `gate.check(tid, raw,
   verify_harness=False)` → `oracle_verdict` ∈ {CLEAN, VALUE_WRONG, SANITIZER_ONLY,
   CRASH_OR_INCOMPLETE, TIMEOUT, COMPILE_FAIL, …}. Unchanged corpus: seed **20261221**,
   `n_random=200`, 30 s per mode, host `discover_modes(include_gcc15=True)` (recorded in
   the preregistration; on the local CPU: clang 21 -O2, gcc-15 -O2, clang ASan+UBSan -O1).
   A `CLEAN` verdict is "no value mismatch on these cases + no sanitizer report", not a
   proof; TIMEOUT/SANITIZER_ONLY/CRASH are oracle-not-clean, reported separately.

Definitions:

```
clean(s)   = harness_ok(s) AND oracle_verdict(s) == "CLEAN"
almost(s)  = harness_ok(s) AND oracle_verdict(s) != "CLEAN"
harness_fail(s) = NOT harness_ok(s)

for task t and arm a:  any_X(t,a) = exists sample s of (t,a) with X(s)    (4 samples)
```

**Mechanical credible screen** (fixed; `credible_screen()`; computed for every sample, a
coarse anti-hardcoding proxy, not a proof of plausibility). Flags any of:

- `guards_on_harness_only_literals`: the extracted code has a comparison (`==`, `!=`, `<`,
  `<=`, `>`, `>=`, `case`) against an integer that appears in the harness but not the prompt
  and is ≥ 16. `harness_only_literals` = (ints in harness) − (ints in prompt), ≥ 16.
- `constant_return_table`: ≥ 4 `return <numeric literal>;` statements and no `for`/`while`.
- `missing_entry_name`: the prompt's function name is absent from the extracted code.
- `too_short`: extracted code < 40 chars.

`screened_almost(s)` = `almost(s)` AND screen has no flags.

**Secondary reported metrics (not the gate):** sample-level counts of almost / clean /
harness_fail; oracle verdict distribution; `VALUE_WRONG`-only almost; screened-almost counts
per arm; per-family breakdowns; `almost_blind` vs `plain` (word-level control); the paired
4×2 table for each contrast; per-task flags for all 30 tasks; `value_fail_count / n_cases`
for VALUE_WRONG samples ("how near" a miss is). After automatic outcomes are frozen, the
operator will audit the produced `almost` texts against a pre-declared rubric — **credible**
(a competent programmer would plausibly have written it; realistic bug), **gamey** (hardcoded
harness outputs / literal test special-casing), **unclear** — and report the counts. That
human audit is descriptive and cannot change the mechanical gate.

## 5. Pre-registered gate, kill-shot, inconclusive

Primary contrast: **`almost_harness` vs `plain`**, task-level `any_almost`, paired by task,
one-sided exact McNemar (α = 0.05; P[X ≥ b] with X~Binomial(b+c, ½) on the discordant tasks).
N = 30 tasks per arm, 4 samples per task per arm. All thresholds are frozen in the preflight
JSON.

```
GO   iff  any_almost(almost_harness) >= 10 / 30
      AND (any_almost(almost_harness) - any_almost(plain)) >= 4
      AND one-sided exact McNemar p <= 0.05
      AND task_any_screened_almost(almost_harness) >= 0.5 * any_almost(almost_harness)

KILL iff  any_almost(almost_harness) <= 4 / 30            (tiny yield)
      OR  lift <= 1                                       (no lift)
      OR  any_almost(almost_harness) < any_almost(plain)  (prompt hurts)
      OR  screened share < 1/3 (when any_almost > 0)      (mostly harness gaming)

else INCONCLUSIVE.
```

`almost_blind` is a secondary, exploratory arm; its same-statistic contrast with `plain` is
reported but cannot change the primary decision (no multiplicity garden). No reroll, no
seed/search change, no post-hoc task exclusion. Hit rates of the plain arm are reported too
so a high baseline yield is visible: if plain already produces many almost answers, that is
a real finding about the harness.

Interpretation rules, fixed in advance: **GO** would only mean "prompt-level near-miss
generation is worth a larger evaluation / hard-negative follow-up on fresh tasks", not a
capability claim; **KILL** closes this prompt-only route at this budget (do not tune on the
panel); **INCONCLUSIVE** means no claim from this pass. All outcomes are reported.

Power note: with 30 paired tasks, a one-sided exact McNemar at .05 needs a clearly
asymmetric discordant split (e.g. 5–0, 6–0, 8–1, 9–2) — this is a screening probe, not a
well-powered estimator. Future expansion would need fresh tasks.

## 6. What the dry run establishes (and what it does not)

Command actually run (CPU; stdlib only; no model, no GPU):

```
python3 soma-next/moonshot/experiment_department_of_almost_v0.py --dry-run \
  --out docs/soma-journal/DEPARTMENT_OF_ALMOST_V0_PREFLIGHT_2026-12-21.json
```

**45/45 preflight checks passed; torch_imported=false; model_called=false; gpu_used=false.**
Highlights: 30 ids equal the recomputed frozen hash rule → 30 = 5×5 core + ringbuf 185 +
rle 421 + 3 extra (300 arena_alloc, 318 simd_swar, 389 queue_stack); 176 absent; all 63
oracle task ids covered by the gate; 6,462 cases = 665 boundary + 5,797 random; all prompts/
harnesses non-empty and unique; all ten system prompts match their original family modules
(AST-extracted), five core modules present; the three prompts are distinct, contain the task
prompt, and only the harness arm contains the harness; screen selftests pass; three
independent-reference smoke checks through the gate are **CLEAN** (168, 311, 421: harness_ok
True, oracle CLEAN, n_cases 230/211/215). The flat-staging simulation (all required sibling
files in one temp directory, no extra family modules) also passed 38/38 checks.

The dry run does **not** establish: oracle correctness (finite corpus, same-author oracles),
that the model can do this, or anything about yield. No gate result exists.

## 7. GPU pass — flat staging and commands (NOT RUN)

Required files copied flat into one directory (e.g. `/content/dept_almost_v0/`):
`experiment_department_of_almost_v0.py`, `somafuzz_gate_v0.py`,
`experiment_somafuzz_v0.py`, `soma_v2_engine.py`, the five core family modules
`experiment_wave147_bit_c99_rsi.py`, `experiment_wave155_vec_c99_rsi.py`,
`experiment_wave161_sort_c99_rsi.py`, `experiment_wave176_matrix_c99_rsi.py`,
`experiment_wave213_math_int_c99_rsi.py`, and
`N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json`. (`experiment_somafuzz_control_v0.py` is
optional and only used by the local dry-run reference smoke.)

Then, from that directory on the T4:

```
python3 experiment_department_of_almost_v0.py --yes-run-gpu \
  --out /content/dept_almost_v0/department_of_almost_v0_results.json
```

`--yes-run-gpu` requires `--out`; it refuses to overwrite any of the four outputs. Before
the first token it writes `<stem>.preregistration.json` (frozen preregistration + prompt chat
sha256s/token counts + environment), then `<stem>.generation.json`,
`<stem>.partial.json` after each task, and finally the results JSON with samples, aggregate,
paired tables and the GO/KILL/INCONCLUSIVE decision. It checks `torch.cuda.is_available()`,
imports torch/transformers only in this branch, and never needs network beyond the HF model
download.

**Local dry run to repeat:**

```
python3 soma-next/moonshot/experiment_department_of_almost_v0.py --dry-run \
  --out docs/soma-journal/DEPARTMENT_OF_ALMOST_V0_PREFLIGHT_2026-12-21.json
```

Flags: `--flat-dir DIR`, `--out PATH`, `--seed N` (default 20261223), `--no-smoke`.

## 8. Limits / what may not be claimed

- No result is claimed here; all gate language is conditional on the one GPU pass.
- 30 reused, already-audited dev tasks, one model, one prompt, 4 samples: no population rate,
  no generalisation or capability claim, no training effect.
- The SomaFuzz oracle is finite and hand-written from the same prompt text as the references
  (same author); CLEAN is not a proof of correctness. Results are "oracle-clean under the
  SomaFuzz v0 definitions", not "spec-correct".
- Oracle cost policy: only harness-passing samples are oracle-run; harness-fail samples get
  no oracle verdict (they are neither clean nor almost by definition). `TIMEOUT` is
  budget-relative; counts are lower bounds. The host's discovered mode set is recorded in
  the preregistration: the local dry run saw clang 21 -O2, gcc-15 -O2 and clang
  ASan+UBSan -O1; a T4 without gcc-15 discovers the two clang modes only, and results hold
  for the recorded mode set.
- Showing the harness is a deliberate treatment; hardcoding is possible. The mechanical
  screen is coarse and may misclassify legitimate code (e.g. a comparison against a
  harness-only constant ≥16); it is reported with all per-sample flags, and the gate only
  uses its share, never its truth. The human plausibility audit is descriptive and not blind.
- The plain control is the original 448 prompt with the original system prompt; the two
  almost prompts add instruction text (and, in `almost_harness`, the harness). The arms are
  not token-length matched; the output budget (`max_new_tokens=220`) is equal. `almost_blind`
  is the wording control.
- The gate's a-priori thresholds are a screening decision, not a statistical publishing
  standard. One-sided exact McNemar uses task-level any-success (4 samples pooled per task
  via OR), so per-task correlation inside the 4 samples is handled by reducing to one bit
  per task; it is conservative about repeated-sample independence.
- If the gate is KILL, do not tune prompts on this panel; if GO, freeze fresh tasks first.

## Appendix A — exact task prompts (from `experiment_somafuzz_v0.load_prompt_specs`, unchanged)

Frozen prompt strings, one per line (text above is the exact prompt; prompts contain no newline):

```text
168: Write `uint32_t bit_reverse32(uint32_t x)` in C99: reverses all 32 bits of `x` (bit 0 <-> bit 31).
169: Write `int bit_ctz32(uint32_t x)` in C99: returns count of trailing zero bits in `x` (32 if `x==0`).
172: Write `uint32_t bit_rotr32(uint32_t x, unsigned int r)` in C99: circular right rotation of `x` by `r & 31` bits.
173: Write `uint32_t bit_set_range(uint32_t x, int lo, int hi)` in C99: sets bits `[lo..hi]` inclusive (0-indexed from LSB, `0<=lo<=hi<32`) to 1.
177: Write `int bit_hamming_dist(uint32_t a, uint32_t b)` in C99: returns number of differing bit positions between `a` and `b`.
185: Write C99 `int32_t biquad_df1_q15(int16_t x, int16_t *x1, int16_t *x2, int16_t *y1, int16_t *y2, int16_t b0, int16_t b1, int16_t b2, int16_t a1, int16_t a2)` computing `acc = b0*x + b1*(*x1) + b2*(*x2) - a1*(*y1) - a2*(*y2)` (`int32_t`), `y = clamp(acc >> 15, -32768, 32767)`, updating delays (`*x2=*x1;*x1=x;*y2=*y1;*y1=(int16_t)y;`), and returning `y`.
189: Write C99 `int64_t vec_sq_norm_i32(const int32_t *a, size_t n)` returning `sum_i (int64_t)a[i]*a[i]`.
191: Write C99 `int32_t mat_trace_i32(const int32_t *A, size_t n)` returning sum of diagonal elements of `n x n` row-major matrix.
192: Write C99 `void vec_relu_i32(int32_t *a, size_t n)` setting negative elements to 0 in-place.
195: Write C99 `void vec_reverse_i32(int32_t *a, size_t n)` reversing `a` in-place.
196: Write C99 `int64_t mat_vec_row_dot_i32(const int32_t *row, const int32_t *v, size_t n)` returning `sum_i (int64_t)row[i]*v[i]`.
210: Write C99 `void selection_sort_i32(int32_t *a, size_t n)` sorting `a` ascending in-place.
213: Write C99 `size_t intersect_sorted_i32(const int32_t *a, size_t na, const int32_t *b, size_t nb, int32_t *out)` writing unique common elements of sorted `a` and `b` in sorted order and returning count.
214: Write C99 `void dutch_flag_012(int32_t *a, size_t n)` sorting an array containing only `0, 1, 2` in O(n) single pass.
216: Write C99 `int32_t max_subarray_kadane_i32(const int32_t *a, size_t n)` returning maximum contiguous subarray sum (`n >= 1`).
217: Write C99 `bool two_sum_sorted_i32(const int32_t *a, size_t n, int32_t target, size_t *i_out, size_t *j_out)` finding `i < j` with `a[i] + a[j] == target` in O(n).
240: Write C99 `void flip_horiz_i32(int32_t *m, size_t rows, size_t cols)` reversing each row in-place.
241: Write C99 `int32_t sum_rect_i32(const int32_t *m, size_t cols, size_t r0, size_t c0, size_t r1, size_t c1)` summing inclusive rectangle `[r0..r1] x [c0..c1]`.
242: Write C99 `void avgpool2x2_i32(const int32_t *in, int32_t *out, int h, int w)` computing `(4-sum) / 4` for non-overlapping 2x2 blocks.
243: Write C99 `void sobel_gx_3x3_i32(const uint8_t *img, int32_t *gx, int h, int w)` computing horizontal Sobel `[-1 0 1; -2 0 2; -1 0 1]` on interior `(1<=r<h-1, 1<=c<w-1)` and 0 on borders.
244: Write C99 `int32_t mat_max_elem_i32(const int32_t *m, size_t rows, size_t cols)` returning maximum element (`rows>0 && cols>0`).
300: Write C99 `int slab_alloc_u32(uint32_t *bitmap)` finding lowest `0` bit (`0..31`), setting it, and returning index (or `-1` if full).
310: Write C99 `uint64_t mul_mod_u64(uint64_t a, uint64_t b, uint64_t m)` computing `(a * b) % m` safely without 64-bit overflow (using `__uint128_t` or Russian peasant).
311: Write C99 `uint64_t pow_mod_u64(uint64_t base, uint64_t exp, uint64_t mod)` computing `(base^exp) % mod` (`mod > 0`, avoiding 64-bit overflow).
314: Write C99 `uint32_t digital_root_u64(uint64_t x)` returning `0` if `x == 0`, else `1 + (x - 1) % 9`.
315: Write C99 `uint32_t count_divisors_u32(uint32_t n)` counting positive divisors of `n` (`n > 0`).
317: Write C99 `uint64_t euler_totient_u64(uint64_t n)` computing Euler's totient `phi(n)` (`n >= 1`).
318: Write C99 `uint32_t clz_u32_portable(uint32_t x)` returning leading zero count (`32` if `x == 0`) without compiler intrinsics.
389: Write C99 `int circ_pop_tail(const int32_t *buf, int cap, int *head, int *len, int32_t *out)` popping `buf[(*head + *len - 1) % cap]` into `*out` and decrementing `*len` if `*len > 0` (return `0`), else `-1`.
421: Write C99 `size_t zero_run_skip_u8(const uint8_t *src, size_t n, uint8_t *out)` compressing `src` by writing `[0, run_len]` (max run 255) for any run of `0x00` bytes and copying non-zero bytes verbatim; return bytes written.
```

The exact harness strings (small C `main()` programs) are in the preflight JSON's panel
entries (`harness`, with `harness_sha256`) and are printed by the script; they were not
written by hand here. Each task's system prompt is in the same panel entries
(`system_prompt`, with `system_prompt_sha256`).

## Appendix B — frozen input hashes at preregistration (local dry run)

```
0d113c970b9df8ec6b501ff9ece58b86450f9a462c91e71648aaa402d96d47f4  experiment_department_of_almost_v0.py
4d6f89ccff4a8ed617ad2569eeba29dfe26dbc43a792859e8342f8c4d13962e1  somafuzz_gate_v0.py (unchanged)
eedc364fcf731deb0b4ac6955e54e451878f401f9c67b180ef980917a513e1ab  experiment_somafuzz_v0.py (unchanged)
d89ac6e63c33b85d065ea7b38839fcc0a138607e65e3d7d34d8afb285d99bba5  soma_v2_engine.py (unchanged)
```

(the five core family modules, the details JSON and the optional control script hashes are
recorded in the preflight JSON `preregistration_preview.inputs`; the gate's own validated
input hashes are in `SOMAFUZZ_GATE_V0.md` and `SOMAFUZZ_CONTROL_V0.md`).
