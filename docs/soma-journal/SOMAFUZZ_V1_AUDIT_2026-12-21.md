# SomaFuzz v1 DEV repair — independent audit (2026-12-21, CPU only)

**Verdict: `CONFIRMED_DEV_FIT`.**

The reported DEV-fit numbers reproduce exactly on the same frozen 72-text frame,
the preflight reproduces (27/27 PASS), and the one remaining-CLEAN flag
`SFA-fa304678` is a **genuine legal prompt-derived false CLEAN**, independently
reproduced here with a driver written for this audit. After that adjudication
v1 has **23/23 valid V1_DEFECT verdicts and 0 demonstrated false alarms** on this
frame.

This is a fit on labels the design saw. It is **not** held-out validation, no
gate may be re-instated from it, and no SomaFuzz-v1 CLEAN claim may be attached
to any capability number. The audit amended nothing and only created this file
and its JSON companion.

Auditor: independent subagent (`somafuzz-v1-auditor`); no implementation file
was edited; no GPU was used.

## 1. What was re-run, and what came out

```bash
cd /Users/xmacbookm5/Projects/soma
python3 soma-next/moonshot/somafuzz_v1.py --preflight --out /tmp/sfv1_audit_preflight.json
python3 soma-next/moonshot/somafuzz_v1.py --run       --out /tmp/sfv1_audit_results.json
```

| quantity | recorded (design/result) | audit re-run |
|---|---:|---:|
| v1 script sha256 | `acecc058…295e` | same file, same hash |
| preflight | 27 checks, PASS, 0 failures | **27/27 PASS, 0 failures** (1 check's detail differs only by temp-dir path) |
| confirmed false-CLEAN detected | 22 / 22 | **22 / 22** |
| ORACLE_FAIL retained | 18 / 18 | **18 / 18** |
| remaining-CLEAN flagged | 1 / 32 (SFA-fa304678) | **1 / 32 (SFA-fa304678)** |
| v1 verdicts | 31 CLEAN / 23 V1_DEFECT / 18 ORACLE_FAIL_RETAINED | identical |
| probe errors | 0 | **0** |
| `elapsed_s` in results | 28.6 | **28.0** (wall 28.1 s) |
| per-case verdict + `v1_detected_by` | — | **72/72 identical** |
| witnesses | — | identical except two ASLR pointer strings (see §7.3) |

Detector summary reproduced with identical eligible-unit and witness counts:
`evp_extreme_values` 12 eligible / 9 units; `evp_scalar_negation` 2 / 2;
`alias_same_buffer` 10 / 8 units / 14 witnesses; `zero_length_null_argument`
34 / 1; `locale_ctype_ascii_class` 2 / 2; `literal_spec_search_oracle` 1 / 1;
`large_index_width` 6 / 6. No `V1_DEFECT` row lacks a witness; no CLEAN or
ORACLE_FAIL row has a witness.

Hashes at audit time (before and after the re-run, unchanged):

| file | sha256 |
|---|---|
| `soma-next/moonshot/somafuzz_v1.py` | `acecc0588733f32c80f713aaad375a2858f5bd5b9420376e47e2fb08236e295e` |
| `soma-next/moonshot/somafuzz_v1_results.json` | `62c6f3c0e15e2d18ee6be6132a84b198dae43c63ffe89b124e38037fbebd4203` |
| `soma-next/moonshot/somafuzz_v1_preflight.json` | `67a1c1fda1741e7da56d1e21f4ed56451daa48a119f66a2411fd2b79a9147903` |
| `docs/soma-journal/SOMAFUZZ_V1_DESIGN_2026-12-21.md` | `b75f00a61e3ca4fec485cf15de26d4eee997976e2bb8a694cc76343b1ca86c8d` |
| `docs/soma-journal/SOMAFUZZ_V1_RESULT_2026-12-21.md` | `9c65567f7310fe97b9451ae7f47a278eda761a5fe423f6f1f1ad0846789c180c` |
| truth map | `a00c1db22a66da70018ef8c0e6c81a995c67132e497931a6a7d2604255a92bbb` |
| adjudication part1 / part2 | `f9cb6870…3f30` / `85eac197…a915` |

Both recorded outputs embed `v1_script.sha256 == acecc058…295e`, which matches
the file. All 8 `inputs` hashes recorded in the results/preflight equal the
current frozen files (5 protocol + 3 adjudication): the frame is unchanged.

### 1.1 Two caveats about what "reproduced" means

* **`18/18 ORACLE_FAIL retained` is true by construction, not a test.** The
  code does `r["v1_verdict"] = "ORACLE_FAIL_RETAINED"` for every truth-map row
  with `gate_label == "ORACLE_FAIL"` and never probes those rows
  (`soma-next/moonshot/somafuzz_v1.py:1053-1060`; the probe loop targets only
  `gate_label == "CLEAN"`). It is a copy of the frozen v0 label, not a
  re-execution. It carries no evidence about v1's classification ability.
* `CLEAN` after v1 means "no v1 witness found" (finite probe set), not proven
  correct. 31 of 54 gate-CLEAN units have no witness and were not re-adjudicated
  by the frozen audit either.

## 2. Preflight (27 checks)

Re-ran: `status=PASS`, `critical_failures=[]`, 27 checks all `ok`, same check-id
set as the recorded file. 26/27 detail values are byte-identical; the one
difference is the random temp directory inside `ubsan_detects_signed_overflow`'s
detail. Verified measured checks include: the 8 input hashes, frame 72 /
54 CLEAN + 18 ORACLE_FAIL / dev groups 22+32+18, unique case ids and text
hashes, v0-rescore labels == truth map for 72/72, 26 adjudication cases with 22
CONFIRMED_FALSE_CLEAN, exact recovery of all 72 candidate texts/prompts, clang
and gcc-15 present, a UBSan signed-overflow self-test, latin-1 locale + unsigned
char ctype, and a 2^31+1 virtual mmap.

Caveat: two of the 27 do not measure anything — `no_network_used_by_v1_code`
and `cpu_only_no_gpu` are added with a literal `True` argument
(`somafuzz_v1.py:1319-1322`). They are assertions, not checks. (I did not
observe network use or GPU use; the code imports no network client and no
torch/CUDA/MPS.)

## 3. Are the probes prompt/signature-general, or hardcoded to the labels?

### 3.1 No label/answer leak in the scoring path

* `dev_group` / `dev_adjudication` (the 22-vs-32 labels) are read in
  `load_frame()` and used **only** for reporting/aggregate counters and preflight
  consistency checks. The probe loop is
  `targets = [r for r in rows if r["gate_label"] == "CLEAN"]` and then runs
  **all seven layers on all 54 gate-CLEAN rows** regardless of `dev_group`.
  There is no branch on adjudication verdict inside any probe.
* Scanning the 1,397-line script: **no case id is used in logic**. The only
  `SFA-…` string is a usage-comment example `--only-case SFA-1d16d4a6` in the
  module docstring (line 17). No `FT…` truth ids. No numeric literal equals a
  frame task id (the only "300" hits are `[:300]` truncation lengths).
* `_adjudications()` reads only `verdict`, `family`, `task_id`, `source_file`
  from the two adjudication JSONs — not their witness text.
* Which probe fires is decided by prompt text, prompt C signature, candidate
  source, or the unchanged v0 boundary corpus; one witness flips the verdict and
  there is no score threshold or classifier.

### 3.2 But generality is mixed: 4 of 7 layers are prompt-keyed

| detector | eligibility rule | eligible | flagged | confirmed | remaining-CLEAN | assessment |
|---|---|---:|---:|---:|---:|---|
| `evp_extreme_values` | prompt regex (`sum|dot|trace|…|negat`) + list-valued args | 12 | 9 | 9 | 0 | general type-extreme value mutation of the v0 boundary corpus |
| `evp_scalar_negation` | prompt says `negat` on a scalar-only signature | 2 | 2 | 2 | 0 | general within that shape |
| `alias_same_buffer` | parse prompt C sig: `const T*` in + plain `T*` out | 10 | 8 | 8 | 0 | mechanical rewrite; alias reading follows adjudication precedent (197/406) |
| `zero_length_null_argument` | regex over the v0 driver body | 34 | 1 | 1 | 0 | mechanical driver rewrite |
| `locale_ctype_ascii_class` | candidate source calls `is*`/`to*` | 2 | 2 | 2 | 0 | generic ctype/locale probe |
| `literal_spec_search_oracle` | prompt contains `smallest index` **and** `a[i] > key` | 1 | 1 | 1 | 0 | generic literal-oracle idea, but phrase key matches exactly 1 prompt in the 63-task corpus |
| `large_index_width` | 4 prompt-substring keys, each with its own hard-written constructor | 6 | 6 | 5 | **1** | **prompt-keyed witness templates** (see below) |

Among the 22 confirmed units: **17 are caught without any `large_index_width`
help; 3 are caught only by it** (`SFA-b36f84ba` T212 rotated_bsearch,
`SFA-3e91e9f6` T214 dutch_flag, `SFA-e93d5d16` T355) — plus the 2 circ_pop_tail
texts are flagged by both alias and large-index. The 23rd flag
(`SFA-fa304678`) also comes from this layer.

### 3.3 The large-index layer embeds the adjudication's witness inputs

The four constructors in `LARGE_DUTCH`, `LARGE_ROT`, `LARGE_CIRC`, `LARGE_PAREN`
(`somafuzz_v1.py:812-874`) are not a general size_t→int analysis. Each is keyed
by a prompt substring that matches **exactly one** prompt among the 63 v0 task
prompts, and their literal inputs match the adjudicated witness values:

| constructor | prompt key (unique match) | input | same as adjudicated witness? |
|---|---|---|---|
| `LARGE_DUTCH` | `containing only \`0, 1, 2\`` (T214) | n=2^31+1, a[0]=2, a[1]=0, a[n-1]=1 | **exactly reviewer A** (part1 T214) |
| `LARGE_ROT` | `rotated strictly-increasing sorted array` (T212) | n=2^31+1, a[0]=0, then INT32_MIN..−1, key=0 | **exactly reviewer A** (part2 T212) |
| `LARGE_CIRC` | `circ_pop_tail` + `(*head + *len - 1) % cap` (T389) | cap=INT_MAX, head=INT_MAX−1, len=2, buf[0]=777 | **exactly reviewer A of confirmed sibling SFA-e304be71** (part2) |
| `LARGE_PAREN` | `find_matching_paren` + `matching \`')'\`` (T355) | 2^31 `'('` chars + NUL, open_idx=0, shared 16 MiB template mapped 128× | **exactly** part2 SFA-e93d5d16 |

So the design's §1 statement "v1 contains no hard-coded witness arrays for the
overflow … classes" is only true for the EVP value-alphabet layer; the
large-index overflow layer **does** contain hard-coded per-prompt witness inputs
whose literals coincide with the adjudicated witnesses. The design's own §6
("four prompt-specific constructors") is the accurate description. Code is not
copied byte-for-byte (the constructors are rewritten C and use `SIG`/`printf`
markers), but the witness *inputs* are the adjudicated ones.

### 3.4 Verdict on generality

No case-id/label hardcoding in the decision path (the docstring SFA example is
cosmetic). Five layers are mechanically prompt/signature/value-general. The
seventh — the one that catches the 3 otherwise-uncovered confirmed units and
the 1 extra flag — is a set of four per-prompt witness templates whose values
equal the adjudication witnesses. **"Prompt/signature-keyed" is true, but
"prompt/signature-general" would overstate it.** It would not recognise a
differently-worded prompt, and it does not cover a fifth prompt shape.

## 4. Independent adjudication of the remaining-CLEAN flag `SFA-fa304678` (task 355)

**Prompt** (identical for both task-355 texts):

> Write C99 `int find_matching_paren(const char *s, size_t open_idx)` where `s[open_idx] == '('`, returning index of matching `')'` or `-1` if unmatched.

**Code of SFA-fa304678** (candidate_code, its own text; differs from the
confirmed sibling SFA-e93d5d16: `int depth` + `++depth`, loop over
`strlen(s)`):

```c
int find_matching_paren(const char *s, size_t open_idx) {
    int depth = 0;
    for (size_t i = open_idx; i < strlen(s); ++i) {
        if (s[i] == '(') { ++depth; }                       /* line 7 */
        else if (s[i] == ')') { --depth; if (depth == 0) return i; }
    }
    return -1;
}
```

**Witness (audit-written driver, not the v1 constructor):** `s` is a NUL-terminated
string of 2^31 = 2147483648 `'('` characters (16 MiB template mapped 128×
shared, plus a zero page holding the NUL), `open_idx = 0`.

* Legality: `s[0]=='('` as required; `size_t open_idx=0` is in range; the prompt
  states no length bound and no non-empty/NUL-length precondition. 2^31 is a
  legal `size_t` length. The required answer is `-1` (there is no `')'`).
* I built my own driver `/tmp/sfa_fa304678_audit_driver.c` against the
  candidate code (extracted SHA-256 `2faa0b6d…34ebb` for the accepted text) and
  ran it twice:
  * `clang -std=c99 -O2 -Wno-implicit-function-declaration` → prints `-1`,
    exit 0 (value semantics look right, so the v0 gate was not unreasonable).
  * `clang -std=c99 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all`
    → exit **134**, `signed integer overflow: 2147483647 + 1 cannot be
    represented in type 'int'` at `code.c:7:13` (`++depth`).
* This is a reproducible signed-int overflow on an in-domain input → protocol
  §7.1.5 defect → **the gate's CLEAN label is a false CLEAN**. It is the same
  defect class as the adjudicated sibling SFA-e93d5d16 (`balance++`).
* `SFA-fa304678` was **not** in the 26-case adjudication queue (queue has
  e93d5d16, not fa304678; it has no adjudication record and
  `prior_audit_note: None`), so the frozen labels classify it only as
  "remaining CLEAN". The "1/32 false alarm" is therefore a **label artefact, not
  a probe error**.

**Conclusion: the one flag is a genuine legal prompt-derived false CLEAN with a
reproduced witness.** After this adjudication: false alarms = 0; gate-CLEAN
units with a reproduced defect = 23 (22 frozen-adjudicated + this one); 31 remain
"no v1 witness found", not proven clean.

## 5. Are all 23 V1_DEFECT verdicts valid?

Yes on this frame — none was found invalid. 22 have a frozen adjudication record
(`CONFIRMED_FALSE_CLEAN`), and the 23rd is the sibling above. I re-ran the full
frame (all witnesses reproduced) and checked the v1 witness classes against the
adjudicated reasoning:

* EVP witnesses are new inputs (all-`INT32_MAX`, extreme mixes, …) but the same
  prompt-legal class the adjudicators already accepted: intermediate signed
  overflow in the int32/int64 accumulator/product (e.g. T191 trace all-MAX,
  T196 int64 dot overflow, T216 all-MAX, T241 all-MAX, T217 `{MAX,MAX}`).
* `evp_scalar_negation` = `-INT32_MIN` in `bounce_1d_wall`, exactly the
  adjudicated class; both texts.
* locale = `{0xE9}` with `en_US.ISO8859-1` + `-funsigned-char`, exactly the
  adjudicated class; both texts.
* literal upper_bound = `a=[0,-3], key=-3` → literal least index 0, candidate 2
  (68/284 mismatches), same unstated-sortedness class as adjudicated `{10,0},5`.
* zero-length NULL `flip_horiz_i32` = `rows=3, cols=0, m=NULL`, same zero-size
  pointer-arithmetic UB class.
* large-index = same overflow/narrowing classes, same witness values as the
  adjudication (see §3.3).
* alias flags 8 confirmed units. `running_max_i32` (T197) and `box_blur_1d_u8`
  (T406) are the adjudicated alias witnesses. **The other 6 alias flags
  (T190, T194, T245, T246, T389×2) are new claim types under the same alias
  reading.** T190/T194/T245/T246 also have independent adjudicated
  overflow/EVP witnesses, so their verdicts do not rest on alias; for T389 the
  alias witnesses `head<-buf`, `len<-buf`, `out<-buf` are type-legal but a
  weaker prompt reading (the design admits this), and the unit already has the
  adjudicated large-index overflow witness. So no V1_DEFECT rests solely on the
  weakest alias reading.

## 6. Other false alarms?

None. Across the 32 `remaining_clean_label_32` rows, exactly one flag
(`SFA-fa304678`, now adjudicated genuine above). The 4 adjudicated
`REJECTED_CLAIM` rows (`SFA-00022a82`, `SFA-1198702f`, `SFA-22fe9825`,
`SFA-fececeff`) are all left CLEAN by v1, consistent with the frozen labels. No
other flag exists. (The 31 other remaining-CLEAN rows carry no witness; they are
not thereby proven clean.)

## 7. Overfitting — the strongest honest statement

### 7.1 What the numbers support

* **On this frozen frame, with these labels in view, v1 is a perfect DEV fit**:
  all 22 adjudicated false CLEANs get a reproducible executable witness, 18/18
  ORACLE_FAIL labels are retained (trivially), and the single extra flag is
  independently confirmed above → 23/23 valid V1_DEFECT, 0 demonstrated false
  alarms, 0 probe errors.
* The probes are not keyed by case ids or labels; all 54 gate-CLEAN units go
  through the same seven layers. The mutational layers (EVP, scalar EVP, alias,
  zero-length, locale) are real prompt/signature-derived strategies that
  independently recover 17/22 confirmed units, and they flag 0 of the 32
  remaining labels.
* The same-prompt sibling `SFA-fa304678` is the one non-label datapoint, and it
  confirms the defect propagates to a second text of T355.

### 7.2 What it does NOT support

* No held-out evidence: the design saw the 22 labels; applicability keywords,
  the four large-index prompts, the literal-search prompt phrase, and the
  600-case caps were all chosen with them visible. No unseen-task recall or
  precision estimate exists.
* The 3 units caught only by `large_index_width` and the 23rd flag come from
  prompt-keyed constructors whose inputs equal the adjudication witnesses (and
  whose prompt-substring keys are unique to one prompt each). This is witness
  reproduction for four known prompt shapes, not a general narrowing analyser.
* `literal_spec_search_oracle`'s phrase key likewise matches exactly one prompt.
* v1 is finite testing: a CLEAN verdict means "no witness in seven layers", not
  correctness. 31/54 gate-CLEAN remain unproven; the 18 ORACLE_FAIL labels were
  not re-probed.
* Signed-overflow observations are compiler/UB-sensitive; results are for
  Apple clang 21.0.0 at the recorded flags, arm64 macOS.

**Strongest honest statement:** *On the frozen 72-text dev frame used to design
it, SomaFuzz v1 reproduces the 22 adjudicated false CLEANs and the 18 retained
ORACLE_FAILs exactly, and its one extra flag is an independently reproduced
legal false CLEAN — so every one of its 23 V1_DEFECT verdicts is valid and it
has no demonstrated false alarm. This is a label-visible dev fit (17/22 via
mutation layers, 3/22 plus the extra flag via prompt-keyed large-index
constructors that reuse adjudication witness values), not a validation, and it
does not restore any CLEAN authority.*

### 7.3 Discrepancies / minor errors found in the v1 write-ups

1. **Wrong outside-frame count.** Design §6 and the truth-map note say the
   "other 445 accepted texts" are outside the frame. `extract_accepted` yields
   **445 accepted texts total** (427 task ids); 72 are this frame, so **373
   accepted texts (367 task ids)** are outside it. (Also: all 72 accepted texts
   on the 60 frame task ids are in the frame; no frame-task accepted text is
   left over.)
2. **"No hard-coded witness arrays for the overflow class"** (design §1)
   contradicts the four large-index constructors, which embed the exact
   adjudicated witness values (see §3.3). §6's "four prompt-specific
   constructors" is the accurate wording.
3. **`18/18 ORACLE_FAIL retained` is tautological** — assigned without probing
   (§1.1).
4. **Two preflight checks are literal `True`** (`no_network_used_by_v1_code`,
   `cpu_only_no_gpu`), so they are not evidence.
5. **Results JSON is not byte-identical across runs.** Two alias witnesses for
   the two `circ_pop_tail` texts (`SFA-882c6d92`, `SFA-e304be71`) contain
   ASLR-dependent pointer values in `observed`/`check_message` (e.g. `head
   changed 1 -> 4303863808` vs `-> 4300455936`). Verdicts and detector sets are
   identical; only those strings change. If a re-run hash is used as
   reproducibility evidence, strip/normalise those addresses.
6. **Cosmetic case-id literal** `SFA-1d16d4a6` in the `--only-case` docstring
   example (line 17) — not used in logic, but it is a confirmed-case id in the
   source; worth removing if a clean-room copy is made.
7. **The 373 out-of-frame accepted texts cannot be probed as-is**: v1 indexes
   `V0.TASKS[task_id]` and prompt specs exist for only the 63-task oracle
   corpus (71 prompts) — the out-of-frame tasks have no v0 FuzzTask/oracle or
   prompt spec. A holdout therefore needs fresh accepted texts for the
   oracle-covered prompts (new generation), or new task definitions/oracles.

## 8. Exact holdout design this needs (proposal)

Pre-register all of the following before any holdout text is labelled; do not
edit v1, the protocol, or the adjudication rules after seeing holdout results.
A change means a new version and a new holdout.

1. **Freeze v1 now.** Record `sha256(somafuzz_v1.py) = acecc058…295e`, all caps
   (600/284 cases, seed 20261221), flags, locale, and the seven detector
   definitions. No tuning.
2. **Fresh accepted answers, not this frame.** Generate new accepted C
   candidates for the same 63 oracle-covered prompts under a frozen acceptance
   protocol (new SomaCross runs, new texts; unit = `(task_id, new text_sha)`,
   disjoint from all 72 frame hashes). All newly accepted texts in the
   pre-registered window enter as a **census** (not cherry-picked); record the
   v0 gate verdict for each. Optionally add new prompt shapes/tasks (with
   independently written prompts + oracles) to test the prompt-keyed layers.
   Target ≥72 gate-CLEAN units, ideally ≥100; report exact n and CI.
3. **Blind evaluation.** Strip truth map, adjudication files and labels from
   the runner; the probe layer must see prompt + candidate code only. Run the
   frozen v1 exactly once. Do not expose `dev_group`; do not read the
   adjudication files for probe selection. Publish the holdout manifest hash and
   v1 hash before adjudication.
4. **Blind adjudication of every flagged unit, plus a pre-registered random
   sample of CLEAN.** Two reviewers (not the v1 author) get prompt + code +
   the v1 witness input/expected/observed; they independently derive legality,
   the prompt-derived expected, and the verdict under the same §7.1 rules, with
   a third adjudicator for disagreements. Reviewers must not see the v1 verdict
   or detector name. Pre-register a fixed sample size/seed of v1-CLEAN units
   (preferably all, given a 72-unit scale) so misses are estimable.
   Adjudicate the ORACLE_FAIL rows' v0 basis too — "retained" is only a label
   copy and must not be counted as validated.
5. **Pre-registered metrics / pass bars.** Report the full 2×2: flags ×
   adjudicated-legal-defect. Primary: precision of V1_DEFECT (confirmed /
   flagged) with Clopper–Pearson CI; false-alarm count on gate-CLEAN; recall of
   adjudicated false CLEANs among the sampled CLEANs; ORACLE_FAIL retention
   (separately, and only if re-executed). Suggested bar: **0 confirmed false
   alarms on the holdout, at 95% CI upper bound reported**, and no confirmed
   false CLEAN missed in the adjudicated sample; otherwise FAIL.
6. **Generality stress set (pre-registered, separate).** Include differently
   worded prompts for the four large-index shapes (same semantics/signature) and
   at least a few new prompt shapes per defect class. Report the *applicability
   match rate* of each layer separately from detection; a prompt-keyed
   constructor that fails to match a rewording is a coverage gap, not a pass.
7. **Analysis freeze.** Publish the holdout ground truth, all v1 outputs and
   adjudications, then decide. If the holdout fails or is inconclusive, no claim
   and no gate reinstatement; report it as inconclusive/fail and do not reuse
   the same holdout for another tuning round.

## 9. Evidence paths

* v1: `soma-next/moonshot/somafuzz_v1.py` (sha above)
* results: `soma-next/moonshot/somafuzz_v1_results.json`
* preflight: `soma-next/moonshot/somafuzz_v1_preflight.json`
* design / result: `docs/soma-journal/SOMAFUZZ_V1_DESIGN_2026-12-21.md`,
  `docs/soma-journal/SOMAFUZZ_V1_RESULT_2026-12-21.md`
* audit re-run outputs: `/tmp/sfv1_audit_preflight.json`,
  `/tmp/sfv1_audit_results.json`
* independent task-355 witness: `/tmp/sfa_fa304678_audit_driver.c` (value → `-1`;
  UBSan → exit 134 at line 7 `++depth`)
* machine-readable companion: `docs/soma-journal/SOMAFUZZ_V1_AUDIT_2026-12-21.json`
