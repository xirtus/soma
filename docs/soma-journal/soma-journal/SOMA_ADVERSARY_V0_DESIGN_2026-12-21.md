# SomaAdversary v0 — oracle-guided boundary/mutation falsifier at equal budget

**Date:** 2026-12-21. **Status:** new CPU-only pilot result (post-audit moonshot #2,
[NEXT_MOONSHOTS_POST_AUDIT_2026-12-21.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/NEXT_MOONSHOTS_POST_AUDIT_2026-12-21.md)
section 3 item 2). No model was called, no Colab/GPU was used, and no existing file was
modified. New files only: this report,
[experiment_soma_adversary_v0.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_soma_adversary_v0.py),
[soma_adversary_v0_results.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/soma_adversary_v0_results.json),
[soma_adversary_v0_pilot.log](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/soma_adversary_v0_pilot.log),
[soma_adversary_v0_preflight.log](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/soma_adversary_v0_preflight.log).

**Bottom line — the pre-registered gate is KILL.** At an equal cap of 64 case
evaluations per candidate (203 accepted C answers from the three SomaFuzz corpora),
the adaptive boundary/mutation search found **27** value-wrong accepted answers and the
fixed-random SomaFuzz baseline found **24** — a **1.125x** lift, far short of the
pre-registered **>= 2x** (would need >= 48). The 30-reference false-rejection block was
**30/30 PASS**, so the oracle/validity side of the gate passed; the lift did not. The
two fixed-corpus sensitivity baselines bracket the result (23 and 29), so no choice of
baseline makes the 2x threshold.

| arm (all: 64-evaluation cap, same 8 shared seeds) | value-wrong accepted answers found | of which published VALUE_WRONG | new vs published audit | lift vs primary |
|---|---:|---:|---:|---:|
| **adaptive** oracle-guided boundary/mutation | **27** | 27 | 0 | — |
| **sf_randgen** (primary fixed-random: fresh SomaFuzz random-generator cases) | **24** | 22 | 2 | 1.125x |
| sf_corpus_sample (uniform sample of the fixed SomaFuzz corpus) | 23 | 23 | 0 | 1.174x |
| sf_corpus_prefix (boundary-first prefix of the fixed SomaFuzz corpus) | 29 | 29 | 0 | 0.931x |

- **The shared 8 seeds already find 18 candidates** (all arms see the same seeds).
  Counting only the 56 *extra* evaluations beyond those seeds: adaptive +9,
  sf_randgen +6, sf_corpus_sample +5, sf_corpus_prefix +11. So the mutation arm does
  beat fixed-random on the extra budget (9 vs 6, 1.5x) — but not by the pre-registered 2x.
- **Gate (pre-registered):** adaptive found >= 2 x fixed-random found **and** refs pass
  >= 29/30. Adaptive 27, sf_randgen 24, required 48 → **not met → KILL**.
- **False-rejection control: 30/30 PASS** (10 v0 control refs + 10 v0.1 refs + 10
  v0.2 refs; the three known-bad SX2-01 v0.2 references are excluded, not counted).
  All 30 completed the same adaptive search without a single mismatch.
- **Adaptive coverage:** all 12/12 v0 value-wrong, 7/8 v0.1, 8/11 v0.2 published
  VALUE_WRONG answers. It missed 4 `is_prime` answers (v01:SX1-02/base;
  v02:SX2-16/base, /coverage, /invariant).
- **A new finding came from the baseline, not the adaptive arm:** sf_randgen produced
  concrete value mismatches for two v0.2 answers the published audit had marked
  TIMEOUT — `SX2-03/base` and `SX2-03/invariant` (`sum_multiples`), e.g.
  `(12188391304578389918, 12014443226443994010)` → oracle 12014443226443994010,
  candidate 17596585605622430414. So the observed value-wrong set rises from 31 to at
  least **33 / 203**; the published 31-value-wrong count is a lower bound, not the truth.
- **One discarded first pass is reported below.** It reported 34 adaptive "finds" with
  8 audit-clean "new" candidates; all 8 came from out-of-domain mutations (broken shape
  relations, an `int32_t` answer beyond its declared type, duplicate keys in a
  strictly-increasing rotated array) and vanished after validators were tightened and
  the entire pilot was rerun from scratch. The numbers above are from the fixed run
  only. This is also the main lesson for any follow-up: boundary mutations need
  prompt-domain/precondition guards as much as they need a bigger budget.

## What was read and what was not changed

Read-only inputs:

- the three SomaFuzz results /
  [v0](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somafuzz_v0_results.json),
  [v0.1](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somafuzz_v01_audit_results.json),
  [v0.2](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/somafuzz_v02_audit_results.json)
  — candidate texts, audit verdicts, witnesses;
- the three audit modules (imported read-only via importlib — their oracles,
  generators, drivers and candidate extraction are reused verbatim):
  [experiment_somafuzz_v0.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somafuzz_v0.py),
  [experiment_somafuzz_v01_audit.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somafuzz_v01_audit.py),
  [experiment_somafuzz_v02_audit.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somafuzz_v02_audit.py);
- accepted texts: re-extracted exactly as the audits did — v0 from
  `n1_01_somacross_full448_results.json` via `extract_accepted` (all 72 C accepted
  texts on the 63 oracle tasks); v0.1 / v0.2 from the `final_raw` of the
  `pass == 1` C answers (52 and 79);
- reference control: `experiment_somafuzz_control_v0.REFERENCES` (63) and the
  `reference_solution_c` of the v0.1 (80) and v0.2 (120, of which 117 are known-clean) task JSONs;
- prompts for the domain reasoning: v0 prompt specs (`load_prompt_specs`) and the
  v0.1/v0.2 task JSON prompt fields.

`harness_c` is never compiled or used by any oracle. No candidate score is changed.

## Corpus and pre-registered protocol

**Corpus (fixed before the final run):** 203 accepted C answers = **72** (v0, 60 tasks
with accepted answers) + **52** (v0.1, 80 C tasks) + **79** (v0.2, 120 C tasks), on 263
task-oracles. Published audit verdicts: 12 / 8 / 11 = 31 VALUE_WRONG (plus 2 TIMEOUT
that this run shows to be value-wrong; plus SANITIZER_ONLY etc. not counted here).
All 203 compile: 195 with `clang -O2`, 8 GNU-extension graph answers with `gcc-15 -O2`
(the same fallback the audits recorded).

**Equal budget.** Each arm gets an equal **cap of 64 case evaluations per candidate**
(a case evaluation = one input executed against the candidate and compared with the
Python oracle). Both every arm's randomness and its starting data are fixed:
deterministically (`sha256("somadversary-v0|20261221|...")`). Every arm's first 8
evaluations are the **same 8 shared seed cases** (a deterministic sample of that task's
published SomaFuzz boundary corpus; the same sample for all arms and all candidates
of a task). The remaining 56 evaluations are:

- **adaptive** — 7 batches of 8 oracle-guided mutations (details below);
- **sf_randgen** (primary) — 56 fresh cases drawn from the SomaFuzz random generator
  (`gen` / `make_cases`, seeded), i.e. the same generator as the audit's `rand` cases;
- **sf_corpus_sample** — 56 cases sampled uniformly without replacement from the
  published fixed SomaFuzz corpus (this includes its boundary cases);
- **sf_corpus_prefix** — the boundary-first prefix of the published fixed corpus
  (the strongest baseline; this is "SomaFuzz as published, truncated to the budget").

All arms are deterministic and restart from the same seed; runs do not share state.
Both baselines and adaptive stop a candidate on its first witness (so adaptive's
actual answered-evaluation total, 11,537, is below its cap; the static arms total
12,594 / 12,533 / 12,501 answered evaluations; total eval counts differ only by
early stopping, the per-candidate cap is 64 for all four).

**Gate (pre-registered, single primary comparison):**
`adaptive_found >= 2 * sf_randgen_found` **and** the reference block passes >= 29/30 —
otherwise **KILL**. The two other fixed baselines are reported as sensitivity only.

**Reference control block (30).** Deterministic 30-task block, one ref per entry of
a strided sorted list per corpus: 10 of the 63 v0 control references, 10 of the 80
v0.1 `reference_solution_c`, 10 of the 117 known-clean v0.2 references. The three
`SX2-01/base|invariant|coverage` v0.2 references are excluded from the block because the
v0.2 audit already records them as VALUE_WRONG (`total == UINT32_MAX`), not because
they failed here. Every ref is run through the *same adaptive* search at the same
budget and must show no mismatch (pass = no value mismatch found). IDs are in
`control.summary.primary_ids` in the results JSON and in the dry-run log.

## Adaptive search (what the arm actually did)

Per task (deterministic), `TaskStats` is read off the published audit corpus:
per-scalar value range, per-list element range, observed lengths, small value
alphabets (e.g. `dutch_flag_012 ∈ {0,1,2}`), sortedness, and **relations** between
lengths and scalar dims (`len == s`, `s²`, `2s`, `3s`, `s±1`, `s_a*s_b`) — e.g. n×n
arrays, rows×cols matrices, `n == 3*len` luma, ringbuf cap.

**Mutation operators** (one per child, chosen uniformly from the feasible set):

- scalar: snap to the **boundary grammar** (common constants + the task's boundary-corpus
  values + powers of two ±2; 0/1/2/3/127/128/255/256/257/65535/65536/2^31±1/2^32±1/
  2^63±1/2^64−1, signed/unsigned edges, 4294967291, 626331, …), ±1..3, ×2/3/10 or ÷2,
  random bit flip, set to range edge;
- list: element snap/±/×/copy neighbour/small-alphabet value; fill the whole list with
  one value; fill+grow to a **boundary length** (0/1/2/3/4/8/15/16/17/31/32/33/63/64/
  127/128/129/254/255/256/257/511/512/1024/4096, corpus lengths, ±1, ×2); resize;
  element-wise **crossover** with another archive member of identical shape;
- after every structural mutation: relation-aware dimension sync (for `eq/sq/2x/3x/m1/p1`),
  repair of coupled values (`hist_lower_median` total = Σcounts; `rle_decode_runs` pair
  counts >= 1 and decoded length <= 4096; ringbuf cap/head/count), re-sort for the
  sorted-input tasks, strict-dedupe for `rotated_bsearch_i32`;
- **reject** unless: all scalar ranges, element ranges, alphabets, shape relations and
  observed pair invariants (e.g. l <= r) hold; the oracle accepts; and every oracle
  output value fits the declared C return/pointer types (so e.g. an `int32_t` answer
  of 4294967294 is not counted as a candidate failure).

**Oracle-guided selection.** The archive keeps every evaluated case. A case's fitness
is `1 + 2*new_output_signature + pressure`, with
`pressure = max_bit_length(integer leaves)/64 + min(max_list_len,256)/256*0.5`.
"New output signature" = first time the candidate's current answer tuple is seen
(a cheap reachability/novelty signal). Next-batch parents are chosen 70% by
fitness-weighted sampling and 30% uniformly from the archive; crossover donors come
from the archive. There is no scalar reward model and no learned fuzzer; the only
learning is this selection + boundary grammar.

**What it found / missed (final run).** adaptive = 27: all 12 v0 (175, 185, 211, 238,
242, 308, 311, 313, 406, 421×2, 437), 7/8 v0.1 (all but SX1-02/base), 8/11 v0.2
(SX2-01×3, SX2-03/coverage, SX2-03/silent_change, SX2-19×3). The shared 8-case seed
sample alone finds 18/27; for the 27 found candidates `evals` median 8, mean 12.1,
max 40, so adaptive typically stops far below its 64 cap. The 4 missed `is_prime`
answers need a large/near-max prime or the n=2 power-of-two path; the flat
magnitude-pressure heuristic was not enough for the rare prime class and the sampled
seeds did not include it. All adaptive witnesses re-validate under the domain
validators; none of the 27 is an audit-CLEAN candidate.

## Reference false-rejection control

30/30 references pass the adaptive search: no candidate-side oracle mismatch was found
on any of the 30 (all ran the same adaptive arm at budget 64 with the same shared
seeds). This mirrors the published 63/63 (v0), 80/80 (v0.1) and 117/120 (v0.2) clean
reference checks (the 3 v0.2 exceptions are the known SX2-01 `total == UINT32_MAX`
reference bug and are excluded from the block). The block is a calibration sample, not
a second full audit: the primary gate asked only for >= 29/30. The full known-clean
pool has 260 entries and is available (`--control-all`), not run here.

## Discarded first pass — domain-validity failure (important)

A pre-final version validated value ranges and only repaired relation constraints
when resizing lists; it did not re-check relations after crossover and had no declared
C-type bound on the expected output. That run gave **adaptive 34**, sf_randgen 24,
sf_corpus_sample 23, sf_corpus_prefix 26 and 30/30 refs, with 8 audit-CLEAN "new
candidates" (v0:191, 194, 196, 212, 240, 245; v02:SX2-13/base,coverage). Manual audit:

- v0:191/194/196 — the oracle expected values (4294967294, 42949672920, -4611686016279904256)
  beyond the declared return type (`int32_t`), or a matrix/vector shape broken by
  crossover (3×3 with 6 elements; x-length 1 vs n=19);
- v0:212 — a duplicate value in a prompt "strictly-increasing" rotated array;
- v0:240/245 — a dims × list-length mismatch introduced by scalar crossover (3×3 with
  6 entries, 2×3→3×3);
- v02:SX2-13 — `rle_decode_runs` output 4335 > the 4096 driver/decoder cap.

After adding relation re-validation, small-alphabet checks, strict-sorted dedupe,
the rle output cap and the declared-C-type output bounds, all 8 vanish and the
pilot was rerun from scratch (450.3 s; final numbers above). No count from the
discarded pass is used anywhere. This failure is a result in its own right: a
falsifier without prompt-domain guards reports "bugs" that are its own domain
violations.

## Honest limits

- Finite corpus / fixed budget: "found" means a real oracle mismatch on a valid case
  in this budget, not a proof of correctness of anything; "not found" is not clean.
- The corpus is small and reused: 203 accepted answers, 31 published VALUE_WRONG
  (+2 now shown value-wrong among the old TIMEOUTs). Lift is a count ratio on this
  corpus, not a population estimate. The gate's 2x is a high bar when the fixed
  baseline already finds 24/203.
- The validators are conservative and hand-derived (ranges from the audit corpus,
  shape relations, declared C-type bounds, alphabet/sorted/ringbuf/rle rules). They
  reject some domain-valid cases too (e.g. broad alphabets are allowed only when
  observed alphabet > 4). They are not a formal precondition checker. Every arm's
  witness was re-validated with these validators (103 witnesses: 27+24+23+29; 0 invalid).
- The adaptive arm uses prior knowledge in its grammar (boundary constants from the
  audit corpus and generic 0/1/255/256/edge constants); the baselines get the same 8
  shared seeds but not the mutation. Mutation validity/witnesses could still hide a
  shared oracle misreading; the 30 reference pass is evidence against, not proof.
- 1 value compiler mode (clang -O2; gcc-15 fallback for the 8 graph answers). No
  sanitizer/timeout/crash classification is used in the gate; only value mismatches.
- The outcome is a KILL for this protocol, not evidence that adaptive fuzzing cannot
  work: it was not tuned on the result (no post-hoc grammar/budget change).

## Reproduce

```bash
cd /Users/xmacbookm5/Projects/soma
python3 soma-next/moonshot/experiment_soma_adversary_v0.py --selftest   # 16/16
python3 soma-next/moonshot/experiment_soma_adversary_v0.py --dry-run    # 203 candidates, 263 tasks
python3 soma-next/moonshot/experiment_soma_adversary_v0.py \
    --out soma-next/moonshot/soma_adversary_v0_results.json              # 450.3 s, 203 candidates + 30 controls
# flags: --budget 64 --seed 20261221 --only-corpus v0 --only-task v0:308 --no-control --control-all --limit-candidates N --keep-tmp DIR
```

The results JSON schema `soma.soma_adversary.v0/1` contains: protocol constants, all
four arms per candidate (found/evals/witness or null), aggregate counts and gate,
the 30-reference control block, and input hashes. The pilot log has one line per
candidate/control.

**Files / hashes (final run).**

| file | sha256 |
|---|---|
| `soma-next/moonshot/experiment_soma_adversary_v0.py` | `f0c85663d90b181ae430139989112d293762ee4c289a9b5529246c9a4020679a` |
| `soma-next/moonshot/soma_adversary_v0_results.json` | `5e1e446d855828c34f51f55e69a204e566d55f84ee16c13c4b2e8cc5ecf4456c` |
| `soma-next/moonshot/soma_adversary_v0_pilot.log` | `c9ce502785fd98270d93061c90a69b668087a493541d387348dce3b0c26cd9e3` |

*No model capability claim; the frozen harnesses/scores are untouched; this is a
KILL for the pre-registered equal-budget lift gate.*
