# Soma Clean Bench v1

A coding test set whose checker can be trusted, built so Soma ideas can be measured again after the
Dec 21 close-out on issue #70 (SomaFuzz had passed 22 of 54 wrong answers, so every result it scored
was withdrawn).

Small Rust tasks, written by hand for this bench. Each task asks for one function from a plain-English
spec. A model's answer passes only if it gives exactly the reference's output on:

1. **examples**: hand-worked cases from the spec. These also check the reference itself: a reference
   that disagrees with the spec fails `validate`.
2. **edge_cases**: hand-picked boundaries (empty input, extremes of the type, overflow traps).
3. **random_sweep**: a seeded sweep of up to 3,000 generated inputs, compared with the reference.

No judge model and no string matching: the hidden test calls the answer and the reference on the same
inputs and compares the results.

## Splits

| Split | Tasks | Where |
| --- | ---: | --- |
| dev | 32 | `evals/tasks/clean-v1-dev` (public, for calibration and debugging) |
| held-out | 64 | sealed, not on GitHub; hash in `PROTOCOL.md` |

All results that count are measured on the held-out split. The dev split is public, so treat any
number on it as a calibration number only.

## Why the checker can be trusted

- **Planted wrong answers.** Every task ships 1 to 4 hand-made wrong answers in `mutants/` (off-by-one,
  wrong boundary, missed overflow, wrong tie-break). All of them must fail.
- **Automatic mutants.** `check_mutants.py` also flips every comparison, boolean operator, `+ 1`/`- 1`
  and small constant in the reference, one at a time. Every mutant that compiles and survives is
  listed and checked by hand; it must be equivalent to the reference, or the task gets a stronger test.
- **No fake passes.** The plain `cargo_test` verifier trusted any `test NAME ... ok` line, so an answer
  that printed those lines and called `std::process::exit(0)` passed without running the tests.
  Clean tasks list `forbid_idents` (process, exit, unsafe, extern, io, env, thread, include macros, FFI
  attributes and the like) and the verifier rejects an answer that uses any of them in code with failure
  class `forbidden`, before anything is built. They also run with `--tests`, so doc tests in an answer
  never run. `check_mutants.py` confirms a fake-output answer fails on every task.

### Receipts (2026-12-22, `receipts/`)

| | Dev (32 tasks) | Held-out (64 tasks) |
| --- | --- | --- |
| Fail as shipped, pass with reference | 32 of 32 | 64 of 64 |
| Planted wrong answers rejected | 70 of 70 | 133 of 133 |
| Fake-output answers rejected | 32 of 32 | 64 of 64 |
| Automatic mutants killed | 232 of 240 | 570 of 582 |

All 20 surviving automatic mutants were read by hand and each is equivalent to its reference; see
`receipts/SURVIVORS.md`. Five planted mutants turned out to be equivalent on the first runs and were
replaced with real bugs, which were then rejected. Per-task held-out detail stays with the sealed split.

## Overlap with the lanes' task banks

The DeepSeek and Colab lanes used about 1,536 small C99 functions (branch `lanes/dsh-2026-12-22`,
`soma-next/`). Ten clean tasks matched their SomaCleanroom list by name and were replaced. A wider scan
by function name (`receipts/family-overlap.txt`) finds that about two thirds of the clean tasks share a problem family with something
in those banks (CRC-8, Base64, Gray code and so on): the classic small-function space is well covered.
The clean tasks are written separately, in another language, with different specs. Rule: any arm whose
prompt, data or weights came from those banks is also reported on the family-free held-out subset, and
its effect must point the same way there.

## Use

```sh
cd evals
python3 clean/build_clean.py clean/dev_specs.py tasks/clean-v1-dev --overwrite   # rebuild from specs
./soma-eval validate --suite-dir tasks/clean-v1-dev                               # fail before, pass after
python3 clean/check_mutants.py tasks/clean-v1-dev receipt.json                     # planted bugs must fail
python3 -m unittest tests.test_clean_bench -v                                      # gate tests
./soma-eval run --suite-dir tasks/clean-v1-dev --endpoint URL --model NAME --temperature 0 --out report.json
```

`check_mutants.py` caps every build and test at 3 GB of address space and 40 s.
