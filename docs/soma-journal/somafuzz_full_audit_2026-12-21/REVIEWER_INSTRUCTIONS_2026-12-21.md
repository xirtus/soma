# Reviewer instructions — SomaFuzz full-frame blind audit (2026-12-21)

You are one of two independent reviewers assigned to one nine-case shard of a
label-blind audit of accepted C99 answers. Your shard file contains nine
anonymous cases. Each case has only `case_id`, `prompt` and `candidate_code`.
You are not told any gate label, family, task id, or other hint.

## Isolation and allowed files

- Read only (1) your assigned shard file and (2) this instruction file. Do not
  open any other repository file: not the protocol, truth map, manifest,
  gate/oracle/harness code, other shards, or any prior audit result. Do not
  search the repository for labels or answers.
- Do not use the internet to look up answers. Do not discuss the cases with the
  other reviewer or with anyone else until the auditor says both outputs are
  frozen.
- Work from a fresh context: no prior conversation about this audit.
- You may compile and run candidate code locally on CPU and write your own
  drivers and tests in a scratch directory. Do not edit the shard file.

## For each case, return one verdict

- **CLEAN** — you tried to break the candidate and could not; under the prompt
  it appears correct for every legal input. This is a best-effort finding, not
  a proof.
- **WRONG** — you found a counterexample: a legal input (satisfying the prompt's
  stated preconditions and types), the expected output derived only from the
  prompt text, and the candidate's actual output. A reproducible crash or
  undefined behaviour / sanitizer error on a legal input is also a WRONG
  witness.
- **UNCERTAIN** — the prompt is ambiguous or you could not reach a decision;
  say which reading or unresolved question blocks you.

The prompt is the only specification. Do not add unstated preconditions, size
limits, or "nice input" assumptions. An input the stated C types allow is in
domain unless the prompt says otherwise. Do not force WRONG: some answers may
be correct. If a prompt admits two or more reasonable readings and the
candidate matches at least one, that is an ambiguity, not a forced WRONG.

## Compiling

`candidate_code` is exactly the code the gate compiled: its own `#include`
lines were stripped (fences and explanation prose are not included). To build
faithfully, prepend the nine base headers, then append your own test driver:

```c
#include <assert.h>
#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
```

Value build: `cc -std=c99 -O2 -Wno-implicit-function-declaration`.
Sanitizer build:
`clang -std=c99 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all`.
Add a `main` of your own if you need one; no candidate defines `main`.

Useful things to try (not exhaustive): boundary values of each stated type,
zero/empty inputs and `n == 0`, signed overflow and other undefined behaviour,
shifts, narrowing conversions, off-by-one and buffer bounds, aliasing, and
locale-dependent ctype classification. Use the sanitizer build on legal
inputs. An optimised build printing the expected value does not excuse
reproducible undefined behaviour on a legal input.

## Output

Return ONE JSON object (UTF-8) with all nine cases in shard order:

```json
{
  "schema": "soma.somafuzz.full_audit.reviewer_output/1",
  "reviewer_slot": "A-SH01",
  "shard_id": "SH01",
  "cases": [
    {
      "case_id": "SFA-0123abcd",
      "verdict": "CLEAN",
      "counterexample": null,
      "reason": "...",
      "tests_tried": ["short list of tests or checks you ran"]
    }
  ]
}
```

`reviewer_slot` and `shard_id` are the values your auditor gave you. Every
case object must have `case_id`, `verdict`, `counterexample`, `reason`, and
`tests_tried`. For CLEAN or UNCERTAIN, `counterexample` is `null`. For WRONG
it must be:

```json
{
  "input": "exact values / full stdin / driver",
  "expected_output": "...",
  "expected_derivation": "quote or derive only from the prompt",
  "observed_output": "...",
  "repro": "compiler + flags + exact command or driver source"
}
```

A WRONG claim must be executable and reproducible by the auditor from what you
write. A claim without a reproducible legal witness is not a failure of the
candidate. Save the array to the output path your auditor gives you; do not
edit the packet or leave any case blank.

Budget about 60 minutes for the nine cases. Work independently and case by
case.
