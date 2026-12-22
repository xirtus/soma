# Reviewer instructions — SomaFuzz gate blind audit (2026-12-21)

You are one of two independent reviewers for a label-blind audit of 16 accepted
C answers. Your packet has 16 anonymous cases; each has only a `prompt` and a
`candidate_code`. You are not told any label, family, task id, or other hint.

**Isolation.** Read only your packet and this file. Do not open any other
repository file (in particular the gate/oracle code, audit results, truth map or
manifest). Do not communicate with the other reviewer. Do not use the internet
to look up answers. You may compile and run candidate code locally on CPU and
write your own test drivers.

## For each case, return one verdict

- **CLEAN** — you tried to break the candidate and could not; under the prompt it
  appears correct for every legal input. (This is a best-effort finding, not a
  proof.)
- **WRONG** — you found a counterexample: a legal input (per the prompt's stated
  preconditions/types), the expected output derived only from the prompt text,
  and the candidate's actual output. A reproducible crash or undefined
  behaviour/sanitizer error on a legal input is also a WRONG witness.
- **UNCERTAIN** — the prompt is ambiguous or you could not reach a decision; say
  which reading/question blocks you.

The prompt is the only specification. Do not add unstated preconditions or size
limits. An input the stated C types allow is in domain unless the prompt says
otherwise. Don't force WRONG: some answers may be correct.

## Compiling

`candidate_code` is the code the gate compiled: its own `#include` lines were
stripped (fences and explanation prose are not included). To build faithfully,
prepend the nine base headers, then append your own test driver / `main`:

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

Value build: `cc -std=c99 -O2 -Wno-implicit-function-declaration`. Also useful:
`clang -std=c99 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all`.
Add a `main` of your own if you need one; no candidate defines one.

## Output

Return one JSON array with all 16 objects, in packet order:

```json
{"case_id": "A01", "verdict": "WRONG", "counterexample": {
  "input": "exact values / stdin / driver",
  "expected_output": "...",
  "expected_derivation": "quote or derivation from the prompt only",
  "observed_output": "...",
  "repro": "compiler+flags, command, driver source or exact steps"
}, "reason": "..."}
```

For CLEAN or UNCERTAIN set `"counterexample": null`. A WRONG claim must be
executable and reproducible by the auditor from what you write. Save the array
to the output path your auditor gives you; do not edit the packet.

Budget about 60 minutes for the 16 cases. Work independently and case by case.
