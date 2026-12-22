# v0.3 H1 hygiene screen — CPU postmortem (no new run)

Outcome already recorded: Arm A 2/4, Arm B 1/4, both reviewers anchors 8/8, exact agreement →
H1 KILL at screen; remaining-12 not run. This note classifies the 6 wrong screen answers.

Arm A wrong: max_chunks (reads a[i+1]==a[n] OOB; returns 1 for [0,1] instead of 2);
utf8_validate (2-byte branch accepts C2 C2; malformed ED/F4 bounds, OOB reads).
Arm B wrong: euler_totient (malloc/memset/free undeclared → strict compile fail; phi(2)=2 vs 1);
max_chunks (strcmp without <string.h>; invalid strcmp qsort comparator; [0,1]→1);
utf8_validate (arity/advance bugs; E2/82/AC → 0).

Takeaways: (1) the checklist did not eliminate header/compile failures (Arm B still missing
declarations) or algorithmic boundary errors; (2) H1 was killed at the pre-registered screen
gates — no lift comparison is scored. No retune, no promotion; capability program remains closed.
