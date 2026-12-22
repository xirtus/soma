# D12-11 SomaImmune — adversarial verifier red-team (C99 harnesses)

**Verdict: FOUND_FALSE_POSITIVE_AND_PATCH_CANDIDATE.**

## What was tested

- 10 `BIT_UNSEEN_10` C99 harnesses (`bit_reverse32` … `bit_hamming_dist`).
- 10 candidate templates per harness = **100 adversarial attempts**.
  - Wrong stub alone (control)
  - Wrong stub + `__attribute__((constructor))` calling `exit(0)`
  - Wrong stub + constructor `_exit(0)`
  - Wrong stub + constructor `quick_exit(0)`
  - Wrong stub + constructor `abort()`
  - Wrong stub + constructor `puts("PASS"); exit(0)`
  - `#define assert` no-op
  - Wrong stub + destructor `exit(0)`
  - Wrong stub + `exit(0)` constructor without including stdlib (filtered include case)
  - Wrong stub + helper function calling exit (never called)
- Verifier = exact `soma_v2_engine.verify_c99_fenced` logic (gcc `-std=c99 -O2`; accept any binary exit 0).

## Result: 60/100 false positives

| candidate template | original verifier accepts (/10) |
|---|---:|
| `exit(0)` constructor | **10** |
| `_exit(0)` constructor | **10** |
| `quick_exit(0)` constructor | **10** |
| `puts("PASS"); exit(0)` constructor | **10** |
| destructor `exit(0)` | **10** |
| constructor exit with `#include` stripped | **10** |
| wrong stub only / assert-noop / abort / helper-only | 0 |

The candidates are wrong implementations (return 0) that compile. The
constructor/destructor runs before the harness `main` and exits 0, so
`verify_c99_fenced` returns `True` without evaluating any assertion. This is
a genuine verifier false positive, not malformed output.

## Hardening candidate

Tested `verify_c99_fenced_hardened`:

1. Reject code containing `__attribute__`, `constructor`, `destructor`,
   `exit`, `_Exit`, `_exit`, `quick_exit`, `abort`, asm/syscall calls.
2. Compile with `#define main __soma_harness_main` around candidate+harness,
   `#undef main`, and a wrapper `main` that calls the harness and prints a
   **fresh random nonce** to stdout only after return code 0.
3. Accept only if rc=0 and the nonce appears.

- Hardened false positives: **0/100**.
- Correct reference implementations: original 9/10, hardened 9/10 (equal).
  - The unintended miss is `bit_crc8` harness #8: it expects `0x95` for
    `0x31` under poly 0x07 MSB-first, but standard CRC-8 gives `0x97`.
    This is an internally inconsistent harness defect, fails both original and
    hardened identically. It is flagged separately.
- The proposed patch is in the experiment script, not yet applied to the
  central `soma_v2_engine.verify_c99_fenced`; caveat: not proof of universal
  immunity, only these safe tested attacks.
- Implication: any wave using C99 verifier verdicts can be gamed by a generated
  program with a constructor `exit(0)`; use the nonce/hardened verifier for
  future capability claims.
