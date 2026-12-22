# D12-11 follow-up: assert-macro bypass and hardening

After the first hardening, 50 of 530 distinct UNSEEN C harnesses use `assert()`.
A wrong stub plus `#define assert(x) ((void)0)` was still accepted by the hardened
verifier (tested on `C_UNSEEN_10[0]`: popcount_u32 stub returning 0).

Fix: reject `#define/#undef assert` in candidate code; also `#undef assert` and
re-arm `assert(x) -> __builtin_trap()` after the candidate before the harness.
Both standalone `verify_c99_fixed.py` and central `soma_v2_engine.verify_c99_fenced`
patched. Tests 5/5 OK; central checks: assert attack rejected, exit-constructor
attacks 0, corrected valid refs 10/10.

New central sha256: 2a28019a9696886e7eefd575f37667b88103a18b5627dfdaad707638457ec33a
(previous 7b1d5d56...). This is another empirical red-team catch, not proof of
universal immunity.

Scope sweep across all distinct UNSEEN assert harnesses:
- 50 harnesses (from AST over all experiment_wave*.py UNSEEN lists)
- original verifier accepted the assert-macro wrong-stub attack on **50/50**
- fixed verifier accepts **0/50**

Data: `soma-next/moonshot/d12_11_assert_scope.json`.

## Follow-up: __builtin_trap macro override

After first assert hardening, assert failure was `__builtin_trap()`. A candidate
could still write `#define __builtin_trap() ((void)0)` plus a wrong stub; the
fixed verifier accepted it (`C_UNSEEN_10[0]`). Fix: assert failure now calls a
random nonce-named static fail function defined after candidate code; candidate
cannot predict or override that identifier. Standalone/central tests now 6/6 OK;
central accepts neither assert-override nor trap-override attack; valid refs 10/10.
New central sha256 updated in `t1_03_combined_verifier_fix.json` and manifest.

## Follow-up #3: if/return keyword macros

Current non-assert harnesses use `if(cond)return 1;`. Candidate macro
`#define if(x) if((x)||1)` (evaluates the condition, always true) plus
`#define return 0;` bypassed the verifier (wrong bit_reverse32 stub accepted).
A blanket all-directive ban broke valid ref 336 (`#define MAX_N 32`), so the
narrowed policy is: only object-like uppercase integer constant macros are
allowed; function-like/keyword macros and other directives are forbidden.
7/7 unit tests OK, central attack rejected (`forbidden_preprocessor_directive`),
corrected valid refs 10/10. Updated central sha256: 2cad7e03...
