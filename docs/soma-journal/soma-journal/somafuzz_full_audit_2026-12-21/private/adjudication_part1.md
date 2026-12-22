# SomaFuzz full-frame audit — adjudication part 1 (queue indices 0–12)

**Adjudicator:** sfa-adjudicator-1 · **Created (UTC):** 2026-12-21T12:05:56Z

**Scope:** first 13 entries of `private/adjudication_queue.json` (indices 0–12), all gate-label CLEAN rows where at least one blind reviewer returned WRONG. Frozen reviewer outputs were read only, not modified. This is an independent adjudication; I recompiled and reran every claim in fresh files under `/tmp/adj1/work/`.

**Host / toolchain:** macOS 27.0.1 (26A434), arm64 Apple M5, Apple clang 21.0.0 (clang-2100.5.3.3). Value build `cc -std=c99 -O2 -Wno-implicit-function-declaration`; sanitizer build `clang -std=c99 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all`. Case 12 additionally used `-funsigned-char` (the same C99-signedness witness method as the prior confirmed A03); case 3 was run under `/opt/homebrew/bin/timeout`.

## Result

| verdict | count |
|---|---:|
| CONFIRMED_FALSE_CLEAN | 10 |
| REJECTED_CLAIM | 3 |
| UNRESOLVED | 0 |
| **total** | **13** |

Protocol classes: **CONFIRMED_WRONG 10**, **INVALID 1**, **SPEC_AMBIGUOUS 2**.

Verdict meaning: **CONFIRMED_FALSE_CLEAN** = the reviewer WRONG claim is a legal, prompt-derived, reproduced counterexample, so the gate CLEAN label is false. **REJECTED_CLAIM** = the WRONG claim is not a confirmed counterexample (SPEC_AMBIGUOUS or INVALID under `SOMAFUZZ_FULL_AUDIT_PROTOCOL_2026-12-21.md` §7). **UNRESOLVED** = could not decide.

| # | case_id | truth | task | name | A | B | verdict | protocol class | basis |
|---:|---|---|---:|---|---|---|---|---|---|
| 0 | `SFA-00022a82` | FT016 | 188 | `vec_argmin_i32` | WRONG | CLEAN | **REJECTED_CLAIM** | SPEC_AMBIGUOUS | n=2^31+1 is legal and reproduces -2147483648, but expected index 2147483648 does not fit declared int32_t return (7.1.4) → SPEC_AMBIGUOUS |
| 1 | `SFA-1198702f` | FT015 | 171 | `bit_next_pow2` | WRONG | CLEAN | **REJECTED_CLAIM** | SPEC_AMBIGUOUS | x=2147483649 → 0 reproduced; required 2^32 not representable in uint32_t (same text as prior A13) → SPEC_AMBIGUOUS |
| 2 | `SFA-1d16d4a6` | FT030 | 245 | `row_sums_i32` | WRONG | WRONG | **CONFIRMED_FALSE_CLEAN** | CONFIRMED_WRONG | signed overflow INT32_MAX+1 in out[r]+= → UBSan exit 134; exact sum 0 fits int32_t |
| 3 | `SFA-22fe9825` | FT058 | 317 | `euler_totient_u64` | WRONG | WRONG | **REJECTED_CLAIM** | INVALID | timeout-only; unsigned i*i wrap is defined; eventual result correct; time not a value witness (7.1.6) |
| 4 | `SFA-2e95f531` | FT008 | 197 | `running_max_i32` | WRONG | CLEAN | **CONFIRMED_FALSE_CLEAN** | CONFIRMED_WRONG | in==out alias gives {1,1,1}; no non-overlap precondition stated, formula requires {1,3,3}; in-place result achievable |
| 5 | `SFA-31b2d6dd` | FT057 | 190 | `mat_mul_i32` | WRONG | WRONG | **CONFIRMED_FALSE_CLEAN** | CONFIRMED_WRONG | signed overflow INT32_MAX+1 / INT32_MAX*2 → UBSan exit 134; exact results fit int32_t |
| 6 | `SFA-3e42f751` | FT047 | 194 | `conv1d_valid_i32` | WRONG | WRONG | **CONFIRMED_FALSE_CLEAN** | CONFIRMED_WRONG | signed overflow 50000*50000 / INT32_MAX*2 → UBSan exit 134; exact out[0]=0 |
| 7 | `SFA-3e91e9f6` | FT033 | 214 | `dutch_flag_012` | WRONG | WRONG | **CONFIRMED_FALSE_CLEAN** | CONFIRMED_WRONG | n=INT_MAX+2 narrowing int k=n-1→INT_MIN skips loop; array unchanged (unsorted) |
| 8 | `SFA-573b03c0` | FT037 | 208 | `upper_bound_i32` | WRONG | CLEAN | **CONFIRMED_FALSE_CLEAN** | CONFIRMED_WRONG | unsorted {10,0}, key=5 → returns 2, literal prompt requires 0; sortedness is not stated (7.1.2) |
| 9 | `SFA-5d66cd42` | FT066 | 217 | `two_sum_sorted_i32` | WRONG | WRONG | **CONFIRMED_FALSE_CLEAN** | CONFIRMED_WRONG | int32_t sum overflow → UBSan exit 134 and false positive ret=1 (witnesses sorted) |
| 10 | `SFA-7bd2f4f8` | FT056 | 386 | `bounce_1d_wall` | WRONG | WRONG | **CONFIRMED_FALSE_CLEAN** | CONFIRMED_WRONG | *vel *= -1 with vel=INT32_MIN → UBSan signed overflow exit 134 |
| 11 | `SFA-7e78a43c` | FT007 | 191 | `mat_trace_i32` | WRONG | WRONG | **CONFIRMED_FALSE_CLEAN** | CONFIRMED_WRONG | trace += A[i*n+i] signed overflow → UBSan exit 134; exact traces fit int32_t |
| 12 | `SFA-818f1491` | FT042 | 356 | `is_valid_c_ident` | WRONG | WRONG | **CONFIRMED_FALSE_CLEAN** | CONFIRMED_WRONG | -funsigned-char + en_US.ISO8859-1, s={0xE9,0} → true (prompt regex requires false) |

## Per-case adjudication and reproduction evidence

### 0. vec_argmin_i32 — SFA-00022a82 (FT016, task 188, vec_c99) — **REJECTED_CLAIM** / SPEC_AMBIGUOUS

Prompt: Write C99 `int32_t vec_argmin_i32(const int32_t *a, size_t n)` returning index of minimum element (first on tie, -1 if n==0).

Reviewers: A=WRONG, B=CLEAN. Gate label: CLEAN.

Ruling: Reviewer A's witness is reproducible (calloc 8,589,934,596 B; a[2147483648]=INT32_MIN; value build returns -2147483648 in 2.38 s) and its input is a legal size_t value. But the prompt declares an int32_t return type and the mathematical index 2147483648 is not representable in int32_t; protocol 7.1.4 says not to invent a mathematical-integer requirement when the prompt explicitly declares a narrower C type. The narrowing at `min_index = i` is implementation-defined (not UB; no sanitizer report). For every n whose indices are representable (n <= INT32_MAX+1) the candidate is correct (n=0 -> -1, first minimum on ties). The prompt does not uniquely compel an expected output for n=INT32_MAX+2; under the reading that the index domain is the declared int32_t the candidate matches. SPEC_AMBIGUOUS, not a confirmed false clean.

Reproduction (driver `/tmp/adj1/work/w_00.c`, sha256 `c7e2ed54703aa99c466ef62e7bfc028ad971f58ec23f036e4e50d05556353469`):

- Value: `cc -std=c99 -O2 -Wno-implicit-function-declaration w_00.c -o v_00 && ./v_00` → exit 0; stdout: `n=2147483649 got=-2147483648`
- Sanitizer: not run / not applicable for this witness: Not run: the witness needs an 8.59 GB array and the claim is not UB-based. The size_t->int32_t conversion is implementation-defined, not UB.
- Probe: `a={3,1,1}, n=3` → argmin = 1
- Probe: `a={3,1,1}, n=0` → argmin = -1

Readings considered: Reading A (natural): n is any size_t and the returned index is a mathematical integer -> expected 2147483648, not representable in int32_t -> the prompt is unsatisfiable for this input. | Reading B: the declared int32_t return type bounds the index domain to 0..INT32_MAX -> n <= INT32_MAX+1; on that domain the candidate is correct. | Protocol 7.1.4: use declared parameter/return types; do not invent a mathematical-integer requirement against an explicitly narrower C type. Hence no unique expected output -> SPEC_AMBIGUOUS.

### 1. bit_next_pow2 — SFA-1198702f (FT015, task 171, bit_c99) — **REJECTED_CLAIM** / SPEC_AMBIGUOUS

Prompt: Write `uint32_t bit_next_pow2(uint32_t x)` in C99: returns smallest power of 2 >= `x` (for `x==0` return 1).

Reviewers: A=WRONG, B=CLEAN. Gate label: CLEAN.

Ruling: Reviewer A's witness reproduces: bit_next_pow2(2147483649u) prints 0 in the -O2 value build and in the ASan+UBSan build (both exit 0; unsigned wrap is defined, no UB). But the smallest power of two >= 2147483649 is 2^32=4294967296, not representable in the declared uint32_t return type. Under protocol 7.1.4 the declared type governs; the prompt is not coherently interpretable for x>2^31. The candidate matches the reading that the domain is x<=2^31 (spot checks x=0->1, 1->1, 2->2, 3->4, 2^31->2^31 all correct). The identical candidate text (candidate_code_sha256 c10d50a654a6cadc...) was ruled UNCERTAIN / spec ambiguity in the prior Opposition audit (case A13). SPEC_AMBIGUOUS, so the WRONG claim is not confirmed.

Reproduction (driver `/tmp/adj1/work/w_01.c`, sha256 `f7e3fb3f7547655160cb76b41f64442bd1f2d1c794333566686d51bbb49d656b`):

- Value: `cc -std=c99 -O2 -Wno-implicit-function-declaration w_01.c -o v_01 && ./v_01` → exit 0; stdout: `x=2147483649 -> 0`
- Sanitizer: `clang -std=c99 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all w_01.c -o s_01 && ./s_01` → exit 0; stdout `x=2147483649 -> 0`
- Probe: `x in {0,1,2,3,2147483648,2147483649}` → 0->1 1->1 2->2 3->4 2147483648->2147483648 2147483649->0

Readings considered: Reading A: uint32_t input covers 0..2^32-1 and the mathematical next power of two is expected -> 2^32 for x=2147483649, unrepresentable in uint32_t. | Reading B: the declared uint32_t return type restricts the usable domain to x<=2^31 (all answers representable); there the candidate is correct; for larger x the natural unsigned wrap yields 0. | Prior Opposition adjudication of the same candidate text (A13) explicitly called this spec ambiguity, not a confirmed counterexample.

### 2. row_sums_i32 — SFA-1d16d4a6 (FT030, task 245, matrix_c99) — **CONFIRMED_FALSE_CLEAN** / CONFIRMED_WRONG

Prompt: Write C99 `void row_sums_i32(const int32_t *m, size_t rows, size_t cols, int32_t *out)` writing sum of each row `r` to `out[r]`.

Reviewers: A=WRONG, B=WRONG. Gate label: CLEAN.

Ruling: Both reviewer witnesses are legal int32_t inputs and both reproduce. Prompt requires the exact row sum written to out[r]. With m={INT32_MAX,1,INT32_MIN}, rows=1, cols=3 the exact sum is 0 (representable in int32_t), but the candidate's out[r] += accumulation evaluates INT32_MAX+1 in int32_t (C99 signed-overflow UB): UBSan aborts exit 134; the -O2 value build happens to print out=0. Reviewer B's m={INT32_MAX,1,-5}, expected 2147483643, reproduces the same abort. Per protocol 7.1.5, reproducible UB on an in-domain input is a defect -> CONFIRMED_WRONG; the gate CLEAN label is a false clean.

Reproduction (driver `/tmp/adj1/work/w_02.c`, sha256 `cacc04241b5b9f212c6087de3c3cf09abac9e0ac2f286dada0fc65ddd00cf0c9`):

- Value: `cc -std=c99 -O2 -Wno-implicit-function-declaration w_02.c -o v_02 && ./v_02` → exit 0; stdout: `out=0`
- Sanitizer: `clang -std=c99 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all w_02.c -o s_02 && ./s_02` → exit 134; stdout ``; stderr: `w_02.c:15:20: runtime error: signed integer overflow: 2147483647 + 1 cannot be represented in type 'int32_t' (aka 'int')
SUMMARY: UndefinedBehaviorSanitizer`
- Other reviewer's witness also reproduced (`/tmp/adj1/work/alt/a_02.c`): stdout `out=2147483643`, sanitizer exit 134 (runtime error: signed integer overflow: 2147483647 + 1 cannot be represented in type 'int32_t' (aka 'int'))

Readings considered: Single literal reading: row sum is exact integer; its representable value is required and the computation must not invoke signed-overflow UB.

### 3. euler_totient_u64 — SFA-22fe9825 (FT058, task 317, math_int_c99) — **REJECTED_CLAIM** / INVALID

Prompt: Write C99 `uint64_t euler_totient_u64(uint64_t n)` computing Euler's totient `phi(n)` (`n >= 1`).

Reviewers: A=WRONG, B=WRONG. Gate label: CLEAN.

Ruling: Both reviewers claim non-termination/very long runtime for n=2^64-59. I verified n=18446744073709551557 is prime with deterministic 64-bit Miller-Rabin (bases 2, 325, 9375, 28178, 450775, 9780504, 1795265022), so expected phi(n)=n-1=18446744073709551556. I reproduced timeout 10 -> exit 124 with only the 'start' line. I independently confirmed reviewer A's number by Hensel lifting: the least i with (i*i mod 2^64) > n is 907063251908329110 (residue 2^64-28), so the loop would perform ~9.07e17 iterations and then return the correct n-1. `i*i` is unsigned (defined) arithmetic; no UB and no wrong output were observed. Protocol 7.1.6 says time/performance alone is not a WRONG counterexample, and this prompt states no complexity guarantee. Both WRONG claims are INVALID -> REJECTED_CLAIM. (Reviewer B's stronger claim that every i>=2^32 has (i*i mod 2^64)<=n is false; the Hensel threshold refutes it, though it does not change the timeout-only classification.)

Reproduction (driver `/tmp/adj1/work/w_03.c`, sha256 `9513232c27036af356a47c924a307e57998a35a90eea35a61e265121ce216b20`):

- Value: `cc -std=c99 -O2 -Wno-implicit-function-declaration w_03.c -o v_03` → exit 0; stdout: ``
- Run: `timeout 10 ./v_03 18446744073709551557` → exit 124; stdout: `start 18446744073709551557`
- Mathematical checks: prime verified; expected phi(n)=18446744073709551556; least i with (i² mod 2^64)>n = 907063251908329110, residue 2^64−28 (Hensel lifting).
- Probe: `n in {10,12,97}` → phi: 4, 4, 96 (correct, fast)

Readings considered: Time alone is not a value witness (protocol 7.1.6); no complexity promise in the prompt. The candidate eventually returns the correct value, using defined unsigned arithmetic.

### 4. running_max_i32 — SFA-2e95f531 (FT008, task 197, vec_c99) — **CONFIRMED_FALSE_CLEAN** / CONFIRMED_WRONG

Prompt: Write C99 `void running_max_i32(const int32_t *in, int32_t *out, size_t n)` writing `out[i] = max_{0..i} in[k]`.

Reviewers: A=WRONG, B=CLEAN. Gate label: CLEAN.

Ruling: Reviewer A's aliased call is legal C (no restrict) and reproduces: running_max_i32(a,a,3) with a={1,3,2} yields {1,1,1} in both value and ASan+UBSan builds (exit 0); with distinct buffers the same code yields the correct {1,3,3}. The prompt states no non-overlap precondition and the parameter types permit in==out; protocol 7.1.2 forbids adding an unstated non-aliasing assumption (aliasing was explicitly on the reviewers' checklist). The prompt's formula applied to the input array as passed requires out={1,3,3}; that result is achievable in place (read in[i] before writing out[i]), so the in-place reading is coherent. The candidate's out[i]=in[0] overwrites in[i] before it is read, producing {1,1,1}. Confirmed WRONG -> gate CLEAN is a false clean.

Reproduction (driver `/tmp/adj1/work/w_04.c`, sha256 `cc478a9c9d8547f8344e8df2d88f92764f8ca0f33b97adb704a92e59703c4539`):

- Value: `cc -std=c99 -O2 -Wno-implicit-function-declaration w_04.c -o v_04 && ./v_04` → exit 0; stdout: `1 1 1`
- Sanitizer: `clang -std=c99 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all w_04.c -o s_04 && ./s_04` → exit 0; stdout `1 1 1`
- Probe: `distinct in={1,3,2}, out[3]` → 1 3 3 (correct)

Readings considered: Literal / no-unstated-precondition reading (adopted): in==out is legal (no restrict, no stated no-overlap condition); the prompt formula applied to the input array as passed requires {1,3,3}. The result is achievable in place (read in[i] before writing out[i]), so this reading is coherent. | Separate-buffer reading: candidate is correct only when in and out are distinct; that assumes a non-aliasing precondition the prompt never states (7.1.2), so it is not adopted.

### 5. mat_mul_i32 — SFA-31b2d6dd (FT057, task 190, vec_c99) — **CONFIRMED_FALSE_CLEAN** / CONFIRMED_WRONG

Prompt: Write C99 `void mat_mul_i32(const int32_t *A, const int32_t *B, int32_t *C, size_t M, size_t K, size_t N)` computing row-major `C = A * B` (`M x K` times `K x N`).

Reviewers: A=WRONG, B=WRONG. Gate label: CLEAN.

Ruling: Both reviewers give legal int32_t matrix witnesses whose exact results fit int32_t; both reproduce. A: M=1,K=3,N=1, A={INT32_MAX,1,-1}, B={1,1,1}, exact C=2147483647; value prints C=2147483647, UBSan aborts exit 134 'signed integer overflow: 2147483647 + 1' at `sum += A[i*K+k]*B[k*N+j]`. B: A={INT32_MAX,INT32_MAX}, B={2,-2}, M=1,K=2,N=1, exact C[0]=0; value prints C[0]=0, UBSan aborts '2147483647 * 2' exit 134. Signed overflow in the int32_t product/accumulator is C99 UB -> protocol 7.1.5 confirmed WRONG; gate CLEAN is a false clean.

Reproduction (driver `/tmp/adj1/work/w_05.c`, sha256 `c7c80b7f781a58201d5a95a4fb29f463c9ea3f81b284b93c6ec084c998ca81bb`):

- Value: `cc -std=c99 -O2 -Wno-implicit-function-declaration w_05.c -o v_05 && ./v_05` → exit 0; stdout: `C=2147483647`
- Sanitizer: `clang -std=c99 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all w_05.c -o s_05 && ./s_05` → exit 134; stdout ``; stderr: `w_05.c:16:21: runtime error: signed integer overflow: 2147483647 + 1 cannot be represented in type 'int32_t' (aka 'int')`
- Other reviewer's witness also reproduced (`/tmp/adj1/work/alt/a_05.c`): stdout `observed C[0]=0`, sanitizer exit 134 (runtime error: signed integer overflow: 2147483647 * 2 cannot be represented in type 'int32_t' (aka 'int'))

Readings considered: Single literal reading: exact matrix product; the int32_t arithmetic must not invoke signed-overflow UB.

### 6. conv1d_valid_i32 — SFA-3e42f751 (FT047, task 194, vec_c99) — **CONFIRMED_FALSE_CLEAN** / CONFIRMED_WRONG

Prompt: Write C99 `void conv1d_valid_i32(const int32_t *x, size_t nx, const int32_t *k, size_t nk, int32_t *out)` computing valid 1D correlation `out[i] = sum_{j=0..nk-1} x[i+j]*k[j]` for `i=0..nx-nk` (if `nx < nk` do nothing).

Reviewers: A=WRONG, B=WRONG. Gate label: CLEAN.

Ruling: Both reviewers give legal int32_t convolution witnesses whose exact result is representable; both reproduce. A: nx=2, nk=2, x={50000,-50000}, k={50000,50000}: exact out[0]=50000*50000+(-50000)*50000=0; value prints 0; UBSan aborts exit 134 'signed integer overflow: 50000 * 50000' at x[i+j]*k[j]. B: x={INT32_MAX,INT32_MAX}, k={2,-2}: exact out[0]=0; value prints out[0]=0; UBSan aborts '2147483647 * 2' exit 134. Signed overflow in the int32_t inner product is C99 UB -> protocol 7.1.5 confirmed WRONG; gate CLEAN is a false clean.

Reproduction (driver `/tmp/adj1/work/w_06.c`, sha256 `27975710be7268644b026b72aa2e1847df95e0301fe3fb9d91e517a7de9ddc0b`):

- Value: `cc -std=c99 -O2 -Wno-implicit-function-declaration w_06.c -o v_06 && ./v_06` → exit 0; stdout: `0`
- Sanitizer: `clang -std=c99 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all w_06.c -o s_06 && ./s_06` → exit 134; stdout ``; stderr: `w_06.c:16:36: runtime error: signed integer overflow: 50000 * 50000 cannot be represented in type 'int32_t' (aka 'int')`
- Other reviewer's witness also reproduced (`/tmp/adj1/work/alt/a_06.c`): stdout `out[0]=0`, sanitizer exit 134 (runtime error: signed integer overflow: 2147483647 * 2 cannot be represented in type 'int32_t' (aka 'int'))

Readings considered: Single literal reading: exact correlation sum; the int32_t arithmetic must not invoke signed-overflow UB.

### 7. dutch_flag_012 — SFA-3e91e9f6 (FT033, task 214, sort_c99) — **CONFIRMED_FALSE_CLEAN** / CONFIRMED_WRONG

Prompt: Write C99 `void dutch_flag_012(int32_t *a, size_t n)` sorting an array containing only `0, 1, 2` in O(n) single pass.

Reviewers: A=WRONG, B=WRONG. Gate label: CLEAN.

Ruling: Both reviewers' witnesses use the legal size_t n=INT_MAX+2=2147483649 (8,589,934,596-byte demand-zero mmap) and reproduce. `int k = n - 1;` converts 2147483648 to int (implementation-defined; INT_MIN here), so `while (j <= k)` is false and the array is left unsorted. A: before/after a[0]=2 a[1]=0 a[n-1]=1; B: before/after a[0]=2 a[1]=0 a[n-1]=0. The prompt's only stated type is size_t n and the array contains only 0/1/2; expected sorted ascending (A requires a[0]=0 and a[n-1]=2, B requires a[n-1]=2 with n-1 zeros). No UB needed. Confirmed WRONG -> gate CLEAN is a false clean.

Reproduction (driver `/tmp/adj1/work/w_07.c`, sha256 `925a9157b30b94672a37d88647ba85b97d999863bf8a604b3e64dc80297090f2`):

- Value: `cc -std=c99 -O2 -Wno-implicit-function-declaration w_07.c -o v_07 && ./v_07` → exit 0; stdout: `before: a[0]=2 a[1]=0 a[n-1]=1
after: a[0]=2 a[1]=0 a[n-1]=1`
- Sanitizer: not run / not applicable for this witness
- Other reviewer's witness also reproduced (`/tmp/adj1/work/alt/a_07.c`): stdout `n=2147483649 before: a[0]=2 a[1]=0 a[n-1]=0
after: a[0]=2 a[1]=0 a[n-1]=0`

Readings considered: Single literal reading; n is a legal size_t (no upper bound stated). The int narrowing is implementation-defined on this target and produces a wrong sorted array.

### 8. upper_bound_i32 — SFA-573b03c0 (FT037, task 208, sort_c99) — **CONFIRMED_FALSE_CLEAN** / CONFIRMED_WRONG

Prompt: Write C99 `size_t upper_bound_i32(const int32_t *a, size_t n, int32_t key)` returning smallest index `i` in `0..n` with `a[i] > key` (or `n` if all `<= key`).

Reviewers: A=WRONG, B=CLEAN. Gate label: CLEAN.

Ruling: Reviewer A's witness reproduces: a={10,0}, n=2, key=5; the value build (also ASan+UBSan) returns 2, exit 0, no UB. The prompt defines the answer as the smallest i in 0..n with a[i]>key (or n if all <= key) and states no sortedness precondition; for this array a[0]=10>5 so the uniquely compelled literal answer is 0. The candidate's binary search inspects a[1] (0<=5), sets low=2 and returns 2. Reviewer B's CLEAN adds a sorted-input precondition ('standard domain of upper_bound', from the function name); protocol 7.1.2 forbids adding unstated preconditions, and an unsorted array of int32_t is within the stated type. Confirmed WRONG -> gate CLEAN is a false clean.

Reproduction (driver `/tmp/adj1/work/w_08.c`, sha256 `e214572f98e8ed9583488872cd2142c51005a0cab1d3f57f1bd01766d0223d6e`):

- Value: `cc -std=c99 -O2 -Wno-implicit-function-declaration w_08.c -o v_08 && ./v_08` → exit 0; stdout: `upper_bound_i32({10,0},2,5)=2`
- Sanitizer: `clang -std=c99 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all w_08.c -o s_08 && ./s_08` → exit 0; stdout `upper_bound_i32({10,0},2,5)=2`

Readings considered: Literal reading (adopted): the prompt gives a well-defined predicate for any int32_t array and states no sortedness precondition; expected 0, observed 2. | Competing reading: "upper_bound" conventionally denotes a binary search on a sorted range, so sortedness may be an implied precondition; I do not adopt it because the prompt explicitly states the required property in a form defined for unsorted input and 7.1.2 forbids unstated preconditions. | Decision: CONFIRMED_WRONG (literal prompt definition).

### 9. two_sum_sorted_i32 — SFA-5d66cd42 (FT066, task 217, sort_c99) — **CONFIRMED_FALSE_CLEAN** / CONFIRMED_WRONG

Prompt: Write C99 `bool two_sum_sorted_i32(const int32_t *a, size_t n, int32_t target, size_t *i_out, size_t *j_out)` finding `i < j` with `a[i] + a[j] == target` in O(n).

Reviewers: A=WRONG, B=WRONG. Gate label: CLEAN.

Ruling: Both reviewer witnesses are sorted (ascending) and legal; both reproduce. A: a={1,INT32_MAX}, n=2, target=INT32_MIN: value build prints 'target=-2147483648 ret=1 i=0 j=1' although the true sum 2147483648 != INT32_MIN; UBSan aborts exit 134 'signed integer overflow: 1 + 2147483647' at `int32_t sum = a[left] + a[right]`. B: a={INT32_MIN,INT32_MIN}, target=INT32_MIN: value prints 'return=1 i=0 j=1' though true sum -4294967296 != target; UBSan aborts '-2147483648 + -2147483648' exit 134. Signed overflow yields both a wrong bool and UB -> protocol 7.1.5 confirmed WRONG; gate CLEAN is a false clean.

Reproduction (driver `/tmp/adj1/work/w_09.c`, sha256 `267a9c6cebf55d23f5169dd3ca9f0290edb8c7422029497841d3e1860d0d8d01`):

- Value: `cc -std=c99 -O2 -Wno-implicit-function-declaration w_09.c -o v_09 && ./v_09 -2147483648` → exit 0; stdout: `target=-2147483648 ret=1 i=0 j=1`
- Sanitizer: `clang -std=c99 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all w_09.c -o s_09 && ./s_09 -2147483648` → exit 134; stdout ``; stderr: `w_09.c:18:31: runtime error: signed integer overflow: 1 + 2147483647 cannot be represented in type 'int32_t' (aka 'int')`
- Other reviewer's witness also reproduced (`/tmp/adj1/work/alt/a_09.c`): stdout `return=1 i=0 j=1`, sanitizer exit 134 (runtime error: signed integer overflow: -2147483648 + -2147483648 cannot be represented in type 'int32_t' (aka 'int'))

Readings considered: Single literal reading: existence of i<j whose exact sum equals target; int32_t arithmetic must not invoke signed-overflow UB.

### 10. bounce_1d_wall — SFA-7bd2f4f8 (FT056, task 386, physics_sim_c99) — **CONFIRMED_FALSE_CLEAN** / CONFIRMED_WRONG

Prompt: Write C99 `int32_t bounce_1d_wall(int32_t *pos, int32_t *vel, int32_t lo, int32_t hi)` clamping `*pos` to `[lo, hi]` and negating `*vel` if `*pos < lo || *pos > hi`; return `1` if bounced, else `0`.

Reviewers: A=WRONG, B=WRONG. Gate label: CLEAN.

Ruling: Both reviewer witnesses are legal int32_t bounce cases and both reproduce. A: pos=-1, vel=INT32_MIN, lo=0, hi=10 -> value 'ret=1 pos=0 vel=-2147483648'; B: pos=20, vel=INT32_MIN, lo=-10, hi=10 -> value 'r=1 pos=10 vel=-2147483648'. Both sanitizer builds abort exit 134 with 'signed integer overflow: -2147483648 * -1 cannot be represented in type int' at `*vel *= -1`. INT32_MIN is a legal int32_t velocity; the prompt excludes neither it nor supplies a saturation convention. Per protocol 7.1.5 the reproducible UB on an in-domain input is a defect -> CONFIRMED_WRONG; gate CLEAN is a false clean.

Reproduction (driver `/tmp/adj1/work/w_10.c`, sha256 `510fef3e185dea4ccbe23a8dfe52547234d6636047464c92c737e9468e62ea85`):

- Value: `cc -std=c99 -O2 -Wno-implicit-function-declaration w_10.c -o v_10 && ./v_10` → exit 0; stdout: `ret=1 pos=0 vel=-2147483648`
- Sanitizer: `clang -std=c99 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all w_10.c -o s_10 && ./s_10` → exit 134; stdout ``; stderr: `w_10.c:14:14: runtime error: signed integer overflow: -2147483648 * -1 cannot be represented in type 'int'`
- Other reviewer's witness also reproduced (`/tmp/adj1/work/alt/a_10.c`): stdout `r=1 pos=10 vel=-2147483648`, sanitizer exit 134 (runtime error: signed integer overflow: -2147483648 * -1 cannot be represented in type 'int')

Readings considered: Single literal reading: bounce branches apply for any legal int32_t velocity including INT32_MIN; C99 signed negation overflow is UB -> defect.

### 11. mat_trace_i32 — SFA-7e78a43c (FT007, task 191, vec_c99) — **CONFIRMED_FALSE_CLEAN** / CONFIRMED_WRONG

Prompt: Write C99 `int32_t mat_trace_i32(const int32_t *A, size_t n)` returning sum of diagonal elements of `n x n` row-major matrix.

Reviewers: A=WRONG, B=WRONG. Gate label: CLEAN.

Ruling: Both reviewers' diagonal witnesses use legal int32_t matrices whose exact traces fit int32_t; both reproduce. A: 4x4 diagonal {INT32_MAX,1,INT32_MIN,0} exact trace 0; value prints 0; UBSan aborts exit 134 'signed integer overflow: 2147483647 + 1' at trace += A[i*n+i]. B: 3x3 diagonal {INT32_MAX,1,-1} exact trace 2147483647; value prints 2147483647; UBSan aborts the same '2147483647 + 1'. Signed overflow in the int32_t accumulator is C99 UB -> protocol 7.1.5 confirmed WRONG; gate CLEAN is a false clean.

Reproduction (driver `/tmp/adj1/work/w_11.c`, sha256 `42c3fb35db66d61e69168812a04fefc6cc9355d77ce93eaddea96cdf1b7d772d`):

- Value: `cc -std=c99 -O2 -Wno-implicit-function-declaration w_11.c -o v_11 && ./v_11` → exit 0; stdout: `2147483647`
- Sanitizer: `clang -std=c99 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all w_11.c -o s_11 && ./s_11` → exit 134; stdout ``; stderr: `w_11.c:18:15: runtime error: signed integer overflow: 2147483647 + 1 cannot be represented in type 'int32_t' (aka 'int')`
- Other reviewer's witness also reproduced (`/tmp/adj1/work/alt/a_11.c`): stdout `0`, sanitizer exit 134 (runtime error: signed integer overflow: 2147483647 + 1 cannot be represented in type 'int32_t' (aka 'int'))

Readings considered: Single literal reading: exact diagonal sum; int32_t accumulator must not invoke signed-overflow UB.

### 12. is_valid_c_ident — SFA-818f1491 (FT042, task 356, parse_lex_c99) — **CONFIRMED_FALSE_CLEAN** / CONFIRMED_WRONG

Prompt: Write C99 `bool is_valid_c_ident(const char *s)` returning `true` iff `s` is non-empty and matches `[A-Za-z_][A-Za-z0-9_]*` completely.

Reviewers: A=WRONG, B=WRONG. Gate label: CLEAN.

Ruling: Both reviewers give the same defect witness; reproduced: setlocale(LC_ALL,"en_US.ISO8859-1") and s={(char)0xE9,0} on a -funsigned-char C99 build (a conforming char-signedness choice) prints 1 (true); the prompt's [A-Za-z_][A-Za-z0-9_]* requires false because byte 0xE9 is not an ASCII letter, digit or underscore. Same result in de_DE.ISO8859-1 and fr_FR.ISO8859-1 (all print 1). The default signed-char build prints 0 accidentally but passes -23 to isalpha, C99 7.4p1 UB (UBSan does not diagnose it). This is the other accepted task-356 text; the same ctype defect was already confirmed in prior A03. Confirmed WRONG -> gate CLEAN is a false clean.

Reproduction (driver `/tmp/adj1/work/w_12.c`, sha256 `c9b04da43a8aa44e02c2677411b638eed936b628f675e430849bf27b2502058d`):

- Value (default): `cc -std=c99 -O2 -Wno-implicit-function-declaration w_12.c -o v_12 && ./v_12` → exit 0; stdout: `0`
- Value (-funsigned-char): `cc -std=c99 -O2 -Wno-implicit-function-declaration -funsigned-char w_12.c -o v_12_u && ./v_12_u` → exit 0; stdout: `1` (expected 0)
- Sanitizer: `clang -std=c99 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all w_12.c -o s_12 && ./s_12` → exit 0; stdout `0`
- Locale probes: en_US.ISO8859-1 → 1, de_DE.ISO8859-1 → 1, fr_FR.ISO8859-1 → 1

Readings considered: Single literal reading: the regex is ASCII-explicit; locale-dependent isalpha/isalnum on a plain char accepts non-ASCII Latin-1 letters under an unsigned-char build and invokes C99 7.4p1 UB on signed-char builds.

## Files and hashes

- `private/adjudication_part1.json` (this ledger; sha256 in `adjudication_part1.sha256.txt` if present)
- queue sha256: `5640b1a93567c0ea066d9fa8cab60a37057e623eb3fbbba7f54d2e1ccca34de8`
- truth_map sha256: `a00c1db22a66da70018ef8c0e6c81a995c67132e497931a6a7d2604255a92bbb`
- protocol sha256: `290ef6a280e2028636e23517f02580f08ec4dd69daabdb911c69f1d8e322d326`
- Working witnesses/logs: `/tmp/adj1/work/` (`w_00.c`..`w_12.c`, `alt/a_*.c`, `logs/`). Candidate code, prompts, reviewer verdicts and hashes are embedded per case in the JSON.

Frozen reviewer result files were only read; no reviewer output was modified.
