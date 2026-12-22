# N1-01 SomaCross win audit — prompt & target/harness exposure

Generated: 2026-12-20T22:01:40Z · mode: DRY RUN — static prompt/target exposure (no GPU run)

This is the readable side file for the N1-01 SomaCross pilot win audit (`experiment_n1_01_somacross_win_audit.py`). For every audited cell it exposes the exact system/user prompt and the exact target/harness string passed to `B.verify(arm, raw, target)`. The point is to let a human (or agent) judge whether a cross-family pass is a genuine solve of the task's own harness, or a verifier-provenance artifact caused by dispatching by ARM name.

- Dataset arm: `B.ARMS[eval_items[tid][0]]` (the task's original/canonical arm).
- Alt arm: the arm whose greedy generation passed under the pilot's `B.verify(alt_arm, raw, target)`.
- Verifier family: the terminal callable reached by the literal `verify` dispatch chain (`run_c_test`, `run_vec_c_test`, `verify_c99_fenced`, ...). The map is re-derived from the benchmark source by the script without importing torch.

## Summary

| task | alt arm | dataset arm | alt verifier | dataset verifier | cross-family | max_t | pilot gen_sha256 | pilot chars |
|---|---|---|---|---|---|---|---|---|
| 176 | `proto` | `bit_c99` | `run_c_test` | `run_c_test` | no | 220 | `f14665cd70385848…` | 401 |
| 176 | `dsc` | `bit_c99` | `run_c_test` | `run_c_test` | no | 220 | `f14665cd70385848…` | 401 |
| 176 | `simd_swar_c99` | `bit_c99` | `verify_c99_fenced` | `run_c_test` | YES | 220 | `3520dcc523976b54…` | 661 |
| 176 | `parse_lex_c99` | `bit_c99` | `verify_c99_fenced` | `run_c_test` | YES | 220 | `b9e5335fead2961e…` | 706 |
| 243 | `bit_c99` | `matrix_c99` | `run_c_test` | `verify_c99_fenced` | YES | 220 | `c2cde2a7dec1a97d…` | 550 |
| 308 | `vec_c99` | `math_int_c99` | `run_vec_c_test` | `verify_c99_fenced` | YES | 220 | `fa6d26fa12db9b0f…` | 560 |
| 308 | `crypto_c99` | `math_int_c99` | `verify_c99_fenced` | `verify_c99_fenced` | no | 220 | `348fc1e2b04800f0…` | 812 |
| 308 | `endian_pack_c99` | `math_int_c99` | `verify_c99_fenced` | `verify_c99_fenced` | no | 220 | `c6cede704eca91d6…` | 823 |
| 308 | `pid_ctrl_c99` | `math_int_c99` | `verify_c99_fenced` | `verify_c99_fenced` | no | 220 | `16fadffafaadf183…` | 817 |
| 336 | `graph_bfs_c99` | `graph_bfs_c99` | `verify_c99_fenced` | `verify_c99_fenced` | no | 420 | `009e8f6945ae7e41…` | 1412 |

Cross-family cells: 4 of 10. Same-family cells call the SAME terminal verifier function on the same raw + target, so the two verdicts are mechanically identical (barring nondeterministic verifier side effects). Cross-family cells are the actual audit question.

**No GPU audit results yet** (this file was written by the dry-run static exposure). The pilot saved only `gen_sha256`/`gen_chars`, so no raw text exists for these cells until the audit is actually run with `--yes-run-gpu` (10 oneshot greedy re-generations).

## Verifier-family notes (read from the current, hash-pinned sources)

- **`run_c_test`** — legacy C harness: rejects raw text containing a ``` markdown fence (markdown_fence_violation); prepends <assert.h>/<stddef.h>/<stdint.h>; concatenates raw + harness unchanged and compiles with `cc -std=c99 -O2`; accepts on return code 0 only (no accept nonce, no exit/asm bans).
- **`run_vec_c_test`** — legacy vector-C harness: strips #include lines from raw and harness; prepends <assert.h>/<stdbool.h>/<stddef.h>/<stdint.h>/<stdio.h>; concatenates raw + harness, `cc -std=c99 -O2`; accepts on return code 0 only. No fence extraction, no nonce.
- **`verify_c99_fenced`** — hardened C harness (soma_v2_engine.verify_c99_fenced): extracts a ```-fenced block if present; bans constructor/destructor/exit/abort/asm/syscall/assert-override and most preprocessor directives; hoists standard includes; renames candidate/harness main; accepts only when the harness main returns 0 AND a random accept nonce is printed.

Dispatch chain followed (file: sha256):

- `experiment_wave338_soma_v412_corrected_benchmark.py` — `450571895658a5aa…`
- `experiment_wave252_soma_v37_ternary_35skill.py` — `8471dda2dc35f6b7…`
- `experiment_wave249_soma_v36_ternary_34skill.py` — `c211e7b7002c3de3…`
- `experiment_wave246_soma_v35_ternary_33skill.py` — `b13dc2cb7367e3e8…`
- `experiment_wave244_soma_v34_ternary_25.py` — `07299d9e4f6d754f…`
- `experiment_wave232_soma_v33_ternary_24.py` — `14dd7cfa58d9cdbf…`
- `experiment_wave229_ternary_v32plus_cascade.py` — `3755ad542f71b677…`
- `experiment_wave219_32skill_soma_v32.py` — `a4dd3e37f1a23ddc…`
- `experiment_wave215_31skill_soma_v31.py` — `5a9c0d800537ba4d…`
- `experiment_wave209_30skill_soma_v30.py` — `0860607215ff359b…`
- `experiment_wave204_29skill_soma_v28.py` — `e7e564fd137d71ab…`
- `experiment_wave201_28skill_soma_v27.py` — `fa1ddc0887770897…`
- `experiment_wave198_27skill_soma_v26.py` — `db4676f6b3f01d46…`
- `experiment_wave192_26skill_soma_v25.py` — `aa6e394d13b63873…`
- `experiment_wave183_25skill_soma_v24.py` — `80b8f05dd20dd24c…`
- `experiment_wave178_24skill_soma_v23.py` — `5ac23889c1d4d1c4…`
- `experiment_wave175_23skill_soma_v22.py` — `35ca6a1fa291826c…`
- `experiment_wave168_22skill_soma_v21.py` — `a48955f24b612399…`
- `experiment_wave163_21skill_cascade.py` — `47fd3b097aefa8de…`
- `experiment_wave160_20skill_cascade.py` — `c49e7bc296d2874b…`
- `experiment_wave157_19skill_cascade.py` — `ce22b528dccb084d…`
- `experiment_wave153_18skill_cascade.py` — `f649b081aca65971…`
- `experiment_wave149_17skill_cascade.py` — `29cd758143be767c…`
- `experiment_wave136_16skill_ternary_cascade.py` — `17118b6ba5fd41d4…`
- `experiment_wave108_15skill_dual_bundle_and_cascade.py` — `5a52dc2e2bcf9f2f…`
- `experiment_wave104_14skill_cascade_148tasks.py` — `e8aa018c7710074c…`

## Task 176 — dataset arm `bit_c99` — `BIT_UNSEEN_10[8]` — max_t 220

Cells audited for this task: `proto` (alt verifier `run_c_test`), `dsc` (alt verifier `run_c_test`), `simd_swar_c99` (alt verifier `verify_c99_fenced`), `parse_lex_c99` (alt verifier `verify_c99_fenced`)

Source: `experiment_wave147_bit_c99_rsi.py` · list `BIT_UNSEEN_10[8]` (layout arm `bit_c99`).

### System prompt (sha256 `b9db93cec636056d61ddc8bceba71b5660c84c6c165aedb2dae79c02ac6113dc`, 193 chars)

```text
You are an expert C99 embedded bit-manipulation engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences, include <stdint.h>, <stddef.h>, <stdbool.h> as needed).
```

### User prompt (sha256 `739b6934d965af7e3c53a25d8472134f208e3da6fb38f02fcdbf00d7c169712a`, 138 chars)

```text
Write `uint8_t bit_crc8(const uint8_t *data, size_t len)` in C99: standard CRC-8 with polynomial `0x07` (init 0, MSB-first, no final XOR).
```

### Target / harness (sha256 `b3fa540a589a86684011480a824dbb931337612983e21e0eb1a78589a2b3ab6b`, 202 chars)

The T1-03 benchmark errata was applied to this target (`0x95u` → `0x97u`); this is the exact string in `eval_items[tid][3]` and it matches the pilot's target_sha256.

This exact target/harness string is passed unchanged to BOTH verifiers (`B.verify(alt_arm, raw, target)` and `B.verify(dataset_arm, raw, target)`).

```c
#include <stdio.h>
#include <stdint.h>
#include <stddef.h>
int main(void){uint8_t d[]={0x31,0x32};uint8_t c=bit_crc8(d,2);uint8_t c1=bit_crc8(d,1);if(c1!=0x97u||c==0)return 1;printf("PASS\n");return 0;}
```

### Cells

#### Cell task 176 / arm `proto`

- alt verifier: `run_c_test` · dataset verifier: `run_c_test` · cross-family: False
- pilot arm_pass: True · pilot gen_sha256: `f14665cd70385848e641f504927f8c9b76cfc73b53e3d89c13c9c117211fe5c6` · pilot gen_chars: 401
- reproduced raw: **not yet produced** (dry run; pilot did not save raw text).

#### Cell task 176 / arm `dsc`

- alt verifier: `run_c_test` · dataset verifier: `run_c_test` · cross-family: False
- pilot arm_pass: True · pilot gen_sha256: `f14665cd70385848e641f504927f8c9b76cfc73b53e3d89c13c9c117211fe5c6` · pilot gen_chars: 401
- reproduced raw: **not yet produced** (dry run; pilot did not save raw text).

#### Cell task 176 / arm `simd_swar_c99`

- alt verifier: `verify_c99_fenced` · dataset verifier: `run_c_test` · cross-family: True
- pilot arm_pass: True · pilot gen_sha256: `3520dcc523976b54d558de4a54ba2927d2727901717b95a90ee4e2ea8e1d9cfd` · pilot gen_chars: 661
- reproduced raw: **not yet produced** (dry run; pilot did not save raw text).

#### Cell task 176 / arm `parse_lex_c99`

- alt verifier: `verify_c99_fenced` · dataset verifier: `run_c_test` · cross-family: True
- pilot arm_pass: True · pilot gen_sha256: `b9e5335fead2961e8f21d14a8428143ed41344904e39db19f33cb052801d6339` · pilot gen_chars: 706
- reproduced raw: **not yet produced** (dry run; pilot did not save raw text).

## Task 243 — dataset arm `matrix_c99` — `MAT_UNSEEN_10[5]` — max_t 220

Cells audited for this task: `bit_c99` (alt verifier `run_c_test`)

Source: `experiment_wave176_matrix_c99_rsi.py` · list `MAT_UNSEEN_10[5]` (layout arm `matrix_c99`).

### System prompt (sha256 `0e3e17db8647f556fbdd42810486d5a70a899790cea140b312cce8fdd4eba171`, 142 chars)

```text
You are an expert C99 embedded vision & matrix math engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences).
```

### User prompt (sha256 `4a003b41251eb993c44dfb55d5cf823a1bd84fc92fffcef2f55e492cb4e9fab2`, 187 chars)

```text
Write C99 `void sobel_gx_3x3_i32(const uint8_t *img, int32_t *gx, int h, int w)` computing horizontal Sobel `[-1 0 1; -2 0 2; -1 0 1]` on interior `(1<=r<h-1, 1<=c<w-1)` and 0 on borders.
```

### Target / harness (sha256 `87faa84f7810a309c627aa78287715f0b04b83616de8b353550b68159dfc1607`, 153 chars)

This exact target/harness string is passed unchanged to BOTH verifiers (`B.verify(alt_arm, raw, target)` and `B.verify(dataset_arm, raw, target)`).

```c
int main(void){uint8_t i[9]={0,0,10, 0,0,10, 0,0,10};int32_t gx[9];sobel_gx_3x3_i32(i,gx,3,3);if(gx[4]!=40||gx[0]!=0)return 1;printf("PASS\n");return 0;}
```

### Cells

#### Cell task 243 / arm `bit_c99`

- alt verifier: `run_c_test` · dataset verifier: `verify_c99_fenced` · cross-family: True
- pilot arm_pass: True · pilot gen_sha256: `c2cde2a7dec1a97d02dbb09cc2e167947df10fd652dca3d0db9c75c40b7324c6` · pilot gen_chars: 550
- reproduced raw: **not yet produced** (dry run; pilot did not save raw text).

## Task 308 — dataset arm `math_int_c99` — `MI_UNSEEN_10[0]` — max_t 220

Cells audited for this task: `vec_c99` (alt verifier `run_vec_c_test`), `crypto_c99` (alt verifier `verify_c99_fenced`), `endian_pack_c99` (alt verifier `verify_c99_fenced`), `pid_ctrl_c99` (alt verifier `verify_c99_fenced`)

Source: `experiment_wave213_math_int_c99_rsi.py` · list `MI_UNSEEN_10[0]` (layout arm `math_int_c99`).

### System prompt (sha256 `c42ab2d7241446a33d71db425bd828f5ea012d5573803a94311e1620c9fd1cef`, 146 chars)

```text
You are an expert C99 embedded systems and integer-math engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences).
```

### User prompt (sha256 `a23601aef7d3195f385b6cd6ab087dacfc476da8b19f616d1caafa6226478169`, 91 chars)

```text
Write C99 `uint32_t isqrt_u32(uint32_t x)` returning `floor(sqrt(x))` without float/math.h.
```

### Target / harness (sha256 `193d41137584fae9229cfd4ab0fde8b2307db1750004726ee6fd14bb5a6f523e`, 138 chars)

This exact target/harness string is passed unchanged to BOTH verifiers (`B.verify(alt_arm, raw, target)` and `B.verify(dataset_arm, raw, target)`).

```c
int main(void){if(isqrt_u32(0)!=0||isqrt_u32(24)!=4||isqrt_u32(25)!=5||isqrt_u32(0xFFFFFFFFu)!=65535u)return 1;printf("PASS\n");return 0;}
```

### Cells

#### Cell task 308 / arm `vec_c99`

- alt verifier: `run_vec_c_test` · dataset verifier: `verify_c99_fenced` · cross-family: True
- pilot arm_pass: True · pilot gen_sha256: `fa6d26fa12db9b0fcc94035bcbf372a86631baa209bac457bbc1f3f304815ffb` · pilot gen_chars: 560
- reproduced raw: **not yet produced** (dry run; pilot did not save raw text).

#### Cell task 308 / arm `crypto_c99`

- alt verifier: `verify_c99_fenced` · dataset verifier: `verify_c99_fenced` · cross-family: False
- pilot arm_pass: True · pilot gen_sha256: `348fc1e2b04800f0e401c3a62e9e4ff270b4571f1c68dacb28960e4ba4097df4` · pilot gen_chars: 812
- reproduced raw: **not yet produced** (dry run; pilot did not save raw text).

#### Cell task 308 / arm `endian_pack_c99`

- alt verifier: `verify_c99_fenced` · dataset verifier: `verify_c99_fenced` · cross-family: False
- pilot arm_pass: True · pilot gen_sha256: `c6cede704eca91d616fa5fa18746254d160858e33f1875b1a185c82ef8e352c8` · pilot gen_chars: 823
- reproduced raw: **not yet produced** (dry run; pilot did not save raw text).

#### Cell task 308 / arm `pid_ctrl_c99`

- alt verifier: `verify_c99_fenced` · dataset verifier: `verify_c99_fenced` · cross-family: False
- pilot arm_pass: True · pilot gen_sha256: `16fadffafaadf1831cda26f7b66a43ee34c8e077c7b8fbef512d7b819024dd54` · pilot gen_chars: 817
- reproduced raw: **not yet produced** (dry run; pilot did not save raw text).

## Task 336 — dataset arm `graph_bfs_c99` — `GRAPH_UNSEEN_10[8]` — max_t 420

Cells audited for this task: `graph_bfs_c99` (alt verifier `verify_c99_fenced`)

Source: `experiment_wave220_graph_bfs_c99_rsi.py` · list `GRAPH_UNSEEN_10[8]` (layout arm `graph_bfs_c99`).

### System prompt (sha256 `027d1917cf2798315569b51f2e6652e2603ff272351fff1c66a510ec04d08363`, 156 chars)

```text
You are an expert C99 embedded systems and static graph algorithm engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences).
```

### User prompt (sha256 `90e190770980678ba427659f7baa6b388f9ff2d0847f40859d8f15c3a466cc94`, 221 chars)

```text
Write C99 `int dijkstra_shortest(const int *w, int n, int src, int dst)` on `n x n` weight matrix (`n <= 32`, `w[u * n + v] <= 0` means no edge, positive means weight), returning shortest path cost or `-1` if unreachable.
```

### Target / harness (sha256 `cd88b621f3af828380256e85174644568e9bade843291b2dadebe38022d8d785`, 178 chars)

This exact target/harness string is passed unchanged to BOTH verifiers (`B.verify(alt_arm, raw, target)` and `B.verify(dataset_arm, raw, target)`).

```c
int main(void){int w[9]={0,5,1, 0,0,0, 0,2,0};if(dijkstra_shortest(w,3,0,1)!=3||dijkstra_shortest(w,3,1,0)!=-1||dijkstra_shortest(w,3,2,2)!=0)return 1;printf("PASS\n");return 0;}
```

### Cells

#### Cell task 336 / arm `graph_bfs_c99`

- alt verifier: `verify_c99_fenced` · dataset verifier: `verify_c99_fenced` · cross-family: False
- pilot arm_pass: True · pilot gen_sha256: `009e8f6945ae7e41425acdb2934db267bc5573ce76aaeece32a9ff2e5efe0a8b` · pilot gen_chars: 1412
- reproduced raw: **not yet produced** (dry run; pilot did not save raw text).

## What this exposes / does not prove

- A pass accepted by the alt-arm verifier but rejected by the dataset-arm verifier is a verifier-provenance artifact: the task's own verifier does not certify it. Do not count it.
- A pass accepted by BOTH verifiers on this raw is certified by the task harness.
- Agreement for one raw does NOT prove the two verifier families are equivalent in general. It is evidence for this reproduced output only. Same-family cells are identical calls by construction.
- If gen_sha256 does not match the pilot row, the re-generation is not the pilot output: report reproducibility failure; no conclusion about the pilot's verdict follows from that raw.

