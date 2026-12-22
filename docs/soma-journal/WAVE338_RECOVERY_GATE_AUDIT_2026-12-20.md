# Wave-338 v4.12 recovery gate — independent audit (2026-12-20)

Auditor: independent recovery/gate auditor. Method: read-only inspection of local files,
`deepseek-gpu-rsi.jsonl` history, the launcher payload, and receipts. No GPU/Colab
operation and no existing file was modified. Status time: 2026-12-20 ~20:14Z
(the benchmark result landed at 20:12:14Z).

## Bottom line

1. **Bundle is internally consistent and matches every stated local claim** (size, SHA-256,
   44 skills, 89 manifest files, all manifest hashes, 15 fp16 arms). The three teacher
   members are byte-identical to the three local teacher carts, whose SHA-256 prefixes are
   recorded in the history just before the original v4.12 run. The sort cart's **payload**
   CRC-32 is `0x52C3A1E0` (equal to its trailing footer).
2. **The corrected benchmark is not a clean apples-to-apples replication of the historical
   423.** Tasks, model, quantization, errata and sampling settings match, but the current
   run uses verifier `soma_v2_engine.py` SHA-256 `d89ac6e6...` (D12-11 "isolated-TU"
   hardening) while the historical corrected 423 used `7b1d5d56...` (T1-03 patch only).
   All 28 C arms (~280/448 tasks) go through the changed `verify_c99_fenced`. Expected
   score can move in either direction; a difference from 423 is therefore confounded.
   The run was a **confounded behavioral read**, not a clean replication.
3. **The run completed at 20:12:14Z: 416/448 (Stage-1 344 + Stage-2 72), KILL.**
   Under the pre-registered numeric rule this is a **FAIL** (≤416; z ≈ −3.28 vs the
   historical mean 424.8, 95% prediction interval [416.6, 433.0]). But it is **not a clean
   falsification of the recovered weights**: the entire Stage-1 deficit is in the 28 C
   arms whose verifier changed. C total 257 vs historical 262–266 (mean 265.0, sd 1.73,
   z ≈ −4.6); non-C total 159, inside the historical range 157–161, and non-C Stage-1 128
   equals the corrected-423 value exactly. This points at the D12-11 verifier hardening
   (and/or a C-specific bundle change), not generic run noise. Do **not** certify
   "recovered v4.12"; also do **not** book 416 as proof the teacher payload is inequivalent.
4. **Without the original archive/manifest digest, content identity cannot be established.**
   The archive SHA is also not a stable content ID: `pack_hybrid_cascade` writes the gzip
   header with the current mtime (and the filename), so re-packing the same content yields
   a different archive SHA-256. The in-run bundle sha was `edff888c...`, not the
   pre-built `048ce0ea...`, confirming this (see §5). A content-level digest should be
   recorded instead.
5. Decision rule (details in §3): with the same engine, PASS/consistent = 423–428/448;
   ambiguous = 417–422 or 429–432; FAIL = ≤416 or ≥433 (95% t4 prediction interval
   [416.6, 433.0] from the five pre-loss scores). Any single run in/near the historical
   range proves only consistency, not recovery.

## 1. Local bundle verification

Target: `.soma-colab-runtime/wave338-recovery/soma_v412_reconstructed_ternary_44skill.soma_cascade`

| item | measured | status |
|---|---:|---|
| size | 5,744,781 bytes (5.47878 MiB; reported 5.479) | matches |
| archive SHA-256 | `048ce0ea81baafda3239af165842a7dd6f97ce8fdc049cffe078897a66b632f7` | matches |
| tar entries | 90 = 89 payload files + `manifest.json` | |
| manifest `n_skills` / `arms` / files | 44 / 44 / 89 | matches |
| formats | 59 `ternary_1p58b` + 30 `fp16` | 29 ternary + 15 fp16 arms × 2 tiers |
| manifest hash check | 89/89 member sha256 and byte sizes match | PASS (0 mismatches, 0 missing, 0 extra) |
| fp16 arm set | 15 arms, same set as v4.7 | |
| manifest sha256 | `a7d7ea8749d186a2dc10d3732da26b35730386048779a3a420cc97abb930d7fe` (16,537 B) | |
| sha256 of decompressed tar | `d21deae027308de7965e2a4cb176d2604e82cfe13b7107aae74b62a2a6375f5d` | content anchor |
| gzip header mtime | 2026-12-20 19:40:13Z | archive SHA is time-dependent |

Structure: 44 arms × 2 tiers = 88 files, plus the shared `3b_cot.tcart` (the `cot` helper is
not one of the 44 arms) = 89. `manifest.json` is the 90th tar member. Tar entries have
mtime 0, uid/gid 0, mode 0644. Files total 7,609,087 bytes; decompressed tar 7,690,240 B.

Caveats:
- All 89 payload checks are **self-consistency** (manifest vs members), not comparison to
  the lost original. **No original archive digest or manifest hash record exists locally.**
- The reconstruction is built from `soma_v47_ternary_44skill.soma_cascade`
  (5,743,793 B, SHA-256 `99efe3bce9874a657dc9e8410c1c292ffb3adbbfad3889c701950f52bec88b79`,
  checked by the script) plus the three pinned teacher carts. In `--recovery-dir` mode the
  staging directory contains only those three carts, so `restore_missing_from_v25` fills
  the other 41 p15/p3 inputs from the v4.7 archive before re-packing. Whether the original
  07:01Z run had individual `/tmp` carts that took precedence is **not recorded** (the
  history shows only the four explicitly checked names). This is a second, structural
  uncertainty about whether the input state is identical to the original.
- 63/90 tar members differ from the v4.7 bundle (62/89 payload files + manifest): all 59
  `.tcart` members (29 ternary arms × 2 tiers plus the `3b_cot` helper; dequantize →
  re-quantize round-trips) and the 3 `1p5b_*` teacher `.soma_cart` members. The other 27
  fp16 files match v4.7. This is expected from `pack_hybrid_cascade` but cannot be checked
  against the lost original.

### Teacher carts (local file = bundle member)

| cart | bytes | SHA-256 | payload CRC-32 | footer |
|---|---:|---|---|---|
| `rsi-sortc99-14bteacher-1p5b-gen1-r4.soma_cart` | 96,688 | `7ca3e9165ea0fccb20aa463371a54df523d153e175f971515b5f23bf6a4cdbac` | `0x52C3A1E0` | `0x52C3A1E0` |
| `rsi-dsuc99-14bteacher-1p5b-gen1-r4.soma_cart` | 96,688 | `748e66ef8007246deeed26cda8e2af664d3cceaae60a8ba30529927ae5373c28` | `0x771E06A2` | `0x771E06A2` |
| `rsi-rlec99-14bteacher-1p5b-gen1-r4.soma_cart` | 96,688 | `b975cbfe7c6c6853021e9af16704c30ab45f11c11c97b0e462e90589dc6f7130` | `0xEF172240` | `0xEF172240` |
| wrong/regen sort (`...keep_20261220...`) | 96,688 | `99a13d76111e9cee54fd0152a89acbb908be6117e0c080fe4fc952f68b45630a` | `0xAE4928AE` | `0xAE4928AE` |

`zlib.crc32(cart[:-4]) == little-endian(cart[-4:])` for all four. All four full-file
CRC-32 values are `0x2144DF1C`; comparing that *full-file* CRC to the historical
*payload* CRC is a scope error (the old incident note did exactly that). The correct check
is the scope-matched payload CRC above.

History cross-check (`deepseek-gpu-rsi.jsonl`, read-only Python):
- `2026-12-19T07:00:56Z`: `/tmp/rsi-sortc99-14bteacher-1p5b-gen1-r4.soma_cart` → `cart True 96688 7ca3e9165ea0`.
  This is 5 seconds before the engine hash check for the original 427 run.
- `2026-12-19T02:28:19Z`: sort cart (pre-harvest version) `32c8430de505`; dsu `748e66ef8007`.
- `2026-12-19T06:01:02Z`: rle `b975cbfe7c6c` (96688 B).
- The three bundle members `1p5b_sort_c99.soma_cart`, `1p5b_dsu_graph_c99.soma_cart`,
  `1p5b_rle_hist_c99.soma_cart` carry exactly these SHA-256 values.
- **The literal CRC `0x52C3A1E0` (or its decimal form) does not occur in
  `deepseek-gpu-rsi.jsonl`.** It is in `soma-next/moonshot/wave326_sort_regen_results.json`
  (`"crc32": "0x52C3A1E0"`), the incident notes, and is verified locally by computing the
  payload CRC. So the history independently corroborates the SHA prefix and size; the CRC
  is corroborated only by the sibling Wave-326 result + local recomputation, not by that
  history file.

## 2. Is the gate apples-to-apples with corrected 423?

Reference receipt (`wave338_v412_corrected_results.json`, 2026-12-20 05:22:27Z):
`n_total 448`, `bundle_mb 5.479`, `stage1 353`, `stage2 70`, `cascade_total 423`,
verdict KILL. Its run started 04:52:18Z.

### What matches

- **Same 448 tasks / same prompt list.** The corrected script is the original
  `experiment_wave338_soma_v412_ternary_44skill.py` plus the two T1-03 errata only:
  `BIT_UNSEEN_10[8]` harness `0x95u` → `0x97u`; `GRAPH_UNSEEN_10` max_t 280 → 420
  (verified by diffing original→seeded→corrected). `n_total` is computed from the same
  list definitions; all receipts say 448.
- **Same answer path / scoring.** Same per-arm dispatch (`verify_35` chain and the same
  `verify_c99_fenced`); same 4-sample Bo4 Stage-1 logic and 3B Stage-2 rescue logic;
  same extraction/fencing behavior at the source level.
- **Same model & quantization.** Qwen/Qwen2.5-Coder-1.5B-Instruct and
  Qwen/Qwen2.5-Coder-3B-Instruct, bf16 (L4), `quantize_spine_asym_4bit_inplace(..., 64)`,
  ternary packing tau=0.55, same `ALPHA_15_MAP` (sort 0.35, dsu 0.85, rle 0.35).
- **Same sampling conditions.** Unseeded sampling (no `manual_seed`) in both the
  historical corrected script and the current one; Stage-1 do_sample temp 0.55 top_p 0.92
  num_return_sequences 3, Stage-2 turns as in the original. Same stated hardware L4.
- **Same errata.** Yes, both include the `0x95u→0x97u` and graph 280→420 changes.
- **Script bytes.** The launcher payload was decoded in memory. Its embedded
  `experiment_wave338_soma_v412_corrected_benchmark.py` is byte-identical to the local
  file (SHA-256 `450571895658a5aa1a5def9357bd049b8f8470f993b61c0d3f9662e3013fbafa`);
  its `soma_v2_engine.py` and the three teacher carts are byte-identical to local.

### The verifier drift (the material confound)

History shows the engine SHA at each point:

| time (UTC) | event / engine SHA-256 |
|---|---|
| 2026-12-19 07:01:11Z | original 427 run: `2e6ead6bf3e99126d419635306bfb0719889edbf88011e1543bfcd615ee404f7` |
| 2026-12-19 19:46:20Z | T1-03 patch uploaded; 19:47:37Z hash `7b1d5d56560cdf82ab17ae3af85b502fdd210d2748df72b9d746a2664a9d3008` |
| 2026-12-20 04:52:02Z | **corrected 423 run** began with `7b1d5d56...` |
| 2026-12-20 05:24–06:25Z | corrected+seeded 421/427 runs also `7b1d5d56...` |
| 2026-12-20 13:00–13:06Z | D12-11 hardening uploads → `d89ac6e6...` |
| 2026-12-20 18:39:03Z | engine `d89ac6e63c33b85d065ea7b38839fcc0a138607e65e3d7d34d8afb285d99bba5` |
| 2026-12-20 ~19:40Z | launcher payload (current run) contains that same `d89ac6e6...` engine |

I reconstructed `7b1d5d56...` by applying
`docs/soma-journal/T1_03_SOMA_V2_ENGINE.patch` to
`soma-next/moonshot/soma_v2_engine.py.pre_t1_03` in a temp dir (SHA matched exactly).
The exact delta from the historical-corrected engine to the current one is the D12-11
hardening, all inside `verify_c99_fenced`:

- reject `#define/#undef assert`; reject all preprocessor directives except object-like
  uppercase integer-constant macros;
- compile candidate and harness as **separate translation units**
  (`-Dmain=__soma_candidate_main` on candidate, `-Wno-implicit-function-declaration` on
  both compiles), replacing the old single-TU `#define main __soma_harness_main` layout;
- (plus `extract_fenced_block`/headers/nonce/exit-constructor-asm screening already present
  in the T1-03 patch, not new).

Scope: 28 of 44 arms are C arms (`*_c99`, including `c99`), i.e. **~280 of 448 tasks**,
and they all route to central `verify_c99_fenced` via the verify_35→verify_34→… chain.
Only the 16 non-C arms (168 tasks) are unaffected. Evidence that this can change scores:
the only other 448-task run on the hardened engine is the v4.12R corrected run:
416 (349+67) vs 424 and 422 on the same 5.489 MiB R bundle before hardening (then
`7b1d5d56...`, no errata). That comparison mixes hardening and errata and involves a
different bundle, but it is at least consistent with a real shift. There is **no**
hardened-engine run of the original/v4.12 bundle to calibrate the effect.

Secondary condition caveat: the new launcher installs any missing package unpinned
(`transformers>=4.56,<6`; torch/accelerate unspecified) into a fresh session, and the
history never recorded torch/transformers versions for the original runs. This is another
unrecorded environment variable (probably small, but not controlled).

**Verdict on apples-to-apples:** not clean. Same task set/model/quantization/errata, but
a different active verifier for up to ~280 tasks means the expected score under the
reconstruction is unknown relative to 423. A current score of 423 would be consistent;
a 426–428 could be verifier noise rather than a better teacher; a 417–421 could be
hardening rather than a different model. A same-verifier rerun is required before causal
claims about the reconstructed teacher.

## 3. Falsifiable decision rule

Historical anchors: five pre-loss v4.12 totals `[427, 426, 423, 421, 427]`, mean **424.8**,
sample sd **2.683** (range 421–427; SE 1.20). Stage-1 mean 352.4 sd 2.41. The corrected
protocol alone (corrected 423 + seeded 421 + seeded 427) has mean 423.67, sd 3.06 (n=3).
Note the five mix pre-/post-T1-03, errata and seeded protocols, so 2.68 is a rough noise
scale, not a rigorous controlled error model.

Normal-approximation quantities for one new same-state score X:
- 95% CI for the historical mean: **[421.47, 428.13]** (t4).
- 95% single-run prediction interval: **[416.64, 432.96]** (t4); normal ±1.96 sd = [419.5, 430.1].
- P(X ≥ 423) ≈ **0.75**; P(421 ≤ X ≤ 427) ≈ **0.79**; P(X ≤ 416) ≈ 0.001.
So a single 421 is *not* failure (it happened pre-loss), and a single 423 is *not* proof
(an equal model has ~25% chance to score below it).

### Proposed pre-registered rule (primary: same verifier `7b1d5d56...` as corrected 423)

- **PASS — consistent with recovered v4.12 (not identity proof):**
  `423 ≤ X ≤ 428` on the 448-task corrected benchmark (at or above the historical
  corrected 423 and inside the 95% CI of the historical mean), plus valid manifest and
  structural checks. Secondary sanity: Stage-1 ≥ 350 (historical mean 352.4), and the
  16 non-C arms total in **157–161** (historical range; mean 159.8 sd 1.79).
- **AMBIGUOUS — repeat, do not pass or fail:**
  `417 ≤ X ≤ 422` or `429 ≤ X ≤ 432`. Inside the t4 95% single-run prediction interval
  but outside the PASS band. Repeat 2 more times; accept only if the mean of the runs is
  ≥423 and none is ≤416; fail if two runs are ≤420.
- **FAIL:** `X ≤ 416` or `X ≥ 433` (outside the 95% prediction interval), or any manifest/
  integrity failure or crash. If repeating, a mean <423 after 3 runs is also fail.
- **With the current hardened engine (`d89ac6e6...`), do not call PASS causal:** treat a
  score in 423–428 as "provisional-consistent but confounded", and any score in the
  ambiguous band as unresolved. The historical 423 was measured with `7b1d5d56...`.
- The script's own `KEEP` predicate (`stage1 ≥ 79%` ⇒ ≥354 and total ≥423) is a different
  thing; it is a gate for "don't lose capability", not evidence of exact recovery.

**What cannot be established without the original digest:** that the 89 reconstructed
member payloads equal the lost original's; that the original archive digest equals the
reconstructed archive SHA; that the non-teacher input state matches the original's
(§1 caveat); or, from a single 448-task score, that the recovered state is the *same*
model state rather than a behaviorally similar one. A 423 match is evidence of behavioral
consistency at best. A genuinely strong claim needs a surviving original member-hash
record/manifest digest, or an original archive whose content digest can be compared.

## 4. Cheap follow-up checks (in priority order)

1. **Repack determinism, content-level.** Run `--recovery-dir <fresh> --prepare-only`
   twice (CPU) from the same v4.7 + three teacher carts in fresh staging dirs; compare
   `manifest.json` bytes (`a7d7ea87...`), sorted member SHA list, and the decompressed-tar
   digest (`d21deae0...`). Do **not** compare raw archive SHA-256 (gzip mtime/filename
   changes each pack). If these content anchors differ → packing is nondeterministic and
   the single recovered archive SHA is not even a stable content identifier.
2. **Same-verifier differential.** Rebuild `7b1d5d56...` from the T1-03 patch (done here;
   SHA confirms) and either (a) do one engine-matched 448-task corrected run, or (b)
   replay a cache of historical C answers through both `7b1d5d56` and `d89ac6e6` and count
   verdict flips. Cheapest useful variant: re-run at least the C arms of the corrected
   423 protocol. This tells whether the current score is comparable to 423 at all.
3. **Control on the 16 non-C arms from the current receipt.** They are immune to the
   verifier patch; compare the current `total_breakdown` non-C subtotal with the historical
   non-C range 157–161 (mean 159.8, sd 1.79). If non-C is in range but C drops, the drift
   is likely verifier; if non-C also falls, the bundle itself differs. Also compare the
   44 per-arm totals to the historical corrected breakdown for gross structure.
   **Observed in the received 416** (§5): non-C 159 (in range), C 257 (z≈−4.6) — the
   control points at a C-specific cause (verifier hardening and/or C-arm rebundle).
4. **Search surviving evidence for an original content digest.** Any original
   `manifest.json`, member-hash list, or `bundle_sha256` from the 07:01–20:18Z runs would
   directly falsify/confirm recovery; none is in the local history or receipts. Note: the
   v4.12 Wave-338 receipts never persisted per-task pass/fail IDs
   (`.soma/tier1/failure_sets_v412_v415_v416.json`: per-task IDs are explicitly
   unrecoverable for wave338), so per-task agreement with the corrected 423 is **not
   possible** from existing artifacts — only per-arm aggregates exist.

## 5. Benchmark result received at 20:12:14Z

`.soma-colab-runtime/wave338-recovery/colab-benchmark.log` now ends with:

`WAVE338_RECOVERY_RESULT {... "n_total":448, "bundle_mb":5.479, "sha256_verified":true,
"bundle_sha256":"edff888ca2113669a8f7981337022b3a6d36af65c68664fe35ecadefed0bc571",
"stage1_1p5b_ok":344, "stage2_3b_rescued":72, "cascade_total":416,
"baseline_v47_stage1_1p5b_ok":354, "baseline_v47_cascade_total":423,
"delta_stage1_vs_v47":-10, "delta_total_vs_v47":-7, "stage1_s":674.66,
"stage2_s":999.7, "verdict":"KILL", "elapsed_s":1767.24}`

- `n_skills` 44, `n_ternary_skills` 29, `n_total` 448, hardware L4, bundle_mb 5.479.
- **416/448 = 344 Stage-1 + 72 Stage-2, verdict KILL.** It is 7 below historical
  corrected 423 and 8.8 below the five-run mean 424.8; z = −3.28 (normal p one-sided
  ≈ 0.0005), outside the 95% t4 single-run prediction interval [416.6, 433.0]. Against
  the three corrected-protocol runs (423/421/427; mean 423.67 sd 3.06) z ≈ −2.51.
- **The in-run bundle SHA differs from the pre-built local archive**: `edff888c...` vs
  `048ce0ea...`. The recovery script calls `pack_hybrid_cascade` again into its temp
  results directory, and gzip header mtime differs → different archive SHA for the same
  content. This is direct empirical confirmation that archive SHA is not a content ID.
  The log does not print manifest/content hashes, and the temp dir was deleted at session
  end, so the rebuilt bundle's member hashes cannot be re-checked from the receipt.
  (The previous local pre-built bundle remains the only one verified member-by-member.)

### Breakdown diagnostic (why 416 is not a clean FAIL)

| slice | current 416 | historical 5 runs | corrected 423 |
|---|---:|---|---:|
| non-C arms (16 arms, 168 tasks), total | **159** | 161,161,157,159,161 (mean 159.8 sd 1.79) | 157 |
| non-C Stage-1 | **128** | 130,130,128,129,128 | 128 |
| C arms (28 arms, 280 tasks), total | **257** | 266,265,266,262,266 (mean 265.0 sd 1.73) | 266 |
| C Stage-1 | **216** | 225,224,225,222,221 (mean 223.4 sd 1.82) | 225 |

The whole Stage-1 deficit vs 423 (353→344, −9) is in C arms; non-C Stage-1 is exactly
unchanged (128→128) and its total is in range (157→159, +2). C total z ≈ −4.6 and C
Stage-1 z ≈ −4.1 against the five historical runs, while non-C is ordinary. The changed
verifier can only touch C arms, and both 448-task runs performed on hardened engine
`d89ac6e6` scored 416: v4.12R corrected (349+67) and this recovery (344+72). Before
hardening the R bundle scored 424 and 422 (no errata then). This is a strong signal that
a systemic verifier effect, not sampling noise, explains much of the drop. It is not
proof: the reconstructed bundle also changed three C teacher arms and repacked all C
arms, so a C-specific bundle effect is not excluded without the same-verifier control.

**Gate decision:** numeric pre-registered rule → FAIL; recovery status → **not qualified
as the recovered v4.12 state**. Because the verifier was not matched, the 416 is also
**not a valid apples-to-apples refutation** of the reconstructed teacher weights. The
clean next measurement is one 448-task run with engine `7b1d5d56...` (reconstructible as
shown in §2) or the verifier differential in §4.2. Until that is done, do not promote
the reconstruction to "v4.12 recovered".
