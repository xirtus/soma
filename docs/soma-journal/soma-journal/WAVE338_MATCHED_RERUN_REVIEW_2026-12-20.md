# Wave-338 matched-verifier rerun — independent design / launcher review (2026-12-20)

Reviewer: matched-reviewer. Read-only: no Colab/GPU command was run and no
existing file was changed; this is the only new file.

**Cut-off: 20:33Z.** `.soma-colab-runtime/wave338-recovery/colab-matched-verifier.log`
was at 172 lines, showing a fresh L4, `WAVE338_MATCHED_ENV 3.13.18
torch=2.14.1+cu130`, the asserted engine SHA, the rebuilt-bundle line (5,744,805 B,
`a9517307…`), and rustc 1.75.0 installation, but **no `WAVE338_MATCHED_RESULT`
yet**. The numeric bands below were fixed from files, before that result was
visible.

## Bottom line

1. Applying `T1_03_SOMA_V2_ENGINE.patch` to `soma_v2_engine.py.pre_t1_03` in a
   fresh temp dir reproduces **7b1d5d56560cdf82ab17ae3af85b502fdd210d2748df72b9d746a2664a9d3008**
   exactly, and byte-matches `/tmp/soma_oldengine/soma_v2_engine.py`. Diff to the
   current `d89ac6e6…` engine is **two hunks, both inside `verify_c99_fenced`**.
   So for this pair, swapping the whole engine module is equivalent to restoring
   only the old verifier.
2. The payload is a clean reconstruction of the launch inputs: 93 files, of
   which 89 are byte-identical to local files, three are the pinned teacher
   carts, and the one difference is the deliberately substituted old engine.
   The current corrected benchmark is a later "recovery edition" (mtime
   19:39:42Z), not byte-identical to the 423-run file; its cached 423-era
   `.pyc` proves the difference is only the recovery/CLI wrapper. Task lists,
   prompts, max_t, model, quantisation, tau, alphas, verify routing and the
   errata are unchanged.
3. The earlier audit's **affected-arm boundary is wrong**: only **22 arms /
   220 tasks**, not 28 arms / 280 tasks, call `verify_c99_fenced`. Re-cutting
   the 416-vs-423 comparison on that boundary still shows an affected-only
   deficit (201 vs 210.0±1.87 across five historical runs; corrected 423 = 212)
   with the unaffected 22 arms at their mean, so the "verifier is a plausible
   cause" conclusion survives; several quoted statistics do not.
4. The matched run is still confounded by an unrecorded **torch/Python/
   transformers/toolchain** difference to 423. A matched result can establish
   behavioral consistency at best, not weight identity. Numeric rule: see §3.

## 1. Engine identity and the exact 7b1d5d56 → d89ac6e6 delta

Reproduced independently (fresh temp dir, `patch -p0`, no existing file
modified):

| item | SHA-256 |
|---|---|
| `soma_v2_engine.py.pre_t1_03` | `2e6ead6bf3e99126d419635306bfb0719889edbf88011e1543bfcd615ee404f7` |
| pre_t1_03 + T1-03 patch (fresh) | `7b1d5d56560cdf82ab17ae3af85b502fdd210d2748df72b9d746a2664a9d3008` |
| `/tmp/soma_oldengine/soma_v2_engine.py` | `7b1d5d56…` (same; `cmp` equal) |
| current `soma-next/moonshot/soma_v2_engine.py` | `d89ac6e63c33b85d065ea7b38839fcc0a138607e65e3d7d34d8afb285d99bba5` |

`diff -u` of old vs current has exactly two hunks (`@@ -63,8 +63,13 @@`,
`@@ -77,19 +82,31 @@`); both lie between the old `verify_c99_fenced`
(lines 50–100) and the next function. The only semantic changes are:

- **New assert-macro screen:** rejects `#define assert` / `#undef assert`
  (`forbidden_assert_override`).
- **New preprocessor allow-list:** after `#include` lines are stripped, any
  remaining candidate `#` line is rejected unless it is an object-like
  `#define` of an uppercase identifier to an integer literal (the regex still
  embeds the old `#define/#undef` holes).
- **New translation-unit split:** old code concatenated candidate then harness
  into one `t.c` with `#define main __soma_harness_main`; new code writes
  `cand.c` and `harness.c`, compiles the candidate with
  `-Dmain=__soma_candidate_main -c` to `cand.o`, then links harness + object.
  Both compile commands gain `-Wno-implicit-function-declaration`; the old
  single-TU compile was `gcc -std=c99 -O2 t.c -o t.out`. A candidate compile
  failure is now labelled `candidate_compile_error`.

Nothing else changed: the nonce, timeout, fenced-block extraction, header
handling, exit/asm screen and run/accept logic are byte-identical; so are
`pack_hybrid_cascade` (old line 190 / new line 207), `verify_python_fenced`
and every other definition in the module. `quantize_spine_asym_4bit_inplace`
is not even in the engine — it is in
`experiment_p7_1_rustc_cartridge_export.py`, whose payload copy is
byte-identical to local (`f5594d62…`, line 431).

**Equivalence answer:** because the whole-file delta is only inside
`verify_c99_fenced`, installing the old module is equivalent to installing
only the old verifier for this run. There are no module-level state/import or
helper differences to leak through.

## 2. Launcher, payload and comparability with corrected 423

### 2.1 Payload contents

Decoded `PAYLOAD` from `matched_verifier_launcher.py` into a fresh temp dir
(tar.gz 6,294,932 B; 93 regular files). All 89 non-engine, non-teacher files
are byte-identical to the local working tree, including the benchmark; the
three teacher carts match the pinned
`7ca3e916…` / `748e66ef…` / `b975cbfe…` hashes; `soma_v47…` is `99efe3bc…`.
The 93rd file is the old engine `7b1d5d56…`. The launcher asserts that SHA
before launching (launcher lines 31–33), runs the script from the fresh root
with `cwd=root` (lines 34–38), and the log confirms the SHA (log line 3).
Nothing else is substituted.

### 2.2 Is the benchmark the same one that produced 423?

Current `experiment_wave338_soma_v412_corrected_benchmark.py`:
34,824 B, mtime `2026-12-20T19:39:42Z`, SHA-256
`450571895658a5aa1a5def9357bd049b8f8470f993b61c0d3f9662e3013fbafa`
(same as the payload). The claims are correct: import at line 94, call at line
117, bit errata at 123–124, graph `max_t=420` at line 377, HOST/model at 289/32,
4-bit quantisation at 414/506, `ALPHA_15_MAP` at 98. All 448 tasks are built
from the same 44-arm `eval_items` list in the same order.

**But it is not the byte file the 423 run used.** There is a 423-era
`__pycache__/experiment_wave338_soma_v412_corrected_benchmark.cpython-313.pyc`
whose header records source mtime **04:51:53Z** and size **32,074 B** — 22 s
before the 04:52:15Z upload that started the 04:52:18Z 423 run. I verified that
this pyc's module and both nested functions are bytecode-identical to
`experiment_wave338_soma_v412_seeded_benchmark.py` with its nine
seeding-related lines removed, apart from one literal: its `main` writes
`/tmp/wave338_v412_corrected_results.json` (matching this receipt), while the
seeded variant writes `…percall_results.json`. The 423 script was therefore
the **unseeded** corrected variant.

The current 34,824 B file is that variant plus only recovery edits; a whole-file
diff has six hunks and they are exactly:

- `argparse/hashlib/shutil/tempfile` imports;
- new `RECOVERY_TEACHER_SHA256`, `verify_sha256` and `prepare_cascade`
  (moves the old inline `/tmp` cart-map/bundle-build block out of `main`);
- `keep` drops `and sha_ok` (the new `prepare_cascade` raises on `sha_ok == false`);
- `"sha256_verified": True` replaces `sha_ok`, and `"bundle_sha256"` is added;
- the result path becomes a parameter (the 423 script wrote
  `/tmp/wave338_v412_corrected_results.json`; the seeded variant wrote
  `…percall_results.json`);
- a new `main()` with `--recovery-dir` / `--prepare-only`.

**No hunk touches `eval_items`, the prompt constants, `max_t`, `verify`,
`ARMS`, `ALPHA_15_MAP`, model names, `tau`, the quantiser calls, or generation
settings.** So, at code level, the matched run scores the same 448 tasks,
order, prompts and sampling configuration as corrected 423. The evidence for
the old file is cached bytecode rather than a recorded source hash; strong, but
not the same as a surviving 423 source receipt.

### 2.3 Environment drift (the remaining uncontrolled variable)

- Matched log line 1–2: `NVIDIA L4`; Python **3.13.18**, `torch=2.14.1+cu130`.
  Log lines 8–74 show apt installed **rustc 1.75.0** during this fresh session.
- The saved 416-run log (`.soma-colab-runtime/wave338-recovery/colab-benchmark.log`)
  contains `WAVE338_GPU NVIDIA L4` but **no environment/version line**. The
  claim that 416 used Python 3.13.18/torch 2.14.1 comes from the lead's issue
  note (`issue70_…_416_…md` line 8), not from a logged print.
- For the **423 run the history has no torch/Python/transformers/sklearn/gcc/
  rustc versions at all** (`deepseek-gpu-rsi.jsonl` has no `torch.__version__`
  output). Its GPU was L4 (receipt `hardware`). Torch 2.14.1 is therefore *not
  known* to match 423's runtime.
- Launcher lines 22–25 install `transformers>=4.56,<6` and `accelerate`
  unpinned only if missing and never record what got installed; the benchmark
  calls `from_pretrained(...)` without a revision. Transformers/tokenizer/
  sklearn/torch/gcc/rustc changes can alter logits or verdicts independently
  of the weights. The gzip/archive hash is also environment-sensitive.

**Consequence:** even a perfect engine match leaves a possible software-stack
confound relative to 423. This does not invalidate the run; it caps the claim
at "behaviorally consistent with the historical state" and stays a residual
alternative if the score is low.

### 2.4 Hidden state / caching / input-path check

The launcher is deliberately hermetic: a fresh `TemporaryDirectory` (line 27),
fresh extraction with `filter="data"` (line 30), fresh `results/` dir, and the
engine is imported from that root. The payload has no `__pycache__`, no
results and no prior reconstructed v4.12 bundle (only the v4.7 base cascade).
There is no notebook globals carry-over. `--recovery-dir` makes
all `p15_map`/`p3_map` paths point at a fresh staging dir; the three teacher
carts are hash-checked and copied there, and `restore_missing_from_v25` fills
the other 41 arms + `cot` from the payload's v4.7 cascade. Thus no pre-existing
`/tmp/rsi-*.soma_cart` is consulted in this mode. `load_soma_cart` and
`pack_ternary_bytes` have no caches; `torch.cuda.empty_cache()` is called
between stages only.

Two genuine caveats, not cache bugs:

- The corrected script has **no `manual_seed`** (unlike the seeded variant), so
  the run is an unseeded new draw. That is the same protocol as corrected 423,
  but it means a repeat cannot be reproduced and a single point cannot separate
  noise (sd≈2.68) from effect.
- The standalone `cot-proxy-frontier-r4.soma_cart` is **not in the payload**.
  In recovery mode `p3_map["cot"]` is the staging path, so
  `restore_missing_from_v25` materialises it from v4.7's `3b_cot.tcart`, not
  from the standalone file the non-recovery 423 branch referenced. The prior
  audit already flagged that the source state of the 41 non-teacher arms is
  unrecorded. A quick, non-authoritative decode of the two cot representations
  found different per-matrix scaling, so this should be treated as an
  **unverified input-state difference** (cot is used only in the `bug`
  stage-2 arm list), not as established equivalence.

### 2.5 Does the launcher record a content digest for the scored repack?

Yes, after the benchmark returns, for each cascade in `results/` it copies the
bundle to `/content/wave338_matched_*`, reads `manifest.json`, and prints
(launcher lines 49–57):

```
WAVE338_MATCHED_MANIFEST_DIGEST  sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")))
WAVE338_MATCHED_MANIFEST_FILES   len(manifest["files"])
WAVE338_MATCHED_MEMBERS_DIGEST   sha256(json.dumps(sorted((name, sha256, bytes)), separators=(",", ":")))
```

The local pre-built bundle's expected values, computed with the same formula,
are:

| expected remote value | local reference |
|---|---|
| members/files count | **89** |
| canonical manifest digest | **`13f398441f12185ba57fc6482d70dc3842e4e5ace1dd3b96bc824ef4d755759c`** |
| members digest | **`79f31ffa07f4c2892bdc31e02028bb3b1790f1e11e9bc7485223e8f68d8259d8`** |

If the matched log prints those three values, the remote repack is byte-equal
to the local pre-built bundle's payload (and its manifest) at member level.
If they differ, the repack is different and must not be called the local
bundle on the strength of the archive SHA. Note the log line 4 archive SHA
**`a9517307…` / 5,744,805 B** is *not* a content id: it differs from local
`048ce0ea…` / 5,744,781 B and from the 416 in-run `edff888c…` / 5,744,805 B
only through gzip header mtime/path (both hardened and matched in-run bundles
are the same 5,744,805 B). To compare archive hashes across runs would be an
error.

## 3. Pre-registered decision rule for the matched result

Primary reference: corrected 423 (same promoted-corrected protocol, T1-03
verifier) and the five pre-loss same-weights scores
[427,426,423,421,427], mean **424.8**, sample **sd 2.683**; 95% t4 CI for the
mean [421.47,428.13], 95% single-run t4 prediction interval [416.64,432.96].
These five mix pre/post-T1-03, errata and seeded protocols, so this is a
rough noise scale, not a controlled error model.

**Hard preconditions (otherwise INVALID, not PASS/FAIL):** subprocess rc 0;
`n_total 448`, `n_skills 44`, L4; logged engine SHA exactly `7b1d5d56…`;
`MANIFEST_FILES 89` and both digests equal §2.5; no crash/manifest error.

| matched `cascade_total` M | pre-registered call |
|---|---|
| **423 ≤ M ≤ 428** | **QUALIFIED — behavioral consistency only.** At/above the historical corrected 423 and inside the 95% CI of the historical mean. Not proof of identical weights; only aggregate receipts exist. |
| **417 ≤ M ≤ 422**, or **429 ≤ M ≤ 432** | **AMBIGUOUS — repeat, do not pass/fail.** Inside the t4 95% single-run prediction interval but outside the qualification band. Repeat with the same engine/protocol; accept only if the 3-run mean is ≥423 and no run is ≤416; fail if not. |
| **M ≤ 416** or **M ≥ 433** | **FAIL (not qualified).** Outside the 95% single-run prediction interval. A matched 416 would remove the verifier explanation and is the cleanest available falsification, subject to the unresolved stack difference. M≥433 means the run is not consistent with the recovered same-state distribution. |

Interpretation notes:

- 421–422 is not evidence *against* the same state — 421 was an observed
  historical draw — but it clears no positive qualification gate under this
  rule. A single 423 is not proof: one same-state draw has ≈25% chance to be
  below 423. With only per-arm aggregates (no per-task IDs) there is no
  paired/McNemar test; "qualified" is a one-draw consistency statement.
- The 416 result is **not** a clean FAIL of the weights because of the verifier
  difference; the matched run is the first fair test. But if 423's torch or
  other stack versions differed, even a matched-score failure is not a pure
  weight test. Say "failed under the matched-engine protocol with a residual
  env caveat", not "proved wrong".
- **Diagnostic (not an extra gate):** if M qualifies, the affected-22 subtotal
  should move up from 201 toward the five-run mean 210.0 (corrected 423 = 212),
  with unaffected-22 near its mean 214.8. If M is ≥423 but the affected slice
  stays ≈201 while the unaffected slice jumps, the gain is not verifier
  recovery; treat as noise/env and inspect the per-arm breakdown.
- With 448 tasks and only integer per-arm totals, a one-point difference is
  below any useful resolution; the bands above are approximate, not a
  hypothesis-test p-value claim.

## 4. Audit of the earlier 416-gate report's arithmetic / logic

All primary totals reproduce: 416 = 344 Stage-1 + 72 Stage-2; 423 = 353+70;
the five totals and mean/sd/CI/PI listed in §3 are arithmetically correct.

**The material error is the affected-arm boundary.** The earlier audit says
"all 28 C arms (~280/448 tasks) go through the changed `verify_c99_fenced`"
and "only the 16 non-C arms (168 tasks) are unaffected"
(`WAVE338_RECOVERY_GATE_AUDIT_2026-12-20.md` §2 and §5). Static routing of the
actual `verify` calls shows **22 arms / 220 tasks** reach `verify_c99_fenced`:

- the nine newest arms directly in the benchmark's `verify` (line 112–117):
  `pid_ctrl_c99`, `dsp_filter_c99`, `physics_sim_c99`, `queue_stack_c99`,
  `color_pixel_c99`, `dsu_graph_c99`, `rle_hist_c99`, `sparse_csr_c99`,
  `img_conv_c99`;
- thirteen more via the chained wrappers: `crypto_c99`, `matrix_c99`,
  `stats_prob_c99`, `hash_bloom_c99`, `fixed_q16_c99`, `endian_pack_c99`,
  `interval_sched_c99`, `arena_alloc_c99`, `math_int_c99`, `simd_swar_c99`,
  `graph_bfs_c99`, `codec_c99`, `parse_lex_c99` (e.g.
  `experiment_wave175_23skill_soma_v22.py:68–71`,
  `experiment_wave246_soma_v35_ternary_33skill.py:88–91`,
  `experiment_wave249_soma_v36_ternary_34skill.py:89–92`,
  `experiment_wave252_soma_v37_ternary_35skill.py:90–93`).

The six legacy `*_c99` arms **`c99`, `bit_c99`, `ringbuf_c99`, `vec_c99`,
`str_c99`, `sort_c99`** never call it; they take `run_c_test` /
`run_ring_c_test` / `run_vec_c_test` / `run_str_c_test` from the old
wrappers (`experiment_wave104…:52–97`, `experiment_wave149…:59–63`,
`experiment_wave153…:61–64`, `experiment_wave157…:62–65`,
`experiment_wave160…:63–66`, `experiment_wave163…:64–67`). `proto`, `num_c`
and `dsc` also use legacy C-family helpers, not the changed function. So the
name-based "C vs non-C" split is not the patched slice **in either direction**.

Correct re-cut (same definitions, same code):

| slice (routing) | arms/tasks | five pre-loss runs: total mean±sd | corrected 423 total/s1 | current 416 total/s1 |
|---|---:|---:|---:|---:|
| reaches `verify_c99_fenced` | 22 / 220 | **210.0±1.87** total; **177.6±3.36** Stage-1 | 212 / 180 | **201 / 171** |
| does not reach it | 22 / 228 | **214.8±2.39** total; **174.8±1.79** Stage-1 | 211 / 173 | **215 / 173** |

Consequences:

- The 416 pattern still points at a **verifier-hit, affected-only** change:
  affected total −11 vs corrected 423 and z≈−4.8 vs the five-run mean;
  unaffected total is at its mean (215 vs 214.8, corrected 211→215 = +4).
  But the quoted "C total z≈−4.6, C Stage-1 z≈−4.1" is for the wrong slice.
  On the actual affected slice the Stage-1 z is only **≈−2.0** (171 vs
  177.6±3.36), not −4.1; the earlier "strong signal" is overstated for
  Stage-1. The six legacy `_c99` arms moved +2 vs corrected (54→56), so the
  name-based C subtotal conceals the right split.
- The correct 416-vs-423 delta is affected −11, unaffected **+4**, net −7 —
  not "C −9, non-C +2". The coarse arithmetic is still "a C-only delta".
- The five-run "sd 1.73/1.79" figures are correct for the name-based 28/16
  partitions but are the wrong variance for the affected-22 inference.
- Everything else in the earlier report that I rechecked (engine identity,
  bundle digest caveat, teacher SHA/CRC scopes, CI/PI numbers, "non-C Stage-1
  128 = 423's 128") is arithmetically consistent. The main repair is to
  replace name-based C/non-C with routing-based affected/unaffected.

**Status at cut-off:** no matched score exists yet, so nothing here should be
read as a pass/fail outcome.
