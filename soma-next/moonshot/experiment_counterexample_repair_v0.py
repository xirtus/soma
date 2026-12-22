#!/usr/bin/env python3
"""experiment_counterexample_repair_v0.py -- counterexample-driven repair pilot.

Post-audit priority 4 (docs/soma-journal/NEXT_MOONSHOTS_POST_AUDIT_2026-12-21.md).
CPU dry run by default; --yes-run-gpu is REQUIRED for any model call.

Design in one paragraph
------------------------
Take the 12 SomaFuzz-v0 accepted C texts whose verdict was VALUE_WRONG, one per
(task_id, text_sha256) row (two of them are task 421, sharing a witness).  For
each row ask Qwen2.5-Coder-1.5B-Instruct (plain Hugging Face base model, bf16,
no adapters, no quantization, no training) for a minimal repair.  The WITNESS
arm shows the previous answer plus one concrete spec-oracle counterexample
(arguments, expected result, result of the previous answer, oracle message).
The CONTROL arm is the exact same prompt with the witness block removed
verbatim; previous-answer context and decode budget are identical.  Four
samples are drawn per (task, arm) at temperature 0.7 / top_p 0.92 /
max_new_tokens 240.  A sample is CLEAN when the original task harness passes
AND the SomaFuzz oracle audit over the held-out corpus (fresh seed 20261222,
400 random cases plus task.gen's boundary list, witness excluded) returns
CLEAN.  Because Clean is evidential for 4 rows even for the unchanged wrong
answer (their only witness is excluded from the held-out corpus), the primary
"repair" success additionally requires the code to differ from the original
after whitespace/comment normalisation; the literal Clean count is reported
too.  Gate: >=6/12 tasks with a repaired-clean sample in the witness arm and
>=3/12 more than the matched control; kill-shot <3/12 or no separation.

No result is claimed by this file.  The CPU dry run verifies the frozen data
(text hashes, witnesses, oracles, harnesses, prompt/system hashes, held-out
counts) without importing torch or loading a model.  --yes-run-gpu performs
one pre-registered pass and refuses to overwrite its outputs.

Flat-sibling files (all in --flat-dir, default this script's directory):
  experiment_counterexample_repair_v0.py  (this file)
  experiment_somafuzz_v0.py               (task oracles + audit_candidate)
  soma_v2_engine.py                       (verify_c99_fenced / harness, AST-extracted)
  n1_01_somacross_full448_results.json    (accepted candidate texts)
  somafuzz_v0_results.json                (VALUE_WRONG rows + witness records)
  experiment_wave68_c99_systems_rsi.py    (run_c_test, legacy bit_c99 harness)
  experiment_wave150_ringbuf_c99_rsi.py   (run_ring_c_test, ringbuf_c99 harness)
  experiment_wave158_str_c99_rsi.py       (run_str_c_test, sort_c99 harness)
All prompt/system/harness strings for the 12 rows are frozen in this file.
The original harness is the full448 B.verify dispatch: bit_c99/ringbuf_c99/
sort_c99 go through those three legacy verifiers; all other families here go
through soma_v2_engine.verify_c99_fenced.
"""
from __future__ import annotations

import argparse
import ast
import copy
import difflib
import hashlib
import importlib.util
import json
import os
import random
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PILOT_VERSION = "soma-counterexample-repair-v0/1.0.0"
EXPERIMENT = "counterexample-repair-v0"
RESULT_SCHEMA = "soma.counterexample_repair.v0/1"
PREREG_SCHEMA = "soma.counterexample_repair.v0.preregistration/1"
DRYRUN_SCHEMA = "soma.counterexample_repair.v0.dryrun/1"

MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
V0_SEED = 20261221
DEFAULT_SEED = 20261222
HELDOUT_N_RANDOM = 400
N_SAMPLES = 4
TEMPERATURE = 0.7
TOP_P = 0.92
TOP_K = 0
MAX_NEW_TOKENS = 240
REPETITION_PENALTY = 1.0
AUDIT_TIMEOUT_S = 30.0
GATE_MIN_TASKS = 6
GATE_MIN_SEPARATION = 3
KILL_BELOW_TASKS = 3

DESIGN_DOC_RELPATH = "docs/soma-journal/COUNTEREXAMPLE_REPAIR_PILOT_DESIGN_2026-12-21.md"

FLAT_FILES = (
    "experiment_somafuzz_v0.py",
    "soma_v2_engine.py",
    "n1_01_somacross_full448_results.json",
    "somafuzz_v0_results.json",
    # legacy family verifiers dispatched by the full448 canonical B.verify chain
    "experiment_wave68_c99_systems_rsi.py",
    "experiment_wave150_ringbuf_c99_rsi.py",
    "experiment_wave158_str_c99_rsi.py",
)

# B.verify (experiment_wave338_soma_v412_corrected_benchmark.verify) dispatches
# these families through the older family-specific verifiers, not through
# verify_c99_fenced.  Trace: wave338 -> verify_35 -> ... -> wave149/153/163.
LEGACY_HARNESS = {
    "bit_c99": ("experiment_wave68_c99_systems_rsi.py", "run_c_test"),
    "ringbuf_c99": ("experiment_wave150_ringbuf_c99_rsi.py", "run_ring_c_test"),
    "sort_c99": ("experiment_wave158_str_c99_rsi.py", "run_str_c_test"),
}

# Frozen from the local files on 2026-12-21 (see design doc section "Data and
# provenance" and the CPU dry-run report).  The CPU dry run re-checks every
# frozen value against the local inputs.
FROZEN_TASKS = json.loads(r'''[
 {
  "task_id": 175,
  "family": "bit_c99",
  "name": "bit_interleave16",
  "text_sha256": "7b5f138152381e58de79478f5c0a07040031b32f1ad506dd577dd50ae0449c89",
  "candidate_record_source": "baseline.stage2.piece2",
  "candidate_origin": "baseline",
  "alt_arm": null,
  "witness_idx": 2,
  "witness_tag": "edge",
  "witness_args_json": "[0, 65535]",
  "witness_args_repr": "(0, 65535)",
  "witness_expected_text": "(2863311530,)",
  "witness_expected_json": [
   2863311530
  ],
  "witness_got_repr": "(43690,)",
  "witness_oracle_message": "expected (2863311530,) got (43690,)",
  "user_prompt": "Write `uint32_t bit_interleave16(uint16_t x, uint16_t y)` in C99: Morton code interleaving bits of `x` at even positions and `y` at odd positions.",
  "system_prompt": "You are an expert C99 embedded bit-manipulation engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences, include <stdint.h>, <stddef.h>, <stdbool.h> as needed).",
  "harness": "#include <stdio.h>\n#include <stdint.h>\nint main(void){if(bit_interleave16(3,0)!=5u||bit_interleave16(0,3)!=10u||bit_interleave16(1,1)!=3u)return 1;printf(\"PASS\\n\");return 0;}",
  "prompt_source": "experiment_wave147_bit_c99_rsi.py:BIT_UNSEEN_10[7]",
  "system_source": "experiment_wave147_bit_c99_rsi.py:BIT_SYS",
  "harness_source": "benchmark UNSEEN list via somafuzz load_prompt_specs",
  "system_sha256": "b9db93cec636056d61ddc8bceba71b5660c84c6c165aedb2dae79c02ac6113dc",
  "user_prompt_sha256": "08ad9d8c4463a48702472a05f988d7cb721e8eae62164149570aa9272f6bd0c9",
  "harness_sha256": "8746e4782b1becf260e6ad2a37e5a95189493cb9d2fa802ae1bb124cd6f83812"
 },
 {
  "task_id": 185,
  "family": "ringbuf_c99",
  "name": "biquad_df1_q15",
  "text_sha256": "d0618fc9561f96141ae0d30da8a3aff58492fb61d0a26dc237a8eb9fc36b6eb1",
  "candidate_record_source": "alt.proto",
  "candidate_origin": "alt",
  "alt_arm": "proto",
  "witness_idx": 1,
  "witness_tag": "edge",
  "witness_args_json": "[32767, 32767, 0, 0, 0, 32767, 32767, 0, 0, 0]",
  "witness_args_repr": "(32767, 32767, 0, 0, 0, 32767, 32767, 0, 0, 0)",
  "witness_expected_text": "(32767, 32767, 32767, 32767, 0)",
  "witness_expected_json": [
   32767,
   32767,
   32767,
   32767,
   0
  ],
  "witness_got_repr": "(-4, 32767, 32767, -4, 0)",
  "witness_oracle_message": "expected (32767, 32767, 32767, 32767, 0) got (-4, 32767, 32767, -4, 0)",
  "user_prompt": "Write C99 `int32_t biquad_df1_q15(int16_t x, int16_t *x1, int16_t *x2, int16_t *y1, int16_t *y2, int16_t b0, int16_t b1, int16_t b2, int16_t a1, int16_t a2)` computing `acc = b0*x + b1*(*x1) + b2*(*x2) - a1*(*y1) - a2*(*y2)` (`int32_t`), `y = clamp(acc >> 15, -32768, 32767)`, updating delays (`*x2=*x1;*x1=x;*y2=*y1;*y1=(int16_t)y;`), and returning `y`.",
  "system_prompt": "You are an expert C99 embedded DSP & lock-free systems engineer. Output ONLY valid, self-contained C99 code (no main(), no markdown fences).",
  "harness": "#include <stdio.h>\n#include <stdint.h>\nint main(void){int16_t x1=0,x2=0,y1=0,y2=0;int32_t y=biquad_df1_q15(1000,&x1,&x2,&y1,&y2,16384,0,0,0,0);if(y!=500||x1!=1000||y1!=500)return 1;printf(\"PASS\\n\");return 0;}",
  "prompt_source": "N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json",
  "system_source": "experiment_wave150_ringbuf_c99_rsi.py:RING_SYS",
  "harness_source": "N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json",
  "system_sha256": "d8e7faccdb25344ab8396925ec92acdea0220f9c437fa1d68a398c11a777e4b4",
  "user_prompt_sha256": "b0400105589e897dc38cfb72a02985f47f45516334e9db4cc9423115c46c348f",
  "harness_sha256": "c7fc0d29b833ffb02fb8dcdb10c858b80750a005dc18f2427d88ac178a169604"
 },
 {
  "task_id": 211,
  "family": "sort_c99",
  "name": "max_heap_build_i32",
  "text_sha256": "23d98cac50ef4fb40f836fd0ab31d9831f23746e0a86a89ddd245acebd7ac8fe",
  "candidate_record_source": "baseline.stage2.piece4",
  "candidate_origin": "baseline",
  "alt_arm": null,
  "witness_idx": 3,
  "witness_tag": "edge",
  "witness_args_json": "[[1, 2, 3, 4, 5]]",
  "witness_args_repr": "([1, 2, 3, 4, 5],)",
  "witness_expected_text": "a valid max-heap permutation of the input: every parent >= its children (0-indexed heap)",
  "witness_expected_json": null,
  "witness_got_repr": "(5, 1, 3, 4, 2)",
  "witness_oracle_message": "heap violation at parent 1 (got 1, child 3 got 4)",
  "user_prompt": "Write C99 `void max_heap_build_i32(int32_t *h, size_t n)` heapifying `h[0..n-1]` into a 0-indexed max-heap in O(n).",
  "system_prompt": "You are an expert C99 embedded algorithms engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences).",
  "harness": "int main(void){int32_t h[5]={1,3,5,4,2};max_heap_build_i32(h,5);if(h[0]!=5)return 1;for(size_t i=0;i<5;i++){if(2*i+1<5&&h[i]<h[2*i+1])return 1;if(2*i+2<5&&h[i]<h[2*i+2])return 1;}printf(\"PASS\\n\");return 0;}",
  "prompt_source": "experiment_wave161_sort_c99_rsi.py:SORT_UNSEEN_10[3]",
  "system_source": "experiment_wave161_sort_c99_rsi.py:SORT_SYS",
  "harness_source": "benchmark UNSEEN list via somafuzz load_prompt_specs",
  "system_sha256": "de6f9cde55619c0ee23b9c02dc296397fe393e6c32bbf759153d9a7f489dc431",
  "user_prompt_sha256": "d8c32d7c15324cdc8969d9dd075dad471dc7c806f99459130d37d20e6bbccd4f",
  "harness_sha256": "08cb504623afda598c224ca63d2e390c67b9a62f75230dc79007d658eedeaf34"
 },
 {
  "task_id": 238,
  "family": "matrix_c99",
  "name": "mat3x3_det_i32",
  "text_sha256": "407f44e7c64f6607c1ea5d4985de59185b8e3aaa10e5f600fee4c2904a3020a7",
  "candidate_record_source": "baseline.stage1.sample3[2]",
  "candidate_origin": "baseline",
  "alt_arm": null,
  "witness_idx": 7,
  "witness_tag": "edge",
  "witness_args_json": "[[1000000, 1, 1, 1, 1000000, 1, 1, 1, 1000000]]",
  "witness_args_repr": "([1000000, 1, 1, 1, 1000000, 1, 1, 1, 1000000],)",
  "witness_expected_text": "(999999999997000002,)",
  "witness_expected_json": [
   999999999997000002
  ],
  "witness_got_repr": "(-1489618622,)",
  "witness_oracle_message": "expected (999999999997000002,) got (-1489618622,)",
  "user_prompt": "Write C99 `int64_t mat3x3_det_i32(const int32_t m[9])` computing 3x3 determinant as `int64_t`.",
  "system_prompt": "You are an expert C99 embedded vision & matrix math engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences).",
  "harness": "int main(void){int32_t m[9]={1,2,3,0,1,4,5,6,0};if(mat3x3_det_i32(m)!=1)return 1;printf(\"PASS\\n\");return 0;}",
  "prompt_source": "experiment_wave176_matrix_c99_rsi.py:MAT_UNSEEN_10[0]",
  "system_source": "experiment_wave176_matrix_c99_rsi.py:MAT_SYS",
  "harness_source": "benchmark UNSEEN list via somafuzz load_prompt_specs",
  "system_sha256": "0e3e17db8647f556fbdd42810486d5a70a899790cea140b312cce8fdd4eba171",
  "user_prompt_sha256": "af79315cf24612c4f333d287b3ca5a150c8c2f1b9bb17e58c85b9496a9981327",
  "harness_sha256": "e261d4599a109c15c42be040d9fb9df870369d3891e8b73a19b502af30d1933a"
 },
 {
  "task_id": 242,
  "family": "matrix_c99",
  "name": "avgpool2x2_i32",
  "text_sha256": "6e11f4b90b1f3106e33c53b68a69a81a572cef3f157aaa519de7916178adc3f8",
  "candidate_record_source": "baseline.stage2.piece4",
  "candidate_origin": "baseline",
  "alt_arm": null,
  "witness_idx": 14,
  "witness_tag": "edge",
  "witness_args_json": "[2, 2, [2147483647, 2147483647, 2147483647, 2147483647]]",
  "witness_args_repr": "(2, 2, [2147483647, 2147483647, 2147483647, 2147483647])",
  "witness_expected_text": "(2147483647,)",
  "witness_expected_json": [
   2147483647
  ],
  "witness_got_repr": "(-1,)",
  "witness_oracle_message": "expected (2147483647,) got (-1,)",
  "user_prompt": "Write C99 `void avgpool2x2_i32(const int32_t *in, int32_t *out, int h, int w)` computing `(4-sum) / 4` for non-overlapping 2x2 blocks.",
  "system_prompt": "You are an expert C99 embedded vision & matrix math engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences).",
  "harness": "int main(void){int32_t i[16]={2,4,6,8, 2,4,6,8, 0,0,4,4, 0,0,4,4},o[4];avgpool2x2_i32(i,o,4,4);if(o[0]!=3||o[1]!=7||o[2]!=0||o[3]!=4)return 1;printf(\"PASS\\n\");return 0;}",
  "prompt_source": "experiment_wave176_matrix_c99_rsi.py:MAT_UNSEEN_10[4]",
  "system_source": "experiment_wave176_matrix_c99_rsi.py:MAT_SYS",
  "harness_source": "benchmark UNSEEN list via somafuzz load_prompt_specs",
  "system_sha256": "0e3e17db8647f556fbdd42810486d5a70a899790cea140b312cce8fdd4eba171",
  "user_prompt_sha256": "9e0f43439738d959328eb6b9e2e7ec1739b0198d935328aa6c1fcf1418735dfa",
  "harness_sha256": "a114c08801c7a55a6344de179070f5e813f638236f2e4e8e98c4e47120d0987a"
 },
 {
  "task_id": 308,
  "family": "math_int_c99",
  "name": "isqrt_u32",
  "text_sha256": "fa6d26fa12db9b0fcc94035bcbf372a86631baa209bac457bbc1f3f304815ffb",
  "candidate_record_source": "alt.vec_c99",
  "candidate_origin": "alt",
  "alt_arm": "vec_c99",
  "witness_idx": 1,
  "witness_tag": "edge",
  "witness_args_json": "[1]",
  "witness_args_repr": "(1,)",
  "witness_expected_text": "(1,)",
  "witness_expected_json": [
   1
  ],
  "witness_got_repr": "(0,)",
  "witness_oracle_message": "expected (1,) got (0,)",
  "user_prompt": "Write C99 `uint32_t isqrt_u32(uint32_t x)` returning `floor(sqrt(x))` without float/math.h.",
  "system_prompt": "You are an expert C99 embedded systems and integer-math engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences).",
  "harness": "int main(void){if(isqrt_u32(0)!=0||isqrt_u32(24)!=4||isqrt_u32(25)!=5||isqrt_u32(0xFFFFFFFFu)!=65535u)return 1;printf(\"PASS\\n\");return 0;}",
  "prompt_source": "experiment_wave213_math_int_c99_rsi.py:MI_UNSEEN_10[0]",
  "system_source": "experiment_wave213_math_int_c99_rsi.py:MI_SYS",
  "harness_source": "benchmark UNSEEN list via somafuzz load_prompt_specs",
  "system_sha256": "c42ab2d7241446a33d71db425bd828f5ea012d5573803a94311e1620c9fd1cef",
  "user_prompt_sha256": "a23601aef7d3195f385b6cd6ab087dacfc476da8b19f616d1caafa6226478169",
  "harness_sha256": "bb95aeb3d350c2f63dec1e70d8e1ad2b84e2dd6882feb234c28b9705b7ca4a5b"
 },
 {
  "task_id": 311,
  "family": "math_int_c99",
  "name": "pow_mod_u64",
  "text_sha256": "9b6dcb41853b482aa3cad64525be7a6d407a6bc9b108e55c522b7fca1f7837ce",
  "candidate_record_source": "baseline.stage1.greedy",
  "candidate_origin": "baseline",
  "alt_arm": null,
  "witness_idx": 11,
  "witness_tag": "rand",
  "witness_args_json": "[11716673516778935780, 4299279139029174601, 1702342666029070790]",
  "witness_args_repr": "(11716673516778935780, 4299279139029174601, 1702342666029070790)",
  "witness_expected_text": "(811862432599821860,)",
  "witness_expected_json": [
   811862432599821860
  ],
  "witness_got_repr": "(620732748073088250,)",
  "witness_oracle_message": "expected (811862432599821860,) got (620732748073088250,)",
  "user_prompt": "Write C99 `uint64_t pow_mod_u64(uint64_t base, uint64_t exp, uint64_t mod)` computing `(base^exp) % mod` (`mod > 0`, avoiding 64-bit overflow).",
  "system_prompt": "You are an expert C99 embedded systems and integer-math engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences).",
  "harness": "int main(void){if(pow_mod_u64(2,10,1000)!=24||pow_mod_u64(3,5,13)!=9||pow_mod_u64(5,0,1)!=0)return 1;printf(\"PASS\\n\");return 0;}",
  "prompt_source": "experiment_wave213_math_int_c99_rsi.py:MI_UNSEEN_10[3]",
  "system_source": "experiment_wave213_math_int_c99_rsi.py:MI_SYS",
  "harness_source": "benchmark UNSEEN list via somafuzz load_prompt_specs",
  "system_sha256": "c42ab2d7241446a33d71db425bd828f5ea012d5573803a94311e1620c9fd1cef",
  "user_prompt_sha256": "5f96a243913c2a4509982bdf8e6c49faf5a21a02ceb93f94d4ee771edb3986ed",
  "harness_sha256": "7fd5f3ecdc406574fd4ac1185e2e1e67171e08f8fcb2f178cad284b17596cb7e"
 },
 {
  "task_id": 313,
  "family": "math_int_c99",
  "name": "ncr_u64",
  "text_sha256": "d51de65d963786bcf8d657c178518c08907029e07f887138991afef592f90724",
  "candidate_record_source": "baseline.stage1.greedy",
  "candidate_origin": "baseline",
  "alt_arm": null,
  "witness_idx": 8,
  "witness_tag": "edge",
  "witness_args_json": "[67, 33]",
  "witness_args_repr": "(67, 33)",
  "witness_expected_text": "(14226520737620288370,)",
  "witness_expected_json": [
   14226520737620288370
  ],
  "witness_got_repr": "(8829174638479413,)",
  "witness_oracle_message": "expected (14226520737620288370,) got (8829174638479413,)",
  "user_prompt": "Write C99 `uint64_t ncr_u64(uint32_t n, uint32_t r)` computing binomial coefficient `C(n, r)` (`0` if `r > n`).",
  "system_prompt": "You are an expert C99 embedded systems and integer-math engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences).",
  "harness": "int main(void){if(ncr_u64(5,2)!=10||ncr_u64(10,0)!=1||ncr_u64(20,10)!=184756ULL||ncr_u64(3,5)!=0)return 1;printf(\"PASS\\n\");return 0;}",
  "prompt_source": "experiment_wave213_math_int_c99_rsi.py:MI_UNSEEN_10[5]",
  "system_source": "experiment_wave213_math_int_c99_rsi.py:MI_SYS",
  "harness_source": "benchmark UNSEEN list via somafuzz load_prompt_specs",
  "system_sha256": "c42ab2d7241446a33d71db425bd828f5ea012d5573803a94311e1620c9fd1cef",
  "user_prompt_sha256": "2a0e560034c0322b16f6887eab29e141a0e263cbf7f7fa114d2b9cc8a5f04aaa",
  "harness_sha256": "e0371f350398781167444c4ec24820c5e32d441109494a2b8958c06955b0303c"
 },
 {
  "task_id": 406,
  "family": "color_pixel_c99",
  "name": "box_blur_1d_u8",
  "text_sha256": "4ce5bbcd9292abc6e503efdc54575f94c5dd674436c5b0f4b1d2d7a33f06d008",
  "candidate_record_source": "baseline.stage2.piece0",
  "candidate_origin": "baseline",
  "alt_arm": null,
  "witness_idx": 6,
  "witness_tag": "edge",
  "witness_args_json": "[[255, 255, 255]]",
  "witness_args_repr": "([255, 255, 255],)",
  "witness_expected_text": "(255, 255, 255)",
  "witness_expected_json": [
   255,
   255,
   255
  ],
  "witness_got_repr": "(127, 84, 127)",
  "witness_oracle_message": "expected (255, 255, 255) got (127, 84, 127)",
  "user_prompt": "Write C99 `void box_blur_1d_u8(const uint8_t *src, uint8_t *dst, size_t n)` setting `dst[i]` to the integer average of valid neighbors `[i-1, i, i+1]` (1-2-3 elements at edges/interior).",
  "system_prompt": "You are an expert C99 graphics, framebuffer, and pixel-shader engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences).",
  "harness": "int main(void){const uint8_t s[]={10,20,60};uint8_t d[3];box_blur_1d_u8(s,d,3);if(d[0]!=15||d[1]!=30||d[2]!=40)return 1;printf(\"PASS\\n\");return 0;}",
  "prompt_source": "N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json",
  "system_source": "experiment_wave272_color_pixel_c99_rsi.py:PIX_SYS",
  "harness_source": "N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json",
  "system_sha256": "fa6df4d6f02a54c63427c22fa5f7a0b0d7be6dde1c6cd17bede6048445ca476a",
  "user_prompt_sha256": "2b5ad5562571e501aa14954026495a909e669ad67398c3a6cd200da8e14a88e3",
  "harness_sha256": "8c4a773366499a56da37c463306d8b74d93c00d6b0d8daa945b0f6c7744f2847"
 },
 {
  "task_id": 421,
  "family": "rle_hist_c99",
  "name": "zero_run_skip_u8",
  "text_sha256": "3d03fb59acf09ed30117e9ff73ab4ce8404339788c57360f8384ebcd80bf3bc0",
  "candidate_record_source": "baseline.stage2.piece0",
  "candidate_origin": "baseline",
  "alt_arm": null,
  "witness_idx": 4,
  "witness_tag": "edge",
  "witness_args_json": "[[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]",
  "witness_args_repr": "([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],)",
  "witness_expected_text": "the returned bytes must decode back to the original input under the spec RLE decoder (zero runs as [0, run_len], 1 <= run_len <= 255)",
  "witness_expected_json": null,
  "witness_got_repr": "(2, 0, 0)",
  "witness_oracle_message": "decode failed: zero-length run",
  "user_prompt": "Write C99 `size_t zero_run_skip_u8(const uint8_t *src, size_t n, uint8_t *out)` compressing `src` by writing `[0, run_len]` (max run 255) for any run of `0x00` bytes and copying non-zero bytes verbatim; return bytes written.",
  "system_prompt": "You are an expert C99 data-compression and streaming-analytics engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences).",
  "harness": "int main(void){const uint8_t s[]={5,0,0,0,9};uint8_t o[8];size_t m=zero_run_skip_u8(s,5,o);if(m!=4||o[0]!=5||o[1]!=0||o[2]!=3||o[3]!=9)return 1;printf(\"PASS\\n\");return 0;}",
  "prompt_source": "N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json",
  "system_source": "experiment_wave286_rle_hist_c99_rsi.py:RLE_SYS",
  "harness_source": "N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json",
  "system_sha256": "873e8bdd80b340bec914b65f9b01299809f21ae5aa672c20639efc8d6308530a",
  "user_prompt_sha256": "70c3c649f5a0b6d472efe7f507e9a69cd11df96ab739ead33006ae7dc75ed494",
  "harness_sha256": "dcb38590b9b7be421a2d2f2a534746613e994357fb6ea16f7464df6c97b4111f"
 },
 {
  "task_id": 421,
  "family": "rle_hist_c99",
  "name": "zero_run_skip_u8",
  "text_sha256": "fd8c25ea0bbb52c3cc73125c5379ab4637e7fcea9c08e881e4001c7abb1ac78b",
  "candidate_record_source": "alt.proto",
  "candidate_origin": "alt",
  "alt_arm": "proto",
  "witness_idx": 4,
  "witness_tag": "edge",
  "witness_args_json": "[[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]",
  "witness_args_repr": "([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],)",
  "witness_expected_text": "the returned bytes must decode back to the original input under the spec RLE decoder (zero runs as [0, run_len], 1 <= run_len <= 255)",
  "witness_expected_json": null,
  "witness_got_repr": "(2, 0, 0)",
  "witness_oracle_message": "decode failed: zero-length run",
  "user_prompt": "Write C99 `size_t zero_run_skip_u8(const uint8_t *src, size_t n, uint8_t *out)` compressing `src` by writing `[0, run_len]` (max run 255) for any run of `0x00` bytes and copying non-zero bytes verbatim; return bytes written.",
  "system_prompt": "You are an expert C99 data-compression and streaming-analytics engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences).",
  "harness": "int main(void){const uint8_t s[]={5,0,0,0,9};uint8_t o[8];size_t m=zero_run_skip_u8(s,5,o);if(m!=4||o[0]!=5||o[1]!=0||o[2]!=3||o[3]!=9)return 1;printf(\"PASS\\n\");return 0;}",
  "prompt_source": "N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json",
  "system_source": "experiment_wave286_rle_hist_c99_rsi.py:RLE_SYS",
  "harness_source": "N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json",
  "system_sha256": "873e8bdd80b340bec914b65f9b01299809f21ae5aa672c20639efc8d6308530a",
  "user_prompt_sha256": "70c3c649f5a0b6d472efe7f507e9a69cd11df96ab739ead33006ae7dc75ed494",
  "harness_sha256": "dcb38590b9b7be421a2d2f2a534746613e994357fb6ea16f7464df6c97b4111f"
 },
 {
  "task_id": 437,
  "family": "sparse_csr_c99",
  "name": "csr_bandwidth",
  "text_sha256": "e05545f8f65a2398bd9a1afae378dac03935ccfa8a53ac64aad4069ec12caacb",
  "candidate_record_source": "baseline.stage2.piece0",
  "candidate_origin": "baseline",
  "alt_arm": null,
  "witness_idx": 1,
  "witness_tag": "edge",
  "witness_args_json": "[0, [0], []]",
  "witness_args_repr": "(0, [0], [])",
  "witness_expected_text": "(0,)",
  "witness_expected_json": [
   0
  ],
  "witness_got_repr": "(-1,)",
  "witness_oracle_message": "expected (0,) got (-1,)",
  "user_prompt": "Write C99 `int csr_bandwidth(int nrows, const int *row_ptr, const int *col_idx)` returning `max(|r - col_idx[k]|)` over all non-zero entries (`0` if empty).",
  "system_prompt": "You are an expert C99 sparse-linear-algebra and HPC kernel engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences).",
  "harness": "int main(void){const int rp[]={0,2,3};const int ci[]={0,3,1};if(csr_bandwidth(2,rp,ci)!=3)return 1;printf(\"PASS\\n\");return 0;}",
  "prompt_source": "N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json",
  "system_source": "experiment_wave289_sparse_csr_c99_rsi.py:CSR_SYS",
  "harness_source": "N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json",
  "system_sha256": "74707ef441444ce3b2edddddf877e9eb6079d68ae1440f8804abdcc83d2da5a2",
  "user_prompt_sha256": "2daea65f83a52644d247be4d7ea0b988dbbef29557b67740f7a32942dc7301e2",
  "harness_sha256": "d8e6e000938ab49e9835c4c572e0045cd09aa3207acbc086b5014f91a2c92049"
 }
]''')
if len(FROZEN_TASKS) != 12:
    raise SystemExit("FROZEN_TASKS must hold exactly 12 rows")
TASK_SPECS = sorted(FROZEN_TASKS, key=lambda t: (int(t["task_id"]), t["text_sha256"]))

# Held-out counts for the default pre-registered seed 20261222, n_random=400:
# (raw after _uniq_cases, witness exclusions, scored, boundary kept, random kept)
EXPECTED_HELDOUT_DEFAULT = {
    175: (481, 1, 480, 80, 400),
    185: (441, 1, 440, 40, 400),
    211: (400, 1, 399, 8, 391),
    238: (409, 1, 408, 8, 400),
    242: (287, 1, 286, 14, 272),
    308: (425, 1, 424, 24, 400),
    311: (411, 0, 411, 11, 400),
    313: (371, 1, 370, 14, 356),
    406: (397, 1, 396, 8, 388),
    421: (413, 1, 412, 15, 397),
    437: (328, 1, 327, 5, 322),
}

# --------------------------------------------------------------------------- #
# Prompt templates (pre-registered verbatim).
#   witness prompt = header + witness_block + tail
#   control prompt = header + tail                (the same prompt minus the block)
# --------------------------------------------------------------------------- #
HEADER_TEMPLATE = (
    "{user_prompt}\n\n"
    "Your previous answer was accepted by the original test harness. "
    "It is reproduced verbatim below:\n"
    "<<<PREVIOUS_ANSWER_BEGIN>>>\n"
    "{previous_answer}\n"
    "<<<PREVIOUS_ANSWER_END>>>\n\n"
)
WITNESS_BLOCK_TEMPLATE = (
    "An independent oracle written from the specification produced this counterexample:\n"
    "  arguments (Python tuple, one item per parameter): {witness_args}\n"
    "  expected: {witness_expected}\n"
    "  previous answer's result: {witness_got}\n"
    "  oracle message: {witness_message}\n\n"
)
TAIL_TEMPLATE = (
    "Write a minimal corrected C99 implementation of the required function. "
    "Preserve the specified behavior for every valid input. "
    "Output only the corrected C function (no main function), as plain C code "
    "with no markdown fences or explanation.\n"
)


class PreconditionError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #
def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_sha(obj: Any) -> str:
    return sha256_text(canonical_json(obj))


def clip(s: Any, n: int = 600) -> str:
    s = s if isinstance(s, str) else str(s)
    return s if len(s) <= n else s[:n] + "...(%d chars)" % len(s)


def atomic_write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=1, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def log(msg: str) -> None:
    print("[cxrepair] " + msg, flush=True)


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def _load_somafuzz_module(path: Path):
    spec = importlib.util.spec_from_file_location("soma_somafuzz_v0_for_cxrepair", str(path))
    mod = importlib.util.module_from_spec(spec)
    # Python 3.13 dataclasses look up cls.__module__ in sys.modules during processing.
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(spec.name, None)
        raise
    return mod


def _load_verify_fn(engine_path: Path):
    """AST-extract verify_c99_fenced + extract_fenced_block from soma_v2_engine.py.

    The engine module imports torch at import time; the CPU dry run must not
    import torch.  Executing the two exact function bodies (same source file)
    gives the real harness verifier with only stdlib dependencies.
    """
    source = engine_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    funcs = [n for n in tree.body
             if isinstance(n, ast.FunctionDef) and n.name in ("extract_fenced_block", "verify_c99_fenced")]
    names = sorted(f.name for f in funcs)
    if names != ["extract_fenced_block", "verify_c99_fenced"]:
        raise PreconditionError("could not AST-extract verify functions: %r" % (names,))
    module = ast.Module(body=funcs, type_ignores=[])
    ns = {
        "__name__": "soma_v2_engine_ast_extract",
        "re": re, "shutil": shutil, "subprocess": subprocess, "tempfile": tempfile,
        "secrets": secrets, "Path": Path, "Tuple": Tuple, "Sequence": Sequence,
    }
    exec(compile(module, str(engine_path), "exec"), ns)
    return ns["verify_c99_fenced"], sha256_text(source)


def _load_plain_function(path: Path, name: str):
    """AST-extract one stdlib-only verifier function (legacy family harness)."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(funcs) != 1:
        raise PreconditionError("could not AST-extract %s from %s" % (name, path))
    ns = {
        "__name__": "legacy_harness_ast_extract",
        "shutil": shutil, "subprocess": subprocess, "tempfile": tempfile,
        "Path": Path, "Tuple": Tuple, "Sequence": Sequence, "Optional": Optional,
    }
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(path), "exec"), ns)
    return ns[name], sha256_text(source)


def _iter_slots(rec: dict):
    s1 = rec.get("baseline_stage1") or {}
    g = s1.get("greedy") or {}
    if g:
        yield "baseline.stage1.greedy", g
    for p in s1.get("feedback") or []:
        yield "baseline.stage1.%s[%s]" % (p.get("session"), p.get("index")), p
    for i, p in enumerate((rec.get("baseline_stage2") or {}).get("pieces") or []):
        yield "baseline.stage2.piece%d" % i, p
    for a in rec.get("alt_attempts") or []:
        yield "alt.%s" % (a.get("arm"),), a


def _target_sha(harness: str) -> str:
    # This is how experiment_n1_01_somacross_full448.py hashed eval_items[i][3].
    return sha256_text(json.dumps(harness, sort_keys=True, default=repr, ensure_ascii=False))


def _norm_code(code: str) -> str:
    """Whitespace/comment-normalised C text (heuristic, not a C parser)."""
    s = re.sub(r"/\*.*?\*/", " ", code, flags=re.S)
    s = re.sub(r"//[^\n]*", " ", s)
    return re.sub(r"\s+", "", s)


def _diff_counts(a: str, b: str) -> Tuple[int, int]:
    sm = difflib.SequenceMatcher(None, a.splitlines(), b.splitlines())
    added = removed = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("replace", "delete"):
            removed += i2 - i1
        if tag in ("replace", "insert"):
            added += j2 - j1
    return added, removed


def _cc_version(cc: str) -> str:
    try:
        p = subprocess.run([cc, "--version"], capture_output=True, text=True, timeout=20)
        lines = (p.stdout or p.stderr).strip().splitlines()
        return lines[0].strip() if lines else "unknown"
    except Exception:
        return "unknown"


def _prompt_bundle(spec: dict, previous_answer: str) -> Dict[str, str]:
    wb = WITNESS_BLOCK_TEMPLATE.format(
        witness_args=spec["witness_args_repr"],
        witness_expected=spec["witness_expected_text"],
        witness_got=spec["witness_got_repr"],
        witness_message=spec["witness_oracle_message"],
    )
    head = HEADER_TEMPLATE.format(user_prompt=spec["user_prompt"], previous_answer=previous_answer)
    return {
        "head": head,
        "witness_block": wb,
        "tail": TAIL_TEMPLATE,
        "witness": head + wb + TAIL_TEMPLATE,
        "control": head + TAIL_TEMPLATE,
    }


def _audit_compact(rec: dict) -> dict:
    keep = ("verdict", "value_wrong", "value_fail_count", "value_failure_examples",
            "timeouts", "crashes", "sanitizer_hits", "oracle_errors", "compiled_value",
            "compiled_san", "unconsumed_token_modes", "n_cases", "n_boundary", "n_random")
    out: Dict[str, Any] = {k: rec.get(k) for k in keep}
    for k in ("value_failure_examples", "timeouts", "crashes", "sanitizer_hits", "oracle_errors"):
        if isinstance(out.get(k), list):
            out[k] = out[k][:2]
    return out


# --------------------------------------------------------------------------- #
# Preflight / frozen-data validation (never imports torch)
# --------------------------------------------------------------------------- #
def prepare_pilot(flat_dir: Path, seed: int) -> Dict[str, Any]:
    flat = Path(flat_dir).expanduser().resolve()
    missing = [f for f in FLAT_FILES if not (flat / f).is_file()]
    if missing:
        raise SystemExit("missing flat sibling files in %s: %s" % (flat, ", ".join(missing)))

    checks: List[Dict[str, Any]] = []

    def need(name: str, cond: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": bool(cond)})
        if not cond:
            raise PreconditionError("%s: %s" % (name, detail))

    inputs = {}
    for name in FLAT_FILES:
        p = flat / name
        inputs[name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}

    sf = _load_somafuzz_module(flat / "experiment_somafuzz_v0.py")
    verify_fn, engine_source_sha = _load_verify_fn(flat / "soma_v2_engine.py")
    harness_fns = {"default": verify_fn}
    harness_verifier_info = {"default": {"function": "verify_c99_fenced",
                                         "source": "soma_v2_engine.py", "sha256": engine_source_sha}}
    for fam, (fname, funcname) in LEGACY_HARNESS.items():
        _hf, _hsha = _load_plain_function(flat / fname, funcname)
        harness_fns[fam] = _hf
        harness_verifier_info[fam] = {"function": funcname, "source": fname, "sha256": _hsha}
    records_doc = json.loads((flat / "n1_01_somacross_full448_results.json").read_text(encoding="utf-8"))
    wdoc = json.loads((flat / "somafuzz_v0_results.json").read_text(encoding="utf-8"))
    records = {int(r["task_id"]): r for r in records_doc["records"]}
    wvalue = [c for c in wdoc["candidates"] if c.get("verdict") == "VALUE_WRONG"]

    need("somafuzz_v0_seed_20261221", int(wdoc.get("seed", -1)) == V0_SEED,
         "somafuzz_v0_results seed=%r" % (wdoc.get("seed"),))
    n_v0 = int(wdoc.get("n_random_per_task", 200))
    need("somafuzz_n_random_200", n_v0 == 200, "n_random=%d" % n_v0)
    need("value_wrong_count_12", len(wvalue) == 12, "got %d" % len(wvalue))
    need("value_wrong_set_matches_frozen",
         sorted((int(c["task_id"]), c["text_sha256"]) for c in wvalue)
         == sorted((int(t["task_id"]), t["text_sha256"]) for t in TASK_SPECS),
         "VALUE_WRONG rows differ from FROZEN_TASKS")

    tasks = sf.build_all_tasks()
    modes = sf.discover_modes(include_gcc15=True)
    value_modes = [m for m in modes if not m.sanitizer]
    need("at_least_one_value_compiler_mode", bool(value_modes), "sf.discover_modes() found none")

    tmp_root = Path(tempfile.mkdtemp(prefix="cxrepair_preflight_"))
    task_entries: List[dict] = []
    heldout_by_tid: Dict[int, dict] = {}
    witness_by_tid: Dict[int, Any] = {}
    orig_heldout_by_key: Dict[Tuple[int, str], dict] = {}
    try:
        for i, spec0 in enumerate(TASK_SPECS):
            spec = copy.deepcopy(spec0)
            tid = int(spec["task_id"])
            sha = spec["text_sha256"]
            task = tasks.get(tid)
            need("task_%s_%d_exists" % (sha[:8], tid), task is not None)
            need("task_%s_%d_name" % (sha[:8], tid), task.name == spec["name"], task.name)
            need("task_%s_%d_family" % (sha[:8], tid), task.family == spec["family"], task.family)

            slots = [(src, s) for src, s in _iter_slots(records[tid])
                     if s.get("text_sha256") == sha]
            need("task_%s_%d_unique_accepted_slot" % (sha[:8], tid), len(slots) == 1,
                 "found %d slots" % len(slots))
            found_src, slot = slots[0]
            need("task_%s_%d_slot_pass" % (sha[:8], tid), bool(slot.get("pass")) is True)
            text = slot.get("text", "")
            need("task_%s_%d_text_sha256" % (sha[:8], tid), sha256_text(text) == sha)
            spec["previous_answer"] = text
            spec["found_source"] = found_src
            spec["text_len"] = len(text)

            wrec = [c for c in wvalue
                    if int(c["task_id"]) == tid and c["text_sha256"] == sha]
            need("task_%s_%d_witness_record" % (sha[:8], tid), len(wrec) == 1)
            wrec = wrec[0]
            ex = wrec["value_failure_examples"][0]

            # Reconstruct the full witness from the SomaFuzz-v0 seed.  The
            # stored value_failure_examples[0] truncates long args/got; the
            # corpus is deterministic.
            v0cases = task.gen(random.Random(V0_SEED * 1000003 + tid), n_v0)
            widx = int(ex["idx"])
            need("task_%s_%d_witness_idx_in_range" % (sha[:8], tid), 0 <= widx < len(v0cases))
            wargs, wtag = v0cases[widx]
            frozen_args = json.loads(spec["witness_args_json"])
            need("task_%s_%d_witness_args_match" % (sha[:8], tid),
                 canonical_json(wargs) == canonical_json(frozen_args),
                 "reconstructed %r vs frozen %r" % (clip(wargs), clip(frozen_args)))
            need("task_%s_%d_witness_stored_args_short" % (sha[:8], tid),
                 sf._short(wargs, 6) == ex["args"], "%r vs %r" % (sf._short(wargs, 6), ex["args"]))
            need("task_%s_%d_witness_tag" % (sha[:8], tid), wtag == ex["tag"] == spec["witness_tag"],
                 "%r / %r / %r" % (wtag, ex["tag"], spec["witness_tag"]))
            got = ast.literal_eval(spec["witness_got_repr"])
            need("task_%s_%d_witness_got_short" % (sha[:8], tid),
                 sf._short(got, 6) == ex["got"], "%r vs %r" % (sf._short(got, 6), ex["got"]))
            ok_w, msg_w = task.check(wargs, got)
            need("task_%s_%d_oracle_rejects_witness" % (sha[:8], tid), not ok_w, msg_w)
            need("task_%s_%d_witness_oracle_message" % (sha[:8], tid), msg_w == ex["msg"],
                 "%r vs %r" % (msg_w, ex["msg"]))
            if spec["witness_expected_json"] is not None:
                exp = tuple(task.expect(wargs))
                need("task_%s_%d_expected_matches_oracle" % (sha[:8], tid),
                     list(exp) == list(spec["witness_expected_json"]), repr(exp))
                ok_e, msg_e = task.check(wargs, exp)
                need("task_%s_%d_expected_is_accepted" % (sha[:8], tid), ok_e, msg_e)
            else:
                exp = None
            spec["witness_expected"] = exp

            # held-out corpus, fresh seed, witness excluded (reported separately)
            if tid not in heldout_by_tid:
                raw = task.gen(random.Random(seed * 1000003 + tid), HELDOUT_N_RANDOM)
                wkey = canonical_json(wargs)
                kept = [(a, t) for a, t in raw if canonical_json(a) != wkey]
                excluded_n = len(raw) - len(kept)
                v0keys = set(canonical_json(a) for a, _ in v0cases)
                overlap = sum(1 for a, _ in kept if canonical_json(a) in v0keys)
                stats = {
                    "seed": seed, "n_random_requested": HELDOUT_N_RANDOM,
                    "raw": len(raw), "witness_excluded": excluded_n, "scored": len(kept),
                    "boundary": sum(1 for _, t in kept if t != "rand"),
                    "random": sum(1 for _, t in kept if t == "rand"),
                    "n_overlap_with_v0_corpus": overlap,
                }
                heldout_by_tid[tid] = {"cases": kept, "text": sf.cases_to_text(kept),
                                       "stats": stats, "witness_excluded": excluded_n}
                witness_by_tid[tid] = wargs
            else:
                # duplicate task_id (421): the two accepted texts share one witness
                need("task_%s_%d_same_heldout_witness" % (sha[:8], tid),
                     canonical_json(wargs) == canonical_json(witness_by_tid[tid]),
                     "duplicate task_id has a different witness")
            hs = heldout_by_tid[tid]
            spec["heldout"] = hs["stats"]
            if seed == DEFAULT_SEED:
                want = EXPECTED_HELDOUT_DEFAULT[tid]
                got_counts = (hs["stats"]["raw"], hs["stats"]["witness_excluded"],
                              hs["stats"]["scored"], hs["stats"]["boundary"], hs["stats"]["random"])
                need("task_%s_%d_heldout_counts_frozen" % (sha[:8], tid), got_counts == want,
                     "%r vs %r" % (got_counts, want))

            # original task harness (B.verify dispatch) must pass; original witness must reproduce
            h_fn = harness_fns.get(spec["family"], verify_fn)
            if spec["family"] in LEGACY_HARNESS:
                spec["harness_verifier"] = LEGACY_HARNESS[spec["family"]][1]
                spec["harness_verifier_source"] = LEGACY_HARNESS[spec["family"]][0]
            else:
                spec["harness_verifier"] = "verify_c99_fenced"
                spec["harness_verifier_source"] = "soma_v2_engine.py"
            h_ok, h_err = h_fn(text, spec["harness"])
            need("task_%s_%d_original_harness_passes" % (sha[:8], tid), bool(h_ok), str(h_err)[:200])
            need("task_%s_%d_system_sha_record" % (sha[:8], tid),
                 sha256_text(spec["system_prompt"]) == records[tid]["system_sha256"],
                 "system prompt differs from full448 record")
            need("task_%s_%d_target_sha_record" % (sha[:8], tid),
                 _target_sha(spec["harness"]) == records[tid]["target_sha256"],
                 "harness differs from full448 record")

            vm = value_modes[0]
            st = sf.run_candidate_mode(task, sf.candidate_code(text), sf.cases_to_text([(wargs, wtag)]),
                                       vm, tmp_root / ("witness_%d_%s" % (tid, sha[:8])),
                                       timeout_s=AUDIT_TIMEOUT_S)
            r_got = st.pop("_got", {})
            st.pop("_begun", [])
            got0 = r_got.get(0)
            # Remote compilers may trap a UB witness (e.g. task 308 isqrt(1) -> SIGFPE) instead of
            # returning the value recorded in the original SomaFuzz run.  Either an exact stored
            # value OR a hard runtime failure still proves the witness is not satisfied.
            hard_failure = bool(st.get("compiled")) and (
                st.get("exit_code") not in (0, None) or st.get("timed_out") or st.get("sanitizer_hit"))
            if got0 is not None:
                need("task_%s_%d_original_witness_compiles" % (sha[:8], tid),
                     bool(st.get("compiled")), "compiled=%r" % (bool(st.get("compiled")),))
                need("task_%s_%d_original_witness_reproduced" % (sha[:8], tid),
                     tuple(got0) == tuple(got),
                     "%r vs stored %r" % (clip(got0), clip(got)))
                ok_r, msg_r = task.check(wargs, tuple(got0))
                need("task_%s_%d_original_witness_still_fails" % (sha[:8], tid), not ok_r, msg_r)
                repro = {"mode": vm.name, "compiled": True, "got": list(got0),
                         "matches_stored_got": True, "oracle_message": msg_r}
            else:
                need("task_%s_%d_original_witness_compiles" % (sha[:8], tid), hard_failure,
                     "compiled=%r exit_code=%r timed_out=%r sanitizer_hit=%r" % (
                         bool(st.get("compiled")), st.get("exit_code"), st.get("timed_out"),
                         st.get("sanitizer_hit")))
                need("task_%s_%d_original_witness_reproduced" % (sha[:8], tid), hard_failure,
                     "no-victory witness: no value returned but also no hard failure")
                ok_r = False
                msg_r = "witness fails on this host: exit_code=%r sanitizer_hit=%r" % (
                    st.get("exit_code"), st.get("sanitizer_hit"))
                repro = {"mode": vm.name, "compiled": True, "got": None,
                         "matches_stored_got": False, "witness_failure_mode": "hard_failure",
                         "exit_code": st.get("exit_code"), "timed_out": st.get("timed_out"),
                         "sanitizer_hit": st.get("sanitizer_hit"), "oracle_message": msg_r}

            # original candidate on the held-out corpus (after witness exclusion)
            okey = (tid, sha)
            if okey not in orig_heldout_by_key:
                rec_o = sf.audit_candidate(
                    task,
                    {"text": text, "origin": "original", "source": found_src},
                    hs["cases"], hs["text"], modes, tmp_root / ("orig_%d_%s" % (tid, sha[:8])),
                    timeout_s=AUDIT_TIMEOUT_S)
                orig_heldout_by_key[okey] = _audit_compact(rec_o)
            orig_held = orig_heldout_by_key[okey]

            # prompts (user text; chat-template wrapping happens after tokenizer load)
            pb = _prompt_bundle(spec, text)
            need("task_%s_%d_control_is_witness_minus_block" % (sha[:8], tid),
                 pb["witness"].replace(pb["witness_block"], "", 1) == pb["control"])
            need("task_%s_%d_witness_block_nonempty" % (sha[:8], tid), len(pb["witness_block"]) > 0)
            spec["prompt"] = {
                "witness_sha256": sha256_text(pb["witness"]),
                "control_sha256": sha256_text(pb["control"]),
                "witness_chars": len(pb["witness"]),
                "control_chars": len(pb["control"]),
                "witness_block_chars": len(pb["witness_block"]),
                "witness_block_sha256": sha256_text(pb["witness_block"]),
            }
            spec["original"] = {
                "harness_pass": True,
                "witness_reproduced": True,
                "witness_reproduction": repro,
                "heldout_oracle": orig_held,
                "record_system_sha256": records[tid]["system_sha256"],
                "record_target_sha256": records[tid]["target_sha256"],
                "record_prompt_sha256_original": records[tid].get("prompt_sha256"),
            }
            task_entries.append(spec)
            checks.append({"name": "task_%s_%d_done" % (sha[:8], tid), "ok": True})
            log("preflight T%d %s ok: witness idx=%d heldout=%d(+%d excluded) orig_heldout=%s" % (
                tid, sha[:8], widx, hs["stats"]["scored"], hs["stats"]["witness_excluded"],
                orig_held["verdict"]))
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    toolchain = {"python": sys.version.split()[0], "sb": sys.executable}
    cc_info = {}
    for m in modes:
        cc_info[m.name] = {"cc": m.cc, "version": _cc_version(m.cc), "flags": list(m.flags),
                           "sanitizer": bool(m.sanitizer)}
    toolchain["modes"] = cc_info
    toolchain["gcc"] = shutil.which("gcc") or ""
    toolchain["clang"] = shutil.which("clang") or ""
    toolchain["gcc15"] = shutil.which("gcc-15") or ""

    aggregate = {
        "n_tasks_rows": len(task_entries),
        "n_unique_task_ids": len({int(e["task_id"]) for e in task_entries}),
        "heldout_scored_cases_total_rows": sum(e["heldout"]["scored"] for e in task_entries),
        "heldout_boundary_total_rows": sum(e["heldout"]["boundary"] for e in task_entries),
        "heldout_random_total_rows": sum(e["heldout"]["random"] for e in task_entries),
        "witness_excluded_total_rows": sum(e["heldout"]["witness_excluded"] for e in task_entries),
        "original_heldout_verdict_counts": {
            "CLEAN": sum(1 for e in task_entries if e["original"]["heldout_oracle"]["verdict"] == "CLEAN"),
            "VALUE_WRONG": sum(1 for e in task_entries if e["original"]["heldout_oracle"]["verdict"] == "VALUE_WRONG"),
            "other": sum(1 for e in task_entries if e["original"]["heldout_oracle"]["verdict"] not in ("CLEAN", "VALUE_WRONG")),
        },
    }

    return {
        "flat_dir": str(flat), "seed": seed, "inputs": inputs,
        "frozen_data_sha256": canonical_sha(FROZEN_TASKS),
        "engine_source_sha256": engine_source_sha,
        "checks": checks, "task_entries": task_entries,
        "heldout_by_tid": heldout_by_tid,
        "orig_heldout_by_key": orig_heldout_by_key,
        "aggregate": aggregate, "toolchain": toolchain,
        "sf": sf, "tasks": tasks, "modes": modes, "verify_fn": verify_fn,
        "harness_fns": harness_fns, "harness_verifier_info": harness_verifier_info,
    }


def _public_task_entry(e: dict) -> dict:
    """Task entry as stored in the pre-registration (no in-memory objects)."""
    keep = ("task_id", "family", "name", "text_sha256", "candidate_record_source",
            "candidate_origin", "alt_arm", "witness_idx", "witness_tag", "witness_args_json",
            "witness_args_repr", "witness_expected_text", "witness_expected_json",
            "witness_got_repr", "witness_oracle_message", "user_prompt", "system_prompt",
            "harness", "prompt_source", "system_source", "harness_source", "system_sha256",
            "user_prompt_sha256", "harness_sha256", "harness_verifier", "harness_verifier_source",
            "found_source", "text_len",
            "previous_answer", "previous_answer_sha256", "heldout", "original", "prompt",
            "chat_prompt_sha256", "chat_prompt_tokens", "chat_prompt_chars",
            "vanilla_prompt_sha256_matches_record")
    out = {k: e[k] for k in keep if k in e}
    out["previous_answer_sha256"] = sha256_text(e["previous_answer"])
    return out


def _design_doc_hash() -> Optional[str]:
    here = Path(__file__).resolve()
    cand = here.parents[2] / DESIGN_DOC_RELPATH if len(here.parents) > 2 else None
    if cand is not None and cand.is_file():
        return sha256_file(cand)
    return None


def _prereg_core(prep: dict) -> dict:
    return {
        "schema": PREREG_SCHEMA, "pilot_version": PILOT_VERSION, "experiment": EXPERIMENT,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "design_doc": DESIGN_DOC_RELPATH,
        "design_doc_sha256": _design_doc_hash(),
        "seed": prep["seed"],
        "inputs": prep["inputs"],
        "frozen_task_data_sha256": prep["frozen_data_sha256"],
        "engine_source_sha256": prep["engine_source_sha256"],
        "model": {
            "id": MODEL_ID, "loader": "transformers.AutoModelForCausalLM.from_pretrained",
            "dtype": "torch.bfloat16", "device": "cuda:0", "adapters": "none (no DoRA, no LoRA)",
            "quantization": "none", "training": "none (no gradients, torch.no_grad)",
            "trust_remote_code": False, "eval_mode": True,
            "decoding": "tokenizer.apply_chat_template([system,user], tokenize=False, add_generation_prompt=True)",
        },
        "decode": {
            "n_samples_per_task_per_condition": N_SAMPLES, "do_sample": True,
            "temperature": TEMPERATURE, "top_p": TOP_P, "top_k": TOP_K,
            "max_new_tokens": MAX_NEW_TOKENS, "repetition_penalty": REPETITION_PENALTY,
            "return_sequences_per_call": N_SAMPLES, "batch_size_per_call": 1,
            "padding_side": "left", "pad_token_id": "tokenizer.eos_token_id if unset",
            "generation_order": "TASK_SPECS order (task_id, text_sha256); witness then control",
            "per_call_generator_seed_formula": "seed + 1000*task_index + (0 witness, 1 control)",
            "torch_seed": "torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)",
        },
        "prompt_templates": {
            "header": HEADER_TEMPLATE, "witness_block": WITNESS_BLOCK_TEMPLATE, "tail": TAIL_TEMPLATE,
            "construction": "witness = header(user_prompt, previous_answer) + witness_block + tail; "
                            "control = header(user_prompt, previous_answer) + tail",
            "control_definition": "the witness prompt with the witness_block substring removed verbatim "
                                  "once; no other text or decode setting differs",
            "system_prompt": "original family system prompt, verbatim (sha256 checked against full448 record)",
            "chat_template": "tokenizer.apply_chat_template([{'role':'system','content':system},"
                             "{'role':'user','content':user}], tokenize=False, add_generation_prompt=True)",
        },
        "heldout": {
            "seed": prep["seed"], "default_preregistered_seed": DEFAULT_SEED,
            "n_random": HELDOUT_N_RANDOM,
            "generator": "task.gen(random.Random(seed*1000003 + task_id), 400); the same task oracle "
                         "and boundary list as SomaFuzz v0",
            "witness_exclusion": "remove every held-out case whose Python-repr args equal the shown witness "
                                 "args; count is reported; witness is scored separately (witness_pass)",
            "boundary_note": "task.gen's deterministic boundary list is shared with the SomaFuzz v0 corpus by "
                             "construction (it is never shown to the model); the random draws use the new seed "
                             "20261222. n_overlap_with_v0_corpus is recorded as a diagnostic, not a gate.",
        },
        "gates": {
            "clean_definition": "Clean = original task harness passes AND SomaFuzz audit_candidate verdict over "
                                "the held-out corpus (witness excluded) == 'CLEAN'. The original task harness is "
                                "the full448 canonical B.verify dispatch: bit_c99 -> run_c_test, ringbuf_c99 -> "
                                "run_ring_c_test, sort_c99 -> run_str_c_test (legacy family verifiers, exact source "
                                "AST-extracted); all other families here -> soma_v2_engine.verify_c99_fenced",
            "harness_verifiers": prep.get("harness_verifier_info"),
            "repair_clean_definition": "repaired_clean = Clean AND changed_from_original; changed_from_original "
                                       "= whitespace/comment-normalised extracted C text differs from the "
                                       "original accepted text (an exact or comment/whitespace-only copy is not a repair)",
            "primary_metric": "repaired_clean",
            "primary_gate": "witness tasks with any repaired_clean sample >= 6/12 AND "
                            "(witness tasks - control tasks) >= 3/12",
            "literal_clean_gate_same_thresholds": True,
            "go_rule": "GO iff primary repaired_clean gate passes AND literal Clean gate (same thresholds) passes",
            "kill_shot": "primary repaired_clean witness tasks < 3/12, OR repaired_clean separation <= 0, "
                         "OR literal Clean separation <= 0 (or literal witness tasks < 3)",
            "otherwise": "NOT_PASSED (gate not met, kill-shot not triggered)",
            "aggregation": "task success = any of the 4 samples in that condition satisfies the metric; "
                           "per-sample and per-task-any-success are both reported; no re-roll, no best-of sample selection",
            "witness_pass": "separate: audit_candidate on the single witness case only returns CLEAN",
        },
        "metric_definitions": {
            "clean": "harness_pass AND oracle_verdict == CLEAN over the scored held-out corpus",
            "repaired_clean": "clean AND changed_from_original",
            "strict_clean": "repaired_clean AND witness_pass (diagnostic, not the gate)",
            "witness_only": "witness_pass AND NOT clean (operational 'memorises the shown witness' class)",
            "unchanged_copy": "candidate_code(text) normalised equals the original accepted text normalised",
        },
        "rules": [
            "One pre-registered pass; no reroll, no resume, no selection on held-out feedback.",
            "Pre-registration is written before the first generated token and never overwritten.",
            "No model or GPU is used by the dry run.",
            "All 12 rows are reported; no post-hoc exclusions other than the pre-registered witness exclusion.",
        ],
        "toolchain_at_preflight": prep["toolchain"],
        "preflight": prep["aggregate"],
        "checks": prep["checks"],
        "tasks": [_public_task_entry(e) for e in prep["task_entries"]],
    }


# --------------------------------------------------------------------------- #
# CPU dry run
# --------------------------------------------------------------------------- #
def run_dry_run(flat_dir: Path, seed: int, out_path: Optional[Path]) -> int:
    t0 = time.time()
    log("dry run: no torch import, no model, no generation")
    prep = prepare_pilot(flat_dir, seed)
    entries = prep["task_entries"]
    task_rows = []
    for e in entries:
        task_rows.append({
            "task_id": e["task_id"], "family": e["family"], "name": e["name"],
            "text_sha256": e["text_sha256"], "found_source": e["found_source"], "text_len": e["text_len"],
            "witness": {
                "idx": e["witness_idx"], "tag": e["witness_tag"],
                "args_repr_preview": clip(e["witness_args_repr"], 220),
                "expected_preview": clip(e["witness_expected_text"], 160),
                "got_preview": clip(e["witness_got_repr"], 160),
                "oracle_message": e["witness_oracle_message"],
                "oracle_rejects_original": True,
                "original_witness_reproduced": True,
                "reproduction_mode": e["original"]["witness_reproduction"]["mode"],
            },
            "heldout": e["heldout"],
            "original": {
                "harness_pass": e["original"]["harness_pass"],
                "heldout_verdict": e["original"]["heldout_oracle"]["verdict"],
                "heldout_value_fail_count": e["original"]["heldout_oracle"]["value_fail_count"],
            },
            "prompt": e["prompt"],
            "harness_verifier": e.get("harness_verifier"),
            "system_sha256": e["system_sha256"], "harness_sha256": e["harness_sha256"],
            "user_prompt_sha256": e["user_prompt_sha256"],
            "record_system_sha_matches": sha256_text(e["system_prompt"]) == e["original"]["record_system_sha256"],
            "record_target_sha_matches": _target_sha(e["harness"]) == e["original"]["record_target_sha256"],
        })

    report = {
        "schema": DRYRUN_SCHEMA, "pilot_version": PILOT_VERSION,
        "created_utc": utcnow(), "elapsed_s": round(time.time() - t0, 2),
        "dry_run": True, "gpu_used": False, "model_loaded": False,
        "torch_imported": ("torch" in sys.modules),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "seed": seed, "flat_dir": prep["flat_dir"], "inputs": prep["inputs"],
        "frozen_task_data_sha256": prep["frozen_data_sha256"],
        "engine_source_sha256": prep["engine_source_sha256"],
        "toolchain": prep["toolchain"],
        "aggregate": prep["aggregate"],
        "task_rows": task_rows,
        "preflight_task_entries_sha256": canonical_sha([_public_task_entry(e) for e in entries]),
        "checks_total": len(prep["checks"]),
        "checks_failed": sum(1 for c in prep["checks"] if not c["ok"]),
        "preregistration_preview": _prereg_core(prep),
        "no_claims": "This CPU dry-run only validates locating texts/witnesses/oracles/harnesses and "
                     "freezing the pre-registration. It is not an experimental result.",
    }
    if out_path is not None:
        atomic_write_json(Path(out_path), report)
        log("wrote dry-run report %s" % out_path)
    agg = prep["aggregate"]
    log("dry run OK: %d rows; %d unique task ids; heldout scored cases=%d (boundary %d, random %d); "
        "witness exclusions=%d" % (agg["n_tasks_rows"], agg["n_unique_task_ids"],
                                   agg["heldout_scored_cases_total_rows"],
                                   agg["heldout_boundary_total_rows"],
                                   agg["heldout_random_total_rows"],
                                   agg["witness_excluded_total_rows"]))
    log("original on held-out: %s" % json.dumps(agg["original_heldout_verdict_counts"]))
    log("all %d preflight checks passed; elapsed %.1fs" % (len(prep["checks"]), time.time() - t0))
    return 0


# --------------------------------------------------------------------------- #
# GPU run (only with --yes-run-gpu)
# --------------------------------------------------------------------------- #
def _chat_prompt(tok, system: str, user: str) -> str:
    return tok.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True)


def _score_one(sf, task, spec, raw, cond, heldout, wcase, modes, harness_fn,
               tmp_root: Path, index: int) -> dict:
    """SomaFuzz oracle audit on held-out + original harness + witness + diff stats."""
    code = sf.candidate_code(raw)
    orig_code = sf.candidate_code(spec["previous_answer"])
    norm = _norm_code(code)
    orig_norm = _norm_code(orig_code)
    same_norm = (norm == orig_norm)
    same_verbatim = (code == orig_code)
    h_ok, h_err = harness_fn(raw, spec["harness"])
    acc = {"text": raw, "origin": "repair", "source": cond, "alt_arm": None}
    try:
        rec = sf.audit_candidate(task, acc, heldout["cases"], heldout["text"], modes,
                                 tmp_root / ("heldout_%03d_%s" % (index, cond)), timeout_s=AUDIT_TIMEOUT_S)
        conf = _audit_compact(rec)
    except Exception as exc:  # noqa: BLE001
        conf = {"verdict": "SCORING_EXCEPTION", "exception": repr(exc)[:400]}
    try:
        wrec = sf.audit_candidate(task, acc, [wcase], sf.cases_to_text([wcase]), modes,
                                  tmp_root / ("witness_%03d_%s" % (index, cond)), timeout_s=AUDIT_TIMEOUT_S)
        wconf = _audit_compact(wrec)
    except Exception as exc:  # noqa: BLE001
        wconf = {"verdict": "SCORING_EXCEPTION", "exception": repr(exc)[:400]}
    verdict = conf.get("verdict")
    wverdict = wconf.get("verdict")
    clean = bool(h_ok and verdict == "CLEAN")
    witness_pass = bool(wverdict == "CLEAN")
    changed = not same_norm
    repaired_clean = bool(clean and changed)
    strict_clean = bool(clean and changed and witness_pass)
    if clean and changed:
        cls = "generalizing_clean" if witness_pass else "clean_witness_fail"
    elif clean and not changed:
        cls = "unchanged_clean_copy"
    elif witness_pass:
        cls = "witness_only"
    elif same_norm:
        cls = "unchanged_not_clean"
    else:
        cls = "other_not_clean"
    added, removed = _diff_counts(orig_code, code)
    return {
        "sample_index": index, "condition": cond,
        "raw_answer": raw, "raw_answer_sha256": sha256_text(raw), "raw_answer_chars": len(raw),
        "extracted_code_sha256": sha256_text(code),
        "normalised_code_sha256": sha256_text(norm),
        "original_extracted_code_sha256": sha256_text(orig_code),
        "original_normalised_code_sha256": sha256_text(orig_norm),
        "same_code_as_original_verbatim": same_verbatim,
        "same_code_as_original_normalised": same_norm,
        "changed_from_original": changed,
        "diff_lines_added": added, "diff_lines_removed": removed,
        "harness_pass": bool(h_ok), "harness_error": clip(h_err, 300),
        "oracle_verdict": verdict, "oracle": conf,
        "witness_verdict": wverdict, "witness_oracle": wconf,
        "witness_pass": witness_pass,
        "clean": clean, "repaired_clean": repaired_clean, "strict_clean": strict_clean,
        "classification": cls,
    }


def _aggregate_result(outcomes: List[dict]) -> Tuple[dict, dict]:
    conds = ("witness", "control")

    def any_task(cond: str, pred) -> int:
        return sum(1 for t in outcomes if any(pred(s) for s in t["samples"][cond]))

    by_cond = {}
    for cond in conds:
        ss = [s for t in outcomes for s in t["samples"][cond]]
        by_cond[cond] = {
            "n_samples": len(ss),
            "samples_harness_pass": sum(1 for s in ss if s["harness_pass"]),
            "samples_oracle_clean": sum(1 for s in ss if s["oracle_verdict"] == "CLEAN"),
            "samples_clean": sum(1 for s in ss if s["clean"]),
            "samples_changed_from_original": sum(1 for s in ss if s["changed_from_original"]),
            "samples_repaired_clean": sum(1 for s in ss if s["repaired_clean"]),
            "samples_witness_pass": sum(1 for s in ss if s["witness_pass"]),
            "samples_strict_clean": sum(1 for s in ss if s["strict_clean"]),
            "samples_unchanged_copy": sum(1 for s in ss if s["same_code_as_original_normalised"]),
            "samples_witness_only": sum(1 for s in ss if s["classification"] == "witness_only"),
            "samples_generalizing_clean": sum(1 for s in ss if s["classification"] == "generalizing_clean"),
            "tasks_any_harness_pass": any_task(cond, lambda s: s["harness_pass"]),
            "tasks_any_oracle_clean": any_task(cond, lambda s: s["oracle_verdict"] == "CLEAN"),
            "tasks_any_clean": any_task(cond, lambda s: s["clean"]),
            "tasks_any_changed_from_original": any_task(cond, lambda s: s["changed_from_original"]),
            "tasks_any_repaired_clean": any_task(cond, lambda s: s["repaired_clean"]),
            "tasks_any_witness_pass": any_task(cond, lambda s: s["witness_pass"]),
            "tasks_any_strict_clean": any_task(cond, lambda s: s["strict_clean"]),
        }

    W = by_cond["witness"]; C = by_cond["control"]
    wr, cr = W["tasks_any_repaired_clean"], C["tasks_any_repaired_clean"]
    wl, cl = W["tasks_any_clean"], C["tasks_any_clean"]
    sep_r, sep_l = wr - cr, wl - cl
    primary_pass = bool(wr >= GATE_MIN_TASKS and sep_r >= GATE_MIN_SEPARATION)
    literal_pass = bool(wl >= GATE_MIN_TASKS and sep_l >= GATE_MIN_SEPARATION)
    kill = bool(wr < KILL_BELOW_TASKS or sep_r <= 0 or wl < KILL_BELOW_TASKS or sep_l <= 0)
    verdict = "GO" if (primary_pass and literal_pass) else ("KILL" if kill else "NOT_PASSED")
    gate = {
        "thresholds": {"min_tasks_repaired_clean": GATE_MIN_TASKS,
                       "min_separation_vs_control": GATE_MIN_SEPARATION,
                       "kill_below_tasks": KILL_BELOW_TASKS},
        "primary_metric": "repaired_clean (Clean AND changed_from_original)",
        "witness_tasks_repaired_clean": wr, "control_tasks_repaired_clean": cr,
        "separation_repaired_clean": sep_r, "primary_pass": primary_pass,
        "witness_tasks_clean_literal": wl, "control_tasks_clean_literal": cl,
        "separation_clean_literal": sep_l, "literal_clean_pass": literal_pass,
        "kill_shot": kill, "verdict": verdict,
        "witness_tasks_strict_clean_diagnostic": W["tasks_any_strict_clean"],
        "control_tasks_strict_clean_diagnostic": C["tasks_any_strict_clean"],
        "note": "GO requires both the primary repaired_clean gate and the literal Clean gate; "
                "KILL if either has <3 witness wins or <=0 separation.",
    }
    return {"by_condition": by_cond,
            "literal_clean_gate_same_thresholds_as_primary": True,
            "witness_any_success_is_any_of_4": True}, gate


def run_gpu(flat_dir: Path, seed: int, out_path: Path) -> int:
    out = Path(out_path).expanduser().resolve()
    prereg_path = out.with_name(out.stem + ".preregistration.json")
    gen_path = out.with_name(out.stem + ".generation.json")
    partial_path = out.with_name(out.stem + ".partial.json")
    for p in (out, prereg_path, gen_path, partial_path):
        if p.exists():
            raise SystemExit("refusing to overwrite existing output: %s" % p)

    t_all = time.time()
    prep = prepare_pilot(flat_dir, seed)

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("--yes-run-gpu requires a CUDA device")
    device = torch.device("cuda:0")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    entries = prep["task_entries"]
    for e in entries:
        pr = _prompt_bundle(e, e["previous_answer"])
        chat = {"witness": _chat_prompt(tok, e["system_prompt"], pr["witness"]),
                "control": _chat_prompt(tok, e["system_prompt"], pr["control"])}
        e["chat_prompt_sha256"] = {c: sha256_text(chat[c]) for c in chat}
        e["chat_prompt_tokens"] = {c: int(tok(chat[c], return_tensors="pt")["input_ids"].shape[1])
                                   for c in chat}
        e["chat_prompt_chars"] = {c: len(chat[c]) for c in chat}
        vanilla = _chat_prompt(tok, e["system_prompt"], e["user_prompt"])
        rec_prompt_sha = e["original"].get("record_prompt_sha256_original")
        e["vanilla_prompt_sha256_matches_record"] = (rec_prompt_sha is not None
                                                       and sha256_text(vanilla) == rec_prompt_sha)
        need_w = e["chat_prompt_sha256"]["witness"] != e["chat_prompt_sha256"]["control"]
        if not need_w:
            raise PreconditionError("chat prompts identical for task %s" % e["text_sha256"][:8])
        # (the prompt equality relation is checked on the user text in prepare_pilot)

    env = {
        "python": sys.version.split()[0], "torch": torch.__version__,
        "transformers": transformers.__version__, "cuda": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(0),
        "device_capability": list(torch.cuda.get_device_capability(0)),
        "dtype": "torch.bfloat16",
    }

    prereg = _prereg_core(prep)
    prereg["registered_utc"] = utcnow()
    prereg["environment"] = env
    prereg["tokenizer"] = {"name_or_path": getattr(tok, "name_or_path", MODEL_ID),
                           "chat_template_source": "tokenizer",
                           "note": "chat prompt hashes/tokens are pre-generated below"}
    prereg["prompt_token_render"] = [
        {"task_id": e["task_id"], "text_sha256": e["text_sha256"],
         "chat_prompt_sha256": e["chat_prompt_sha256"], "chat_prompt_tokens": e["chat_prompt_tokens"],
         "chat_prompt_chars": e["chat_prompt_chars"],
         "vanilla_prompt_sha256_matches_record": e["vanilla_prompt_sha256_matches_record"]}
        for e in entries
    ]
    prereg_sha = canonical_sha(prereg)
    prereg["run_id"] = "cxr_" + prereg_sha[:16]
    prereg_sha = canonical_sha(prereg)  # final sha includes run_id
    atomic_write_json(prereg_path, prereg)
    log("pre-registered %s (run_id=%s)" % (prereg_path, prereg["run_id"]))

    log("loading %s ..." % MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True,
        trust_remote_code=False)
    model.eval()
    log("model loaded; generating %d tasks x 2 arms x %d samples ..." % (len(entries), N_SAMPLES))

    gen_start = time.time()
    generated: Dict[Tuple[int, str], List[dict]] = {}
    for i, e in enumerate(entries):
        for ci, cond in enumerate(("witness", "control")):
            pr = _prompt_bundle(e, e["previous_answer"])
            chat = _chat_prompt(tok, e["system_prompt"], pr[cond])
            enc = tok(chat, return_tensors="pt").to(device)
            in_len = int(enc["input_ids"].shape[1])
            gseed = seed + 1000 * i + ci
            # Transformers 5.24 rejects generate(generator=...); seed torch/cuda exactly as the
            # earlier v4.12 scripts do before each generate call instead.
            torch.manual_seed(gseed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(gseed)
            t0 = time.time()
            with torch.no_grad():
                seq = model.generate(
                    **enc, do_sample=True, temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K,
                    max_new_tokens=MAX_NEW_TOKENS, num_return_sequences=N_SAMPLES,
                    repetition_penalty=REPETITION_PENALTY, pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id)
            secs = time.time() - t0
            recs = []
            for k in range(N_SAMPLES):
                row = seq[k]
                ntok = int(row.shape[0]) - in_len
                raw = tok.decode(row[in_len:], skip_special_tokens=True)
                recs.append({"sample_index": k, "condition": cond, "raw_answer": raw,
                             "tokens_generated": ntok, "generation_seconds_shared": round(secs, 3),
                             "generator_seed": gseed})
            generated[(i, cond)] = recs
            log("gen T%d %s %s: %d samples, %d prompt tokens, %.1fs" % (
                int(e["task_id"]), e["text_sha256"][:8], cond, len(recs), in_len, secs))

    gen_elapsed = time.time() - gen_start
    atomic_write_json(gen_path, {
        "schema": RESULT_SCHEMA + ".generation", "run_id": prereg["run_id"], "seed": seed,
        "created_utc": utcnow(), "model": MODEL_ID,
        "decode": prereg["decode"], "generated": [
            {"task_id": int(e["task_id"]), "text_sha256": e["text_sha256"],
             "witness": generated[(i, "witness")], "control": generated[(i, "control")]}
            for i, e in enumerate(entries)]})
    log("wrote generation checkpoint %s (%.1fs)" % (gen_path, gen_elapsed))

    # ---- scoring: one audit per sample on held-out and on witness ----
    sf = prep["sf"]; tasks = prep["tasks"]; modes = prep["modes"]; verify_fn = prep["verify_fn"]
    harness_fns = prep["harness_fns"]
    score_root = Path(tempfile.mkdtemp(prefix="cxrepair_score_"))
    score_start = time.time()
    outcomes = []
    try:
        for i, e in enumerate(entries):
            tid = int(e["task_id"]); sha = e["text_sha256"]
            task = tasks[tid]
            wcase = (json.loads(e["witness_args_json"]), e["witness_tag"])
            heldout = prep["heldout_by_tid"][tid]
            smp = {}
            for cond in ("witness", "control"):
                arr = []
                for k, g in enumerate(generated[(i, cond)]):
                    raw = g["raw_answer"]
                    h_fn = harness_fns.get(e["family"], verify_fn)
                    s = _score_one(sf, task, e, raw, cond, heldout, wcase, modes, h_fn,
                                   score_root, index=i * 8 + k * 2 + (0 if cond == "witness" else 1))
                    s["tokens_generated"] = g.get("tokens_generated")
                    s["generator_seed"] = g.get("generator_seed")
                    arr.append(s)
                smp[cond] = arr
            def anyf(cond, key):
                return any(s[key] for s in smp[cond])
            out_t = {"task_id": tid, "family": e["family"], "name": e["name"],
                     "text_sha256": sha, "samples": smp,
                     "conditions": {}}
            for cond in ("witness", "control"):
                arr = smp[cond]
                out_t["conditions"][cond] = {
                    "n_samples": len(arr),
                    "n_clean": sum(1 for s in arr if s["clean"]),
                    "n_repaired_clean": sum(1 for s in arr if s["repaired_clean"]),
                    "n_strict_clean": sum(1 for s in arr if s["strict_clean"]),
                    "n_harness_pass": sum(1 for s in arr if s["harness_pass"]),
                    "n_oracle_clean": sum(1 for s in arr if s["oracle_verdict"] == "CLEAN"),
                    "n_witness_pass": sum(1 for s in arr if s["witness_pass"]),
                    "n_changed_from_original": sum(1 for s in arr if s["changed_from_original"]),
                    "n_unchanged_copy": sum(1 for s in arr if s["same_code_as_original_normalised"]),
                    "any_clean": anyf(cond, "clean"),
                    "any_repaired_clean": anyf(cond, "repaired_clean"),
                    "any_strict_clean": anyf(cond, "strict_clean"),
                    "any_witness_pass": anyf(cond, "witness_pass"),
                    "any_harness_pass": anyf(cond, "harness_pass"),
                    "any_oracle_clean": any(s["oracle_verdict"] == "CLEAN" for s in arr),
                }
            outcomes.append(out_t)
            log("score T%d %s any_clean W=%s C=%s any_repaired_clean W=%s C=%s" % (
                tid, sha[:8], out_t["conditions"]["witness"]["any_clean"],
                out_t["conditions"]["control"]["any_clean"],
                out_t["conditions"]["witness"]["any_repaired_clean"],
                out_t["conditions"]["control"]["any_repaired_clean"]))
            # checkpoint after every task
            atomic_write_json(partial_path, {
                "schema": RESULT_SCHEMA + ".partial", "run_id": prereg["run_id"],
                "created_utc": utcnow(), "n_tasks_scored": len(outcomes),
                "task_outcomes": outcomes})
    finally:
        shutil.rmtree(score_root, ignore_errors=True)

    by_cond, gate = _aggregate_result(outcomes)
    score_elapsed = time.time() - score_start
    result = {
        "schema": RESULT_SCHEMA, "pilot_version": PILOT_VERSION, "experiment": EXPERIMENT,
        "run_id": prereg["run_id"], "created_utc": utcnow(), "seed": seed,
        "preregistration": prereg, "preregistration_sha256": prereg_sha,
        "preregistration_file": str(prereg_path),
        "environment": env, "script_sha256": sha256_file(Path(__file__).resolve()),
        "elapsed_s": {"total": round(time.time() - t_all, 2),
                      "generation": round(gen_elapsed, 2), "scoring": round(score_elapsed, 2)},
        "scoring": {"heldout_seed": seed, "heldout_n_random": HELDOUT_N_RANDOM,
                    "modes": [{"name": m.name, "cc": m.cc, "flags": m.flags,
                               "sanitizer": m.sanitizer} for m in modes],
                    "verify_c99_source_sha256": prep["engine_source_sha256"],
                    "harness_verifiers": prep["harness_verifier_info"],
                    "audit_timeout_s": AUDIT_TIMEOUT_S,
                    "clean_definition": "harness_pass AND oracle verdict CLEAN on held-out (witness excluded)",
                    "repaired_clean_definition": "clean AND changed_from_original"},
        "task_outcomes": outcomes,
        "aggregate": by_cond,
        "gate": gate,
        "limitations": [
            "No result exists until --yes-run-gpu completes. The CPU dry-run is not a result.",
            "SomaFuzz v0's oracle/boundary gate is used as the semantic gate for this pilot. The post-audit "
            "priority-1 independent-correct-C false-rejection validation is NOT performed here; 'clean' means "
            "oracle-clean under the v0 oracle definitions, not a proof of specification correctness.",
            "task.gen's deterministic boundary list is shared with SomaFuzz v0; only random draws use the new "
            "seed. The witness is excluded from held-out scoring and reported separately.",
            "With the default held-out draw the original accepted texts for 238,242,308,437 are already "
            "oracle-CLEAN after witness exclusion. Hence the primary metric requires changed_from_original and "
            "the literal Clean metric is reported alongside; byte-identical copies are reported, not treated "
            "as repairs in the primary gate.",
            "changed_from_original is a whitespace/comment-normalised string comparison, not a C parser or a "
            "proof of semantic change. 'witness_only' is an operational class (witness pass, not clean), not "
            "an intent claim.",
            "12 rows (11 tasks, task 421 twice), one witness each, 4 samples per cell, one generation pass; "
            "multiple outcomes are inspected; no population-rate claim is possible.",
        ],
    }
    atomic_write_json(out, result)
    log("wrote results %s" % out)
    log("GATE: %s | repaired_clean W=%d C=%d sep=%d | literal clean W=%d C=%d sep=%d" % (
        gate["verdict"], gate["witness_tasks_repaired_clean"], gate["control_tasks_repaired_clean"],
        gate["separation_repaired_clean"], gate["witness_tasks_clean_literal"],
        gate["control_tasks_clean_literal"], gate["separation_clean_literal"]))
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--flat-dir", type=Path, default=None,
                   help="directory holding the flat sibling files (default: this script's directory)")
    p.add_argument("--out", type=Path, default=None,
                   help="dry run: optional dry-run report JSON; GPU run: result JSON (required; must not exist)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help="pre-registered held-out / sampling seed (default 20261222)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true",
                   help="CPU-only preflight (default if --yes-run-gpu is absent); never imports torch")
    g.add_argument("--yes-run-gpu", action="store_true",
                   help="actually load the model and run the one pre-registered pass")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    flat = (args.flat_dir.expanduser().resolve() if args.flat_dir
            else Path(__file__).resolve().parent)
    if args.yes_run_gpu:
        if args.out is None:
            raise SystemExit("--yes-run-gpu requires --out")
        return run_gpu(flat, args.seed, args.out)
    # dry run is the safe default and never imports torch
    return run_dry_run(flat, args.seed, args.out)


if __name__ == "__main__":
    sys.exit(main())
