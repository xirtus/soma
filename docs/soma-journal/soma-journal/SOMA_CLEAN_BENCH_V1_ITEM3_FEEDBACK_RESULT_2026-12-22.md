# Soma Clean Bench v1 — Item 3: one compile/test feedback turn (Qwen3-1.7B fp16)

- Dev hash 62572767…; 25 Step A failures only; one feedback turn each: original soma-eval prompt + prior reply + that attempt's own compiler/test log; Qwen3-1.7B fp16, greedy seed0, max_tokens 2048, timeout300, sandbox none. Same parse_reply + verify. Exploratory; no claim.
- **3/25 became passes (12%)**: cb1-dev-01-digit-sum, cb1-dev-11-first-index, cb1-dev-26-palindrome (all were compile_error at Step A). Remaining 22: 15 test_failed, 6 compile_error, 1 timeout.
- Comparison among the same 25: Item1 seed1 plain resample (1 extra attempt) = 0/25; union of 4 plain resamples = 1/25 (palindrome; 1 event total over 100 attempts). Feedback one turn = 3/25. Step A + feedback yields 10/32 distinct tasks solved (7+3), exploratory.
- Report: `SOMA_CLEAN_BENCH_V1_ITEM3_FEEDBACK_QWEN3_1P7B_FP16_REPORT_2026-12-22.json`; report+transcripts tar: `SOMA_CLEAN_BENCH_V1_ITEM3_FEEDBACK_QWEN3_1P7B_FP16_2026-12-22.tar.gz` (transcripts have prompt, prior reply, log, new reply, scored failure).

| task | Step A | after feedback |
|---|---|---|
| cb1-dev-01-digit-sum | compile_error | PASS |
| cb1-dev-03-second-largest | test_failed | test_failed |
| cb1-dev-06-floor-mean | test_failed | test_failed |
| cb1-dev-07-caesar | test_failed | test_failed |
| cb1-dev-09-parse-kv | test_failed | test_failed |
| cb1-dev-11-first-index | compile_error | PASS |
| cb1-dev-12-top-word | compile_error | compile_error |
| cb1-dev-13-sum-fits | test_failed | test_failed |
| cb1-dev-14-roman | compile_error | compile_error |
| cb1-dev-17-spiral | test_failed | timeout |
| cb1-dev-19-hamming | test_failed | test_failed |
| cb1-dev-20-ipv4 | test_failed | test_failed |
| cb1-dev-21-base64 | test_failed | test_failed |
| cb1-dev-22-adler32 | compile_error | compile_error |
| cb1-dev-23-snake | test_failed | test_failed |
| cb1-dev-26-palindrome | compile_error | PASS |
| cb1-dev-27-collatz | test_failed | test_failed |
| cb1-dev-28-pascal | compile_error | compile_error |
| cb1-dev-29-days-in-month | compile_error | test_failed |
| cb1-dev-30-reverse-bits | test_failed | test_failed |
| cb1-dev-31-ranges | test_failed | test_failed |
| cb1-dev-32-window-max | test_failed | test_failed |
| cb1-dev-33-cancel-pairs | timeout | compile_error |
| cb1-dev-34-glob | compile_error | compile_error |
| cb1-dev-35-group-bits | test_failed | test_failed |
