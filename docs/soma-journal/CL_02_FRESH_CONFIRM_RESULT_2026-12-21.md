# CL-02 fresh-panel fixed-dose confirmation — result (2026-12-21 ~04:45Z, T4)

**Verdict: DEV_GATE_FAIL__CYCLE_CLAIM_CLOSED; sealed split not run.**

Fresh 40 tasks: dev + sealed, each 10 queue_stack_c99 + 10 vec_c99, new symbols/prompts/
harnesses (115 prompt-oracle cases), α=.65 only, current hardened verify_c99_fenced for both
skills (changed from old W300 snapshot/run_vec_c_test; documented sensitivity). v4.7 cascade
pinned 99efe3bc. 40/40 references pass, 40/40 stubs fail; preflight 25 checks pass. SomaFuzz
coverage for these fresh tasks: none (oracle_clean null; harness-clean only). T4 59.8s, tiny GPU.

| direction | baseline | candidate | delta | gate |
|---|---:|---:|---:|---|
| queue_stack→vec | 9/10 | 10/10 | **+1** gains [4], losses [] | passes |
| vec→queue_stack | 4/10 | 2/10 | **−2** gains [], losses [0,4] | fails |

Baselines: queue_stack 4/10, vec 9/10. **split_gate_passed=False; verdict
DEV_GATE_FAIL__CYCLE_CLAIM_CLOSED; cycle_claimed=False.** Both directions positive with zero
losses required; v→q has 2 losses. Per pre-registration the sealed split was NOT run.
This closes the queue_stack↔vec cycle claim from the reused-panel dose sweep.
Receipt `soma-next/moonshot/cl_02_fresh_dev_results.json` (18,220 B); stdout in
`.soma-colab-runtime/wave338-recovery/cl_02_fresh_dev_stdout.txt`; design
`CL_02_FRESH_CONFIRM_DESIGN_2026-12-21.md`.
