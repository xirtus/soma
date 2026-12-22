# HumanEvalFix-Rust seed0 raw-completion baseline — calibration FAIL (0/164 compile_error)

Pre-registered post-chat wrapper variant: exact frozen prompt tokenized raw (no chat
template), Qwen2.5-Coder-7B-Instruct 4-bit, seed 0, T=.2/top_p=.95, max_new_tokens 512.
Generation 5279.2 s; 164 rows. Frozen scorer (direct assembly): **0 passed, 164 compile_error**.

Evidence: 100/164 hit the 512-token cap; Rust/0 continuation starts by restating the buggy
function (`// bug: missing return statement`) and then repeats the prompt, not a patch.
Chat-template variant also 0/164 (all prose + fences, 83 capped, 131 closed code blocks;
33 no closed block). So the prompt-wrapper/extraction protocol is not producing a valid
baseline measurement. **Do not report 0/164 as a base-model capability number.**
Next: reproduce the official HumanEvalPack post-processing/extraction contract (or a
pre-registered explicit prompt + code-block extraction) before any baseline/soma contrast.
No claim. Files: raw predictions and `HUMANEVALFIX_RUST_BASELINE_SEED0_RAW_SCORE_2026-12-22.json`.

**CORRECTION (00:30Z):** re-scoring the same raw predictions with the official upstream
`remove_last_block` assembly gives **40/164 passed (24.4%)**. The 0/164 above came from
the local `--assembly direct` diagnostic (no official post-processing) and is NOT the
official metric. See `HUMANEVALFIX_RUST_BASELINE_SEED0_RAW_UPSTREAM_RESULT_2026-12-22.md`.
