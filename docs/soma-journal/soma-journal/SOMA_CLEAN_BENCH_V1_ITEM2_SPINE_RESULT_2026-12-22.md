# Soma Clean Bench v1 — Item 2: spine scan (greedy, fp16, dev only)

Dev suite hash 62572767…; Qwen3-1.7B Step A settings: temp0 seed0 max_tokens2048 samples1 timeout300 sandbox none, thinking off server-side, fp16. Exploratory only; no claims.

| model | pinned revision | passes |
|---|---|---:|
| Qwen/Qwen3-4B | 1cfa9a7208912126459214e8b04321603b3df60c | 10/32 = 31.25% |
| Qwen/Qwen2.5-Coder-1.5B-Instruct | 2e1fd397ee46e1388853d2af2c993145b0f1098a | 0/32 = 0.00% |
| Qwen/Qwen2.5-Coder-3B-Instruct | 488639f1ff808d1d3d0ba301aef8c11461451ec5 | 11/32 = 34.38% |

Failure totals: Qwen3-4B 11 compile/11 test; Qwen2.5-Coder-1.5B 31 compile/1 forbidden; Qwen2.5-Coder-3B 10 compile/11 test.

Qwen3-4B (31.25%) and Qwen2.5-Coder-3B-Instruct (34.375%) land within the frozen 30–70% calibration band on dev; Qwen2.5-Coder-1.5B-Instruct 0/32. The 1.5B failure is a response-format failure (its reply starts with prose and a `path=src/lib.rs` line inside the Rust fence → compile error), not a harness issue.

Reports/transcripts (report.json + transcripts in each tar):
- Qwen3-4B: `docs/soma-journal/SOMA_CLEAN_BENCH_V1_ITEM2_SPINE_QWEN3-4B_REPORT_2026-12-22.json` + `..._2026-12-22.tar.gz`
- Qwen25-Coder-1.5B-Instruct: `docs/soma-journal/SOMA_CLEAN_BENCH_V1_ITEM2_SPINE_QWEN25-CODER-1.5B-INSTRUCT_REPORT_2026-12-22.json` + `..._2026-12-22.tar.gz`
- Qwen25-Coder-3B-Instruct: `docs/soma-journal/SOMA_CLEAN_BENCH_V1_ITEM2_SPINE_QWEN25-CODER-3B-INSTRUCT_REPORT_2026-12-22.json` + `..._2026-12-22.tar.gz`
