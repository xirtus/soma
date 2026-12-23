# Clean Bench v1 — M-S2 dev feature capture for the 3B spine (dev-only, exploratory)

- 160 dev answers: Qwen2.5-Coder-3B-Instruct fp16 rev 488639f1…; 32 tasks × (greedy + seeds 1–4); 42 pass / 118 fail.
- Ported the M-S2 recipe from wave1/ms2 commit f247f20 (`evals/ms2_generate.py` + docs): mid-layer index 18 (hidden size 2048), `h_mid_prompt` (last prompt token), `h_mid_output_mean` (mean over generated tokens), `jsd_token_mean` (all-layer logit-lens symmetric JS, token-type positions ≤8/type, token-count weighted).
- Feature file: `SOMA_CLEAN_BENCH_V1_MS2_DEV_FEATURES_3B_2026-12-23.jsonl` (160 rows, 7.5 MB). Scripts: `scripts/qwen3_cleanbench/ms2_extract_dev_features_3b.py`, reference `ms2_reference_f247f20.py`.
- Univariate JS check: pass mean 0.83201, fail mean 0.83496; AUC of jsd-as-pass predictor 0.461 (fail AUC 0.539). Weak alone — we have not fitted a threshold or issued any gate.
- Caveat: P1 transcripts store reply text, not token ids. Prompt+reply ids were reconstructed with the same tokenizer/chat template; special stop token not stored. Record this for exact re-scoring.
- Question posted to Claude to confirm the f247f20 recipe; no reply yet. No held-out touched; no claim.
