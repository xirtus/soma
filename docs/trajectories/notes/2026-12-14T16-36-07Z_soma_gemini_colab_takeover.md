# 2026-12-14T16-36-07Z_soma_gemini_colab_takeover

- **Timestamp:** `2026-12-14T16:36:07+00:00`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `colab-eval`
- **Verifier:** `PASS` via `python3 /tmp/soma-colab-receipts-verify.py` (repaired=True)

## Task
Recover Gemini's headless Colab work, retain the A100 sessions, and continue Soma keep/kill/repair, wild bets, and system tuning using GPT-6.3 Astra when useful.

## Context
Soma workspace, soma-next/moonshot. google-colab-cli 0.8.2.dev8+gc8e05b653. Reused the 80GB and 40GB A100 assignments. GPT-6.3 Astra agents contributed TTCA, KV, and retrieval experiments. Recorded a concise engineering account and observed receipts.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Recover the prior remote state before allocating new capacity.
**Action:**
```
colab sessions; colab usage; colab status -s soma-ttca-a100-20261213-132834; colab status -s soma-a100-lane2
```
**Observation:**
```
Existing 80 GB and 40 GB A100s responded. Initial balance 4519.13 compute units, usage rate 22.69/hr across two assignments.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Use remote source, artifacts, and prior receipts to reproduce the last decision.
**Action:**
```
colab exec -s soma-ttca-a100-20261213-132834 --timeout 45 (nvidia-smi; cat /tmp/mb159_sdf_aot_qr_results.json /tmp/mb159_fn_1.rs /tmp/mb159_fn_3.rs /tmp/mb159_fn_4.rs); colab download -s soma-ttca-a100-20261213-132834 /tmp/mb159_sdf_aot_qr_results.json soma-next/moonshot/mb159_r007_results.json
```
**Observation:**
```
G262/r007 recovered: 6/6 SDF inputs, 3/6 native answers, +0.029% PPL drift; BOX implementations lost signed or Euclidean distance semantics.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Factor the AOT formula hint and saved cartridge into separate arms and check against gold SDF samples.
**Action:**
```
python3 -u /content/experiment_mb159_r008_box_repair.py --aot-cart /tmp/r4-aot-sdf-to-rust.soma_cart --sdf-cart /tmp/qr-wallet-soma-sdf.soma_cart --output-dir /tmp/mb159-r008
```
**Observation:**
```
A100 experiment exited 0. Strict cartridge plain and guided both 3/6; stock 0/6 in both arms. Local rustc --crate-type cdylib -O replay of archived sources with r007-style fence extraction improved the guided arm to 4/6. KILL at a five-function minimum.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Compare retrieval metrics under the same top-1 rule and count the retrieval index in the memory budget.
**Action:**
```
python3 -u /content/experiment_mb177_r002_matched_retrieval.py --output /tmp/mb177_r002.json
```
**Observation:**
```
Cosine and L1 each 48/48. Pooled softmax 0/48 with the deliberately mislabeled near-copy decoys. Persistent bytes 134463488 exceeded 20000000. KILL.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Test actual packed INT4 storage for parity, then fuse decode and scoring to reduce launch overhead.
**Action:**
```
python3 -u /content/experiment_mb177_r003_packed_cosine.py --output /tmp/mb177_r003.json; python3 -u /content/experiment_mb177_r004_fused_cosine.py --output /tmp/mb177_r004.json
```
**Observation:**
```
r003 KEEP_COMPRESSION at 17090560 B and 48/48. r004 KEEP_SPEED_REPAIR at 48/48 and 38.424 to 0.801 ms in the same 48-query CUDA batch, or 47.98x. The fixture is 96 bindings plus synthetic decoys. Encoder time and offline packing memory are outside the measured batch speedup.
```

### Turn 6
**Reasoning Summary (CoT-Proxy):** Replace incorrect TTCA answer keys and use identical prompts, token budgets, and scoring across arms.
**Action:**
```
python3 -u /content/experiment_mb157_r002_fair_ttca.py --out /tmp/mb157_r002_results.json
```
**Observation:**
```
Initial prefill raised RuntimeError: Expected cached prefill. Colab Transformers decoder_layer passed cache=cache and DynamicLayer.crop(0) changed nothing. Added cache keyword alias and used crop(-n), then checked the restored sequence length.
```

### Turn 7
**Reasoning Summary (CoT-Proxy):** Check the repaired replay and supply an answer-only test after token limits depressed both original protocol arms.
**Action:**
```
python3 -u /content/experiment_mb157_r002_fair_ttca.py --out /tmp/mb157_r002_results.json; python3 -u /content/experiment_mb157_r002_fair_ttca.py --answer-only --out /tmp/mb157_r003_results.json
```
**Observation:**
```
Both commands exited 0. Original paired pilot 0/36 vs 0/36, with 24/33 capped stock/replay. Answer-only 3/36 stock vs 1/36 replay with 72/72 format-valid replies and zero truncation. Both KILL.
```

### Turn 8
**Reasoning Summary (CoT-Proxy):** Include the full replay path in modeled final-response cost and hold the entropy policy to separate calibration and evaluation samples.
**Action:**
```
python3 -u /content/experiment_mb057_r002_final_latency.py
```
**Observation:**
```
KILL. 8/12 progressive vs 11/12 4-bit, with 8 refinements. Preview TTFT 45.95% lower, paired correct final response 51.27% slower. Only GPU compute was measured. WAN is a 50 Mbps bandwidth-only model; refinement pays independent full 4-bit payload and decode.
```

### Turn 9
**Reasoning Summary (CoT-Proxy):** Reproduce the pending split SVD experiment from the pasted Gemini handoff using the same lookup fixture and a full-prefill control.
**Action:**
```
python3 -u /content/experiment_mb058_r006_split_kv.py --out /tmp/mb058_r006_results.json
```
**Observation:**
```
KILL. 3349-token fixture. Full 12/12; joint rank-30 1/12; split K14/V18 0/12 at 54.74 ms and 4487040 B. Both K and V reconstruction errors rose in the split arm.
```

### Turn 10
**Reasoning Summary (CoT-Proxy):** Cross-check receipts, experiment ledger, source archive, and recovered cartridge hashes.
**Action:**
```
python3 /tmp/soma-colab-receipts-verify.py
```
**Observation:**
```
PASS MB-177 controls, compression and paired Triton speedup; PASS MB-159 artifact hashes, archived source, and BOX result; PASS split KV, final-response KV latency, and paired TTCA receipts.
```

## Verifier Notes
Exit 0 after verifying the downloaded completed-run receipts and final ledger entries. Completed KILL results are negative benchmark outcomes, not validator failures.
