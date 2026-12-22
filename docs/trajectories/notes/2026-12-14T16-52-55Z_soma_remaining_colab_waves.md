# 2026-12-14T16-52-55Z_soma_remaining_colab_waves

- **Timestamp:** `2026-12-14T16:52:55+00:00`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `colab-eval`
- **Verifier:** `PASS` via `python3 /tmp/soma-colab-receipts-verify.py && python3 /tmp/soma-wave22-checkpoint-verify.py && python3 -m py_compile soma-next/moonshot/experiment_wave22_multimodal_sidecar_crossarch_and_ncm_organs.py` (repaired=True)

## Task
Continue Gemini's queued Soma waves with paired controls, recover verified experiment output, and preserve both headless A100 assignments.

## Context
Follow-up to 2026-12-14T16-36-07Z_soma_gemini_colab_takeover. Wave 21 MB-060 isolated 14B check; Wave 22 original 40GB run with MB-100 isolated repair; Wave 23 MB-178 routing-only; GPT-6.3 Astra contributed the scoped MB-060, MB-068 and MB-178 probes.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Confirm the intended queued work against the live receipts.
**Action:**
```
shasum -a 256 on both pasted attachments; colab log -s soma-a100-lane2 -n 10
```
**Observation:**
```
Both pasted copies have the same SHA-256. Wave 20B and Wave 19 receipts existed. The pasted handoff queued split KV r006, then Wave 21 and Wave 22, and both halves of Wave 23.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Skip the impossible fixed accounting arm and evaluate the 14B recipe under the stated storage and quality targets.
**Action:**
```
python3 -u /content/soma-codex-wave21/experiment_mb060_r002_14b_validation.py
```
**Observation:**
```
MB-060 KILL. 8/12 BF16 vs 5/12 simulated quantization. Nominal estimate 5.41969 GiB and FP16-group-metadata estimate 5.81059 GiB vs 4.30 GiB. Both executed at 27.5113 GiB of BF16 parameters. Peak allocated 33.0646 GiB during reconstruction. MB-024 deferred because the existing fixed KV accounting yields only 14.70x of its required 28x.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Test whether the 16-byte routing result depends on external domain labels.
**Action:**
```
python3 -u /content/soma-codex-mb178/experiment_mb178_r002_routing_only.py --output /tmp/mb178_r002.json
```
**Observation:**
```
KILL at 46/48 gate. Raw task 37/48, masked 32/48, oracle domain specification 48/48. Lexical tag baseline alone 48/48 on the raw tasks. Scope is frozen BF16 routing, not four-domain generation.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Check whether selectively protecting MLP down projections helps the failed sidecar recipe.
**Action:**
```
python3 -u /content/soma-codex-mb068/experiment_mb068_r003_down.py
```
**Observation:**
```
KILL. Held-out PPL BF16 1.6881, Q4 1.7774, all-MLP sidecar 19972.99, protected down projections 26502.33. Projection-only estimate 3.05789 bpp, over 3.05.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Run Wave 22 headlessly on the existing 40 GB session and preserve process output across websocket loss.
**Action:**
```
colab exec -s soma-a100-lane2 --timeout 25; python3 -u experiment_wave22_multimodal_sidecar_crossarch_and_ncm_organs.py (detached to /tmp/soma-codex-wave22.log)
```
**Observation:**
```
After a transient websocket loss and reconnect, initial run exited 1 because isolated working directory lacked soma-game-v1-ecs-14b-r4.soma_cart.
```

### Turn 6
**Reasoning Summary (CoT-Proxy):** Restore the exact cartridge dependency and retain the completed stages if the last stage fails.
**Action:**
```
colab upload -s soma-a100-lane2 soma-next/moonshot/soma-game-v1-ecs-14b-r4.soma_cart /content/soma-codex-wave22/soma-game-v1-ecs-14b-r4.soma_cart; python3 -u experiment_wave22_multimodal_sidecar_crossarch_and_ncm_organs.py (detached to /tmp/soma-codex-wave22-retry.log)
```
**Observation:**
```
First nine stages logged verdicts. MB-100 aborted with AttributeError: 'tuple' object has no attribute 'view' because a forward hook returned a tuple of append return values and replaced the q_proj output. The hooked tensors were unused.
```

### Turn 7
**Reasoning Summary (CoT-Proxy):** Keep the validated work and re-run only the failed stage.
**Action:**
```
Remove unused projection hooks, extract run_cross_arch_transplant, write a checkpoint before calling it, and run python3 -u experiment_wave22_multimodal_sidecar_crossarch_and_ncm_organs.py --cross-arch-only in Colab.
```
**Observation:**
```
MB-100 completed on A100 and saved /tmp/wave22_mb100_results.json. Baseline and transplanted target both 0/12 on 101 vocabulary anchors. The best of three transfer strengths was scored on the same set. Recovered Wave 22 has ten entries with source provenance. MB-072 and MB-033 passed their gates, and MB-172 passed a timing-only gate without output verification.
```

### Turn 8
**Reasoning Summary (CoT-Proxy):** Confirm receipts and the checkpoint failure path, then check both assignments without stopping them.
**Action:**
```
python3 /tmp/soma-colab-receipts-verify.py && python3 /tmp/soma-wave22-checkpoint-verify.py && python3 -m py_compile soma-next/moonshot/experiment_wave22_multimodal_sidecar_crossarch_and_ncm_organs.py; colab sessions && colab usage
```
**Observation:**
```
Receipt coverage and metrics passed; simulated MB-100 failure preserved nine results and success upgraded to ten. Both A100s remained assigned. Balance 4507.78 compute units; active usage rate 22.69/hr.
```

## Verifier Notes
Completed runs and ten Wave 22 receipts checked after the final edit. The default whole patched Wave 22 was not rerun: stages 1–9 ran on GPU before the last-stage crash, MB-100 was rerun separately, and checkpoint failure/success behavior was tested locally.
