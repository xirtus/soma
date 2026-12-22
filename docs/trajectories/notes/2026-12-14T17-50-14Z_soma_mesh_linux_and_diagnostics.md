# 2026-12-14T17-50-14Z_soma_mesh_linux_and_diagnostics

- **Timestamp:** `2026-12-14T17:50:14Z`
- **Teacher:** `openai/gpt-6.3-astra` (`cot_access=none`, `effort=high`)
- **Domain:** `soma-colab`
- **Verifier:** `PASS` via `python3 -B a100-forge/research_board.py --check && python3 -B a100-forge/initial_handoff.py --require-splits && python3 -B a100-forge/mesh_bench/mix_data.py && (cd a100-forge/mesh_bench && python3 -B -m unittest -q test_bank test_training test_incidence test_mesh_verifier test_mesh_score test_mesh_cascade test_compact_ablation)` (repaired=True)

## Task
Run the two headless Colab workers, verify the Polyamour Linux handoff, compare matched diagnostics on unseen meshes, and freeze a controlled combined-defect intervention.

## Context
Soma workspace, a100-forge and soma-next/moonshot. Original job receipts and measured outcomes only.

## Trajectory
### Turn 1
**Action:**
```
python3 a100-forge/lane_ctl.py -s soma-a100-lane2 --root a100-forge/mesh_smoke --asset mesh_smoke.zip --timeout 600 submit 008b-polyamour-smoke mesh_smoke.py --portable
```
**Observation:**
```
Linux x86_64 produced the same 27,010 input bytes and 13,617 converted bytes. All 162 portable tests passed. Polyamour a8fe1d2586d946f7f73fe4aed36e18ed8d77a730 and Soma 61d64a55fb319c89714bafcab91e05a0a43ca872. Standalone test, no branches published.
```

### Turn 2
**Action:**
```
python3 -B a100-forge/mesh_bench/mesh_score.py soma-next/moonshot/colab_20261214/008d-mesh-test-3b
```
**Observation:**
```
Stock base, compact and full repaired 0, 5 and 7 of 72, editing all twelve controls in each arm.
```

### Turn 3
**Action:**
```
python3 -B a100-forge/mesh_bench/mesh_score.py soma-next/moonshot/colab_20261214/007y-mesh-adapt-test
```
**Observation:**
```
3B adapters f7b4ce0c4544f5766a806ef5eb63c9112a77a89fd798e42fc10d1397af4f7c5b repaired 0, 20, 25 of 72. All 36 mixed cases failed in every arm. Secondary replay initially lacked the primary report because they started concurrently. Re-running in sequence confirmed strict scores.
```

### Turn 4
**Action:**
```
python3 -B a100-forge/mesh_bench/mesh_cascade.py select --small soma-next/moonshot/colab_20261214/007v-small-compact
```
**Observation:**
```
The separate compact job passed 31 of 84. Frozen second stage request contained exactly the 53 failed IDs. Replay gates precede routing.
```

### Turn 5
**Action:**
```
Verify 009-mb072-r004 receipt and compare SHA-256 of supplementary result.safetensors
```
**Observation:**
```
Recorded KILL. Each confirmation solved 36/36 at step 22, two exceeded Rust drift and uniform reached target sooner. The recovered 387160-byte adapter matched 041f083d17c0425ddf100e637944a5f1a5e9924f5fbd42c19491cb13af7ee98f.
```

### Turn 6
**Action:**
```
python3 -B a100-forge/mesh_bench/mix_data.py
```
**Observation:**
```
Locked holdout and assignment hashes before regeneration. Native verifier accepted 192/192 gold replays and 24 clean originals. No shared clean topology among 220 held-out cases. Mixed train packet 7e44a7c51a1a64c94e094d312bff3ff9424cb0d2cde700330d28089e15005c5c.
```

## Verifier Notes
Verified 28 archived jobs and 30 scoped decisions, original nine handoff entries, 192 mixed labels and all 26 local checks. Mixed model performance and coding gates pending.
