# 2026-12-13T22-41-00Z_voxflow2_conformer_shallow_flow

- **Timestamp:** `2026-12-13T22:41:00Z`
- **Teacher:** `google/antigravity` (`cot_access=summary`, `effort=medium`)
- **Domain:** `audio-ml-conformer-shallow-flow`
- **Verifier:** `PASS` via `fp16_roundtrip_and_e2e_vocos_validation` (repaired=False)

## Task
Build and train Gate 2 VOXFLOW2 (22-singer 6-layer RoPE Conformer + Deterministic Prosody/Base-Mel + 4-block Shallow-Diffusion Residual Refiner + --add-singer CLI) on M5 MPS, export 12.50 MB FP16 vox_flow2.bin, verify pure-NumPy FP16 roundtrip parity, dump 96-frame Rust parity fixture, and evaluate 4 held-out clips end-to-end through vox_vocos_48k.bin.

## Context
vox/neural/nsf_flow on Apple Silicon M5 MPS (PyTorch 2.15.0, bf16 autocast); 672 cached .npz files (283.77 min: 464 SynthV 2 + 48 NUS-48E + 160 GTSinger; 636 train / 36 held-out val).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Audited locked VOXFLOW2 binary contract (64B <8s14I header, 12,501,424 bytes FP16 weights + FP32 stats/biases/LN), cached .npz prosody targets (uv in {-1,+1} -> {0,1} for BCEWithLogits), and validation lengths (NUS-48E up to 40,110 frames). Designed overlapping chunked inference (chunk=512, overlap=128) for long utterances and 25% eroded pure-silence clean_studio=1.0 augmentation on real-human clips so clean_studio disentangles from singer_id.
**Action:**
```
Write train_flow2_conformer.py and run --self-test on M5 MPS
```
**Observation:**
```
Exported 12,501,424B FP16 binary; pure-NumPy roundtrip passed (dur_max=0.00, pros_max=1.49e-7, mel_max=9.54e-7). Throughput B=12, T=384, bf16=True: 5.71 step/s; full 36-file val took 12.4s.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Ran Stage-1 (7,066 steps, 23.0 min, sigma_ref_train=0.25). Base Conformer slashed SynthV Mel-L1 from 0.875 -> 0.502 and F0 from 37.6c -> 26.0c, and clean_studio=1.0 dropped human sil mel from -7.8 to -11.3. Diagnosed why Ref(0.20) inflated Mel-L1 (0.684) and frame delta dt (0.264 vs GT 0.171): sigma=0.25 * mean(mel_std=2.343) = 0.59 log-mel white noise exceeded the residual std.
**Action:**
```
Run 3,000-step Stage-2 polish (11.6 min) from step 7,066 with sigma_ref_train=0.12, 25% zero-r0 mixture, endpoint L1 + temporal-delta refiner losses, and ref_lr_mult=2.0
```
**Observation:**
```
Selected EMA @ step 8,066 (score 0.9202 -> 0.8593): SynthV Base=0.4996 (HF=0.4207), Ref(0.0)=0.5099, Ref(0.08)=0.6058, F0=26.1c, UV=97.58%; Human Base=0.8398, Ref(0.0)=0.8649, Ref(0.08)=0.9293 (vs V1 1.111), F0=51.6c (vs V1 65.1c), UV=96.10%. E2E VOXVOC01 renders: natalie_2 F0=18.9c fl=-94.2dB hf/rms=0.129 (ref 0.147), hayden_2 F0=22.7c fl=-94.5dB hf/rms=0.146 (ref 0.173), gtsinger_tenor Base=0.587/Ref=0.712 F0=30.0c UV=96.82%.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Verified final vox_flow2.bin FP16 roundtrip parity, 96-frame Rust parity fixture in /tmp/flow2_sanity/, and smoke-tested --add-singer CLI mode expanding 22 -> 23 singers cleanly.
**Action:**
```
Run FP16 roundtrip verify + --add-singer smoke test (22 -> 23 singers, 15 steps)
```
**Observation:**
```
Production vox_flow2.bin (12,501,424 B): dur=6.26e-7, pros=3.34e-6, mel=3.58e-6. --add-singer expanded to 12,501,488 B (n_singers=23, +64 B exact), roundtrip max_mel_diff=3.34e-6.
```

## Verifier Notes
FP16 pure-NumPy roundtrip max_abs_diff=3.58e-6 (<1e-3 gate); --add-singer 22->23 expansion max_abs_diff=3.34e-6; all 4 held-out E2E VOXVOC01 renders beat V1 VOXFLOW1 with zero excess HF hiss and -94.2/-94.5 dB studio silence floor.
