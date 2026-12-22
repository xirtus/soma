# 2026-12-13T21-50-00Z_vox_vocos_48k_gate1_mpd_mrd

- **Timestamp:** `2026-12-13T21:50:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-audio-neural-dsp`
- **Verifier:** `PASS` via `cargo test --manifest-path /Users/xmacbookm5/Projects/vox/crates/vox-neural/Cargo.toml --release && vox-neural vocode-vocos parity check && build_vocos_gate1_ab.py` (repaired=False)

## Task
Diagnose tinny hiss and metallic reverb in vox-neural V1, then design, train, implement in pure zero-dependency Rust, and verify Gate 1: a 48 kHz Harmonic-Plus-Noise Vocos (VOXVOC01) vocoder with MPD + MRD.

## Context
Repo: xirtus/vox, crates/vox-neural (0 external crates, 0 raw samples, 0 Python at inference) + neural/nsf_flow/train_vocos_48k.py on M5 MPS. Strictly isolated from Codex src/ and airflow-connected/.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Measure HF/RMS, ZCR, quiet-frame floor p10, and 6-band spectral tilt across ref, copy-synthesis, and end-to-end VOXFLOW1 clips to isolate vocoder artifacts vs acoustic flow artifacts.
**Action:**
```
python3 spectral_diag(ref, copysyn, ba_natalie_2_new, avela-fresh-middle)
```
**Observation:**
```
VOXFLOW1 had +16.2 dB excess 6-12 kHz hiss and +33 dB raised floor (-52.6 vs -85.9 dB); 1.02 MB NSF-HiFiGAN had 8-ch final bottleneck and no MRD, yielding MR-STFT=1.208 and Mel-L1=0.449.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Design Gate 1 (VOXVOC01): 48 kHz Harmonic-Plus-Noise Vocos (10x ConvNeXt dim=384, hidden=1152, exact complex harmonic + noise phase carriers, per-bin alpha mixing, exact Hann OLA iSTFT) trained with BOTH MPD and MRD + 5-scale MR-STFT (up to 4096 FFT). Lock exact binary/math contract across parallel PyTorch trainer and zero-dep Rust runtime workers.
**Action:**
```
invoke_subagent(train_vocos_48k.py) || invoke_subagent(crates/vox-neural/src/vocos.rs)
```
**Observation:**
```
Rust VOXVOC01 runtime (radix-2 1024-pt FFT/IFFT, ConvNeXt, CarrierGen, HNM-iSTFT) passed 6/6 release tests with 0 warnings. PyTorch trainer completed 12,000 steps (2k warmup + 10k MPD+MRD GAN) in 40.16 min on M5 MPS, dropping overall held-out Mel-L1 0.449->0.163 (-63.6%), HF-Mel 0.355->0.131 (-63.0%), and MR-STFT 1.208->0.749 (-38.0%).
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Verify exact PyTorch FP16 vs Pure-Rust VOXVOC01 waveform parity on the 64-frame deterministic fixture and build the 3-way Gate 1 A/B listening room.
**Action:**
```
vox-neural vocode-vocos vox_vocos_48k.bin parity_test_mel.bin parity_test_f0.bin 64 parity_test_rust.wav --noise-f32 parity_test_noise.bin && python3 build_vocos_gate1_ab.py && curl -sI http://127.0.0.1:8765/vox_vocos_gate1_ab.html
```
**Observation:**
```
Pure-Rust parity MAE=0.000096 (-80.4 dB), RTF=0.368x single-thread CPU. All 6 held-out clips matched ref hf/rms to 3 decimal places and -92..-95 dB SynthV floor. Gate 1 3-way A/B room live at HTTP 200 OK.
```

## Verifier Notes
Beat every Gate 1 target (Mel-L1 0.163 < 0.25, MR-STFT 0.749 < 0.85) with -80.4 dB PyTorch-to-Rust waveform parity on first run.
