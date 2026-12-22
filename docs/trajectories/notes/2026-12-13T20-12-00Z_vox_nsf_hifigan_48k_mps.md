# 2026-12-13T20-12-00Z_vox_nsf_hifigan_48k_mps

- **Timestamp:** `2026-12-13T20:12:00Z`
- **Teacher:** `google/gemini-antigravity` (`cot_access=summary`, `effort=high`)
- **Domain:** `pytorch-audio-vocoder-mps`
- **Verifier:** `PASS` via `VOXNSF01 binary round-trip + held-out copy-synthesis verification + Agent 2/3 contract check` (repaired=True)

## Task
Build train_nsf_hifigan.py and train a compact 48 kHz 8-singer NSF-HiFiGAN (VOXNSF01) neural singing vocoder on Apple Silicon M5 MPS with shared HTK Slaney Mel contract, MPD + MR-STFT + Mel-L1 + FM loss, FP16/FP32 binary export, and held-out copy-synthesis verification.

## Context
Repo: vox/neural/nsf_flow; Python 3.14 + PyTorch 2.12.0 MPS on Apple Silicon M5; strict studio-dry 48 kHz corpus excluding benchmarks/novel/probe.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Lock shared 48 kHz 80-bin HTK Slaney Mel contract in mel.py and models/mel_config.json with reflect pad (1024-240)//2=392 and center=False so L=T*240 produces exact T frames; verify exact numerical match with librosa and cross-check Agent 2 import.
**Action:**
```
write_file(mel.py) && python mel.py
```
**Observation:**
```
max abs diff vs librosa = 1.12e-9; wrote models/mel_config.json (sha256 6c313e34793badd8); confirmed train_flow_acoustic.py imports mel.py directly.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Resolve odd-stride ConvTranspose1d (k=10,s=5 and k=6,s=3) and noise_conv (k=6,s=3) length alignment via padding=(k-s+1)//2 and output_padding=(k-s)%2 so every stage preserves exact 240*T length; implement cached FFT-YIN F0 extractor (W_YIN=1536, first-valley CMNDF, 3-frame median filter) and RMS>-45dBFS / zero-run<0.05 crop filter.
**Action:**
```
write_file(train_nsf_hifigan.py) && python train_nsf_hifigan.py --benchmark-only --warmup-steps 50 --batch-size 16
```
**Observation:**
```
Cached F0 for corpus in 133s (0.23%-0.46% octave jump rate); initial 100-step benchmark ran at 1.69 steps/s (59.3s).
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Profile MPS latency per module: found parametrizations.weight_norm doubled step time (+535ms/step), BF16 autocast was 4.5x slower on MPS Conv1d (2017ms vs 450ms), and Conv2d((5,1)) MPD could be replaced by mathematically identical 1D-batched Conv1d over [B*p, C, T//p] with fused cat([real, fake]) D-pass and cached detached real feature maps.
**Action:**
```
edit_file(train_nsf_hifigan.py) to use plain convs (use_wn=False) + fused 1D-batched MPD (channels 16->128)
```
**Observation:**
```
MPS throughput jumped 3.8x-4.7x from 0.93 to 3.5-4.4 GAN steps/s (7.5-8.3 warmup steps/s) at bs=16.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Diagnosed initial warmup plateau (mel=1.00 at step 500) via 1-batch overfit and deterministic CPU-vs-MPS gradcheck: gradients matched CPU to cos>=0.999 (0 bad layers), but std=0.01 init attenuated 5 chained convs by ~1e-5, Slaney log-mel mean (-6.2) pushed conv_pre negative, and grad_clip=5.0 clipped 98% of 45*Mel-L1 gradients (norm ~150-360). Applied Kaiming init + zero-mean conv_pre.bias + grad_clip=50.0.
**Action:**
```
edit_file(train_nsf_hifigan.py) && run 3-stage training totaling 5,243 steps (500 warmup + 4,743 MPD-GAN with MR-STFT weight 2->6->10)
```
**Observation:**
```
EMA held-out copy-synthesis dropped steadily to mean_mel_l1=0.4235, mean_mr_stft=1.2026 (train mel=0.3796); exported vox_nsf.bin (1,023,978 bytes, 510,139 params); round-trip f16 vs f32 max_diff=0.000203, mae=0.000018.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Verify VOXNSF01 binary header, Agent 3 Rust loader byte-for-byte parity (crates/vox-neural/src/nsf.rs), and all 3 held-out 48 kHz copy-synthesis WAVs in /tmp/nsf_sanity/.
**Action:**
```
Verify binary struct header, mel_config.json, Rust nsf.rs padding/order, and sanity WAV RMS/peaks
```
**Observation:**
```
VOXNSF01 80-byte header and 1,023,978-byte payload verified; Rust nsf.rs matches exact padding/order; natalie_2, hayden_2, solaria 8s copy-synthesis WAVs finite, non-clipping, within 1.4-2.2 dB of reference RMS.
```

## Verifier Notes
5,243 steps on M5 MPS (~24m total across 3 stages); vox_nsf.bin=1,023,978 bytes; round-trip f16/f32 mae=1.8e-5; held-out mean_mel_l1=0.4235, mean_mr_stft=1.2026.
