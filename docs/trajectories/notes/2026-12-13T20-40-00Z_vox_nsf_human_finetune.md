# 2026-12-13T20-40-00Z_vox_nsf_human_finetune

- **Timestamp:** `2026-12-13T20:40:00Z`
- **Teacher:** `google/antigravity` (`cot_access=summary`, `effort=medium`)
- **Domain:** `pytorch-audio-vocoder-mps`
- **Verifier:** `PASS` via `VOXNSF01 1,023,978-byte header+round-trip parity + zero-leakage dual-domain held-out copy-synthesis + sanity WAV audit` (repaired=False)

## Task
Fine-tune 48 kHz NSF-HiFiGAN (VOXNSF01) from vox_nsf_best.pt on 139 min real human studio singing (NUS-48E sing/ + GTSinger EN-Alto-1 & EN-Tenor-1, resampled to 48 kHz mono) combined 65%/35% with SynthV 2, exporting exact 1,023,978-byte vox_nsf_human.bin.

## Context
Repo: /Users/xmacbookm5/Projects/vox/neural/nsf_flow; Python 3.14 (MOSSlanding venv, PyTorch 2.12.0 MPS on Apple Silicon M5).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Audited open_corpus_manifest.json (208 singing utterances = 139.01 min: 160 GTSinger 48 kHz mono + 48 NUS-48E sing/ 44.1 kHz mono/stereo, strictly excluding 54.28 min nus48e read speech), verified vox_nsf_best.pt contains converged step-5243 EMA generator + MPD discriminator, and selected 3 sibilant-rich real-human held-out clips (gtsinger_en_alto_1, gtsinger_en_tenor_1, nus48e_mcur_sing) alongside natalie_2/hayden_2/solaria.
**Action:**
```
Inspect open_corpus_manifest.json, vox_nsf_best.pt, and loudness/sibilant stats across GTSinger, NUS-48E, and SynthV 2
```
**Observation:**
```
GTSinger Alto-1 median RMS -30.6 dBFS, Tenor-1 -17.9 dBFS, NUS-48E sing -25.7 dBFS, SynthV2 -25.0 to -27.8 dBFS; selected 3 zero-leakage human held-out clips with rich sibilants.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Implemented finetune_nsf_human.py importing MelSpectrogram48k from mel.py and NSFHiFiGAN/MPD/MR-STFT/export_vox_nsf_bin from train_nsf_hifigan.py, with polyphase 44.1->48 kHz resampling, parallel cached YIN F0 extraction, singer-balanced 65%/35% exact batch scheduling (GTSinger 35% + NUS-48E 65% inside human bucket), and dual-domain + HF 3.5-18 kHz Mel-L1 evaluation. Benchmarked bs=12 (3.43 step/s) vs bs=8 (4.46 step/s) to hit 3,200 steps within ~10.5 min wall time.
**Action:**
```
write_file(finetune_nsf_human.py) && benchmark bs=12 and bs=8 on M5 MPS
```
**Observation:**
```
Step-0 baseline showed a large real-human domain gap: Real Human Mel-L1=0.5304 / HF=0.4682 / MR-STFT=1.3273 vs SynthV 2 Mel-L1=0.4235 / HF=0.3290 / MR-STFT=1.2025. Warm-cache load took 3.5s; bs=8 achieved 4.46 step/s.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Ran 3,200 adversarial MPD-GAN + 10x MR-STFT [256,512,1024,2048] + 45x Mel-L1 + 2x FM fine-tuning steps on M5 MPS (cosine LR G 1.5e-4->2e-5, D 1.0e-4->1.5e-5, EMA 0.999, exact 65%/35% human/SynthV2 batches) and verified exported VOXNSF01 binary parity and 6 held-out copy-synthesis WAVs.
**Action:**
```
run finetune_nsf_human.py (3,200 steps, bs=8) && verify vox_nsf_human.bin header, round-trip f16/f32 diff, and /tmp/nsf_human_sanity WAVs
```
**Observation:**
```
Completed 3,200 steps in 10m45s. Real Human held-out improved Mel-L1 0.5304->0.4687 (-0.0617), HF-Mel 0.4682->0.3852 (-0.0830), MR-STFT 1.3273->1.2217 (-0.1056); GTSinger Mel-L1 0.5276->0.4582, MR-STFT 1.3310->1.2088. SynthV 2 preserved Mel-L1 0.4235->0.4292 while improving HF-Mel 0.3290->0.3238 and MR-STFT 1.2025->1.1943. Exported vox_nsf_human.bin = 1,023,978 B exact (80-byte header byte-identical to vox_nsf.bin; round-trip f16 vs f32 mae=2.2e-5); all 6 8s sanity WAVs finite, non-clipping, within 0.26-2.76 dB of ref RMS.
```

## Verifier Notes
3,200 steps in 10m45s on M5 MPS; Real Human Mel-L1 -0.0617 & MR-STFT -0.1056 with SynthV 2 MR-STFT also improving (-0.0082).
