# vox-20261213-perceptual-oracle-baseline

- **Timestamp:** `2026-12-13T16:22:00Z`
- **Teacher:** `google/gemini-3-pro` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `audio_dsp_evaluation`
- **Verifier:** `PASS` via `perceptual_oracle_and_numpy_parity` (repaired=False)

## Task
Build perceptual audio oracle (tools/vox_oracle.py) with L1 MR-STFT, L2 24-order MCD, L3 3-band pitch-synchronous HNR, L4 2D temporal modulation distance, L5 neural/mel embedding cosine distance, and extract clean SynthV 2 vocal anatomy (register shift, piriform-fossa notch, 3-band HNR) into ref/captures/vox_oracle_baseline.json.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspected MOSSlanding venv (Python 3.14, PyTorch 2.12, SciPy 1.17, librosa 0.11) and /opt/homebrew/bin/python3.13 (NumPy 2.4.6), local HF caches (no lightweight WavLM/HuBERT/EnCodec cached; only 6.6G MOSS-Audio-Tokenizer), and tools/recapture.py (5 recaptured voices live in ref/realtime/<voice>, 3 original clean voices in ref/captures/<voice>).
**Action:**
```
Checked Python environments, HF cache, capture manifests, and recapture.py audio_dir mapping.
```
**Observation:**
```
All 8 voices have 40 vowel clips across 5 MIDI pitches [48,55,60,67,72] (C3..C5); MOSSlanding venv has PyTorch/SciPy; L5 falls back cleanly to local_mel_embedding when no small HF audio encoder is locally cached.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Implemented tools/vox_oracle.py with dual PyTorch/pure-NumPy STFT backend, Kubichek-normalized 24-order log-Mel cepstral MCD, 4-term Blackman-Harris (-92 dB sidelobe) per-frame F0-refined 3-band HNR estimator, 24-band 375 Hz 2D modulation spectrum distance (4-12 Hz & 15-60 Hz), local_mel_embedding L5 cosine distance, and voice-averaged piriform-fossa notch (3.8-5.5 kHz) + register shift (C3->C5 H1*-H2* & tilt slope) extractors.
**Action:**
```
Wrote /Users/xmacbookm5/Projects/vox/tools/vox_oracle.py and ran it against target/release/moan-vox across all 8 voices.
```
**Observation:**
```
Completed 315 clips in 15.17s. Eval grid (187 clips): MR-STFT=1.885, MCD=6.56 dB, 3-band HNR MAE=8.78 dB (signed +10.10 / -6.82 / -8.13 dB), Mod2D=11.30 dB, Cos L5=0.1020. Out-of-fit pitches (128 clips): MCD=8.23 dB, MR-STFT=2.027.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Verified pure-NumPy fallback compatibility under /opt/homebrew/bin/python3.13 on natalie_2.
**Action:**
```
Ran /opt/homebrew/bin/python3.13 tools/vox_oracle.py --voices natalie_2 --out /tmp/vox_oracle_numpy_check.json
```
**Observation:**
```
Exact 4-decimal match with PyTorch backend (MR-STFT=1.8498, MCD=7.9136 dB).
```
