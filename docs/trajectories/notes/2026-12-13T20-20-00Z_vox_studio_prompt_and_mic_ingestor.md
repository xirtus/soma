# 2026-12-13T20-20-00Z_vox_studio_prompt_and_mic_ingestor

- **Timestamp:** `2026-12-13T20:20:00Z`
- **Teacher:** `google/gemini-antigravity` (`cot_access=summary`, `effort=medium`)
- **Domain:** `vox-audio-ml-pipeline`
- **Verifier:** `PASS` via `~/Library/Application Support/MOSSlanding/venv/bin/python /Users/xmacbookm5/Projects/vox/neural/nsf_flow/ingest_mic_session.py --input /Users/xmacbookm5/Projects/vox/ref/captures/natalie_2/02_cv_vcv_coarticulation_matrix.wav --out-dir /tmp/mic_ingest_test --singer natalie_2 --strict-48k && programmatic validation of manifest, 28 WAV slices, NPZ shapes/finiteness, MelSpectrogram48k roundtrip, and 4-band centroid bounds` (repaired=True)

## Task
Author docs/STUDIO_RECORDING_PROMPT_SHEET.md (5-minute 4-pass studio vocal dry recording sheet + Suno dry persona guide) and neural/nsf_flow/ingest_mic_session.py (VAD >250ms auto-slicer, 200 Hz FFT-YIN F0/UV, 80-bin Slaney log-Mel via mel.py, 4-band sibilant/vocal-fry centroids & energy envelopes, session_manifest.json) and smoke-test on natalie_2/02_cv_vcv_coarticulation_matrix.wav.

## Context
Repo: /Users/xmacbookm5/Projects/vox; Python venv: ~/Library/Application Support/MOSSlanding/venv/bin/python; Mel contract: VOXNSF01_MEL_V1 (48 kHz, hop=240, n_fft=1024, stft_pad=392, 80 HTK Slaney bins).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect mel.py, train_flow_acoustic.py, train_nsf_hifigan.py, and build_neural_ab.py to lock exact 48 kHz / 240-hop STFT alignment, MelSpectrogram48k API, YIN F0/UV conventions, and NSF crop validity thresholds.
**Action:**
```
read_file(mel.py, train_flow_acoustic.py, train_nsf_hifigan.py, build_neural_ab.py)
```
**Observation:**
```
Confirmed VOXNSF01_MEL_V1 (sr=48000, hop=240, n_fft=1024, win=1024 periodic Hann, stft_pad=392, center=False, 80 HTK Slaney bins) and NSF crop validity (80 frames = 19200 samples, RMS > -45 dBFS, zero_run_frac < 0.05).
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Author STUDIO_RECORDING_PROMPT_SHEET.md covering signal-chain specs and all 4 passes (sibilant/affricate morph drills, chromatic CC2->CC11 ramps every 3rd semitone for Alto/Soprano G3..G5 and Baritone/Tenor C3..C5, studio breaths/vocal fry/glottal stops, connected A/B melodies + Suno dry style/lyrics templates + de-reverb hygiene checklist). Implement ingest_mic_session.py importing MelSpectrogram48k directly, with RMS+HF hysteresis VAD splitting strictly on silence > 250 ms, 200 Hz FFT-YIN F0 down to 45 Hz fry, crisp UV mask, and Parseval-calibrated 4-band sibilant/fry centroids & energy envelopes.
**Action:**
```
write_file(docs/STUDIO_RECORDING_PROMPT_SHEET.md) && write_file(neural/nsf_flow/ingest_mic_session.py)
```
**Observation:**
```
Both files written cleanly.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Run smoke test on natalie_2/02_cv_vcv_coarticulation_matrix.wav -> /tmp/mic_ingest_test/ to verify runtime and outputs.
**Action:**
```
ingest_mic_session.py --input ref/captures/natalie_2/02_cv_vcv_coarticulation_matrix.wav --out-dir /tmp/mic_ingest_test --singer natalie_2 --strict-48k
```
**Observation:**
```
NameError: name 'orig_channels' is not defined (unpacked as orig_ch).
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Fix orig_channels -> orig_ch typo in manifest construction, re-run smoke test, and validate all 28 sliced WAVs, NPZ shapes/finiteness, MelSpectrogram48k roundtrip parity, and 4-band centroid bounds.
**Action:**
```
edit_file(ingest_mic_session.py) && re-run smoke test + programmatic assertion suite
```
**Observation:**
```
Exit 0 in 0.89s: 28 slices (31.22s/39.75s, 78.5%), 986 NSF valid crops, f0_med=261.6Hz, mel_mean=-6.341, Mel roundtrip mean abs diff 1.64e-5 (24-bit PCM floor), all 28 utterance assertions passed.
```

## Verifier Notes
Caught and fixed orig_ch/orig_channels typo on first run; second run + full assertion suite passed cleanly.
