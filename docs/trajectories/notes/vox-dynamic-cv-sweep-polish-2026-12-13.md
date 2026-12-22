# vox-dynamic-cv-sweep-polish-2026-12-13

- **Timestamp:** `2026-12-13T15:52:00Z`
- **Teacher:** `google/gemini-3.1-pro` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `audio_dsp`
- **Verifier:** `PASS` via `cargo_test_score_vox_score_phrases` (repaired=False)

## Task
Apply 6 surgical dynamic, CV coarticulation, and parameter-sweep fixes in src/vocal.rs while keeping all 8 SynthV 2 voices strictly < 0.020 dB 7-Band EQ MAE.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Audited phrase_gap_report.json, score_phrases.py, and src/vocal.rs. Identified per-voice neutral defaults (base_breath 0.12-0.16, base_voicing 0.95-0.97, OperaDiva MOUTH_OPEN=0.72) so all 6 fixes could be anchored with zero impact on neutral sustained vowels.
**Action:**
```
Apply 6 surgical dynamic/CV/sweep fixes to src/vocal.rs (S/SH/T/K levels & centroids, whisper LP + scaling, tension high-shelf + Rd slope, mouthOpening tilt, breathiness aspiration/effort balance, nasal murmur LP + post-stop abduction Rd).
```
**Observation:**
```
cargo test --release: 11/11 passed; score_vox.py: 7 voices 0.00-0.01 dB MAE, OperaDiva regressed to 0.40 dB because its default MOUTH_OPEN is 0.72.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Root-caused OperaDiva 0.40 dB shift to MOUTH_OPEN=0.72, WhisperASMR test failure (-14.9 dBFS) to reduced deep_w whisper gain, and unvoiced consonant/whisper LF floor to ungated sub_rumble/chest_breath.
**Action:**
```
Center extra mouthOpening tilt on base_mouth_open (0.72 for OperaDiva, 0.55 otherwise), gate sub_rumble/chest_breath by voiced_scale=(voicing/0.95).clamp(0,1), route anterior frication downstream of body_eq with 0.12x waveguide injection, raise WhisperASMR gain_trim 20->32, and tune nasal murmur LP (260 Hz, 2.95x).
```
**Observation:**
```
cargo test --release: 11/11 passed, 0 warnings; score_vox.py --build: all 8 voices 0.00-0.01 dB 7-Band EQ MAE (grand avg 0.00 dB, zero regression); score_phrases.py: flagged gaps 20 -> 13, Whisper->Belt dRMS within 0.1-1.5 dB with positive dCent across all 3 voices, sa Env r -0.171 -> +0.903.
```
