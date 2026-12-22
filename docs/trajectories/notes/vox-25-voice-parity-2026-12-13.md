# vox-25-voice-parity-2026-12-13

- **Timestamp:** `2026-12-13T22:01:00Z`
- **Teacher:** `google/antigravity` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `audio-dsp-calibration`
- **Verifier:** `PASS` via `cargo_test_and_25_voice_eq_mae_lt_0_020_db` (repaired=False)

## Task
Integrate and calibrate 17 newly captured SynthV 2 voices in Moan-Vox to <0.020 dB 7-Band Studio EQ MAE with debranded names, 25-voice parity report, WASM bundle, and passing gain-staged test suite.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Added 17 debranded Moan-Vox preset names to tools/voice_names.py (keeping original 8 order and backward-compatible apply_catalog), added 17 VocalVoiceKind variants (Kaelia..Aurelia, indices 12..28) in src/vocal.rs, wired src/main.rs, tools/score_vox.py (CARGO_TARGET_DIR support), and tools/fit_vox_precision.py (VowelSpec + 8 extended BodyEqSpec fields), then ran closed-loop precision fitting (--stage all).
**Action:**
```
uv run --with numpy --with scipy python3 tools/fit_vox_precision.py --stage all
```
**Observation:**
```
All 17 new voices converged below 0.020 dB 7-Band Studio EQ MAE (mean 0.0049 dB, max 0.0129 dB).
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** cargo test failed on Jianor (-15.4 dBFS) in all_12_voices_render_clean_gain_staged_at_48k_and_96k because BODY_EQ attenuation lowered 15 new voices below -14.5 dBFS. Measured all 17 peaks at 48kHz/96kHz and scaled each new voice's linear gain_trim to target -10.0 dBFS (0.3162 peak), preserving relative 7-band EQ MAE.
**Action:**
```
Scaled gain_trim for Kaelia..Aurelia in src/vocal.rs, rebuilt docs/moan_vox.wasm (437K), updated docs/index.html (29 voices), re-scored all 25 voices to ref/captures/vox_25_parity.json, and wrote docs/VOX_25_VOICE_PARITY_REPORT.md.
```
**Observation:**
```
20/20 unit tests passed; 25-voice parity confirmed New-17 avg=0.0049 dB (max=0.0129 dB < 0.020 dB), All-25 avg=0.3547 dB, Orig-8 untouched; cleaned all /tmp/vox-* target dirs.
```
