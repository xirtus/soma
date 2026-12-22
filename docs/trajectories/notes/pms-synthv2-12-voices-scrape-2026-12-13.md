# pms-synthv2-12-voices-scrape-2026-12-13

- **Timestamp:** `2026-12-13T20:56:00Z`
- **Teacher:** `google/antigravity-synthv-voice-scraper` (`cot_access=summary`, `effort=medium`)
- **Domain:** `audio_dsp_vocal_synthesis`
- **Verifier:** `PASS` via `CARGO_TARGET_DIR=/tmp/sw-synthv cargo test --release vocal -- --nocapture && rm -rf /tmp/sw-synthv` (repaired=True)

## Task
Audit all 12 installed Synthesizer V Studio 2 voice databases (up from 8), update ref/vocal_synth/synthv2_spec.json with public metadata, synthesize 12 new 48 kHz vocal archetype & vocal mode reference WAVs in ref/vocal_synth/wavs/ + manifest.json, and verify cargo vocal tests.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Read-only audit of SynthV2 databases/ found 12 UUID dirs (4 new v205 single-dnni databases: 477f7fa6, a206fc79, b3ec0d73, f9186fe0) and 110 public meta/*.json catalog entries. Database manifests (m) are binary/encrypted so no decryption was attempted; 8 verified active voices (Natalie 2, Mo Xu, Hayden 2, Kevin, NYL II, Sheena 2, SOLARIA, Ritchy 2) from plaintext recovery .svp sessions match the 8 calibrated voices in src/vocal.rs.
**Action:**
```
Inspect ref/vocal_synth/{synthv2_spec.json,wavs/manifest.json,au_params.json}, src/vocal.rs, and SynthV2 databases/ + databases/meta/ (read-only)
```
**Observation:**
```
12 installed UUID dirs (8 original + 4 new v205 single-dnni), 110 public meta/*.json entries, 8 calibrated voices in src/vocal.rs.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Synthesized 12 new 48 kHz 16-bit mono WAVs (8 voice archetypes + 4 vocal modes) using analytical LF-glottal + 5-formant cascade, then caught an anomalously high centroid (2221.5 Hz) on mode_dark_chest_C3.wav caused by parallel singer's formant bypass on raw excitation.
**Action:**
```
Recalibrate singer's formant coupling (cascade after F1-F5, 0 dB on Dark/Chest and natural voices) and update synthv2_spec.json + wavs/manifest.json
```
**Observation:**
```
All 12 new WAVs normalized to -6.0 dBFS with acoustically ordered centroids (Ritchy 2 A2 462.3 Hz .. Natalie 2 G4 874.5 Hz; Dark/Chest 703.1 Hz .. Power/Belt 1184.4 Hz); 28 total WAVs in manifest.json.
```

## Verifier Notes
10 passed; 0 failed; all 28 manifest WAVs validated 48 kHz 16-bit mono; /tmp/sw-synthv removed.
