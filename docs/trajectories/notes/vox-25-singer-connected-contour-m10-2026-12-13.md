# vox-25-singer-connected-contour-m10-2026-12-13

- **Timestamp:** `2026-12-14T00:57:00Z`
- **Teacher:** `google/antigravity` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `audio-dsp-calibration`
- **Verifier:** `PASS` via `airflow_connected_26_tests_and_100_wasm_renders` (repaired=False)

## Task
Upgrade Moan-Vox Connected Singers & Contour M10 engine from 8 to 25 singers (Avela..Liora + Kaelia..Aurelia), build Stage 1 AIRUNIT3/AIRJOIN1 banks, fit all 5 Stage 2 Contour M10 models across 1,350 recordings, rebuild singer.wasm, and publish to docs/connected and pms-education/docs/pms-studio/connected.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Audited crates/airflow-connected/src/{lib.rs, expression.rs, contour.rs, contour/hold.rs, contour/entrance.rs, contour/turn.rs, colour.rs}. Made singer count dynamic from embedded binary length (with graceful fallback for singer >= n_singers so Stage 1 works before Stage 2 weights exist, and Stage 2 25-singer weights work automatically). Expanded physical() to all 25 VocalVoiceKind variants and studio_take() limit to 25. Upgraded Python bank/contour scripts and Studio UI JS (legato.js, studio.js, worker.js).
**Action:**
```
CARGO_TARGET_DIR=/tmp/vox-conn-wasm cargo test --manifest-path crates/airflow-connected/Cargo.toml
```
**Observation:**
```
26/26 Rust tests passed with 0 warnings; singer.wasm built cleanly.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** On Stage 1 completion, built AIRUNIT2 -> AIRUNIT3 (.bank, 14.9 MB) + AIRJOIN1 (.joins, 4.46 MB) + 51 1:1 reference A/B WAVs for all 17 new voices. Smoke test caught prefix-collision bug in tools/voice_names.py (solaria matched before solaria_ii, mai before mai_2). Fixed by sorting NAMES keys by descending length in public_file() and public_text().
**Action:**
```
Fixed tools/voice_names.py, republished, and verified all 25/25 voices in Node WASM across modes 3, 8, 10.
```
**Observation:**
```
75/75 WASM renders passed and 75/75 reference A/B WAVs verified.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** On Stage 2 completion (969/969 AUv2 WAVs), built all 25 .motion banks (1,152 segments, 79.9 MB each), prepared 1,350 recordings, trained 25-singer contour.f32 on Apple Silicon MPS (3,426,675 frames, 5,000 steps -> 28.33 cents / 2.82% UV / 2.19 dB), fitted hold.bin (6,017 held notes), turn.bin (27,000 transitions, RMSE [0.0110, 0.0562]), entrance.bin (6,100 entrances), colour.bin (33,425 vowels), and generated 51 AIRPER11 Follow Take .gesture guides. Rebuilt docs/connected/singer.wasm (2.9M), materialized 4,500 syllable .unit packs across 25 singers, and mirrored to pms-education/docs/pms-studio/connected/.
**Action:**
```
RUSTFLAGS='-D warnings' cargo test + Node ESM end-to-end verification of all 25 voices across modes 3, 8, 10 (Contour M10 via units.mjs), and 11 (AIRPER11 Follow Take sing_studio).
```
**Observation:**
```
26/26 Rust tests passed (0 warnings) and 100/100 Studio WASM renders passed with zero NaNs and all /tmp/vox-* cleaned.
```
