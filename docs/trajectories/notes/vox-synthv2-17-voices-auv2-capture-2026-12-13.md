# vox-synthv2-17-voices-auv2-capture-2026-12-13

- **Timestamp:** `2026-12-13T21:48:00Z`
- **Teacher:** `google/antigravity-synthv-voice-scraper` (`cot_access=summary`, `effort=medium`)
- **Domain:** `audio_dsp_vocal_capture`
- **Verifier:** `PASS` via `68/68 WAV byte-length + active RMS + SHA-256 distinctness check across all 17 new + 8 existing voices` (repaired=True)

## Task
Discover all 17 newly installed Synthesizer V Studio 2 voices via AUv2 probing (no DRM decryption), generate 4-project capture kits, and render + quality-gate all 68 real AUv2 WAVs in /Users/xmacbookm5/Projects/vox/ref/captures/<slug>/.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Compiled vox/tools/synthv2_au_render.m and verified binary oracle behavior: missing voices produce maxPeak=0.0 (no WAV), installed voices produce non-zero audio with --realtime warmup. Pass 1 (native 'la', 4s warmup) found 11 voices; Pass 2 (cross-lingual English 'ah'/'aa', 5s warmup) caught the remaining 6 (SOLARIA II, Ayame 2, Archie, Etta, ASTERIAN II, An Xiao 2) for 17/17 total.
**Action:**
```
2-pass parallel AUv2 probe across 102 catalog voices in databases/meta/*.json
```
**Observation:**
```
Discovered all 17 new voices: Amara, An Xiao 2, ANDI Vesper, ANRI Arcane RDX, ANRI Requiem, Archie, ASTERIAN II, Ayame 2, Etta, Felicia 2, GALENAIA, HXVOC, Mai, Mai 2, Natalie, SAROS II, SOLARIA II.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Generated all 17 4-project capture kits via synthv2_capture_kit.py (with --language-override english for non-English voices). Verified 4x concurrency on amara (4/4 WAVs, 0 drops, 75.3s). Initial full-batch script aborted stdout on andi_vesper/04 peak=1.352 (float32 lossless headroom on +4.5 dB belt crescendo); repaired runner to log float32 peaks cleanly, add per-job timeout, and resume idempotently.
**Action:**
```
Render and quality-gate all 68 WAVs (17 voices x 4 projects) with --warmup 7 --realtime and atomic swap
```
**Observation:**
```
68/68 WAVs passed exact byte-length, active RMS (-28.1..-19.2 dBFS), and 100% distinct SHA-256 waveform checks vs each other and all 8 existing voices.
```

## Verifier Notes
All 17 voices (68/68 WAVs) verified; existing 8 capture folders untouched; /tmp/synthv2_au_render cleaned.
