# vox-connected-contour-m10-17-voices-capture-2026-12-14

- **Timestamp:** `2026-12-14T00:50:00Z`
- **Teacher:** `google/antigravity-synthv-voice-scraper` (`cot_access=summary`, `effort=medium`)
- **Domain:** `audio_dsp_vocal_capture`
- **Verifier:** `PASS` via `SHA-256 + exact byte-length + per-note validity audit across all 102 Stage 1 + 867 Stage 2 WAVs (969 total)` (repaired=True)

## Task
Capture complete Stage 1 (connected, legato, articulation = 102 WAVs) and Stage 2 (performance_test 51 WAVs + Contour M10 train 612 WAVs + pairs 204 WAVs = 867 WAVs) AUv2 reference corpora for all 17 new Moan-Vox voices in /Users/xmacbookm5/Projects/vox/ref/ without touching existing 8 voices.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Initial single-shot 65s ref/connected renders retried because the AUv2 live-render buffer drops late notes past ~35s; repaired by adopting connected_blocks.py's 5-block split (5x16s) + stitch, completing all 102 Stage 1 WAVs (17 connected + 34 legato + 51 articulation) in 22.3m with 0 failures.
**Action:**
```
Run 5-block split Stage 1 AUv2 captures across all 17 new voices at 5x concurrency
```
**Observation:**
```
17/17 connected passed checked_audio(), 34/34 legato passed sustain check, 51/51 articulation passed phrase_inventory.validate(); posted [stage1-ready] to pms-trainer.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Captured 51 locked evaluation references (performance_test base/confirm/transfer) in 4.8m, then ran Contour M10 train (36 groups) + pairs (12 pilot groups) in 4 batches (4+4+4+5 voices) at 5x concurrency with automatic suffix recovery and per-note validation.
**Action:**
```
Capture 51 performance_test + 612 contour/train + 204 contour/pairs WAVs for all 17 new voices
```
**Observation:**
```
All 867/867 Stage 2 WAVs passed SHA-256 and exact byte-length verification; /tmp/synthv2_au_render removed.
```

## Verifier Notes
train=612/612 (SHA256 OK), pairs=204/204 (SHA256 OK), performance_test=51/51 (exact 1920044 B), connected=17/17, legato=34/34, articulation=51/51; existing 8 voices untouched.
