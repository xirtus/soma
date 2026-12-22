# vox-dynamic-phrase-sweep-audit-20261213

- **Timestamp:** `2026-12-13T15:25:00Z`
- **Teacher:** `google-antigravity/gemini-frontier` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `audio-dsp`
- **Verifier:** `PASS` via `score_phrases_cli` (repaired=False)

## Task
Build pure-NumPy dynamic & temporal parity auditor (tools/score_phrases.py) comparing Moan-Vox against SynthV 2 captures (02_cv_vcv_coarticulation_matrix, 03_all_9_parameter_sweeps, 04_singing_and_rap_phrases) across natalie_2, hayden_2, ritchy_2 and save ref/captures/phrase_gap_report.json.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspected capture_manifest.json and 02_cv_vcv_coarticulation_matrix.wav RMS envelopes around start_s. Discovered SynthV places consonants pre-beat (50-170 ms before start_s) so the vowel nucleus aligns on start_s, whereas moan-vox bench plays consonant starting at t=0. Designed a backward-walk contiguous consonant detector and 500-1500 Hz F1/F2 oral-release vowel-onset detector so both engines align apples-to-apples.
**Action:**
```
Write /Users/xmacbookm5/Projects/vox/tools/score_phrases.py evaluating all 6 sweeps on /a/ and /i/, 7 CV transitions (pa,ta,ka,sa,sha,ma,na), and phrase_04/05 probes.
```
**Observation:**
```
Initial run raised IndexError because st_m (10ms window t_vow, len 496) indexed rms_all (8ms window, len 497).
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Separated steady-vowel masks st_m (for t_vow) and st_m_all (for t_all), and refined recommendation text for voicing RMS gap (logarithmic linear gain 0.29x = -10.9 dB) and nasal centroid (oral antiformant LP instead of fric_freq).
**Action:**
```
Edit /Users/xmacbookm5/Projects/vox/tools/score_phrases.py and run /opt/homebrew/bin/python3.13 /Users/xmacbookm5/Projects/vox/tools/score_phrases.py
```
**Observation:**
```
Exited 0. Generated valid /Users/xmacbookm5/Projects/vox/ref/captures/phrase_gap_report.json with 21 quantitative >20% gap recommendations across sweeps and CV consonants.
```
