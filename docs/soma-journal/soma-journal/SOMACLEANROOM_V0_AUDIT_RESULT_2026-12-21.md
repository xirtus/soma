# SomaCleanroom v0 seed audit — SEED_AUDIT_FAIL (no candidate run; G0 STOP)

Audit `SOMACLEANROOM_V0_AUDIT_2026-12-21.md` (+json). Reproducibility PASS: validator 16/16,
117 boundary, 3,816 property, 11,426 value + 148 schema assertions; hashes match. **But 3 blockers:**
- **F-01** `scr_rotate_left_bytes` boundary vector expected "cdefab" for s="abcdef", k=100; 100 mod 6=4 → correct "efabcd" (reference prints that). Validator recomputes expected and never reads `vector["expected"]` (also same blind spot in 6 other checks). 74/75 vectors independently agree.
- **F-02** `scr_count_subarray_sum`: no bound on int64 target; a={0}, n=1, target=INT64_MIN → reference/oracle B signed-overflow UBSan. Need |target| bound or overflow-safe contract.
- **F-03** `scr_schedule_max_profit`: no profit-sum bound; jobs [0,1,INT64_MAX],[1,2,1] max=2^63 unrepresentable; ref+oracles UBSan. This is in the 4-task cheap kill → G3 unusable until fixed.
Other: oracle independence weak in 3/16 (merge/schedule/edit_distance); freshness over old banks shows 2 direct duplicate identities + near variants (5/16); anchor conflict (schedule positive anchor); small gate ambiguities (G4 title/body, identity attestation).
**Action:** builder asked for v0.1 fixes (new files), revalidate/re-freeze/re-audit; no candidate run; no claim; close-out stays in force.
