# SomaCleanroom v0.1 re-audit — SEED_AUDIT_FAIL (one blocking overlap remains)

Audit `SOMACLEANROOM_V0_1_AUDIT_2026-12-21.md` (+json). Passes: hashes/14 manifest/11 freeze
match; validator rerun 16/16, 93 declared vectors independently recomputed 93/93 and mutation
catches 93/93; F-02 |target|≤2^62 and F-03 profit sum bound fixed with UBSan; oracle
independence improved (DSU / suffix DP / brute; 1,125 stress cases 0 mismatch); anchors fixed;
protocol clarifications present; G0 STOP respected/no candidate.

**Blocker B-01:** new `scr_histogram_max_rectangle` duplicates old bank
`cl02_fresh_dev_qs_03` / `max_hist_rect_area_i64` — same problem identity, same examples
([2,1,5,6,2,3]→10, [1,2,3,4,5]→9), same monotonic-stack reference; only name/wording/bounds
differ. Also histogram wording literally says width=count*height.
→ **SEED_AUDIT_FAIL. Replace histogram with genuinely new identity, fix wording, rebuild
v0.2 (new nonce/hashes), rerun overlap check+validator, fresh re-audit. G0 STOP, no claim.**
