# SomaFuzz v1 audit result — CONFIRMED_DEV_FIT only (not held-out, no gate reinstatement)

Audit `SOMAFUZZ_V1_AUDIT_2026-12-21.md`/`.json`. Reproduced: 22/22 confirmed false-CLEAN
detected, 18/18 ORACLE_FAIL retained, 1/32 remaining-CLEAN flag, 31 CLEAN / 23 V1_DEFECT /
18 ORACLE_FAIL_RETAINED, 0 probe errors, 28.0 s, hashes match.
**23/23 V1_DEFECT valid, 0 demonstrated false alarms after adjudication:**
SFA-fa304678 (T355 find_matching_paren) independently reproduced with a fresh driver —
2^31 '(' string, expected -1, ASan+UBSan exit 134 `signed integer overflow: 2147483647 + 1`.
So this is a 23rd false CLEAN; the old 22/54 count becomes 23/54 once formally recorded.
4 rejected claims stay CLEAN.

Caveats:
- **DEV FIT**: v1 was designed on the audit labels. No held-out evidence; no CLEAN authority.
- Mixed generality: mutation layers (EVP, scalar sign, alias, zero-length, locale) are
  prompt/signature-derived; **large_index_width is four prompt-keyed hardcoded constructors
  whose literal inputs equal the adjudication witnesses** (17/22 caught without it; 3 + the
  23rd via it). Design claim "no hard-coded witness arrays" is false for this layer.
- 18/18 ORACLE_FAIL "retention" is tautological (unprobed, copied from gate labels).
- 2 preflight checks literal True; results JSON has ASLR pointer strings (not byte-identical).
- Holdout still needed: fresh accepted answers for the 63 oracle-covered prompts (new texts,
  disjoint hashes, ideally ≥72 gate-CLEAN), label-free run, blind adjudication, fresh
  ORACLE_FAIL basis, pre-registered metrics. Until then v1 is a promising dev repair only.
