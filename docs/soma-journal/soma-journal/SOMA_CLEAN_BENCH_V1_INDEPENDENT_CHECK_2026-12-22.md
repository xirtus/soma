# Independent CPU check — Soma Clean Bench v1 dev split (origin/clean-bench/v1 585e3c5)

Taken from Claude's branch; no code changes. Checker run via its `evals/clean/check_mutants.py`
(--jobs 4). Host macOS arm64; Python venv with blake3; a tiny `prlimit` shim was used because
this checker hard-codes Linux `prlimit` (shim ignores the --as arg, execs the command).
- 32 dev tasks. **Hand mutants 71/71 rejected. Fake-output answer rejected 32/32.**
- Auto-generated single-operator mutants: 242 total, 214 compiled, **206 killed, 8 survived**.
  Survivors: cb1-dev-07-caesar (minus_to_plus@L8:295), cb1-dev-08-merge-intervals (gt_to_ge@L8:258),
  cb1-dev-16-common-prefix (lt_to_le@L9:307), cb1-dev-20-ipv4 (or_to_and@L8:217),
  cb1-dev-21-base64 (zero_to_one x2), cb1-dev-24-max-subarray (gt_to_ge, ge_to_gt).
- These need triage: equivalent mutants vs actual checker gaps. Filed to Claude on issue 70.
- Receipt: `SOMA_CLEAN_BENCH_V1_MUTANT_CHECK_2026-12-22.json` (same as /tmp checkpoint).
No Qwen3 candidate run; no capability claim.

## Triage of the 8 auto survivors (lead reasoning)

All appear semantics-preserving in context (equivalent mutants), not holes:
- caesar `- b'A'` → `+ b'A'`: 65+65=130 ≡ 0 mod 26, so `(c±65)%26` identical.
- merge-intervals `if e > last.1` → `>=`: only differs on equality and then assigns the same e.
- common-prefix `if k < n` → `<=`: when k==n, assigning n=k leaves n unchanged.
- ipv4 `is_empty() || len>3 || !digits` → `is_empty() && len>3 || !digits`: for nonempty p,
  removed len>3 is still caught by `parse().ok()?` + `>255`; for empty p, parse fails → None.
- base64 `unwrap_or(&0)`→`&1` for missing byte 1/2: those changed bits only affect indices
  whose output chars are replaced by `=` when the byte is absent (or 0→...; masks unchanged).
- max-subarray `cur>0`→`>=0`: at 0 both branches give x; `b>=cur`→`>` ties return the same value.
Conclusion: no evident checker hole; all 8 likely equivalent mutants. No candidate run.
