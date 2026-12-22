# SomaCross semantic-audit correction — 2026-12-21 ~01:56Z

**Bottom line.** The pre-registered canonical-verifier gates were met (pilot 3/13; confirmation
raw 9W/0L, canonical-valid 8W/0L p=.0039, untouched72 7W/0L p=.0078; full-448 427 vs fresh
baseline 423). But an independent semantic audit of every added pass weakens the claim:

- **Full-448:** of 22 alt passes, 16 plausible, 5 weak/incorrect, 1 harness exploit. Of the 4
  canonical net wins [47,185,218,308], only **47** is semantically clean → **+1 clean net**
  (not +4). 185 ignores the prompt's required clamp; 308 divides by zero at x=1 (harness skips 1);
  218 imports third-party `toml` (works only in Colab image).
- **Confirmation:** of 8 canonical wins, **4 plausible** [234,346,353,406], **4 weak**
  [185,300,308,332]. Only 353/406 are fully clean; 234/346 lean on verifier header-hoisting;
  332 uses a function before declaration + zero-length VLA UB; 308 is the only residual13 win
  and is weak. Full85/untouched72 semantic plausible = **4W/0L p=.0625** → **not** ≤.05.
- **Claim status: DOWNGRADED to exploratory signal; promotion held.** Official benchmark scores
  (416 hardened, 427 old-engine matched, 427 SomaCross full448 vs 423 baseline) stand as
  verifier-defined scores, but "SomaCross validated capability gain" does not.
- **Next needed:** harden the task harnesses with boundary tests (e.g. x=1 for 308, clamp-boundary
  for 185) before any future acceptance is called a solve; design SomaFuzz / differential spec
  tests; do not select on the sealed Succession v0 until the protocol is untangled.
- Audits: `N1_01_SOMACROSS_ADDED_PASS_AUDIT.md` (+ _DETAILS.json), `N1_01_SOMACROSS_CONFIRM_SEMANTIC_AUDIT.md`.
  Result JSONs carry `lead_postrun_semantic_audit` blocks; handoff updated.

*No existing artifact's recorded verifier-based numbers were deleted; this is an additive
correction record.*
