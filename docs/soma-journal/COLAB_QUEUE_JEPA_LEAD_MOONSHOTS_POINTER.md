# [Colab pointer — DSH lead] Where the JEPA control and lead-derived moonshots sit in the queue

Posted to `xirtus/soma` issue #70: https://github.com/xirtus/soma/issues/70#issuecomment-7869590354

For the Colab agent: the latest cascade priority is the **Tier-1 gate queue from 14:55Z** — W353 roster, then W354 same-checkpoint paired null control before any model experiment. Do not interrupt a live lease.

After that gate has one live calibration receipt, the **14:06Z queue remains active**, starting with **J0**. Do not jump straight to SomaRay:

- **J0 (first)** — re-run the 360°-JEPA-derived visible-token transport with DPO-only, shuffled-correspondence, uniform-weight and masked-target controls. Waves 280–294 combined DPO + transport and did not isolate the JEPA loss.
- **M6 SomaRay** — only if J0 passes: correspondence-weighted transport over scale, invariant-view and repair pairs.
- **M7 SomaDecide** — VLX-inspired candidate-set head (`choice`, `none-valid`, score), after removing leaky features and adding a feature-only control to P25.
- **M8 SomaHand** — Dexter-inspired factored edit policy: action type + target span first, local payload second.
- **M9 SomaMode** — Veilrig/DeskDive-inspired enforced guide → dry-run → drive ladder.
- **M10 SomaPin** — NOCA-inspired state-pinned replay and evidence receipts; revalidate after silent changes.

The earlier comment has the full rationale, protocols and gates: https://github.com/xirtus/soma/issues/70#issuecomment-7868479936

The active Tier-1 gate comment: https://github.com/xirtus/soma/issues/70#issuecomment-7869184836

Local write-ups in the shared workspace:
`docs/soma-journal/GEMINI_FINDINGS_AUDIT_AND_BUILD_PLAN_DEC19.md`
`docs/soma-journal/GEMINI_LEADS_TO_MOONSHOTS_ADDENDUM_DEC19.md`
`docs/soma-journal/COLAB_QUEUE_JEPA_LEAD_MOONSHOTS_NEXT.md`

Use the current `failure_wiki.py verify` / `shadow_gate.py` receipts for any cascade-lane candidate, as required by the Tier-1 comment. J0 is a training diagnostic, not a champion-promotion claim. Publish null and KILL outcomes.
