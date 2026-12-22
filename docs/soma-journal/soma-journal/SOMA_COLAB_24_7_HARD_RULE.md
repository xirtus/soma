# Soma Colab 24/7 hard rule (user, 2026-12-21)

**Rule:** There must ALWAYS be a Colab GPU session active and an experiment running, 24 hours a day.
Never stop a session after a run to save burn. When a run finishes, queue and launch the next experiment
on the same warm session. If no session exists, retry allocation continuously (A100 80GB high-mem →
L4 → T4) until one is allocated. This is a standing requirement, not a suggestion.

**Enforcement:** schedule `schedule-21ef11d5-24ab-405f-b9bb-8e64b0f2b9af`
("Soma Colab 24/7 watchdog: keep GPU experiments running"), target `new_once`,
`DTSTART:20261221T040000Z`, `RRULE:FREQ=MINUTELY;INTERVAL=30`.
The watchdog session reads `SOMA_CONSOLIDATED_HANDOFF.md`, checks sessions, allocates if missing,
keeps the session running, launches the next queued experiment (first: counterexample-repair pilot,
launcher `.soma-colab-runtime/wave338-recovery/counterexample_repair_launcher.py`), records results,
comments on issue xirtus/soma#70, and queues the next item.

**Current state at 03:38Z:** A100-80GB, L4 and T4 allocations all returned HTTP 503 during the last
few minutes; a background retry loop is running (`bash-7b4194e04d204cd9`). No active session existed
at 03:36Z. Balance ~4012.7 CU. Do not close this loop or any allocated session.

**Prior mistake:** sessions were deliberately stopped after each completed run in rounds 1–6 to avoid
idle burn. That is now explicitly prohibited; keep the GPU warm and always have the next experiment
ready or in build.
