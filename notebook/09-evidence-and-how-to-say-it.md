# Evidence and how to say it

Use this file in every video. It is what separates Soma coverage from hype.

## The method

Every experiment gets a run ID, a stated gate, and a public verdict:
KEEP (passed) or KILL (falsified, rule extracted). Receipts are JSON files
and Rust modules named in issue #70. Many evaluations use real oracles —
`rustc --test`, compilers, VMs, executables — that cannot be sweet-talked.
Failures are reported with the same prominence as wins: the Outlier
Channel Law, the K=24 fusion cliff, the stateful QR ceiling, test-selection
leakage in a Polyamour run, "neither establishes a deployable gain."

## The caveats, plainly

- Internal results, not peer review, not independently reproduced yet.
- Small task sets (often 12 tasks): percentages swing on single tasks.
- Compression ratios compare cartridges against full BF16 teachers, not
  against conventional adapters.
- KEEP counts are the swarm's own cumulative tally, including
  diagnostic-grade keeps.
- Dec 13–14 receipts largely live in lanes/issue comments; committing
  them to `main` with pinned revisions and splits is the next step.
- "World record" phrasing in agent reports is the swarm's voice; on camera
  say "reported" and show the receipt.

## Phrasing that keeps credibility

- Say: "In internal experiments reported with run IDs…" not "scientists
  have proven…".
- Say: "a 2,384-byte cartridge taught a model a language it scored 0/12
  on, on a 12-task test" — the specifics are more impressive than the
  adjective.
- Show one KILL per video. The failures are the proof the KEEPs mean
  something.
- Name the hardware: T4, L4, A100, Apple M5. Name the cost: fractions of
  a compute unit, zero idle.
- End with the reproduction invitation: receipts are public, issue #70,
  github.com/xirtus/soma.
