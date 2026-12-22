# Soma claim ledger — FROZEN 2026-12-21 12:52Z (post-SomaFuzz kill)

**Programme state: capability measurement is closed. No capability claim currently
passes its original pre-registered gate. Do not run another capability experiment
without meeting the reopen conditions below.**

## What survives (and is NOT a capability claim)

| id | item | what is actually supported |
|---|---|---|
| R01 | Wave338 v4.12 structural recovery | structural equality/reproducibility of the recovered engine; no capability claim |
| R02 | Harness Hardening V1 | 42/42 self-tests, 7 weakness classes hardened; frozen harnesses untouched; engineering only |
| R03 | Oracle Forge SQL/Rust audit | prompt-derived audit: 13/16 CLEAN, 3 VALUE_WRONG (SX2-25); limited audit evidence, not a gate |
| R04 | SomaWitness CBMC POC | 5/10 references discharged, R185/R308 rejected; W06–W10 open; no capability claim; trial 1/5 descriptive |
| R05 | Succession v0.2 harness FreshScore | raw verifier-defined numbers (24–26/34 across reruns; variance diagnostic). NOT semantic/oracle-clean and NOT a capability claim |
| R06 | Keepalive / variance diagnostics | 15 v0.2 same-state repeats and driver logs: NON-EVIDENCE, variance only |

## Withdrawn / killed (do not cite as evidence)

- **WITHDRAWN — all SomaFuzz-gate-derived `oracle-clean` numbers.** The full 72-text audit
  confirmed 22/54 gate-CLEAN labels false; v1 holdout had only 6/16 valid flags and 9/16
  sampled v1-CLEAN texts actually WRONG. This includes v0.2 oracle-clean 19/34, v0.1
  oracle-clean, Capability Compiler oracle-clean scores, and SomaFuzz 63/63 control claims.
- **KILLED** — SomaFuzz gate CLEAN authority; Capability Compiler graph (dev + fresh NO_GO);
  Department of Almost; SomaBoundary panel-usability gate (unstable 1/3); SomaJury;
  SomaAdversary; CL-02 fresh; counterexample repair pilot; SomaWitness prompt-repair line;
  SomaSynth v0.1/v0.2 (self-answering contracts; holdout fail).
- **Withdrawn** — SomaSynth GO claims and the SomaCross promotion claim (prior semantic audit
  reduced it; never promoted).
- **NON-EVIDENCE** — all keepalive repetitions (1–15), v0.2 reruns 2–? and variance numbers.
  They must never be counted as an experimental result.

## Reopen conditions (all required)

1. **Independently authored benchmark/spec** (not authored by the same agent/model whose
   score is measured, not copied from previous cases), frozen SHA before any run.
2. **Pre-registered blind adjudication protocol**: two independent reviewers blind to labels,
   third adjudicator for disagreements; confirmed false-oracle defects must be recorded.
3. **A cheap pre-registered kill** (budget/time, gate threshold) that can actually fail.
4. **No SomaFuzz gate used**; no oracle-clean claim from an unvalidated oracle; no promotion
   before a fresh replication.
5. **One-shot stop/go check**: a fresh reviewer must find a positive claim that still passes
   its own original gate in this ledger; expected: none.

## Freeze

- Ledger date: 2026-12-21 12:52Z. T4 keepalive driver continues only to honour the 24/7 rule;
  all runs it launches are non-evidence. `n=15` at freeze.
- Files: this ledger; close-out `SOMA_CLOSEOUT_2026-12-21.md`; non-evidence log
  `SOMA_KEEPALIVE_NON_EVIDENCE_2026-12-21.md`.
