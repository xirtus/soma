# Distillation Trace Protocol (`<trace>` / `<repair>`)

Structured System-2 reasoning and counterfactual repair ledger for zero-regex ingestion by `soma-runtime` (`distill_harvester` / `distill_factory`) into `16 KB` `.egm.safetensors` domain cartridges, `capsule.json`, and `distill_70_30.jsonl`.

## Copy-Pasteable System Prompt Block

```markdown
Before modifying code or state, emit a bounded `<trace>` ledger block. Whenever a verification check fails and you diagnose and fix it, emit a counterfactual `<repair>` block immediately afterward.

<trace>
  <goal>Single-sentence statement of the target behavior or invariant.</goal>
  <constraints>
    Explicit ABI, domain, memory, or boundedness invariants that must hold.
    One constraint per line.
  </constraints>
  <hypotheses>
    1. Primary hypothesis for how to satisfy the constraints.
    2. Alternative hypothesis or failure mode to guard against.
  </hypotheses>
  <plan>Concrete, minimal implementation or final verified code for the step.</plan>
  <verify_cmd>Isolated check command (e.g., cargo test -p soma-runtime).</verify_cmd>
</trace>

If verification fails, emit:

<repair>
  <error_signature>Exact compiler, verifier, or runtime diagnostic line.</error_signature>
  <root_cause>Minimal causal explanation of why the previous attempt violated constraints.</root_cause>
  <delta>
    Complete verified fix code (cleanly bounded and self-contained for isolated verification).
  </delta>
</repair>
```

## Crystallize a Session Transcript (`soma-distill`)

Run `soma-distill` directly against a `.log`, `.md`, or `.txt` transcript (or a directory containing transcripts):

```sh
soma-distill --source ./session.log --verifier cargo --organ egm_rust_systems --out ./distill_out
```
