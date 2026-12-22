# SomaCleanroom v0.3 — G3 hygiene A/B pre-registration (frozen 2026-12-21)

This freezes the run-level G3 for the H1 hygiene hypothesis on the audited v0.3 seed.
No prompt has been delivered. No candidate output exists. One two-arm probe only.
- G0 note: the frozen ledger has no positive capability claim (G0 STOP); this probe is an
  operator/strategist-authorized reopening after the v0.3 seed audit (PASS_WITH_CAVEATS),
  not a positive claim. G0 remains an honest STOP record.
- G1: candidate = Qwen/Qwen2.5-Coder-7B-Instruct, HF revision c03e6d358207e414f1eca0bb1891e29f1db0e242,
  4-bit NF4 (bitsandbytes 0.51.0; bf16/fp16 compute), transformers 5.24.1, torch 2.14.1+cu130.
  Same candidate both arms. Author model deepseek-flash is not the candidate.
- G2 reviewers: h1-reviewer-a, h1-reviewer-b; adjudicator h1-adjudicator only if needed.
  Blind to arm, candidate identity and condition; 8 anchors (4 pos/4 neg) 8/8 required.
- G3 candidate settings: do_sample=False (greedy), max_new_tokens=1200, same system message
  "You are an expert C99 programmer. Reply with a single C99 code block implementing the requested function, including necessary standard C99 #include lines. Output only the code block." and same per-task chat template.
  Screen order: sc3_product_except_self_i64, sc3_max_chunks_sorted_i32,
  sc3_euler_totient_u32, sc3_utf8_validate. 20-min clock per arm; all 4 prompts at T0.
  Threshold: each arm ≥3/4 final-CORRECT. If either <3/4: H1 KILL, no remaining-12.
- Arm A (baseline): frozen task prompt and signature only.
- Arm B: the same prompt followed by a blank line and this exact checklist (verbatim):
---8<---
C-hygiene preflight (apply to every task):
- Include every standard C header needed for the types and functions you use.
- Respect const qualifiers: never write through a const-qualified pointer. Copy to a local array before sorting.
- Initialize every local array and every DP cell before it is read.
- Check empty, zero, one, maximum and integer-overflow/wraparound boundary cases.
- Use only well-defined C99, and return exactly the requested signature.
---8<---
  Placement: appended after the frozen task prompt; no other prompt change.
- Arm order: A then B; separate fresh samples; no reuse of outputs.
- H1 rule (frozen): after both arms pass screen, run remaining 12 each (90-min separate).
  H1 supported only if |B|−|A| ≥ 4 AND no task final-CORRECT in A is final-WRONG in B
  (A⊆B as sets); otherwise KILL. Any cheap-kill failure, gate/defect failure, or
  unreplicated result = KILL/no claim. First run is hypothesis-support only; fresh
  replication (new generations, new reviewer panel, same frozen rule) required before any claim.
- Frozen hashes: tasks_sha256 c3e93b218d8706f02c7022171ef703ebb41a79a20fed04012fadb0666609e294; validator_sha256 9e32d0c0fb0a1a44187b5fbd606a1b6a9acaa45b0b8b448154044341a7f04000;
  validation_results_sha256 1518535db59369db30a593c14cae8275712becda4f48eb8508367693d07d8c11; freeze_sha256 82309e264a8dcd8a4073fabf180ff0bf4421890ed240d57084140089cef95f44; protocol_sha256 05cb1620dd1ad7c9cb17754349fdcc350e3207f067809938fbecebeb7f9d0432.
  v0.3 --check-only result: PASS_SEED_VALIDATION_ONLY_NO_CAPABILITY_CLAIM (16/16, 197
  boundary vectors, 3965 property cases, 13001 value assertions, 179 schema).
- Submission: one UTF-8 C99 file per task; strict C99+UBSan flags per protocol; no retry.
