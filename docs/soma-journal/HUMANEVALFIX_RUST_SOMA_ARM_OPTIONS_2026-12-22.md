# HumanEvalFix-Rust 1:1 — Soma arm options (not chosen, nothing run)

Baseline (3 seeds, official assembly): 40,42,42/164 = 25.2%. A 1:1 contrast needs ONE
frozen, named Soma toggle, same Qwen2.5-Coder-7B-Instruct checkpoint/prompt/seeds/budget.

Checked `.soma`: tier1 governance + failure_wiki, no code-capability craft. Only crafts
found are qwen3 model-recovery (unrelated). So no existing vetted arm exists. Options:

1. **Soma verifier gate** — after the first answer, run the official tests on CPU, and only
   submit if checks pass; budget-match the baseline with equal extra samples/retries.
   Requires a new pre-registration for both arm A(extra sampling) and B(gate).
2. **Failure-wiki memory** — prepend a small retrieved failure-pattern block to the prompt.
   Requires a principled retrieval map to HumanEvalFix tasks (not implemented).
3. **v4.12 44-arm cascade** — existing Soma-style routing, but a different/bigger pipeline;
   would be compute-matched pipeline test, not same-base 1:1. Needs its files re-verified.

Recommendation: start with option 1 only after writing the frozen arm + budget-matched
controls. No Soma arm has been selected; do not compare baseline to an invented arm.
