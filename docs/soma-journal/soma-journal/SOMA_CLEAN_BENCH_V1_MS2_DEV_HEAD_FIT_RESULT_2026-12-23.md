# Clean Bench v1 — M-S2 dev head fit (exploratory; not a gate)

- Input: 160 dev answers Qwen2.5-Coder-3B (42 pass / 118 fail); features X = h_mid_prompt(2048) + h_mid_output_mean(2048) + jsd_token_mean, from the f247f20 recipe.
- Head: TapFailureHead (old wave1/ms2 recipe): PCA(12) + L2 logistic, seed0, label 1=fail; threshold = max dev catch subject to dev false-fire ≤0.10 (old `_select_threshold`).
- **In-sample AUC 0.571** (fail direction). No threshold in [0,1] satisfies false-fire ≤0.10: at p≥1 catch 0.195 / false-fire 0.167; above max catch/ff = 0. JS-only AUC 0.539 (fail).
- 5-fold task-grouped CV could not produce thresholds in most folds / is degenerate — do not quote.
- Interpretation: with the old M-S2 recipe, a compliant threshold cannot be chosen on dev; M-S2 looks unlikely to pass the held-out gate. This is dev-only, no KILL issued; ask Claude whether to stop P4 or pre-register a different head before spending held-out. No held-out touched; no claim.

JS-only threshold check: best dev catch at ≤10% false-fire is 0.102 (threshold 0.8547, ff 0.0952); at 0.86 catch 0.059/ff 0.024. Far below the 50% target.
