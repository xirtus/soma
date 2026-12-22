# Qwen3-1.7B x Soma Clean Bench v1 dev dry-run — preflight BLOCKED at T4 sandbox

Stage executed: uploaded clean-bench-v1-review tar (from origin/clean-bench/v1 585e3c5) +
qwen3_cleanbench kit to T4; installed bitsandbytes, blake3, soma-contract; installed rustc/cargo
1.75; ran preflight-only. Passed: 283-file manifest, suite digest 847d3bd6…, python imports,
torch CUDA T4, transformer/gpu check. **Blocked:** `unshare -rn true` → Operation not permitted;
plain `unshare -n true` also EPERM; `bwrap` absent. Protocol pre-registers `--sandbox linux`
(must be unshare-net+landlock) and forbids `--sandbox none`. No model weights loaded; no eval.
Options for decision: (a) T4 `--sandbox none` dev-only with a new explicit pre-reg/acknowledged
limitation, (b) macOS `sandbox-exec` endpoint on our Mac, (c) new environment that permits userns.
