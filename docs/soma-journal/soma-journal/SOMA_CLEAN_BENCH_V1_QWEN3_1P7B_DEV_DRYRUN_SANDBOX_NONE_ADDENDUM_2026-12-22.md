# Addendum — Qwen3-1.7B clean-bench v1 dev-only dry-run, T4 `--sandbox none` fallback

The pre-registered T4 dry run (Qwen/Qwen3-1.7B rev 70d244cc…, NF4, temp 0, max_tokens 2048,
seed 0, 32 clean-v1-dev tasks, suite hash 847d3bd6…) was blocked at preflight because
`unshare -rn`/`unshare -n` are EPERM in this Colab T4 and bwrap is absent. No weights were
loaded. After reporting to issue 70 and with no reply, this addendum chooses the fallback:
**same model/settings/tasks, `--sandbox none` instead of `--sandbox linux`**, dev-only.

Limitations (explicit): model-written Rust code and cargo run without network/write
confinement on our T4 for this dev dry run. Only the already-public 32 dev tasks are used;
no held-out split; one attempt; result is harness diagnostics only. It cannot be used as a
capability/benchmark claim. This deviation is recorded, not hidden; we will not silently
compare it with sandboxed results.
