# 2026-12-18T15-53-00Z_soma_zebra_reference_and_qwen3_import

- **Timestamp:** `2026-12-18T15:53:00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-zebra-sexos-integration`
- **Verifier:** `PASS` via `zebra info + zebra run --temp 0 --f32-acts --cpu + ref_tokens exact u32 ID parity` (repaired=False)

## Task
Build Zebra at xirtus/zebra@6264442, import Qwen3-1.7B-4bit-fnords to GGUF, capture greedy --f32-acts --cpu reference token IDs/text for llama32-3b-mlx4.gguf and qwen3-1.7b-fnords.gguf, and post results on Xaebia/sexos#1550.

## Context
Repos: /Users/xmacbookm5/Projects/soma, /Users/xmacbookm5/Projects/Sex/sexwork/zebra-serve (worktree /tmp/zebra-snr5i8 at 6264442), /Users/xmacbookm5/Projects/Sex/models.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Fetch claude/project-thread-snr5i8 (6264442) in a detached worktree and build release zebra-cli.
**Action:**
```
git -C zebra-serve fetch origin claude/project-thread-snr5i8 && git worktree add --detach /tmp/zebra-snr5i8 FETCH_HEAD && cargo build --release -p zebra-cli
```
**Observation:**
```
Finished release profile in 1m 16s.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Import release-publish/Qwen3-1.7B-4bit-fnords into Sex/models/qwen3-1.7b-fnords.gguf, inspect with zebra info, and run --f32-acts --cpu on both models.
**Action:**
```
zebra import Qwen3-1.7B-4bit-fnords qwen3-1.7b-fnords.gguf && zebra info && zebra run ... --temp 0 --f32-acts --cpu
```
**Observation:**
```
Imported 310 tensors (197 Affine{bits:4,group:64,head:BF16} = 922.9 MiB, 113 F32 = 0.5 MiB). llama32-3b-mlx4 generated ' Paris. The capital of France is Paris. The capital of France is Paris. (This is a test of the formatting'; qwen3-1.7b-fnords generated ' Paris, and the capital of the United States is Washington, D.C. Which of the following is true about the capital'.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Run Session::complete with Params{logprobs: Some(0), draft: 0, temperature: 0.0} via ref_tokens example to capture exact u32 token IDs, remove temporary worktree, and post to Xaebia/sexos#1550.
**Action:**
```
cargo build --release --example ref_tokens && ref_tokens on both GGUFs && git worktree remove /tmp/zebra-snr5i8 && gh issue comment 1550
```
**Observation:**
```
Captured exact 24 gen_ids for both models matching CLI output text; posted https://github.com/Xaebia/sexos/issues/1550#issuecomment-7845601688.
```

## Verifier Notes
Verified exact byte sizes, SHA-256 digests, GGUF tensor counts, and greedy token IDs for both models.
