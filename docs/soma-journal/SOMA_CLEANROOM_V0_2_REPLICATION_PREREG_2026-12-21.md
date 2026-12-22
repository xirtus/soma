# SomaCleanroom v0.2 — fresh replication pre-registration (after 8/16 descriptive)

First full run (greedy Qwen2.5-Coder-7B-Instruct 4-bit): cheap-kill PASS 3/4 → full 16 = 8/16,
descriptive only. This is the protocol §6 **fresh replication**:

- SAME frozen SomaCleanroom v0.2 hashes, same 16 tasks, same gates (cheap-kill 4, ≥3/4;
  then remaining 12, 90-min clock).
- **Fresh candidate sample:** same candidate model Qwen2.5-Coder-7B-Instruct 4-bit NF4,
  now stochastic sampling (do_sample=True, temperature=0.2, top_p=0.95, seed 20261235) —
  never-seen sample, not greedy replay. Max_new_tokens 1200; same system prompt.
- Newly selected reviewers: CK5-A/B for cheap-kill screen; CK6-A/B for remaining 12; same
  8-anchor rule (8/8 required) and blind packet protocol; adjudicator only on disagreement.
- Claim rule frozen before replication: **replication supports the descriptive claim iff the
  fresh sample passes cheap-kill (≥3/4) AND full 16 correctly verified ≥8/16**. Otherwise
  the 8/16 does not replicate (report failure; no claim). Still no universal capability
  claim; SomaCleanroom v0.2 is one frozen benchmark.
- No prompt/task edits. No reuse of prior verdicts. Generation must not leak judges.
