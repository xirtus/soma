# Frontier Trajectory Schema (`soma.frontier_trajectory/0.1`)

Lightweight, append-only JSONL format for capturing real-world engineering & research trajectories from frontier models (**Gemini**, **Astra / GPT-5.6 Luna**, etc.) while doing actual Soma work.

Designed to feed **both**:
1. **CoT-Proxy Distillation (`arXiv:2611.33148`)** into `Qwen3-4B-Thinking-2507` (empty `<think></think>` blocks + concise ~20–100 token reasoning summaries + multi-turn action/observation trajectories + KL self-replay).
2. **Soma Offline Giant-Organ Detach / Null-Space Sleep** (verified-only `pass` trajectories and 2-turn compiler/test-repair pairs).

---

## 1. JSONL Record Schema (`episodes.jsonl`)

Each line in `episodes.jsonl` is one self-contained JSON object:

```json
{
  "schema": "soma.frontier_trajectory/0.1",
  "id": "2026-12-13T08-50-00Z_rust_kv_fix",
  "timestamp": "2026-12-13T08:50:00Z",
  "teacher": {
    "provider": "openai",
    "model": "gpt-5.6-luna",
    "reasoning_effort": "high",
    "cot_access": "summary"
  },
  "domain": "rust-soma-runtime",
  "task": "Fix O(1) KV ring-buffer wrap-around off-by-one in o1_hybrid_kv.rs and pass cargo test.",
  "system_context": "Repo: xirtus/soma, crate: soma-runtime",
  "turns": [
    {
      "role": "assistant",
      "reasoning_summary": "Check index modulo arithmetic at capacity boundary before editing.",
      "action": "read_file(crates/soma-runtime/src/o1_hybrid_kv.rs, 40..95)",
      "observation": "Line 62 uses `(head + 1) % cap` instead of `(head + len) % cap`."
    },
    {
      "role": "assistant",
      "reasoning_summary": "Patch write offset calculation and run cargo test.",
      "action": "edit_file(...) && cargo test -p soma-runtime",
      "observation": "test result: ok. 212 passed; 0 failed"
    }
  ],
  "verifier": {
    "gate": "cargo test -p soma-runtime",
    "passed": true,
    "repaired": false,
    "notes": "Clean pass on first edit."
  },
  "tags": ["rust", "o1-kv", "multi-turn"]
}
```

### Field Reference

| Field | Type | Required | Notes |
|---|---|---|---|
| `schema` | string | yes | Must be `"soma.frontier_trajectory/0.1"`. |
| `id` | string | yes | Unique episode ID (timestamp + short slug). |
| `timestamp` | string | yes | ISO-8601 UTC timestamp. |
| `teacher.provider` | string | yes | e.g. `"google"` (Gemini), `"openai"` (Astra / GPT-5.6 Luna), `"anthropic"`. |
| `teacher.model` | string | yes | Exact model ID (e.g. `"gpt-5.6-luna"`, `"gemini-4-hydrogen"`). |
| `teacher.reasoning_effort` | string | no | `"none"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`, `"max"`. |
| `teacher.cot_access` | string | yes | `"summary"` (CoT-proxy), `"none"` (action-only), or `"full"` (open-weight/visible CoT). |
| `domain` | string | yes | Short category (e.g. `"rust-soma-runtime"`, `"colab-eval"`, `"cuda-kernel"`). |
| `task` | string | yes | Exact problem statement / user prompt. |
| `system_context` | string | no | Repo, crate, or environment context needed to interpret the actions. |
| `turns` | array | yes | Ordered list of `{role, reasoning_summary, action, observation}`. |
| `turns[].reasoning_summary` | string | no | Concise CoT-proxy (~20–100 tokens). Empty `""` for pure action-only. |
| `turns[].action` | string | yes | Exact tool call, code patch, or shell command issued by the teacher. |
| `turns[].observation` | string | no | Environment feedback: compiler error, test stdout, or tool result. |
| `verifier.gate` | string | yes | Command or check used to verify correctness (e.g. `"cargo test"`, `"rustc --test"`). |
| `verifier.passed` | boolean | yes | **Only `passed: true` episodes are exported for distillation/sleep.** |
| `verifier.repaired` | boolean | no | `true` if turn 1 failed verification and a later turn fixed it (high-value repair trace). |
| `tags` | array[string] | no | Freeform tags for filtering. |

---

## 2. Capturing CoT-Proxy Summaries from OpenAI Responses API (`gpt-5.6-luna`)

OpenAI reasoning models hide raw CoT tokens behind the API, but the Responses API returns a **reasoning summary** when requested explicitly:

```python
from openai import OpenAI

client = OpenAI()
resp = client.responses.create(
    model="gpt-5.6-luna",
    input=task_prompt,
    reasoning={
        "effort": "high",
        "summary": "auto",  # Returns concise reasoning summary items
    },
)
```

Extract the `reasoning` output item's `summary` text into `turns[i].reasoning_summary` and the tool call / code output into `turns[i].action`.

---

## 3. CoT-Proxy Training Format (`--export-cot-proxy`)

When exporting for `Qwen3-4B-Thinking-2507` (following `arXiv:2611.33148`), each assistant turn is formatted with an **empty `<think></think>` block**, followed optionally by the concise `reasoning_summary` proxy, then the `action`:

- **With proxy (`mode="proxy"`):**
  ```text
  <think></think>
  [Reasoning Summary]: Check index modulo arithmetic at capacity boundary before editing.
  read_file(crates/soma-runtime/src/o1_hybrid_kv.rs, 40..95)
  ```
- **Pure action-only (`mode="action-only"`):**
  ```text
  <think></think>
  read_file(crates/soma-runtime/src/o1_hybrid_kv.rs, 40..95)
  ```

Pair this exported JSONL with a KL-divergence self-replay buffer during A100-80GB SFT, then re-enable thinking at inference time.
