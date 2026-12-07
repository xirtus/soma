# Claude API Setup: $200/mo Cloud Escalation & 50%-Off Batch Toolkit

This guide wires your Anthropic API key (`ANTHROPIC_API_KEY`) into **Soma** (`soma.anthropic_bridge`), **Tailor**, and **Vegavis / Zebra** with a strict `$200.00/mo` spend cap and 50%-off overnight Batch API jobs.

> **Security rule:** Never hardcode or commit an API key into source files, `.craft` bundles, or JSONL payloads. Always pass credentials through `ANTHROPIC_API_KEY` (or Tailor's `0600` credential store).

---

## 1. Export `ANTHROPIC_API_KEY`

Add your key to `~/.zshrc` (or export it per-session before launching Soma, Tailor, or Vegavis):

```zsh
export ANTHROPIC_API_KEY="sk-ant-..."
```

Verify it is visible to the Soma Python environment:

```zsh
/Users/xmacbookm5/Projects/soma/soma-sleep/.venv-sleep/bin/python -c \
  'import os; assert os.environ.get("ANTHROPIC_API_KEY"), "missing ANTHROPIC_API_KEY"; print("ANTHROPIC_API_KEY OK")'
```

---

## 2. Wire into Tailor

In `tailor-runtime` (`crates/tailor-runtime/src/oauth.rs`), `AuthStore::load()` reads `~/.config/tailor/credentials.json` (saved with `0600` permissions on Unix) and automatically overlays `ANTHROPIC_API_KEY` into `store.claude.api_key` whenever no stored Claude API key is present.

Tailor supports four ways to authenticate with Claude:

1. **Environment variable (recommended for shared CLI + Soma workflows):** Export `ANTHROPIC_API_KEY` in the shell before running `cargo run --release -p tailor-desktop -- --workspace /path/to/project`.
2. **Accounts & Subscriptions UI:** Paste `ANTHROPIC_API_KEY` directly in Tailor's toolbar dialog (persisted to `~/.config/tailor/credentials.json`).
3. **Claude Pro/Max OAuth or local CLI import:** Sign in via PKCE loopback (`localhost:54545`) or auto-import `~/.claude/.credentials.json` (and macOS Keychain `Claude Code-credentials`).
4. **CLIProxyAPI-Rust proxy:** Toggle proxy mode in Tailor to point at `http://127.0.0.1:8317` (sends `x-api-key` + `anthropic-version: 2023-06-01` for `/v1/messages`).

---

## 3. Wire into Vegavis & Zebra Cloud Escalation

### Local-first Zebra + Vegavis configuration

- **Zebra** serves an OpenAI-compatible endpoint locally on `http://127.0.0.1:8080/v1` (`zebra serve BASE.gguf --crafts <bundle>/crafts`).
- **Vegavis** (`crates/vegavis-core/src/provider.rs`) includes the built-in `Anthropic` preset (`Kind::Anthropic`, `https://api.anthropic.com/v1`, `key: true`) and sends `x-api-key` plus `anthropic-version` (`crates/vegavis-core/src/backend.rs`).
- On the host terminal, `vegavis-cli` (`crates/vegavis-cli/src/main.rs`) reads `VEGAVIS_API_KEY` for plain-HTTP OpenAI-compatible endpoints (such as local Zebra or a local TLS proxy); inside SexOS, `HttpBackend` connects directly over TLS to `https://api.anthropic.com/v1` with `Kind::Anthropic`.

If you want `vegavis-cli` or a local gateway to reuse the same key:

```zsh
export VEGAVIS_API_KEY="$ANTHROPIC_API_KEY"
```

### Confidence-gated cloud escalation from Zebra/MLX to Claude

Keep fast local Zebra/MLX inference on easy tasks, and escalate to Claude (`/v1/messages`) only when Tier-1 JEPA flags low pass confidence (`local_pass_prob < 0.55`) or high epistemic surprise (`epistemic_surprise > 0.45`):

```python
from pathlib import Path
from soma.anthropic_bridge import AnthropicCloudClient, MonthlyBudgetGuard

guard = MonthlyBudgetGuard(
    Path.home() / ".soma" / "anthropic_budget.json",
    monthly_cap_usd=200.0,
)
client = AnthropicCloudClient(budget_guard=guard)

# Tier-1 JEPA outputs from local Zebra/MLX critic:
local_pass_prob = 0.42
epistemic_surprise = 0.61

if client.should_escalate_from_local(local_pass_prob, epistemic_surprise):
    resp = client.messages(
        "Explain why Bobbin rejected LDG offset 4096 on sm_86.",
        system="You are a concise Rust and GPU compiler assistant.",
        model="claude-sonnet-4-5",
        max_tokens=2048,
    )
    print(client.extract_text(resp))
    print(guard.get_month_summary())
```

Before every call, `MonthlyBudgetGuard.check_can_spend(...)` verifies `spent_usd + estimated_usd <= 200.0` for the current `YYYY-MM` UTC month and raises `BudgetExceededError` if the monthly cap would be exceeded. Actual token usage is atomically written to the JSON ledger under `input_tokens`, `output_tokens`, `batch_discount_applied`, `spent_usd`, and `remaining_usd`, rolling over cleanly when `YYYY-MM` advances.

---

## 4. Overnight 50%-Off Batch API Jobs

Anthropic's Message Batches API (`POST /v1/messages/batches`) applies a **50% token discount** across all supported models. `soma.anthropic_bridge` provides ready-to-run JSONL builders for all six pipelines:

| Pipeline | Builder Function | Typical Overnight Use |
|---|---|---|
| **Bobbin** | `build_bobbin_shader_batch(kernels)` | SPIR-V -> `sm_86` SASS & `nvdisasm` lowering fixes |
| **Kaleidoscope** | `build_kaleidoscope_compat_batch(cases)` | DOM/CSS/JS spec compliance triage |
| **Self-Hosting Triage** | `build_build_triage_batch(logs)` | `cargo` / `rustc` / test log root-cause fixes |
| **Synctank** | `build_content_pipeline_batch(items, pipeline="synctank")` | Release notes & technical doc synthesis |
| **Metaspace** | `build_content_pipeline_batch(items, pipeline="metaspace")` | Knowledge-graph entity & cross-link extraction |
| **3JSE** | `build_content_pipeline_batch(items, pipeline="3jse")` | WebGL/Three.js scene specs & shader reviews |

### Example: Submit an overnight multi-pipeline batch under the $200/mo cap

```python
from pathlib import Path
from soma.anthropic_bridge import (
    AnthropicCloudClient,
    MonthlyBudgetGuard,
    build_bobbin_shader_batch,
    build_build_triage_batch,
    build_content_pipeline_batch,
    build_kaleidoscope_compat_batch,
    write_batch_jsonl,
)

guard = MonthlyBudgetGuard(
    Path.home() / ".soma" / "anthropic_budget.json",
    monthly_cap_usd=200.0,
)
client = AnthropicCloudClient(budget_guard=guard)

requests = []
requests.extend(
    build_bobbin_shader_batch([
        {"id": "bobbin-ldg", "name": "saxpy_sm86", "arch": "sm_86", "issue": "LDG offset limit"}
    ])
)
requests.extend(
    build_kaleidoscope_compat_batch([
        {"id": "kaleido-ro", "name": "ResizeObserver", "spec": "css-resize-observer-1", "error": "missing borderBoxSize"}
    ])
)
requests.extend(
    build_build_triage_batch([
        {"id": "triage-bobbin", "crate": "crates/sex-bobbin", "command": "cargo test", "exit_code": 101, "stderr": "E0308"}
    ])
)
requests.extend(build_content_pipeline_batch([{"id": "sync-1", "title": "Nightly Digest", "content": "..."}], pipeline="synctank"))
requests.extend(build_content_pipeline_batch([{"id": "meta-1", "title": "Graph Sync", "content": "..."}], pipeline="metaspace"))
requests.extend(build_content_pipeline_batch([{"id": "3jse-1", "title": "Stage PBR", "scene": "stage", "target_fps": 120}], pipeline="3jse"))

# Optional: inspect or archive the exact JSONL payload
jsonl_path = write_batch_jsonl(requests, Path.home() / ".soma" / "batches" / "overnight.jsonl")
print("Wrote:", jsonl_path)

# Submit (checks 50%-off estimated batch cost against $200/mo cap)
batch = client.submit_batch(requests)
print("Submitted batch:", batch["id"], batch["processing_status"])

# Later: poll status and record 50%-off actual usage when processing_status == "ended"
status = client.poll_batch(batch["id"])
if status.get("processing_status") == "ended":
    results = client.fetch_batch_results(status.get("results_url") or batch["id"], record_budget=True)
    print("Completed items:", len(results))
    print("Updated budget:", guard.get_month_summary())
```

---

## 5. Run the Test Suite

```zsh
PYTHONPATH=/Users/xmacbookm5/Projects/soma/macq-src/packages/soma-contract:/Users/xmacbookm5/Projects/soma/macq-src/packages/soma-harness \
  /Users/xmacbookm5/Projects/soma/soma-sleep/.venv-sleep/bin/python -m pytest -v \
  /Users/xmacbookm5/Projects/soma/macq-src/packages/soma-harness/tests/test_anthropic_bridge.py
```
