# soma-harness

The thin Soma harness. It owns a `.soma` bundle and does five things:

1. **Epochs.** Immutable `epochs/epoch_NNNN.toml` files and one atomic `manifest.toml` pointer. Promote flips forward, rollback flips back; nothing is ever edited or deleted.
2. **Gate.** A craft is staged, scored against the bare base by an external verifier, and promoted only on a passing receipt for that exact craft on that exact base.
3. **Crafts and handbooks.** Hash-verified loading, hard routing of crafts by keyword and domain, exact lookups from handbooks.
4. **Memory.** An append-only experience log that ties each turn to the epoch and craft that produced it and to verifier verdicts, plus a file-based skills store.
5. **Models.** Routing to local OpenAI-compatible endpoints by role, with failover.

```
pip install -e packages/soma-contract -e "packages/soma-harness[dev]"
pytest packages/soma-harness

soma init my.soma --name my --base-id mlx-community/SomeModel-4bit --base-path ~/models/SomeModel-4bit
soma status -C my.soma
soma promote path/to/name.craft -C my.soma \
    --verifier "python -m evals.run --endpoint {endpoint} --model {model} --seed {seed} --out {out}" \
    --baseline http://127.0.0.1:8080/v1 --candidate http://127.0.0.1:8081/v1
soma rollback -C my.soma
```

Endpoints go in `<bundle>/models.toml`:

```toml
[[models]]
name = "local"
base_url = "http://127.0.0.1:8080/v1"
model = "default"
roles = ["chat", "code"]
kind = "zebra"               # zebra | mlx_lm | openai (default): how the server mounts a craft
```

- `zebra` (the default backend for crafts): crafts are mounted by hash. Start the server with each craft under its
  hash, `zebra serve BASE.gguf --craft <hash>=<craft dir>` (`soma.models.zebra_serve_args` builds the line), and the
  harness sends `"crafts": [{"id": "<hash>", "scale": 1.0}]`. It first checks `/v1/models` that the server holds
  that hash.
- `mlx_lm`: `mlx_lm.server`, the cross-check. The harness sends the craft's adapter folder in `"adapters"`.
- `openai`: any other server. Crafts are never sent to it.

## Running on a small machine plus cloud

The harness never loads weights itself, so it runs anywhere. What needs memory is the model server you point it at.

- **Pick a small base as the spine.** Crafts are pinned to one base hash and only mount on a local server that holds that base, so choose a model that fits your RAM at 4-bit with room to spare. The bundle and every craft carry over unchanged to a bigger machine only if the base stays the same; a new base means new crafts.
- **Use cloud endpoints for heavy roles.** Any OpenAI-compatible API works. Give it its own role (for example `plan` or `teacher`) and keep the key in an environment variable. Crafts are never sent to an endpoint of kind `openai`.
- **Gate with one server at a time.** Serve the bare base, run a promotion once, and keep the baseline report it saves under `staging/reports/`. Later promotions reuse it with `--baseline-report`, so only the candidate server needs to be up. A baseline is valid for one base hash and one suite hash.

```toml
[[models]]
name = "local-small"
base_url = "http://127.0.0.1:8080/v1"
roles = ["chat", "code"]

[[models]]
name = "cloud"
base_url = "https://api.example.com/v1"
model = "some-large-model"
roles = ["plan", "teacher"]
api_key_env = "CLOUD_API_KEY"
```

## Limits in v0.1

- You start the model servers. For a gate you need two endpoints: the bare base, and the base with the candidate craft loaded.
- One LoRA per request. If no endpoint is of kind `zebra` or `mlx_lm`, requests run on the bare base and the log records which craft would have been routed.
- Craft routing is keyword and domain matching; embedding triggers are not used yet.
- No training loop, no live fast-weights, no hub client.
