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
adapter_param = "adapters"   # only if your server can take a LoRA path per request; otherwise omit
```

## Limits in v0.1

- You start the model servers. For a gate you need two endpoints: the bare base, and the base with the candidate craft loaded.
- One LoRA per request. If no endpoint has `adapter_param`, requests run on the bare base and the log records which craft would have been routed.
- Craft routing is keyword and domain matching; embedding triggers are not used yet.
- No training loop, no live fast-weights, no hub client.
