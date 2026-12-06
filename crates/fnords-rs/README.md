# fnords-rs

Fnords in Rust: the recipe runner, quality gates, `.craft` packaging, receipts and REAP
expert pruning. Model math (quantization, DWQ, LoRA, forward passes) plugs in as stages.
The Python package (`packages/mlx-recover`) is unchanged and stays the reference.

```
cargo run -p fnords-rs -- plan packages/mlx-recover/recipes/granite-1b-a400m-reap.yaml
fnords run <recipe> [--workdir D] [--force] [--until ID]
fnords status <recipe> [-v]        fnords compare <recipe>
fnords verify <x.craft>            fnords receipt --craft X --baseline A.json --candidate B.json [--write]
fnords reap-apply <model> <reap.json> --out <dir>
```

## Same runs as Python

Recipes, stage ids, plans and digests are byte-identical to the Python runner
(`tests/parity.rs` checks all shipped recipes), and `state.json` has the same layout. So a
run started by either implementation can be resumed, inspected (`status`, `compare`) or
packaged by the other.

## Writing a stage

```rust
impl fnords::Stage for MyStage {
    fn run(&self, ctx: &mut Context, plan: &Plan) -> anyhow::Result<serde_json::Value> {
        let StageConfig::RecoverDwq(cfg) = &plan.stage else { unreachable!() };
        let input = ctx.model_path(&plan.model);          // "base" or <workdir>/stages/<id>/model
        let out = ctx.stage_dir(&plan.id)?.join("model");  // models you produce go here
        let teacher = ctx.result(plan.teacher.as_ref().unwrap()); // what teacher_dump returned
        Ok(json!({"model": out}))
    }
}
```

Register it in `src/stages/mod.rs`. Results the packager reads: `quantize_mixed` returns
`bits_per_weight`; `recover_lora` returns `adapter`, a folder with `adapters.safetensors`
and `adapter_config.json` in mlx-lm layout (or `null` when discarded). A failed check
returns `Err(GateFailed(..).into())`; the runner records `gate_failed` and stops.

Forward passes come through the traits in `src/backend.rs`: `Measure` (gate metrics:
`ppl`, `kl`, `top1_agreement`) and `ExpertProbe` (REAP saliency per MoE layer). Without a
`Measure`, gates still run `eval_cmd` and the eval `suite`, and any threshold that needs a
missing metric fails rather than passing silently.

## Gates and receipts

`validate_gate` ports the Python checks exactly (thresholds, `eval_cmd`, the suite served
over an OpenAI-compatible endpoint, the contract's gate rule on suite metrics). `suite:
{evals: smoke}` runs the repo's coding eval suite (`evals/soma-eval run --smoke`, found by
walking up from the working directory or the source tree, or `SOMA_EVALS`); `cmd:` runs any
other report-writing command. `server:` is `mlx_lm` (default, `python3 -m mlx_lm server`),
`zebra` (`zebra serve <model>`, `ZEBRA_BIN`) or an argv with `{model}`, `{port}`, `{adapter}`;
`FNORDS_SERVER` overrides it. Each suite gate records `eval_report_hash`, the report's content
hash, which is also what the receipt names as `results.candidate_report`. `tests/eval_gate.rs`
runs the real `soma-eval --smoke` (and `cargo test` of every task) through a gate: a candidate
with wiped weights is rejected, a good one passes and is packaged with a matching receipt.

`package` writes `<name>.craft/` (`craft.toml`, `adapters/`, `recipe.json`) and `base.json`,
hashes with soma-core, and verifies the craft before returning. New in the Rust port: when
the gate that covers the shipped model ran the suite against a baseline gate that also ran
it, a self-attested `soma.receipt/0.1` goes into `receipts/` (outside the craft hash, as
the contract says). `tests/e2e.rs` runs a whole recipe with fake model stages and checks the
craft and receipt with the Python `soma_contract` verifier.

## REAP

Saliency (mean of `gate_value * ||expert_output||` over routed tokens) needs a forward pass
and comes from an `ExpertProbe`. The rest is pure Rust over memory-mapped safetensors:
keep the top experts per layer, slice every expert tensor and the router's rows on the
expert axis (float or MLX-quantized `weight`/`scales`/`biases`), and fix `config.json`.
Supports the MLX layouts of Qwen3-MoE and Granite-MoE. `fnords reap-apply` applies a
`reap.json` measured by the Python port.

With `--features mlx` the probe is `mlx::moe::MlxExpertProbe`, so `reap_prune` runs end to
end in Rust: the shared model (`mlx/model.rs`) runs both MoE layouts (`mlx/moe.rs`), float
or affine-quantized, and a recorder collects the statistics over the same calibration
batches as Python. `scripts/reap_parity.sh` checks it against the Python stage on tiny
random models of both layouts (float, a 7-batch subset, and 4-bit quantized): the same
experts kept in every layer, saliencies within 1e-7 relative, pruned weights byte-identical.
`reap.json` lists layers first to last (the Python stage used to write them last to first).

Licence: Apache-2.0, like Fnords.
