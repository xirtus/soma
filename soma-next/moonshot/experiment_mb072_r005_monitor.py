"""MB072 r005. Independent paired fits. Only the twelve monitor prompts can choose scale."""
import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

import torch
import transformers
import experiment_mb072_r004_paired_replay as prev

REV = "488639f1ff808d1d3d0ba301aef8c11461451ec5"
ARMS = {"uniform22": (22, (1.,)), "short6": (6, (1.,)), "scaled22": (22, (.5, .75, 1.))}
FRESH_RUST = {
    "windows": """pub fn rising_runs(values: &[i64]) -> Vec<usize> {
    let mut starts = Vec::new();
    if !values.is_empty() { starts.push(0); }
    for (i, pair) in values.windows(2).enumerate() {
        if pair[1] <= pair[0] { starts.push(i + 1); }
    }
    starts
}""",
    "bucket": """use std::collections::BTreeMap;
pub fn group(items: &[(u16, usize)]) -> BTreeMap<u16, usize> {
    let mut counts = BTreeMap::new();
    for &(key, size) in items {
        let total = counts.entry(key).or_insert(0usize);
        *total = total.saturating_add(size);
    }
    counts
}""",
    "ticket": """use std::sync::atomic::{AtomicU64, Ordering};
pub struct Ticket(AtomicU64);
impl Ticket {
    pub fn claim(&self, limit: u64) -> Option<u64> {
        self.0.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v|
            if v < limit { Some(v + 1) } else { None }).ok()
    }
}""",
    "decode": """pub fn parse_dims(s: &str) -> Option<(usize, usize)> {
    let (w, h) = s.trim().split_once('x')?;
    let width = w.parse::<usize>().ok()?;
    let height = h.parse::<usize>().ok()?;
    width.checked_mul(height).filter(|&area| area > 0)?;
    Some((width, height))
}""",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fresh(previous):
    """3 binary operations × 3 new ordered suffix pairs × 4 constants."""
    seen = {tuple(t["targets"]) for split in previous.values() for t in split}
    out = []
    for prefix, sign, binary in (("A", "+", "ADD"), ("S", "-", "SUB"), ("P", "*", "MUL")):
        for suffix, opcode in (("|", "ABS"), ("<", "MINK"), (">", "MAXK")):
            for shift, bound in ((3, 9), (5, 13), (7, 11), (8, 17)):
                name = f"calc_{600 + len(out)}"
                expr = f"((in0 {sign} in1) + {shift}.0)"
                if suffix == "|":
                    expr, arg = f"abs({expr})", ""
                elif suffix == "<":
                    expr, arg = f"min({expr}, {bound}.0)", f", {bound}.0"
                else:
                    expr, arg = f"max({expr}, -{bound}.0)", f", -{bound}.0"
                targets = []
                for a, b in prev.PROBES:
                    y = {"A": a+b, "S": a-b, "P": a*b}[prefix] + shift
                    targets.append({"|": abs(y), "<": min(y, bound), ">": max(y, -bound)}[suffix])
                code = (f"soma_ir {name} {{\n  LD r0, in0\n  LD r1, in1\n  {binary} r2, r0, r1\n"
                        f"  ADDK r3, r2, {shift}.0\n  {opcode} r4, r3{arg}\n  RET r4\n}}")
                case = dict(name=name, shape=prefix+"+"+suffix, targets=targets, code=code,
                            prompt=f"Compile soma_ir {name} returning {expr}.", edge=True)
                if tuple(targets) in seen or prev.verify(code, case) != "pass":
                    raise ValueError(name)
                seen.add(tuple(targets))
                out.append(case)
    random.Random(720500).shuffle(out)
    return out


@torch.no_grad()
def lock(params, arm, seed, check):
    # All scales originate from the same FP32 snapshot. Never multiply both factors.
    originals = {k: t.detach().clone() for k, t in params.items()}
    attempts = []
    for scale in ARMS[arm][1]:
        start = prev.stamp()
        blob = prev.serialize({k: t*scale if k.endswith(".A") else t for k, t in originals.items()},
                              dict(model=prev.MODEL, revision=REV, arm=arm, seed=str(seed),
                                   step=str(ARMS[arm][0]), applied_scale=str(scale),
                                   format="soma.mb072.int8.v1", base="simulated_q4_group64_bf16"))
        prev.restore_int8(params, blob)
        packed = prev.stamp()
        monitor = check() if arm == "scaled22" else None
        attempts.append(dict(scale=scale, bytes=len(blob), sha256=digest(blob), monitor=monitor,
                             pack_reload_s=packed-start, monitor_s=prev.stamp()-packed))
        if monitor is None or monitor["hits"] == monitor["n"] == 12:
            break
    return blob, attempts  # If none passes, fallback to unscaled; gate still requires monitor.


def fit(model, modules, basis, encoded, seed, arm, check):
    start = prev.stamp()
    adapter = prev.Adapter(modules, basis, seed)
    try:
        params = adapter.params
        opt = torch.optim.AdamW(params.values(), lr=prev.LR, weight_decay=1e-4)
        rows = []
        for step in range(ARMS[arm][0]):
            if step % 6 == 0:
                plan = prev.choose(model, encoded, params, "uniform", seed, step//6)
            off = (step % 6)*4
            batch = plan["order"][off:off+4]
            opt.zero_grad(set_to_none=True)
            loss = prev.losses(model, encoded, batch).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True)
            opt.step()
            prev.project(params, basis)
            rows.append(dict(batch=batch, loss=loss.item(), tokens=int((encoded[1][batch] != -100).sum())))
        trained = prev.stamp()
        blob, attempts = lock(params, arm, seed, check)
    finally:
        adapter.close()
    end = prev.stamp()
    return blob, dict(arm=arm, seed=seed, steps=rows, attempts=attempts,
                      fp32_bytes=sum(p.numel()*p.element_size() for p in params.values()),
                      train_setup_s=trained-start, selection_and_serialization_s=end-trained,
                      fit_s=end-start, scale=attempts[-1]["scale"], bytes=len(blob), sha256=digest(blob))


def verdict(runs):
    out = {}
    for arm in ARMS:
        selected = [r for r in runs if r["arm"] == arm]
        passed = len(selected) == 3 and all(
            r["confirmation"]["hits"] == r["confirmation"]["n"] == 36
            and all(prev.preserved(r["rust"][k]) for k in ("fresh", "exposed"))
            and (arm != "scaled22" or r["attempts"][-1]["monitor"]["hits"] == 12)
            for r in selected)
        out[arm] = dict(quality_and_preservation=passed, median_fit_s=statistics.median(
            r["fit_s"] for r in selected), median_ready_s=statistics.median(r["ready_s"] for r in selected))
        speedup = out["uniform22"]["median_ready_s"]/out[arm]["median_ready_s"]
        out[arm].update(speedup=speedup, faster_and_preserved=passed and speedup > 1)
    return out


def run(seed, path):
    begin = prev.stamp()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = prev.fixture(7203)
    test = fresh(data)
    data.pop("validation")
    suites = dict(exposed=prev.eval_gate.HELD_OUT_DOMAINS, fresh=FRESH_RUST)
    record = dict(experiment="MB072_r005", seed=seed, model=prev.MODEL, revision=REV,
                  torch=torch.__version__, transformers=transformers.__version__, gpu=torch.cuda.get_device_name(),
                  sources={p.name:digest(p.read_bytes()) for p in map(Path, (__file__,prev.__file__,prev.eval_gate.__file__))},
                  reused_r004_seed=7203, **data, confirmation=test, probes=prev.PROBES,
                  confirmation_sha256=digest(json.dumps(test, sort_keys=True).encode()), rust=suites,
                  protocol=ARMS, lr=prev.LR, rank=prev.RANK, layers=prev.LAYERS, system=prev.SPEC,
                  gate="Each arm separately requires 36/36 VM exact on 35 probes across all three paired seeds, "
                       "both Rust suites <=+0.25% geometric PPL and <=+1% each domain. Scaled requires first "
                       "12/12 monitor in order .5, .75, 1 else unscaled failure. Speed win also needs lower "
                       "median ready time than uniform22. No selection by confirmation or Rust.",
                  timing="Ready includes shared Q4 simulation, encoding and basis once per standalone fit plus "
                         "optimizer setup, training, INT8 roundtrip and all scale checks. Model load, warmup, "
                         "blind audit and logging excluded from ready. Job wall includes these through final audit.",
                  runs=[], status="INCOMPLETE")
    prev.save(path, record)
    opts = dict(revision=REV, local_files_only=True)
    tok = transformers.AutoTokenizer.from_pretrained(prev.MODEL, padding_side="left", **opts)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    torch.manual_seed(seed)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        prev.MODEL, dtype=torch.bfloat16, **opts).cuda().eval().requires_grad_(False)
    start = prev.stamp()
    record["load_and_init_s"] = start-begin
    record["q4_tensors"] = prev.quantize_spine_asym_4bit_inplace(model)
    modules = prev.projections(model)
    def tokenize(texts):
        return {k: tok(v, return_tensors="pt", truncation=True, max_length=256).input_ids.cuda()
                for k, v in texts.items()}
    encoded = prev.encode(tok, data["train"], model.device)
    basis = prev.basis_for(model, modules, tokenize(prev.eval_gate.TRAIN_DOMAINS).values())
    record["shared_s"] = prev.stamp()-start
    def monitor():
        return prev.evaluate(model, tok, data["monitor"])
    start = prev.stamp()
    record["stock_monitor"] = monitor()
    fit(model, modules, basis, encoded, seed+999, "short6", monitor)
    record["warmup_s"] = prev.stamp()-start
    blobs = []
    for offset in range(3):
        order = list(ARMS)
        for arm in order[offset:]+order[:offset]:
            blob, row = fit(model, modules, basis, encoded, seed+offset, arm, monitor)
            blobs.append(blob)
            row["ready_s"] = record["shared_s"]+row["fit_s"]
            record["runs"].append(row)
            prev.save(path, record)
    record["status"] = "LOCKED"
    prev.save(path, record)
    start = prev.stamp()
    ids = {k: tokenize(v) for k, v in suites.items()}
    base = {k: prev.drift_nll(model, v) for k, v in ids.items()}
    record["base_nll"] = base
    record["stock_confirmation"] = prev.evaluate(model, tok, test)
    record["stock_audit_s"] = prev.stamp()-start
    for row, blob in zip(record["runs"], blobs, strict=True):
        start = prev.stamp()
        if digest(blob) != row["sha256"]:
            raise ValueError("invalid adapter identity")
        adapter = prev.Adapter(modules, basis, row["seed"])
        try:
            prev.restore_int8(adapter.params, blob)
            row["confirmation"] = prev.evaluate(model, tok, test)
            row["nll"] = {k: prev.drift_nll(model, v) for k, v in ids.items()}
            row["rust"] = {k: prev.drift(base[k], row["nll"][k]) for k in ids}
        finally:
            adapter.close()
        row["audit_s"] = prev.stamp()-start
        prev.save(path, record)
    record.update(status="COMPLETE", verdict=verdict(record["runs"]), job_wall_s=prev.stamp()-begin,
                  peak_cuda_bytes=torch.cuda.max_memory_allocated())
    prev.save(path, record)
    print(json.dumps(record["verdict"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=72050)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.seed, args.out)
