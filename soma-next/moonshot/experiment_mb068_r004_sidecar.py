"""Paired MB-068 ablations with per-arm JSON checkpoints. No packed inference.

Each arm reconstructs directly from identical original BF16 MLP weights. Q4
attention is shared except in BF16. All held-out text is evaluation only.
The historical 3.4033 used AWQ, 4 Q4 boundary layers and an attention mask.
Here "rms" uses its exact Lloyd function with no such policy changes.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch
import experiment_wave21_14b_mb024_mb060_unified_and_sub3bit as w21
import experiment_wave22_multimodal_sidecar_crossarch_and_ncm_organs as w22
import experiment_mb062_mb063_mb064_mb066_r002_trellis_lloyd_w2a4 as w12

PROSE = {
    "marsh": "At low tide, the water retreated from the boardwalk and left small pools between the reeds. A heron stood still beside one pool. Its reflection broke into pieces when a crab pushed through the mud. We waited until the bird had flown before measuring the depth of the channel.",
    "archive": "The town archive keeps its oldest maps in shallow drawers. Each map has a paper sleeve with the date, the name of the surveyor, and a short description of the boundaries. When two editions disagree, the librarian brings both to the table and asks visitors to compare the notes in the margins.",
    "clock": "A pendulum clock in the hallway began to lose several minutes each week. The owner checked the hands for friction and found no sign of wear. After a carpenter leveled the shelf, the ticking became regular again. The clock still needed a small adjustment at the end of winter.",
}
ARMS = ("bf16", "q4", "centered", "legacy", "overwrite", "rms", "rms_residual",
        "edge", "edge_residual", "edge_gain")
BUDGET = 2.66  # per MLP weight, joint across all layers
SCOPE = ("Projection estimates only. No packed inference. Excludes embeddings, head, "
         "biases, norms, alignment, framing and KV. 4.5 bpp Q4; 2-bit indices + "
         "two FP16 fields/group of 64 for centered or one for RMS, four FP32 "
         "centroids per matrix. FP16 sidecar values, uint16 column IDs and uint32 "
         "row pointers. Original helpers compute group fields in float32. "
         "Residual variants spend at most 2.66 bpp across all MLPs including edges. "
         "Gain fits one float32 scalar per quantized MLP matrix from weights only.")


def score(model, tok):
    result = {}
    for prefix, corpus in (("rust", w22.eval_gate.HELD_OUT_DOMAINS), ("prose", PROSE)):
        rows = {}
        for label, text in corpus.items():
            ids = tok(text, return_tensors="pt").input_ids.to(model.device)
            loss = model(input_ids=ids, labels=ids, use_cache=False).loss.item()
            if not math.isfinite(loss):
                raise ValueError(f"nonfinite loss on {label}")
            rows[label] = dict(tokens=ids.numel() - 1, nll=loss)
        tokens = sum(r["tokens"] for r in rows.values())
        result[prefix] = dict(slices=rows, tokens=tokens,
                              token_nll=sum(r["tokens"] * r["nll"] for r in rows.values()) / tokens,
                              macro_ppl=math.exp(sum(r["nll"] for r in rows.values()) / len(rows)))
    return result


def csr_bits(w):
    if w.shape[1] > 65536 or w.numel() >= 2**32:
        raise ValueError("CSR index width exceeded")
    return 32 * (w.shape[0] + 1)


def residual_rate(entries, n_mlp, edge):
    # Reserve per-matrix metadata, then floor each allocation separately.
    base = sum(4.5 * w.numel() if boundary and edge else
               2.25 * w.numel() + 128 + csr_bits(w) for _, boundary, w, _ in entries)
    eligible = sum(w.numel() for _, boundary, w, _ in entries if not (boundary and edge))
    if base >= BUDGET * n_mlp or not eligible:
        raise ValueError("No residual capacity")
    return (BUDGET * n_mlp - base) / (32 * eligible)


def repair_residual(w, q, k):
    # A direct sparse residual on the largest actual weight errors, not largest
    # magnitudes. topk selects exactly k entries even in the presence of ties.
    diff = (w.float() - q.float()).flatten()
    indices = diff.abs().topk(k, sorted=False).indices
    fixed = q.float().flatten().clone()
    fixed[indices] += diff[indices].half().float()
    return fixed.view_as(w).to(w.dtype)


def legacy(w, overwrite):
    # Faithfully keep the Wave 22 fit. Compare overwriting the outlier slots
    # after BF16 reconstruction, with no change to the learned centroids.
    q, _ = w22.quantize_hadamard_2bit_with_0p5pct_sidecar(w)
    original = w22.fwht_block64(w.float())
    abs_w = original.abs()
    cutoff = abs_w.flatten().topk(max(1, int(w.numel() * .005)), sorted=False).values.min()
    mask = abs_w >= cutoff
    rotated = w22.fwht_block64(q.float())
    if overwrite:
        rotated = torch.where(mask, original.half().float(), rotated)
        q = w22.fwht_block64(rotated).to(w.dtype)
        rotated = w22.fwht_block64(q.float())
    count = mask.sum().item()
    err = ((rotated - original).square() * mask).sum().item()
    return q, count, err


def quantize(arm, w, boundary, H, rate):
    n = w.numel()
    if arm == "q4" or (arm.startswith("edge") and boundary):
        return w22.quantize_asym_q4_g64(w).to(w.dtype), 4.5 * n, 0, 0.
    if arm == "centered":
        return w21.quantize_hadamard_lloyd2bit_g64(w), 2.5 * n + 128, 0, 0.
    if arm in ("legacy", "overwrite"):
        q, count, err = legacy(w, arm == "overwrite")
        return q, 2.5 * n + 128 + csr_bits(w) + 32 * count, count, err
    q = w12.quantize_lloyd_max_hadamard_2bit(w, H, salience=None, awq_alpha=0.)
    bits = 2.25 * n + 128
    if arm.endswith("_residual"):
        count = int(rate * n)
        return repair_residual(w, q, count), bits + csr_bits(w) + 32 * count, count, 0.
    if arm == "edge_gain":
        scale = w.float().norm() / q.float().norm().clamp_min(1e-12)
        q = (q.float() * scale).to(w.dtype)
        bits += 32
    return q, bits, 0, 0.


def apply(arm, entries, H, attn):
    n = sum(w.numel() for _, _, w, _ in entries)
    rate = residual_rate(entries, n, arm.startswith("edge")) if arm.endswith("_residual") else 0
    stats = []
    for name, boundary, w, target in entries:
        q, bits, count, masked_sse = quantize(arm, w, boundary, H, rate)
        target.copy_(q)
        d = q.float() - w.float()
        energy, sse, norm, bias = torch.stack([
            w.float().square().sum(), d.square().sum(), q.float().square().sum(), d.sum()
        ]).tolist()
        stats.append(dict(name=name, bits=bits, entries=count, energy=energy, sse=sse,
                          reconstructed_energy=norm, error_sum=bias, masked_sse=masked_sse,
                          nmse=sse / max(energy, 1e-20)))
    sums = {k: sum(s[k] for s in stats) for k in ("bits", "entries", "energy", "sse",
            "reconstructed_energy", "error_sum", "masked_sse")}
    if rate and sums["bits"] > BUDGET * n:
        raise AssertionError("Residual budget exceeded")
    return dict(mlp_bpp=sums["bits"] / n, projection_bpp=(4.5 * attn + sums["bits"]) / (n + attn),
                sidecar_entries=sums["entries"], fraction=sums["entries"] / n,
                nmse=sums["sse"] / sums["energy"], bias=sums["error_sum"] / n,
                norm_ratio=math.sqrt(sums["reconstructed_energy"] / sums["energy"]),
                masked_mse=sums["masked_sse"] / sums["entries"] if arm in ("legacy", "overwrite") else None,
                matrices=stats)


def checkpoint(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


@torch.no_grad()
def run(args):
    torch.manual_seed(args.seed)
    model = w22.AutoModelForCausalLM.from_pretrained(
        w22.HOST_3B, dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True).eval()
    tok = w22.AutoTokenizer.from_pretrained(w22.HOST_3B)
    layers = model.model.layers
    entries = []
    for i, layer in enumerate(layers):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            weight = getattr(layer.mlp, proj).weight
            entries.append((f"{i}.{proj}", i < 2 or i >= len(layers)-2, weight.clone(), weight))
    attention = [getattr(layer.self_attn, proj).weight for layer in layers
                 for proj in ("q_proj", "k_proj", "v_proj", "o_proj")]
    attn = sum(w.numel() for w in attention)
    n = sum(w.numel() for _, _, w, _ in entries)
    metadata = dict(experiment="MB-068_r004", seed=args.seed, model=w22.HOST_3B,
                    revision=getattr(model.config, "_commit_hash", None), torch=str(torch.__version__),
                    gpu=torch.cuda.get_device_name(), scope=SCOPE, mlp_params=n, attn_params=attn,
                    arms=args.arms, prose=PROSE, rust=w22.eval_gate.HELD_OUT_DOMAINS,
                    source_sha256={Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                   for p in (__file__, w21.__file__, w22.__file__, w12.__file__)})
    report = dict(metadata=metadata, results={}, complete=False)
    if args.out.exists():
        report = json.loads(args.out.read_text())
        if report["metadata"] != metadata:
            raise ValueError("Incompatible checkpoint. Choose a different --out.")
    H = w12.build_hadamard(64, model.device)
    results = report["results"]
    for arm in ARMS:
        if arm == "q4":
            for weight in attention:
                weight.copy_(w22.quantize_asym_q4_g64(weight))
        if arm not in args.arms or arm in results:
            continue
        torch.cuda.synchronize()
        start = time.perf_counter()
        data = (dict(mlp_bpp=16, projection_bpp=16) if arm == "bf16" else apply(arm, entries, H, attn))
        data.update(score(model, tok))
        data["elapsed_s"] = time.perf_counter() - start
        data["rust_gate"] = data["rust"]["macro_ppl"] <= 2.35 and data["projection_bpp"] <= 3.05
        if "q4" in results:
            data["delta_token_nll_vs_q4"] = {k: data[k]["token_nll"] - results["q4"][k]["token_nll"]
                                            for k in ("rust", "prose")}
        results[arm] = data
        report["complete"] = set(results) == set(args.arms)
        checkpoint(args.out, report)
        print(arm, "rust/prose macro PPL", data["rust"]["macro_ppl"], data["prose"]["macro_ppl"],
              "projection bpp", data["projection_bpp"], "NMSE", data.get("nmse"),
              "rust gate", data["rust_gate"], flush=True)


@torch.no_grad()
def smoke(seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    H = w12.build_hadamard(64, torch.device("cpu"))
    w = torch.randn(64, 1024).bfloat16()
    torch.testing.assert_close(w22.fwht_block64(w.float()), (w.float().reshape(-1, 64) @ H).view_as(w))
    q, old_count, old_err = legacy(w, False)
    torch.testing.assert_close(q, w22.quantize_hadamard_2bit_with_0p5pct_sidecar(w)[0], rtol=0, atol=0)
    _, count, new_err = legacy(w, True)
    assert old_count == count and new_err < old_err
    original = w.clone()
    entries = [(str(i), i == 0, w, torch.empty_like(w)) for i in range(8)]
    results = {arm: apply(arm, entries, H, 1) for arm in ARMS[1:]}
    assert torch.equal(original, w)
    for base in ("rms", "edge"):
        sparse = results[base + "_residual"]
        assert 2.65 < sparse["mlp_bpp"] <= BUDGET
        assert sparse["nmse"] < results[base]["nmse"]
    assert results["legacy"]["mlp_bpp"] == results["overwrite"]["mlp_bpp"]
    assert len(set(PROSE.values()) | set(w22.eval_gate.HELD_OUT_DOMAINS.values())) == 7
    print("CPU smoke PASS. Masked MSE", old_err / count, "->", new_err / count,
          "synthetic BF16", {k: round(v["nmse"], 6) for k, v in results.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=68)
    parser.add_argument("--out", type=Path, default=Path("/tmp/mb068_r004_results.json"))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        smoke(args.seed)
    else:
        run(args)
