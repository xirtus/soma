"""Wave 21 MB-060 only. Quantize then reconstruct into BF16, no packed inference."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import time

GIB = 1 << 30
BPP = {4: 4.5, 3: 3.25, 2: 2.125}


def plan(model):
    yield model.model.embed_tokens.weight, 4
    if model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr():
        yield model.lm_head.weight, 4
    layers = model.model.layers
    for i, block in enumerate(layers):
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            yield getattr(block.self_attn, name).weight, 4
        yield block.mlp.down_proj.weight, 3
        bits = 3 if i in (0, 1, len(layers) - 1) else 2
        yield block.mlp.gate_proj.weight, bits
        yield block.mlp.up_proj.weight, bits


def footprint(counts, luts, other_bytes):
    nominal = sum(BPP[b] * n for b, n in counts.items())
    # Alternative layout: fp16 min/scale or mean/std per group plus one
    # four-entry float32 Lloyd codebook per 2-bit matrix. No headers.
    explicit = sum((b + 32 / 64) * n for b, n in counts.items()) / 8
    return dict(params_by_bits=dict(counts), unmodified_bytes=other_bytes,
                assumed_bpp=BPP, nominal_bpp=nominal / sum(counts.values()),
                wave21_estimated_gib=nominal / 8 / GIB,
                fp16_group_metadata_estimated_gib=(explicit + luts * 16 + other_bytes) / GIB,
                lloyd_codebooks=luts)


def gate(size, passed):
    return "KEEP" if size <= 4.30 and passed >= 7 else "KILL"


def inventory(model):
    counts = Counter()
    total = 0
    for p in model.parameters():
        counts[str(p.dtype)] += p.numel()
        total += p.numel() * p.element_size()
    return dict(params_by_dtype=dict(counts), parameter_bytes=total, parameter_gib=total / GIB)


def simulate(model, wave):
    quantizers = {4: wave.quantize_asym_q4_g64, 3: wave.quantize_hadamard_3bit_g64,
                  2: wave.quantize_hadamard_lloyd2bit_g64}
    counts = Counter()
    seen = set()
    luts = 0
    with wave.torch.no_grad():
        for weight, bits in plan(model):
            if weight.data_ptr() in seen or weight.shape[-1] % 64:
                raise ValueError("Unexpected weight alias or incomplete group")
            seen.add(weight.data_ptr())
            counts[bits] += weight.numel()
            luts += int(bits == 2)
            # Q4 is group-local. Limit embedding scratch space, but preserve
            # per-matrix Lloyd fitting on complete gate/up projections.
            chunks = weight.split(2048) if bits == 4 else (weight,)
            for chunk in chunks:
                chunk.copy_(quantizers[bits](chunk))
    other = sum(p.numel() * p.element_size() for p in model.parameters() if p.data_ptr() not in seen)
    return footprint(counts, luts, other)


def run():
    import experiment_wave21_14b_mb024_mb060_unified_and_sub3bit as wave
    torch = wave.torch
    device = torch.device("cuda:0")
    wave.ensure_rustc()
    tasks = wave.ttca_gate.get_frozen_suite()
    ids = [t.task_id for t in tasks]
    if len(ids) != 12 or len(set(ids)) != 12:
        raise ValueError("Expected 12 unique frozen tasks")
    report = dict(experiment="MB-060_r002", model=wave.GIANT_14B, gpu=torch.cuda.get_device_name(0),
                  torch_version=torch.__version__, packed_inference=False, phases={})

    def measure(label, operation):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = operation()
        torch.cuda.synchronize()
        metrics = dict(seconds=time.perf_counter() - start,
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       peak_allocated_gib=torch.cuda.max_memory_allocated() / GIB,
                       end_allocated_bytes=torch.cuda.memory_allocated())
        report["phases"][label] = metrics
        print(label, metrics, flush=True)
        return result

    tok = wave.AutoTokenizer.from_pretrained(wave.GIANT_14B)
    model = measure("load", lambda: wave.AutoModelForCausalLM.from_pretrained(
        wave.GIANT_14B, dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": 0}
    ).eval().requires_grad_(False))

    def evaluate(label, baseline=None):
        ppl = wave.eval_ppl(model, tok, device, wave.eval_gate.HELD_OUT_DOMAINS)
        records = wave.eval_config(model, tok, device, tasks, bands=[])
        if [r.task_id for r in records] != ids:
            raise ValueError("Frozen suite changed")
        summary = wave.summarize_ttca(label, records, baseline)
        report[label] = dict(**inventory(model), ppl=ppl, ttca=summary,
                             records=[asdict(r) for r in records])
        print(label, "PPL", ppl, summary, flush=True)
        return records

    baseline = measure("bf16", lambda: evaluate("bf16"))
    size = measure("reconstruction", lambda: simulate(model, wave))
    report["estimated_packing"] = size
    print(size, flush=True)
    measure("simulated", lambda: evaluate("simulated", baseline))
    passed = report["simulated"]["ttca"]["passed"]
    report["peak_allocated_gib"] = max(p["peak_allocated_gib"] for p in report["phases"].values())
    report["gate"] = dict(max_estimated_gib=4.30, min_passed=7, total=12,
                          nominal_verdict=gate(size["wave21_estimated_gib"], passed),
                          fp16_metadata_verdict=gate(size["fp16_group_metadata_estimated_gib"], passed))
    return report


def smoke():
    from types import SimpleNamespace as NS
    projection = NS(weight=NS(data_ptr=lambda: 1))
    block = NS(self_attn=NS(**dict.fromkeys(("q_proj", "k_proj", "v_proj", "o_proj"), projection)),
               mlp=NS(gate_proj=projection, up_proj=projection, down_proj=projection))
    model = NS(model=NS(embed_tokens=projection, layers=[block] * 48), lm_head=projection)
    assert Counter(b for _, b in plan(model)) == {4: 193, 3: 54, 2: 90}
    model.lm_head = NS(weight=NS(data_ptr=lambda: 2))
    assert Counter(b for _, b in plan(model))[4] == 194
    size = footprint({4: 64, 3: 64, 2: 64}, 1, 8)
    assert size["wave21_estimated_gib"] * GIB == 79
    assert size["fp16_group_metadata_estimated_gib"] * GIB == 108
    assert gate(4.30, 7) == "KEEP" and gate(4.301, 12) == gate(4.2, 6) == "KILL"
    print("MB-060_r002 CPU smoke PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("/tmp/mb060_r002_results.json"))
    args = parser.parse_args()
    if args.smoke:
        smoke()
    else:
        result = run()
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(result["gate"], args.output)
