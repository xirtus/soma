"""MB-057_r002. Serial preview and full replay on Wave 19's lookup workload.

Only compute is timed. WAN is a bandwidth-only model with independent packed
pages and four metadata bytes per quantization group as in Wave 19. The
dequantized caches are resident. No packing, RTT, overlap or delta codec.
"""
import argparse
import json
import re
import time
from pathlib import Path
from statistics import mean

CAL = tuple(range(0, 32, 4))
TEST = tuple(range(1, 24, 2))
MBPS = 50
TOKENS = 8


def parse(text):
    # The completion is a line of Rust. Score only the first line, in full.
    m = re.fullmatch(r"([0-9]+);?", text.partition("\n")[0].strip())
    return m.group(1) if m else None


def wan_ms(size):
    return size * 8 / (MBPS * 1000)


def calibrate(rows):
    # Accept as many previews as possible with zero observed calibration
    # errors among accepted previews. Strict inequality handles tied errors.
    return min((r["entropy"] for r in rows if not r["correct"]), default=None)


def refine(preview, threshold):
    return threshold is not None and preview["entropy"] >= threshold


def summarize(rows):
    paired = [r for r in rows if r["baseline"]["correct"] and r["final_correct"]]
    stats = {"n": len(rows), "refined": sum(r["refined"] for r in rows),
             "paired_correct": len(paired)}
    for key in ("preview", "baseline"):
        stats[key + "_correct"] = sum(r[key]["correct"] for r in rows)
        for field in ("ttft_ms", "total_ms", "compute_ms"):
            stats[key + "_" + field] = mean(r[key][field] for r in rows)
    stats["final_correct"] = sum(r["final_correct"] for r in rows)
    stats["final_ms"] = mean(r["final_ms"] for r in rows)
    stats["paired_baseline_ms"] = mean(r["baseline"]["total_ms"] for r in paired) if paired else None
    stats["paired_final_ms"] = mean(r["final_ms"] for r in paired) if paired else None
    stats["paired_cut_pct"] = (100 * (1 - stats["paired_final_ms"] / stats["paired_baseline_ms"])
                               if paired else None)
    stats["preview_ttft_cut_pct"] = 100 * (1 - stats["preview_ttft_ms"] / stats["baseline_ttft_ms"])
    return stats


def combine(idx, preview, baseline, replay):
    return dict(idx=idx, expected=str(91000 + idx * 431), preview=preview,
                baseline=baseline, replay=replay, refined=replay is not None,
                final_correct=(replay or preview)["correct"],
                final_ms=preview["total_ms"] + (replay["total_ms"] if replay else 0))


def verdict(summary):
    cut = summary["paired_cut_pct"]
    keep = (summary["final_correct"] >= max(11, summary["baseline_correct"])
            and cut is not None and cut >= 40)
    return "KEEP" if keep else "KILL"


def run():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    import experiment_mb040_mb051_mb056_mb057_mb083_mb104_mb107_frontier_sweep as wave

    tok = AutoTokenizer.from_pretrained(wave.HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(
        wave.HOST_3B, dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": 0}).eval()
    wave.quantize_spine_asym_4bit_inplace(host, 64)
    layers = len(host.model.layers)
    document = "// Distributed Configuration Table:\n" + "".join(
        f"pub const CLUSTER_TOKEN_{i:02d}: u32 = {91000 + i * 431};\n" for i in range(32))
    caches = {2: DynamicCache(), 4: DynamicCache()}
    sizes = {2: 0, 4: 0}
    with torch.inference_mode():
        raw = host(input_ids=tok(document, return_tensors="pt").input_ids.cuda(),
                   use_cache=True).past_key_values
        for layer in range(layers):
            k, v = wave.get_kv_tensors(raw, layer)
            k2, v2, b2, k4, v4, _ = wave.quantize_kv_2bit_preview_and_4bit(k, v)
            caches[2].update(k2, v2, layer)
            caches[4].update(k4, v4, layer)
            sizes[2] += b2
            # Independent full page, never the difference in payload sizes.
            sizes[4] += (k.numel() + v.numel() + 1) // 2 + 4 * (
                k.numel() // k.shape[-2] + v.numel() // v.shape[-1])

    @torch.inference_mode()
    def decode(idx, bits):
        prompt = f"\n// Value of CLUSTER_TOKEN_{idx:02d} is "
        ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        generated, entropies = [], []
        torch.cuda.synchronize()
        start = time.perf_counter()
        cache = wave.clone_dynamic_cache(caches[bits], layers)
        for step in range(TOKENS):
            out = host(input_ids=ids, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            logits = out.logits[:, -1, :]
            ids = logits.argmax(-1, keepdim=True)
            if bits == 2:
                lp = logits.float().log_softmax(-1)
                entropies.append(float(-(lp.exp() * lp).sum().item()))
            token = ids.item()
            if step == 0:
                torch.cuda.synchronize()
                first = (time.perf_counter() - start) * 1000
            if token == tok.eos_token_id:
                break
            generated.append(token)
        text = tok.decode(generated, skip_special_tokens=False)
        answer = parse(text)
        torch.cuda.synchronize()
        compute = (time.perf_counter() - start) * 1000
        transfer = wan_ms(sizes[bits])
        return dict(text=text, answer=answer, correct=answer == str(91000 + idx * 431),
                    entropy=max(entropies, default=None), compute_ms=compute,
                    first_compute_ms=first, wan_ms=transfer,
                    ttft_ms=transfer + first, total_ms=transfer + compute)

    for bits in (2, 4):
        decode(31, bits)
    calibration = [dict(idx=i, **decode(i, 2)) for i in CAL]
    threshold = calibrate(calibration)
    print("Calibration max-entropy cutoff (nats, null accepts all)", threshold, flush=True)
    rows = []
    for j, idx in enumerate(TEST):
        if j % 2 == 0:
            baseline = decode(idx, 4)
        preview = decode(idx, 2)
        replay = decode(idx, 4) if refine(preview, threshold) else None
        if j % 2:
            baseline = decode(idx, 4)
        rows.append(combine(idx, preview, baseline, replay))
    summary = summarize(rows)
    return dict(experiment="MB-057_r002", model=wave.HOST_3B, gpu=torch.cuda.get_device_name(0),
                tokens_max=TOKENS, modeled_mbps=MBPS, modeled_bytes=sizes,
                assumptions=__doc__, calibration=calibration, refine_at_or_above_nats=threshold,
                rows=rows, summary=summary, verdict=verdict(summary),
                gate="At least 11/12 and baseline accuracy parity, with at least 40% paired final latency reduction")


def smoke():
    assert not set(CAL) & set(TEST)
    assert parse(" 91431;\nnext") == "91431"
    assert parse("191431") != "91431" and parse("91431 2") is None
    assert parse("x91431") is None and parse("91431.5") is None
    assert wan_ms(6_250_000) == 1000
    good = dict(correct=True, entropy=0.1, total_ms=6, ttft_ms=5, compute_ms=2)
    bad = dict(good, correct=False, entropy=0.4)
    base = dict(good, total_ms=10, ttft_ms=9)
    tau = calibrate([good, bad])
    assert refine(bad, tau) and not refine(good, tau)
    assert not refine(good, calibrate([good]))
    result = summarize([combine(1, bad, base, base), combine(3, good, base, None),
                        combine(5, bad, base, None)])
    assert result["paired_final_ms"] == 11 and result["paired_baseline_ms"] == 10
    assert result["refined"] == 1 and result["final_correct"] == 2
    assert verdict(result) == "KILL"
    assert verdict(dict(final_correct=11, baseline_correct=11, paired_cut_pct=40)) == "KEEP"
    assert verdict(dict(final_correct=11, baseline_correct=12, paired_cut_pct=40)) == "KILL"
    assert summarize([combine(7, bad, base, None)])["paired_cut_pct"] is None
    print("MB-057_r002 CPU smoke PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("/tmp/mb057_r002_results.json"))
    args = parser.parse_args()
    if args.smoke:
        smoke()
    else:
        report = run()
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(report["verdict"], json.dumps(report["summary"], indent=2), args.output)
