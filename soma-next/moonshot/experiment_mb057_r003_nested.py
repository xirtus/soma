"""MB-057_r003. Cold KV lookup with a genuine nested preview and residual.

One prefilled document KV is already at the sender. For each query and arm,
time fresh packing, host serialization, receiver upload and dequantization,
complete greedy answer and any serial residual/replay. Charge 50 Mbps and a
request RTT per message, without overlap. No physical WAN, transport framing,
model load or document prefill in latency. The receiver retains preview codes.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
from statistics import mean
import struct
import time

import torch

MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
HEADER = struct.Struct("<4sBIIII")  # magic, bits, layers, heads, tokens, channels
MBPS = 50
ARMS = ("full", "cheap", "progressive")


def quantize(x, dim):
    x = x.float()
    lo, hi = torch.aminmax(x, dim=dim, keepdim=True)
    # Quantize with the actual rounded metadata represented on the wire.
    lo = lo.half()
    step = ((hi - lo.float()) / 15).clamp_min(2**-20).half()
    code = ((x - lo.float()) / step.float()).round().clamp_(0, 15).byte()
    return code.flatten(), torch.stack([lo, step]).flatten()


def pack(codes, bits):
    # Four-bit reference uses ordinary nibbles; all other widths use planes.
    if bits == 4:
        data = (codes[0::2] << 4) | codes[1::2]
    else:
        x = codes.view(-1, 8)
        shifts = torch.arange(8, dtype=torch.uint8, device=x.device)
        data = torch.stack([(((x >> i) & 1) << shifts).sum(1, dtype=torch.uint8)
                            for i in range(bits)])
    return data.cpu().numpy().tobytes()


def unpack(data, bits, device):
    packed = torch.frombuffer(bytearray(data), dtype=torch.uint8).to(device)
    if bits == 4:
        return torch.stack([packed >> 4, packed & 15], 1).flatten()
    shifts = torch.arange(8, dtype=torch.uint8, device=device)
    planes = packed.view(bits, -1, 1)
    result = ((planes[0] >> shifts) & 1)
    for i in range(1, bits):
        result |= ((planes[i] >> shifts) & 1) << i
    return result.flatten()


def encode(keys, values, bits):
    if keys.shape != values.shape or keys.ndim != 4 or keys.numel() % 8:
        raise ValueError("Expected equal [layers, heads, tokens, channels] with aligned count")
    k, km = quantize(keys, -2)
    v, vm = quantize(values, -1)
    codes = torch.cat([k, v])
    meta = torch.cat([km, vm]).cpu().numpy().tobytes()
    return HEADER.pack(b"KVP3", bits, *keys.shape) + meta + pack(codes >> (4 - bits), bits), codes


def residual(codes, bits):
    return pack(codes & ((1 << (4 - bits)) - 1), 4 - bits)


def receive(packet, device):
    magic, bits, l, h, t, d = HEADER.unpack_from(packet)
    size = l * h * t * d
    offset = HEADER.size + 4 * l * h * (d + t)
    if magic != b"KVP3" or bits not in (2, 3, 4) or len(packet) != offset + size * 2 * bits // 8:
        raise ValueError("Invalid preview or full payload")
    meta = torch.frombuffer(bytearray(packet[HEADER.size:offset]), dtype=torch.float16).to(device).float()
    hi = unpack(packet[offset:], bits, device)
    return (l, h, t, d), bits, meta, hi


def reconstruct(received, tail=None):
    shape, bits, meta, hi = received
    l, h, t, d = shape
    gap = 4 - bits
    if tail is not None:
        if not gap or len(tail) * 8 != hi.numel() * gap:
            raise ValueError("Invalid residual payload length")
        codes = ((hi << gap) | unpack(tail, gap, hi.device)).float()
    else:
        # Center of the interval of possible 4-bit codes.
        codes = (hi << gap).float() + ((1 << gap) - 1) / 2
    k, v = codes.view(2, *shape)
    kl, ks = meta[:2*l*h*d].view(2, l, h, 1, d)
    vl, vs = meta[2*l*h*d:].view(2, l, h, t, 1)
    return (kl + k * ks).bfloat16(), (vl + v * vs).bfloat16()


def documents(seed):
    rng = random.Random(seed)
    keys = iter(rng.sample(range(100, 1000), 32 * 10))
    values = iter(rng.sample(range(100000, 1000000), 32 * 10))
    for doc_id in range(10):  # warm-up, three calibration and six test documents
        table = [(next(keys), str(next(values))) for _ in range(32)]
        text = "// Distributed Configuration Table:\n" + "".join(
            f"pub const CLUSTER_TOKEN_{key}: u32 = {value};\n" for key, value in table)
        yield doc_id, text, rng.sample(table, 8)


def parse(text, eos):
    # A complete unsigned decimal Rust field must actually terminate.
    field = re.split(r"[;\n]", text, maxsplit=1)
    if len(field) == 1 and not eos:
        return None
    result = field[0].strip()
    return result if re.fullmatch(r"[0-9]{6}", result) else None


def calibrate(rows):
    # Never knowingly accept an erroneous calibration preview. A malformed
    # answer always replays, so it cannot impose an entropy threshold.
    return min((x["entropy"] for x in rows if x["answer"] is not None and not x["correct"]),
               default=None)


def eligible(answer, entropy, threshold):
    return answer is not None and (threshold is None or entropy < threshold)


def wire(size, rtt):
    return size * 8 / (MBPS * 1000) + rtt


def summary(rows):
    report = {"n": len(rows)}
    base = [r["full"] for r in rows]
    for arm in ARMS:
        subset = [r[arm] for r in rows]
        pairs = [(b["total_ms"], a["total_ms"]) for b, a in zip(base, subset)
                 if b["correct"] and a["correct"]]
        data = {k: mean(a[k] for a in subset) for k in
                ("total_ms", "compute_ms", "wire_ms", "bytes", "round_trips")}
        data.update(correct=sum(a["correct"] for a in subset), paired_correct=len(pairs),
                    losses=sum(b["correct"] and not a["correct"] for b, a in zip(base, subset)),
                    gains=sum(a["correct"] and not b["correct"] for b, a in zip(base, subset)))
        data["paired_full_ms"] = mean(x for x, _ in pairs) if pairs else None
        data["paired_arm_ms"] = mean(y for _, y in pairs) if pairs else None
        data["paired_cut_pct"] = 100 * (1 - data["paired_arm_ms"] / data["paired_full_ms"]) if pairs else None
        data["all_cut_pct"] = 100 * (1 - data["total_ms"] / report["full"]["total_ms"]) if arm != "full" else 0
        report[arm] = data
    prog = report["progressive"]
    accepted = [r["progressive"] for r in rows if r["progressive"]["eligible"]]
    prog["eligible"] = len(accepted)
    prog["false_accepts"] = sum(not a["correct"] for a in accepted)
    prog["replayed"] = len(rows) - len(accepted)
    prog["replay_mismatches"] = sum(r["full"]["answer"] != r["progressive"]["answer"]
                                     for r in rows if not r["progressive"]["eligible"])
    prog["preview_mismatches"] = sum(r["cheap"]["answer"] != r["progressive"]["preview"]["answer"]
                                      for r in rows)
    prog["mean_preview_ms"] = mean(r["progressive"]["preview"]["total_ms"] for r in rows)
    # Preserve the original quality floor and 40% speed target, now at complete response.
    passed = (prog["correct"] >= max(report["full"]["correct"], math.ceil(11 * len(rows) / 12))
              and prog["paired_cut_pct"] is not None and prog["paired_cut_pct"] >= 40
              and not prog["replay_mismatches"])
    report["verdict"] = "KEEP" if passed else "KILL"
    return report


def timed(function):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = function()
    torch.cuda.synchronize()
    return result, 1000 * (time.perf_counter() - start)


@torch.inference_mode()
def run(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    from experiment_p7_1_rustc_cartridge_export import quantize_spine_asym_4bit_inplace
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": 0}).eval()
    quantize_spine_asym_4bit_inplace(model, 64)
    device = model.device

    def answer(cache_tensors, query, gate):
        cache = DynamicCache()
        for layer, (k, v) in enumerate(zip(*cache_tensors)):
            cache.update(k.unsqueeze(0), v.unsqueeze(0), layer)
        ids = tok(f"\n// Value of CLUSTER_TOKEN_{query} is ", add_special_tokens=False,
                  return_tensors="pt").input_ids.to(device)
        generated = []
        text = ""
        entropy = 0.
        for _ in range(10):
            result = model(input_ids=ids, past_key_values=cache, use_cache=True)
            cache = result.past_key_values
            logits = result.logits[:, -1, :]
            ids = logits.argmax(-1, keepdim=True)
            token = ids.item()
            if gate:
                lp = logits.float().log_softmax(-1)
                entropy = max(entropy, -(lp.exp() * lp).sum().item())
            eos = token == tok.eos_token_id
            if eos:
                break
            generated.append(token)
            text = tok.decode(generated, skip_special_tokens=False)
            if ";" in text or "\n" in text:
                break
        return dict(text=text, answer=parse(text, eos), entropy=entropy if gate else None,
                    steps=len(generated) + int(eos))

    def evaluate(raw, query, expected, arm, threshold=None):
        bits = 4 if arm == "full" else args.preview_bits
        gate = arm in ("progressive", "calibration")
        (packet, codes), pack_ms = timed(lambda: encode(*raw, bits))
        received, receive_ms = timed(lambda: receive(packet, device))
        decoded, dequant_ms = timed(lambda: reconstruct(received))
        first, decode_ms = timed(lambda: answer(decoded, query, gate))
        compute = pack_ms + receive_ms + dequant_ms + decode_ms
        first.update(correct=first["answer"] == expected, pack_ms=pack_ms, receive_ms=receive_ms,
                     dequant_ms=dequant_ms, decode_ms=decode_ms, compute_ms=compute, bytes=len(packet),
                     wire_ms=wire(len(packet), args.rtt_ms), round_trips=1)
        first["total_ms"] = compute + first["wire_ms"]
        if arm != "progressive":
            return first
        accept = eligible(first["answer"], first["entropy"], threshold)
        if accept:
            return dict(first, eligible=True, preview=first)
        tail, tail_ms = timed(lambda: residual(codes, bits))
        exact, restore_ms = timed(lambda: reconstruct(received, tail))
        replay, replay_ms = timed(lambda: answer(exact, query, False))
        compute += tail_ms + restore_ms + replay_ms
        transfer = first["wire_ms"] + wire(len(tail), args.rtt_ms)
        return dict(replay, correct=replay["answer"] == expected, eligible=False, preview=first,
                    tail_bytes=len(tail), tail_pack_ms=tail_ms, restore_ms=restore_ms, replay_ms=replay_ms,
                    bytes=len(packet) + len(tail), round_trips=2, compute_ms=compute, wire_ms=transfer,
                    total_ms=compute + transfer)

    report = dict(experiment="MB-057_r003", model=MODEL, gpu=torch.cuda.get_device_name(),
                  assumptions=__doc__, seed=args.seed, preview_bits=args.preview_bits, mbps=MBPS,
                  rtt_ms=args.rtt_ms, calibration=[], rows=[], documents=[], complete=False)
    threshold = None
    order = random.Random(args.seed + 1)
    for doc_id, text, queries in documents(args.seed):
        ids = tok(text, return_tensors="pt").input_ids.to(device)
        cache = model(input_ids=ids, use_cache=True).past_key_values
        def pairs(i):
            if hasattr(cache, "key_cache"):
                return cache.key_cache[i][0], cache.value_cache[i][0]
            return cache.layers[i].keys[0], cache.layers[i].values[0]
        raw = tuple(torch.stack(items) for items in zip(*(pairs(i) for i in range(len(model.model.layers)))))
        full, reference = encode(*raw, 4)
        preview, codes = encode(*raw, args.preview_bits)
        tail = residual(codes, args.preview_bits)
        direct = reconstruct(receive(full, device))
        restored = reconstruct(receive(preview, device), tail)
        if (len(full) != len(preview) + len(tail) or not torch.equal(reference, codes)
                or not all(torch.equal(a, b) for a, b in zip(direct, restored))):
            raise AssertionError("Residual integrity failure")
        if doc_id == 0:
            for arm in ARMS:
                evaluate(raw, *queries[0], arm, threshold=0.)
            continue
        report["documents"].append(dict(id=doc_id, sha256=hashlib.sha256(text.encode()).hexdigest(),
            tokens=ids.numel(), full_bytes=len(full), preview_bytes=len(preview), residual_bytes=len(tail),
            exact_roundtrip=True))
        for key, expected in queries:
            case = dict(doc=doc_id, key=key, expected=expected)
            if doc_id <= 3:
                case.update(evaluate(raw, key, expected, "calibration"))
                report["calibration"].append(case)
            else:
                sequence = order.sample(ARMS, len(ARMS))
                for arm in sequence:
                    case[arm] = evaluate(raw, key, expected, arm, threshold)
                report["rows"].append(dict(case, order=sequence))
        if doc_id == 3:
            threshold = calibrate(report["calibration"])
            report["refine_at_or_above_nats"] = threshold
        if report["rows"]:
            report["summary"] = summary(report["rows"])
        report["complete"] = doc_id == 9
        args.out.parent.mkdir(exist_ok=True, parents=True)
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(args.out)
        print("doc", doc_id, "cutoff", threshold, "test cases", len(report["rows"]), flush=True)
    print(json.dumps(report["summary"], indent=2))


def smoke(seed):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    for bits in (1, 2, 3, 4):
        x = torch.arange(128).byte() % (1 << bits)
        blob = pack(x, bits)
        assert len(blob) == len(x) * bits // 8 and torch.equal(x, unpack(blob, bits, "cpu"))
    keys = torch.randn(3, 2, 11, 64).bfloat16()
    values = torch.randn_like(keys)
    keys[0] = 0
    values[1] = 2
    direct, codes = encode(keys, values, 4)
    exact = reconstruct(receive(direct, "cpu"))
    assert len(direct) == HEADER.size + 4 * 3 * 2 * (11 + 64) + keys.numel()
    for bits in (2, 3):
        packet, preview_codes = encode(keys, values, bits)
        tail = residual(preview_codes, bits)
        decoded = receive(packet, "cpu")
        assert torch.equal(preview_codes, codes)
        assert len(packet) + len(tail) == len(direct)
        assert all(torch.equal(x, y) for x, y in zip(exact, reconstruct(decoded, tail)))
        assert all(torch.isfinite(x).all() for x in reconstruct(decoded))
        try:
            reconstruct(decoded, tail[:-1])
        except ValueError:
            pass
        else:
            raise AssertionError("Truncated residual accepted")
    assert parse(" 123456;\n", False) == parse("123456", True) == "123456"
    assert all(parse(x, False) is None for x in ("0123456;", "123456", "x123456;", "123456.5;"))
    docs = list(documents(seed))
    assert len({k for _, _, pairs in docs for k, _ in pairs}) == 80
    assert len({v for _, _, pairs in docs for _, v in pairs}) == 80
    cutoff = calibrate([dict(answer="123456", entropy=.12, correct=False)])
    assert not eligible(None, .01, cutoff) and not eligible("123456", .12, cutoff)
    assert eligible("123456", .11, cutoff)
    assert math.isclose(wire(10000, 20) + wire(2000, 20), wire(12000, 20) + 20)
    full = dict(answer="123456", total_ms=10, compute_ms=3, wire_ms=7, bytes=40, round_trips=1, correct=True)
    low = dict(full, answer=None, correct=False, total_ms=8)
    prog = dict(full, preview=low, eligible=False, total_ms=14, round_trips=2)
    report = summary([dict(full=full, cheap=low, progressive=prog)])
    assert report["cheap"]["paired_cut_pct"] is None
    assert math.isclose(report["progressive"]["paired_cut_pct"], -40)
    print("CPU PASS: nested 2+2 and 3+1, exact BF16 equality, malformed field, disjoint keys, paired replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=5703)
    parser.add_argument("--out", type=Path, default=Path("/tmp/mb057_r003_results.json"))
    parser.add_argument("--rtt-ms", type=float, default=20.)
    parser.add_argument("--preview-bits", type=int, choices=(2, 3), default=3)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.rtt_ms < 0 or not math.isfinite(args.rtt_ms):
        parser.error("RTT must be finite and nonnegative")
    if args.smoke:
        smoke(args.seed)
    else:
        run(args)
