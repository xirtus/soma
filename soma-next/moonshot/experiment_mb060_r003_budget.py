"""MB-060_r003: a 4.30 GiB weight-stream budget, not a runtime memory claim.

P29C's 2.946 bpp was a mixed TCQ estimate over selected 7B linear matrices.
Here we use a different codec: signed, activation-scaled Hadamard-128,
fixed Lloyd levels and FP16 fitted group scale. All tensors are serialized,
including the embedding, output head, biases, norms and codec metadata.
Both plans share the exact same packets. Only the 3-bit upgrade order changes.
Greedy math is a subset control, not a substitute for the 12-task TTCA gate.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import time

import torch
import eval_gate
import ttca_gate

MODEL = "Qwen/Qwen2.5-Coder-14B-Instruct"
LIMIT = 43 * (1 << 30) // 10
G = 128
CHUNK = 2048
LEVELS = {2: [-1.5104, -.4528, .4528, 1.5104],
          3: [-2.1519, -1.3439, -.7560, -.2451, .2451, .7560, 1.3439, 2.1519]}
CAL = [
    "A brass key was lying in the alley behind the bookshop. The owner posted a short notice near the door and waited until dusk.",
    "Rain filled the tank before the orchard crew finished replacing the drain. They opened the lower valve to divert the overflow.",
    "A test engineer labels the samples in chronological order, records the ambient temperature, and notes which instrument was used.",
    "Explain how to find the shortest path between two vertices of a graph when every edge has a positive weight.",
    "pub fn sum_even(xs: &[u32]) -> u32 { xs.iter().copied().filter(|x| x % 2 == 0).sum() }",
    "def transpose(rows):\n    return [list(col) for col in zip(*rows)]\n",
    "#include <stdint.h>\nstatic int clamp(int v, int low, int high) { return v < low ? low : v > high ? high : v; }",
    "fn push(&mut self, x: T) { self.items.push(x); self.count += 1; }",
]
PROSE = {
    "rail": "The first train reaches the platform shortly after sunrise. A porter walks the length of the carriages, checking the chalk marks on the doors against a list of destinations. By the time the passengers arrive, the luggage for the branch line has already been transferred to a smaller train.",
    "lake": "In summer the upper layer of a deep lake can be several degrees warmer than the water below it. Wind stirs the surface, yet the difference in density limits vertical mixing. When autumn cools the upper layer, circulation can carry oxygen farther down into the lake.",
    "translation": "The translator kept two versions of the poem on her desk. One followed the order of the original words almost exactly, while the other preserved the changing rhythm of the lines. After reading both aloud, she chose a different ending for the second verse.",
    "workshop": "A cabinetmaker often starts with a rough drawing and a list of parts. Before cutting the expensive boards, she checks the joints on scraps of wood. This small trial reveals whether the pieces will slide together easily and whether the edges meet without a gap.",
}
PYTHON = {
    "merge": "def merge_intervals(intervals):\n    out = []\n    for lo, hi in sorted(intervals):\n        if out and lo <= out[-1][1]:\n            out[-1][1] = max(hi, out[-1][1])\n        else:\n            out.append([lo, hi])\n    return out\n",
    "csv": "import csv\nfrom pathlib import Path\n\ndef read_rows(path: Path):\n    with path.open(encoding='utf-8', newline='') as stream:\n        for row in csv.DictReader(stream):\n            yield row['name'], int(row['quantity'])\n",
    "binary": "def lower_bound(data, key):\n    left, right = 0, len(data)\n    while left < right:\n        mid = (left + right) // 2\n        if data[mid] < key:\n            left = mid + 1\n        else:\n            right = mid\n    return left\n",
}
CORPORA = {"rust": eval_gate.HELD_OUT_DOMAINS, "prose": PROSE, "python": PYTHON}


def hadamard(device):
    h = torch.ones(1, 1, device=device)
    while h.size(0) < G:
        half = torch.cat([h, h], dim=1)
        h = torch.cat([half, torch.cat([h, -h], dim=1)])
    return h / math.sqrt(G)


def raw(x):
    return x.contiguous().view(torch.uint8).cpu().numpy().tobytes()


def pack(idx, bits):
    x = idx.byte().view(-1, 8)
    shifts = torch.arange(8, dtype=torch.uint8, device=x.device)
    return raw(torch.stack([(((x >> i) & 1) << shifts).sum(dim=1, dtype=torch.uint8)
                            for i in range(bits)], dim=1))


def unpack(buf, bits, device):
    x = torch.frombuffer(bytearray(buf), dtype=torch.uint8).to(device).view(-1, bits, 1)
    shifts = torch.arange(8, dtype=torch.uint8, device=device)
    codes = (x[:, 0] >> shifts) & 1
    for i in range(1, bits):
        codes |= ((x[:, i] >> shifts) & 1) << i
    return codes.view(-1, G).long()


def frame(metadata):
    payload = json.dumps(metadata, separators=(",", ":"), sort_keys=True).encode()
    return struct.pack("<I", len(payload)) + payload


def unframe(packet):
    offset = 4 + struct.unpack_from("<I", packet)[0]
    return json.loads(packet[4:offset]), memoryview(packet)[offset:]


def header(config, count):
    return frame(dict(codec="SOMA-H128-v1", tensors=count, levels=LEVELS, group=G,
                      model=MODEL, config=config, endian="little"))


def prefix(name, tensor, bits):
    return frame(dict(name=name, shape=list(tensor.shape), dtype=str(tensor.dtype), bits=bits))


def encode(name, weight, scale, H, bits):
    levels = torch.tensor(LEVELS[bits], device=weight.device)
    bounds = (levels[1:] + levels[:-1]) / 2
    parts = [prefix(name, weight, bits), raw(scale)]
    for block in weight.split(CHUNK):
        x = (block.float() * scale.float()).reshape(-1, G) @ H
        rms = x.square().mean(1, keepdim=True).sqrt().clamp_min(1e-10)
        idx = torch.bucketize(x / rms, bounds, out_int32=True)
        # Least squares scale for the fixed assignments. Serialize exactly
        # the FP16 scales used by the decoder, including zero groups.
        values = levels[idx]
        gain = ((x * values).sum(1) / values.square().sum(1)).half()
        parts.extend((raw(gain), pack(idx, bits)))
    return b"".join(parts)


def restore(name, packet, target, H, levels):
    meta, buf = unframe(packet)
    if (meta["name"] != name or meta["shape"] != list(target.shape)
            or meta["dtype"] != str(target.dtype)):
        raise ValueError("Inconsistent tensor metadata")
    bits = meta["bits"]
    if bits == 16:
        target.copy_(torch.frombuffer(bytearray(buf), dtype=target.dtype).view_as(target))
        return
    offset = 0

    def read(n):
        nonlocal offset
        offset += n
        return buf[offset-n:offset]

    def half(n):
        return torch.frombuffer(bytearray(read(n * 2)), dtype=torch.float16).to(target.device).float()

    scale = half(target.shape[1])
    for block in target.split(CHUNK):
        n = block.numel()
        gain = half(n // G).view(-1, 1)
        idx = unpack(read(n * bits // 8), bits, target.device)
        rotated = levels[bits][idx] * gain
        block.copy_((rotated @ H.T).view_as(block) / scale)
    if offset != len(buf):
        raise ValueError("Bad packet size")


def moment(model, tok):
    # Accumulate diagonal X'X from BF16 inputs only. No evaluation samples.
    sums = {}
    handles = []

    def hook(name):
        def observe(module, inputs):
            x = inputs[0].detach().float().flatten(0, -2)
            sums[name] = sums.get(name, 0) + x.square().sum(0)
        return observe

    try:
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                handles.append(module.register_forward_pre_hook(hook(name + ".weight")))
        for text in CAL:
            model(input_ids=tok(text, return_tensors="pt").input_ids.to(model.device), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return sums


def protected(name):
    return name in ("model.embed_tokens.weight", "lm_head.weight")


def build(state, hdiag, H, seed, stream_header):
    gen = torch.Generator(device=H.device).manual_seed(seed)
    variants, scores = {}, {}
    metadata, _ = unframe(stream_header)
    levels = {int(k): torch.tensor(v, device=H.device) for k, v in metadata["levels"].items()}
    for name, w in state.items():
        if w.dtype != torch.bfloat16:
            raise ValueError(f"Unexpected tensor dtype {name}: {w.dtype}")
        if w.ndim != 2:
            variants[name] = {16: prefix(name, w, 16) + raw(w)}
            continue
        if w.shape[1] % G:
            raise ValueError(f"Unsupported group size for {name}")
        h = hdiag.get(name)
        if h is None:
            if not protected(name):
                raise ValueError(f"Missing calibration input {name}")
            h = torch.ones(w.shape[1], device=w.device)
        h = h / h.mean().clamp_min(1e-12)
        signs = torch.randint(2, (w.shape[1],), device=w.device, generator=gen) * 2 - 1
        scale = (h.pow(.25).clamp(.25, 4) * signs).half()
        if protected(name):
            variants[name] = {3: encode(name, w, scale, H, 3)}
            continue
        variants[name] = {}
        loss = {}
        scratch = torch.empty_like(w)
        energy = (w.float().square() * h).sum().clamp_min(1e-12)
        for bits in (2, 3):
            packet = encode(name, w, scale, H, bits)
            variants[name][bits] = packet
            restore(name, packet, scratch, H, levels)
            loss[bits] = (((scratch.float() - w.float()).square() * h).sum() / energy).item()
        # Benefit per added byte, normalized by each matrix's output energy.
        delta = len(variants[name][3]) - len(variants[name][2])
        scores[name] = dict(loss2=loss[2], loss3=loss[3], extra_bytes=delta,
                            priority=(loss[2] - loss[3]) / delta)
    return variants, scores, levels


def allocate(variants, scores, header_bytes, limit, layers, calibrated):
    plan = {k: min(v) for k, v in variants.items()}
    size = header_bytes + sum(len(variants[k][b]) for k, b in plan.items())
    if size > limit:
        raise ValueError("Minimum stream exceeds budget")

    def fixed(name):
        i = int(name.split(".")[2])
        return (".self_attn." not in name, min(i, layers - 1 - i), name)

    order = sorted(scores, key=(lambda name: -scores[name]["priority"]) if calibrated else fixed)
    for name in order:
        extra = scores[name]["extra_bytes"]
        if size + extra <= limit:
            plan[name] = 3
            size += extra
    return plan, size


def evaluate(model, tok):
    metrics = {}
    for kind, corpus in CORPORA.items():
        samples = {}
        for key, text in corpus.items():
            ids = tok(text, return_tensors="pt").input_ids.to(model.device)
            loss = model(input_ids=ids, labels=ids, use_cache=False).loss.item()
            samples[key] = dict(nll=loss, tokens=ids.numel() - 1)
        tokens = sum(x["tokens"] for x in samples.values())
        weighted = sum(x["tokens"] * x["nll"] for x in samples.values()) / tokens
        macro = sum(x["nll"] for x in samples.values()) / len(samples)
        metrics[kind] = dict(tokens=tokens, token_nll=weighted, token_ppl=math.exp(weighted),
                             macro_ppl=math.exp(macro), samples=samples)

    tasks = [t for t in ttca_gate.get_frozen_suite() if t.kind == "math"]
    prompts = [tok.apply_chat_template(
        [{"role": "system", "content": "Use concise reasoning and put the final integer in a box."},
         {"role": "user", "content": t.prompt}], tokenize=False, add_generation_prompt=True)
        for t in tasks]
    tok.padding_side = "left"
    batch = tok(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to(model.device)
    generated = model.generate(**batch, max_new_tokens=128, do_sample=False, pad_token_id=tok.pad_token_id)
    replies = tok.batch_decode(generated[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
    rows = {t.task_id: dict(text=text, passed=ttca_gate.verify_task(t, text).passed)
            for t, text in zip(tasks, replies)}
    metrics["math"] = dict(passed=sum(x["passed"] for x in rows.values()), n=len(rows), rows=rows)
    return metrics


def checkpoint(report, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@torch.inference_mode()
def run(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True).eval()
    state = model.state_dict()
    count = sum(w.numel() for w in state.values())
    container = header(json.loads(model.config.to_json_string(use_diff=False)), len(state))
    report = dict(experiment="MB-060_r003", model=MODEL, gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), seed=args.seed, params=count, limit_bytes=LIMIT,
                  max_bpp=LIMIT * 8 / count, header_bytes=len(container), scope=__doc__,
                  calibration=CAL, held_out=CORPORA, bf16=evaluate(model, tok),
                  complete=False, plans={})
    checkpoint(report, args.out)
    print("BF16", report["bf16"]["rust"]["macro_ppl"], "max bpp", report["max_bpp"], flush=True)
    H = hadamard(model.device)
    variants, scores, levels = build(state, moment(model, tok), H, args.seed, container)
    report["allocation_scores"] = scores
    report["seconds_through_encoding"] = time.perf_counter() - start
    print("Encoded candidate packets", report["seconds_through_encoding"], flush=True)
    for label in ("fixed", "calibrated"):
        plan, size = allocate(variants, scores, len(container), LIMIT,
                              len(model.model.layers), label == "calibrated")
        digest = hashlib.sha256(container)
        sizes = {}
        for name, w in state.items():
            packet = variants[name][plan[name]]
            digest.update(packet)
            sizes[name] = len(packet)
            restore(name, packet, w, H, levels)
        if len(container) + sum(sizes.values()) != size or size > LIMIT:
            raise AssertionError("Stream size accounting mismatch")
        metrics = evaluate(model, tok)
        deltas = {kind: metrics[kind]["token_nll"] - report["bf16"][kind]["token_nll"]
                  for kind in CORPORA}
        report["plans"][label] = dict(stream_bytes=size, gib=size / 2**30, bpp=8 * size / count,
            sha256=digest.hexdigest(), tensor_bytes=sizes, bits=plan, metrics=metrics,
            delta_token_nll_vs_bf16=deltas, size_pass=size <= LIMIT,
            peak_cuda_allocated_gib=torch.cuda.max_memory_allocated() / 2**30)
        print(label, "GiB", size / 2**30, "Rust macro PPL", metrics["rust"]["macro_ppl"],
              "token NLL deltas", deltas, "greedy math", metrics["math"]["passed"], flush=True)
        report["complete"] = label == "calibrated"
        report["elapsed_s"] = time.perf_counter() - start
        checkpoint(report, args.out)


def smoke(seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    H = hadamard("cpu")
    torch.testing.assert_close(H @ H.T, torch.eye(G), atol=1e-6, rtol=1e-6)
    for b in (2, 3):
        x = (torch.arange(4 * G) % (1 << b)).view(-1, G)
        assert torch.equal(unpack(pack(x, b), b, "cpu"), x)
    state = {"model.embed_tokens.weight": torch.randn(CHUNK + 1, G).bfloat16(),
             "lm_head.weight": torch.randn(10, G).bfloat16(),
             "model.norm.weight": torch.ones(G).bfloat16(),
             "model.layers.0.self_attn.q_proj.weight": torch.randn(8, G).bfloat16(),
             "model.layers.1.mlp.down_proj.weight": torch.randn(8, G).bfloat16()}
    h = {name: torch.rand(G) for name in state if "layers." in name}
    container = header({}, len(state))
    variants, scores, levels = build(state, h, H, seed, container)
    minimum = len(container) + sum(len(v[min(v)]) for v in variants.values())
    limit = minimum + G
    for calibrated in (False, True):
        plan, size = allocate(variants, scores, len(container), limit, 2, calibrated)
        assert size == limit and list(plan.values()).count(3) == 3
        assert size == len(container) + sum(len(v[plan[k]]) for k, v in variants.items())
        for name, w in state.items():
            for b, packet in variants[name].items():
                copy = torch.empty_like(w)
                restore(name, packet, copy, H, levels)
                nmse = ((copy.float() - w.float()).norm() / w.float().norm()).square()
                assert nmse.item() < {3: .08, 2: .24, 16: 1e-9}[b]
    texts = [t for corpus in CORPORA.values() for t in corpus.values()]
    assert len(set(texts + CAL)) == len(texts) + len(CAL)
    print("CPU PASS: all bitplanes, H128, chunk boundary, tensor metadata, exact cap, disjoint text")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=6003)
    parser.add_argument("--out", type=Path, default=Path("/tmp/mb060_r003_results.json"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        smoke(args.seed)
    else:
        run(args)
