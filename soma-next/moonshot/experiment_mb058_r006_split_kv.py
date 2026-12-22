"""Standalone MB-058 r006. Replay Wave20B with full, joint-30, and split K14/V18.
Serialized sizes include codes, scales, bases and means. Shapes are out of band.
TTFT includes a file read for compressed arms. OS page cache is not evicted.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import statistics
import tempfile
import time
from pathlib import Path

MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
PROBES = [0, 4, 8, 12, 16, 20, 24, 28, 33, 38, 43, 47]
RANKS = {"joint30": (30,), "split14_18": (14, 18)}


def fixture():
    repo_text = "<|im_start|>system\nYou are Soma's codebase engine. Answer symbol lookups with ONLY the exact integer.<|im_end|>\n<|im_start|>user\n"
    for m_id in range(48):
        repo_text += (
            f"pub mod crate_mod_{m_id:02d} {{\n"
            f"    pub const RPC_PORT_{m_id:02d}: u16 = {7000 + m_id * 41};\n"
            f"    pub const MAX_RING_SLOTS_{m_id:02d}: usize = {128 + m_id * 16};\n"
            f"    pub fn check_epoch_{m_id:02d}(e: u64) -> bool {{ e >= {m_id * 3} }}\n"
            f"}}\n"
        )
    return repo_text


def question(m_id):
    return f"\nQuestion: What is RPC_PORT_{m_id:02d}? Answer ONLY the integer.<|im_end|>\n<|im_start|>assistant\n"


def wire_bytes(layers, length, width, ranks):
    # int8 coefficients, fp16 scales, fp16 basis, fp16 mean.
    d = 2*width // len(ranks)
    return layers * sum(length*r + 2*(r+r*d+d) for r in ranks)


def gate(hits, size, ms):
    return hits >= 11 and size < 5*2**20 and 0 < ms < 100


def self_test():
    assert len(PROBES) == len(set(PROBES)) == 12
    assert fixture().count("pub mod ") == 48
    assert all(f"RPC_PORT_{i:02d}: u16 = {7000+41*i};" in fixture() for i in PROBES)
    assert gate(11, 5*2**20-1, 99.99)
    assert not any((gate(10, 1, 10), gate(12, 5*2**20, 10), gate(12, 1, 100)))
    sizes = [wire_bytes(36, 3349, 256, r) for r in RANKS.values()]
    assert sizes == [36*(3349*30+60+30*512*2+1024), 36*(3349*32+64+32*256*2+1024)]
    print("PASS fixture, gate boundaries, wire sizes", sizes)


# Vendored Wave20B rotate_half, MB033 cache accessor and P7.1 quantizer
# so this Colab diagnostic does not import the other Wave20B experiments.
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def get_kv_tensors(cache, layer_idx: int):
    if hasattr(cache, "key_cache"):
        return cache.key_cache[layer_idx], cache.value_cache[layer_idx]
    layer_c = cache.layers[layer_idx]
    return layer_c.keys, layer_c.values

def quantize_asym_q4_g64(w: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    orig_shape = w.shape
    wf = w.float().reshape(-1, group_size)
    w_min = wf.amin(dim=1, keepdim=True)
    w_max = wf.amax(dim=1, keepdim=True)
    mid = 0.5 * (w_max + w_min)
    half_orig = 0.5 * (w_max - w_min)
    best_q = wf
    best_err = torch.full((wf.shape[0], 1), float("inf"), device=wf.device)
    for shrink in (1.0, 0.96, 0.92):
        half = half_orig * shrink
        lo = mid - half
        sc = (2.0 * half).clamp(min=1e-8) / 15.0
        q = torch.round((wf - lo) / sc).clamp(0.0, 15.0) * sc + lo
        err = (q - wf).pow(2).sum(dim=1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_q = torch.where(better, q, best_q)
    return best_q.reshape(orig_shape)


def quantize_spine_asym_4bit_inplace(model, group_size: int = 64) -> int:
    n = 0
    for name, p in model.named_parameters():
        if p.ndim == 2 and p.shape[1] % group_size == 0 and "embed" not in name and "lm_head" not in name:
            p.copy_(quantize_asym_q4_g64(p.data, group_size).to(p.dtype))
            n += 1
    return n


def pack(matrix, rank):
    mu = matrix.mean(dim=0, keepdim=True)
    u, s, vh = torch.linalg.svd(matrix-mu, full_matrices=False)
    lat = u[:, :rank] * s[:rank]
    sc = (lat.abs().amax(0, keepdim=True).clamp_min(1e-6)/127).half()
    codes = torch.round(lat/sc.float()).clamp(-127, 127).to(torch.int8)
    return (codes, sc, vh[:rank].half(), mu.half()), (s[:rank].square().sum()/s.square().sum()).item()


def serialize(groups, path):
    layout = []
    with path.open("wb") as f:
        for group in groups:
            for parts in zip(*group):
                buf = torch.stack(parts).contiguous().cpu()
                n = buf.numel()*buf.element_size()
                layout.append((f.tell(), n, buf.dtype, tuple(buf.shape)))
                f.write(buf.view(torch.uint8).numpy().tobytes())
    assert sum(row[1] for row in layout) == path.stat().st_size
    return layout


def restore(path, layout, cos, sin, shape):
    raw = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.uint8).to(cos.device)
    data = [raw[i:i+n].view(dt).reshape(dims).to(cos.dtype) for i,n,dt,dims in layout]
    matrices = []
    for i in range(0, len(data), 4):
        codes, sc, vh, mu = data[i:i+4]
        matrices.append(torch.bmm(codes*sc, vh)+mu)
    k, v = matrices[0].chunk(2, -1) if len(matrices) == 1 else matrices
    def heads(m):
        return m.reshape(shape).permute(0, 1, 3, 2, 4)
    pre = heads(k)
    return (pre*cos + rotate_half(pre)*sin).contiguous(), heads(v).contiguous()


def cache_of(output):
    return output.cache if hasattr(output, "cache") else output.past_key_values


def run(directory, out):
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache
    torch.manual_seed(58)
    tok = AutoTokenizer.from_pretrained(MODEL)
    host = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
    quantize_spine_asym_4bit_inplace(host, 64)
    def encode(text):
        return tok(text, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
    ids = encode(fixture())
    length = ids.shape[1]
    layers = len(host.model.layers)
    original = cache_of(host(input_ids=ids, use_cache=True))
    key, _ = get_kv_tensors(original, 0)
    _, heads, _, dim = key.shape
    shape = (layers, 1, length, heads, dim)
    assert shape == (36, 1, 3349, 2, 128), shape
    cos, sin = [t.unsqueeze(1) for t in host.model.rotary_emb(key, torch.arange(length, device="cuda")[None])]
    cf, sf = cos.float(), sin.float()
    raw_size = sum(t.numel()*t.element_size() for i in range(layers) for t in get_kv_tensors(original,i))
    rows = []
    info = dict(experiment="MB-058_r006", model=MODEL, revision=getattr(host.config, "_commit_hash", None),
                gpu=torch.cuda.get_device_name(), torch=torch.__version__, transformers=transformers.__version__,
                fixture_sha256=hashlib.sha256(fixture().encode()).hexdigest(), tokens=length,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                gate="full exact 12/12; split exact >=11/12, <5 MiB, mean TTFT <100 ms",
                timing="one warmup each, all 12 scored. File reads may hit OS page cache. Compression offline.",
                ranks=RANKS, raw_kv_bytes=raw_size, quantization="simulated Q4 group64, BF16 compute",
                codecs={}, rows=rows, verdict="INCOMPLETE")
    print(info, flush=True)
    layouts = {}
    for name, ranks in RANKS.items():
        groups = [[] for r in ranks]
        variance = []
        torch.cuda.synchronize()
        start = time.perf_counter()
        for i in range(layers):
            k, v = get_kv_tensors(original,i)
            pre = k.float()*cf - rotate_half(k.float())*sf
            mats = [t.transpose(1,2).reshape(length,-1) for t in (pre,v.float())]
            if len(ranks) == 1:
                mats = [torch.cat(mats, dim=-1)]
            fractions = []
            for group, matrix, rank in zip(groups, mats, ranks):
                parts, fraction = pack(matrix,rank)
                group.append(parts)
                fractions.append(fraction)
            variance.append(fractions)
        path = directory/name
        layout = serialize(groups,path)
        layouts[name] = (path, layout)
        size = path.stat().st_size
        estimate = wire_bytes(layers,length,heads*dim,ranks)
        assert size == estimate
        codec = dict(file_bytes=size, tensor_buffer_bytes=sum(t[1] for t in layout),
                     estimated_wire_bytes=estimate, compression_x=raw_size/size,
                     compression_s=time.perf_counter()-start, centered_variance_fractions=variance)
        recovered = restore(path, layout, cos, sin, shape)
        for j, label in enumerate(("post_rope_k", "v")):
            errors, norms = [], []
            for i in range(layers):
                ref = get_kv_tensors(original,i)[j].float()
                errors.append((ref-recovered[j][i].float()).square().sum().item())
                norms.append(ref.square().sum().item())
            codec[label+"_relative_l2"] = math.sqrt(sum(errors)/sum(norms))
            codec[label+"_relative_l2_by_layer"] = [math.sqrt(e/n) for e,n in zip(errors,norms)]
        del groups, recovered
        info["codecs"][name] = codec
        print(name, size, "L16", variance[16], "K,V relative L2", codec["post_rope_k_relative_l2"], codec["v_relative_l2"], flush=True)

    def evaluate(arm, index):
        q = encode(question(index))
        prompt = torch.cat((ids,q),1) if arm=="full" else q
        torch.cuda.synchronize()
        start = time.perf_counter()
        kwargs = {}
        if arm != "full":
            ks, vs = restore(*layouts[arm], cos, sin, shape)
            cache = DynamicCache()
            for i in range(layers):
                cache.update(ks[i], vs[i], i)
            kwargs["past_key_values"] = cache
        output = host(input_ids=prompt, use_cache=True, **kwargs)
        nxt = output.logits[:, -1:, :].argmax(-1)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter()-start)*1000
        assert cache_of(output).get_seq_length() == length + q.shape[1]
        tokens = []
        for j in range(8):
            token = nxt.item()
            if token == tok.eos_token_id:
                break
            tokens.append(token)
            if j < 7:
                output = host(input_ids=nxt, use_cache=True, past_key_values=cache_of(output))
                nxt = output.logits[:, -1:, :].argmax(-1)
        text = tok.decode(tokens, skip_special_tokens=True)
        target = str(7000+index*41)
        return dict(arm=arm, module=index, expected=target, text=text, exact=text.strip()==target,
                    legacy_contains=target in text, ttft_ms=elapsed)

    arms = ["full", *RANKS]
    for arm in arms:
        evaluate(arm, 1)
    for n, index in enumerate(PROBES):
        offset = n%3
        for arm in arms[offset:] + arms[:offset]:
            row = evaluate(arm,index)
            print(row, flush=True)
            rows.append(row)
        out.write_text(json.dumps(info, indent=2))
    summary = {}
    for arm in arms:
        selected = [r for r in rows if r["arm"]==arm]
        t = [r["ttft_ms"] for r in selected]
        summary[arm] = dict(exact=sum(r["exact"] for r in selected),
                            legacy_contains=sum(r["legacy_contains"] for r in selected),
                            mean_ttft_ms=statistics.mean(t), median_ttft_ms=statistics.median(t))
    split = summary["split14_18"]
    size = info["codecs"]["split14_18"]["file_bytes"]
    ms = split["mean_ttft_ms"]
    valid = summary["full"]["exact"] == 12
    info.update(summary=summary, legacy_gate=gate(split["legacy_contains"],size,ms),
                stretch=valid and split["exact"]==12 and size<5*2**20 and ms<75,
                verdict=("KEEP" if gate(split["exact"],size,ms) else "KILL") if valid else "INVALID")
    out.write_text(json.dumps(info, indent=2, allow_nan=False))
    print(summary, info["verdict"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("/tmp/mb058_r006_results.json"))
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        import torch
        with torch.no_grad(), tempfile.TemporaryDirectory() as directory:
            run(Path(directory), args.out)
