"""MB060 r005. Two equal-size H128 streams, decoded into BF16 before inference.
Use --verify result.json --out scored.json on macOS after CUDA generation.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time

import experiment_mb060_r004_decimal as old

REV = "aedcc2d42b622764e023cf882b6652e646b95671"
ARMS = ("decimal_gain8", "decimal_ridge8")
CAL = [
    "A surveyor compared the new coastline against a map from the previous century. A narrow inlet had filled with sand, and pine trees were growing where fishing boats once tied up.",
    "After a long concert the stage manager inventoried the cables and sent the musicians a note about a missing case. The next morning a driver returned it from the loading dock.",
    "A microscope produces a larger image by refracting light through carefully shaped glass. Adjusting the distance between a sample and the objective brings different parts of the sample into focus.",
    "Find the volume of a cylinder of radius five and height eleven. The cross section is a circle of area twenty-five times pi. Multiplication by the height gives 275 pi cubic units.",
    "Write a compact explanation of the distinction between a necessary condition and a sufficient condition. Give a simple example drawn from the properties of triangles.",
    "pub fn marks(s: &str) -> Vec<usize> {\n    s.char_indices().filter_map(|(i, c)| c.is_whitespace().then_some(i)).collect()\n}",
    "use std::collections::VecDeque;\npub fn rotate<T>(queue: &mut VecDeque<T>) {\n    if let Some(first) = queue.pop_front() { queue.push_back(first); }\n}",
    "impl From<&str> for Label {\n    fn from(text: &str) -> Self { Self(text.trim().to_owned()) }\n}",
    "def count_types(records):\n    counts = {}\n    for row in records:\n        label = row.get('type', 'unknown')\n        counts[label] = counts.get(label, 0) + 1\n    return counts\n",
    "from dataclasses import dataclass\n@dataclass(frozen=True)\nclass Point:\n    x: float\n    y: float\n    def distance(self, other):\n        return ((self.x-other.x)**2 + (self.y-other.y)**2)**0.5\n",
    "#include <vector>\ndouble energy(const std::vector<double>& data) {\n    double total = 0;\n    for (double sample : data) total += sample * sample;\n    return total;\n}",
]
RIDGE = 1.
PPL_RATIO = 1.30


def sha(b):
    return hashlib.sha256(b).hexdigest()


def header(c, config, count):
    return c.frame(dict(codec="SOMA-H128-gain8-v1", tensors=count, levels=c.LEVELS, group=c.G,
                        model=c.MODEL, revision=REV, config=config, endian="little", row_chunk=c.CHUNK,
                        layout="FP16 signed input multiplier; each chunk FP16 row maxima, uint8 gains "
                               "times row maximum / 255, then bitplanes in runs of eight. Vectors raw."))


def lengths(c, name, w):
    if w.ndim == 1:
        return {16:len(c.prefix(name, w, 16))+w.nbytes}
    if w.ndim != 2 or w.shape[1] % c.G:
        raise ValueError(name)
    return {b:len(c.prefix(name, w, b))+2*sum(w.shape)+w.numel()//c.G+w.numel()*b//8
            for b in ((3,) if c.protected(name) else (2, 3))}


def plan(c, state, header_size, layers):
    sizes = {n:{b:range(k) for b,k in lengths(c,n,w).items()} for n,w in state.items()}
    candidates = [n for n,v in sizes.items() if len(v) == 2]
    return old.allocate(c, "decimal_kv", sizes, candidates, header_size, layers)


def capture(torch, model, tok):
    # Only fresh BF16 calibration inputs. No prompts from TTCA or the PPL guard.
    samples, hooks = {}, []
    def hook(name):
        def observe(module, inputs):
            samples[name] = inputs[0].detach().flatten(0,-2).contiguous()
        return observe
    try:
        for n,m in model.named_modules():
            if isinstance(m, torch.nn.Linear) and n != "lm_head":
                hooks.append(m.register_forward_pre_hook(hook(n+".weight")))
        ids = tok("\n\n".join(CAL),return_tensors="pt").input_ids.to(model.device)
        model.model(input_ids=ids,use_cache=False)
        return samples, ids.numel()
    finally:
        for h in hooks:
            h.remove()


def refine(torch, x, levels):
    bounds = (levels[1:]+levels[:-1])/2
    gain = x.square().mean(1,keepdim=True).sqrt()
    # Two reassignment steps after r004's initial least-squares fit.
    for _ in range(3):
        idx = torch.bucketize(x/gain.clamp_min(1e-12), bounds, out_int32=True)
        values = levels[idx]
        gain = (x*values).sum(1,keepdim=True)/values.square().sum(1,keepdim=True)
    return idx, values*gain, gain


def ridge(torch, w, approx, samples, group):
    """Four preconditioned CG steps per row, applied to relative changes in group gains.
    D[:,j] is group j's contribution to one output over calibration tokens.
    Minimize ||X(w-q) - D delta||² + lambda sum_j ||D_j||² delta_j².
    """
    groups = w.shape[1]//group
    contribution = torch.bmm(approx.reshape(len(w),groups,group).transpose(0,1),
                             samples.reshape(-1,groups,group).permute(1,2,0)).permute(1,2,0).contiguous()
    target = ((w.float()-approx) @ samples.T).unsqueeze(2)
    dt = contribution.transpose(1,2)
    norm = dt.square().sum(-1, keepdim=True).clamp_min(1e-20)
    residual = torch.bmm(dt,target)
    delta = torch.zeros_like(residual)
    p = residual/norm
    dot = (residual*p).sum(1,keepdim=True)
    for _ in range(4):
        ap = torch.bmm(dt,torch.bmm(contribution,p))+RIDGE*norm*p
        alpha = dot/(p*ap).sum(1,keepdim=True).clamp_min(1e-25)
        delta += alpha*p
        residual -= alpha*ap
        z = residual/norm
        new = (residual*z).sum(1,keepdim=True)
        p = z + (new/dot.clamp_min(1e-25))*p
        dot = new
    return 1+delta.squeeze(-1).clamp(-.25,.25)


def gains(c, gain):
    top = gain.amax(1, keepdim=True).half()
    codes = (gain/top.float().clamp_min(1e-15)*255).round().clamp(0,255).byte()
    return c.raw(top)+c.raw(codes)


def encode(torch, c, name, w, bits, samples, h, levels, gen):
    if bits == 16:
        return [c.prefix(name,w,16)+c.raw(w)]*2
    if samples is None and not c.protected(name):
        raise ValueError("missing calibration "+name)
    if samples is not None:
        samples = samples.float()
        diag = samples.square().mean(0)
        diag = diag/diag.mean().clamp_min(1e-12)
    else:
        diag = torch.ones(w.shape[1],device=w.device)
    signs = torch.randint(2,(w.shape[1],),device=w.device,generator=gen)*2-1
    scale = (diag.pow(.25).clamp(.25,4)*signs).half()
    parts = [[c.prefix(name,w,bits),c.raw(scale)] for _ in ARMS]
    for block in w.split(c.CHUNK):
        x = (block.float()*scale.float()).reshape(-1,c.G) @ h
        idx, quant, gain = refine(torch,x,levels[bits])
        gain = gain.reshape(len(block),-1)
        indices = c.pack(idx,bits)
        plain = gains(c,gain)
        parts[0].extend((plain,indices))
        if samples is not None:
            approx = (quant @ h.T).view_as(block)/scale.float()
            tuned = gains(c,gain*ridge(torch,block,approx,samples,c.G))
        else:
            tuned = plain
        parts[1].extend((tuned,indices))
    return [b"".join(p) for p in parts]


def restore(torch, c, name, packet, w, h, levels):
    meta, buf = c.unframe(packet)
    bits = meta["bits"]
    if len(packet)!=lengths(c,name,w).get(bits) or not packet.startswith(c.prefix(name,w,bits)):
        raise ValueError("invalid packet "+name)
    if bits == 16:
        c.restore(name,packet,w,h,levels)
        return
    offset = 0
    def read(n):
        nonlocal offset
        offset += n
        return buf[offset-n:offset]
    def values(n,dtype,width):
        return torch.frombuffer(bytearray(read(n*width)),dtype=dtype).to(w.device).float()
    scale = values(w.shape[1],torch.float16,2)
    for block in w.split(c.CHUNK):
        top = values(len(block),torch.float16,2).view(-1,1)
        codes = values(block.numel()//c.G,torch.uint8,1).view(len(block),-1)
        gain = (codes*top/255).reshape(-1,1)
        idx = c.unpack(read(block.numel()*bits//8),bits,w.device)
        block.copy_(((levels[bits][idx]*gain) @ h.T).view_as(block)/scale)
    if offset != len(buf):
        raise ValueError("bad length")


def build(torch,c,state,samples,allocation,h,levels,seed):
    gen = torch.Generator(device=h.device).manual_seed(seed)
    streams = {a:{} for a in ARMS}
    for n,w in state.items():
        if w.dtype != torch.bfloat16:
            raise ValueError(n)
        bits = allocation[n]
        packets = encode(torch,c,n,w,bits,samples.get(n),h,levels,gen)
        for a,packet in zip(ARMS,packets,strict=True):
            if len(packet)!=lengths(c,n,w)[bits]:
                raise ValueError(n)
            streams[a][n] = packet
    return streams


def run(args):
    import torch
    import transformers
    import experiment_mb060_r003_budget as c
    start = time.perf_counter()
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    report = dict(experiment="MB060_r005", model=c.MODEL, revision=REV, seed=args.seed,
                  suite_hash=old.suite_hash(), system=old.SYSTEM, cap=old.CAP, limit=old.GB,
                  torch=str(torch.__version__), transformers=transformers.__version__,
                  gpu=torch.cuda.get_device_name(), packed_inference=False, calibration=CAL, held_out=c.CORPORA,
                  gate="Per stream <=4300000000 bytes and >=7/12. Also report macro PPL <=1.30x BF16 "
                       "in each domain separately. Both arms prespecified; no post-test allocation.",
                  method="KV-first, three LS fits, linear 8-bit group gains with FP16 row max. Ridge arm "
                         "adjusts gains only on transformer linear layers using four PCG steps, lambda=1.",
                  phases={}, arms={}, generation_complete=False, verified=False, verdict="PENDING_LOCAL_SANDBOX",
                  source_sha256={Path(f).name:sha(Path(f).read_bytes())
                                 for f in (__file__,old.__file__,c.__file__,old.gate.__file__,c.eval_gate.__file__)})
    def phase(name, fn):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        value = fn()
        torch.cuda.synchronize()
        stats = dict(seconds=time.perf_counter()-begin, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                     peak_reserved_bytes=torch.cuda.max_memory_reserved(),end_allocated_bytes=torch.cuda.memory_allocated())
        report["phases"][name] = stats
        print(name,stats,flush=True)
        return value

    args.out.parent.mkdir(exist_ok=True,parents=True)
    options = dict(revision=REV,local_files_only=True)
    tok = transformers.AutoTokenizer.from_pretrained(c.MODEL,**options)
    model = phase("load",lambda:transformers.AutoModelForCausalLM.from_pretrained(
        c.MODEL,dtype=torch.bfloat16,device_map={"":0},low_cpu_mem_usage=True,**options).eval())
    state = model.state_dict()
    container = header(c,json.loads(model.config.to_json_string(use_diff=False)),len(state))
    metadata,_ = c.unframe(container)
    allocation,size = plan(c,state,len(container),len(model.model.layers))
    report.update(header_bytes=len(container), header_sha256=sha(container), params=sum(w.numel() for w in state.values()),
                  weight_tensor_bytes=sum(w.nbytes for w in state.values()),planned_stream_bytes=size,
                  decoded_dtype="bfloat16", tensor_order=list(state), bits=allocation)
    print("plan",size,"bytes",flush=True)
    old.write(args.out,report)
    with torch.inference_mode():
        h = c.hadamard(model.device)
        levels = {int(k):torch.tensor(v,device=model.device) for k,v in metadata["levels"].items()}
        samples,report["calibration_tokens"] = phase("calibrate",lambda:capture(torch,model,tok))
        streams = phase("encode",lambda:build(torch,c,state,samples,allocation,h,levels,args.seed))
        del samples
        # Both byte streams are complete before the first task or guardrail is evaluated.
        report["arms"]["bf16"] = phase("bf16",lambda:old.evaluate(torch,model,tok,c))
        old.write(args.out,report)
        for label in ARMS:
            digest = hashlib.sha256(container)
            sizes = {}
            def decode():
                for n,w in state.items():
                    packet = streams[label].pop(n)
                    digest.update(packet)
                    sizes[n] = len(packet)
                    restore(torch,c,n,packet,w,h,levels)
            phase(label+"_decode",decode)
            actual = len(container)+sum(sizes.values())
            if actual!=size or actual>old.GB or streams[label]:
                raise ValueError("actual stream length mismatch")
            arm = phase(label,lambda:old.evaluate(torch,model,tok,c))
            arm.update(stream_bytes=actual, decimal_gb=actual/1e9, gib=actual/2**30,
                       bpp=actual*8/report["params"], tensor_bytes=sizes, sha256=digest.hexdigest(),
                       decoded_weight_bytes=sum(w.nbytes for w in state.values()))
            report["arms"][label] = arm
            old.write(args.out,report)
    report.update(generation_complete=True,elapsed_s=time.perf_counter()-start,
                  peak_cuda_allocated_bytes=max(p["peak_allocated_bytes"] for p in report["phases"].values()))
    old.write(args.out,report)


def validate(report):
    if (report["experiment"]!="MB060_r005" or report["revision"]!=REV or report["suite_hash"]!=old.suite_hash()
            or report["system"]!=old.SYSTEM or report["cap"]!=old.CAP or not report["generation_complete"]
            or report["limit"]!=old.GB or set(report["arms"])!={"bf16",*ARMS}
            or report["params"]!=14_770_033_664 or report["weight_tensor_bytes"]!=2*report["params"]):
        raise ValueError("model or suite mismatch")
    for name,arm in report["arms"].items():
        if name in ARMS:
            sizes = arm["tensor_bytes"]
            if (list(sizes)!=report["tensor_order"] or any(type(v)!=int or v<=0 for v in sizes.values())
                    or report["header_bytes"]+sum(sizes.values())!=arm["stream_bytes"]
                    or arm["stream_bytes"]!=report["planned_stream_bytes"] or arm["stream_bytes"]>old.GB
                    or arm["decoded_weight_bytes"]!=report["weight_tensor_bytes"]):
                raise ValueError("invalid stream accounting")
        if set(arm["ppl"])!={"rust","prose","python"}:
            raise ValueError("missing PPL guard")
        for values in arm["ppl"].values():
            if not 0 < values["macro_ppl"] < math.inf:
                raise ValueError("bad PPL")
        for row,t in zip(arm["rows"],old.tasks(),strict=True):
            if (row["task_id"]!=t.task_id or row["kind"]!=t.kind or row["tier"]!=t.tier or
                    not 0<row["wall_s"]<3600 or not 0<row["tokens"]<=old.CAP):
                raise ValueError("invalid task evidence")


def verify(args):
    report = json.loads(args.verify.read_text())
    validate(report)
    check = old.sandbox()
    old.check_reference(check)
    baseline = report["arms"]["bf16"]
    for label in ("bf16",*ARMS):
        arm = report["arms"][label]
        rows = arm["rows"]
        for row,t in zip(rows,old.tasks(),strict=True):
            start = time.perf_counter()
            if t.kind=="math":
                result = old.gate.verify_task(t,row["text"])
                ok,reason = result.passed,result.error
            else:
                ok,reason = check(t,row["text"])
            row.update(passed=ok,reason=reason,verify_s=time.perf_counter()-start)
        hits = sum(r["passed"] for r in rows)
        wall = sum(r["wall_s"] for r in rows)
        tokens = sum(r["tokens"] for r in rows)
        arm["ttca"] = dict(passed=hits,total=12,pass_at_1=hits/12,seconds=wall,
            tokens=tokens,end_to_end_tps=tokens/wall,ttca_s=wall/hits if hits else None,
            at_cap=sum(r["at_cap"] for r in rows), verifier_seconds=sum(r["verify_s"] for r in rows),
            by_kind={k:sum(r["passed"] for r in rows if r["kind"]==k) for k in ("math","rust")},
            by_tier={k:sum(r["passed"] for r in rows if r["tier"]==k) for k in ("easy","medium","hard")},
            gained=sum(r["passed"] and not b["passed"] for r,b in zip(rows,baseline["rows"])),
            lost=sum(b["passed"] and not r["passed"] for r,b in zip(rows,baseline["rows"])))
        arm["ppl_ratio"] = {k:v["macro_ppl"]/baseline["ppl"][k]["macro_ppl"] for k,v in arm["ppl"].items()}
        arm["ppl_pass"] = max(arm["ppl_ratio"].values())<=PPL_RATIO
        arm["decimal_pass"] = label in ARMS and hits>=7
        arm["guarded_pass"] = arm["decimal_pass"] and arm["ppl_pass"]
        print(label,hits,arm["ppl_ratio"],flush=True)
    report.update(verified=True,verifier="macOS sandbox-exec rustc --test, TTCA frozen math extraction",
                  rustc=subprocess.check_output(["rustc","--version"],text=True).strip(),
                  verdict="PASS_WEIGHT_STREAM" if any(a["decimal_pass"] for a in report["arms"].values())
                  else "FAIL_WEIGHT_STREAM")
    old.write(args.out,report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=6004)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--verify",type=Path)
    args = parser.parse_args()
    if args.verify:
        if args.verify.resolve()==args.out.resolve():
            raise ValueError("use a separate output for the scored report")
        verify(args)
    else:
        run(args)
