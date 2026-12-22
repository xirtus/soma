"""MB060_r006. Calibrated, groupwise error feedback before INT2/3 rounding.

Decode format and budget unchanged from r005. GPU produces answers only.
Local --verify reads the frozen raw report and requires the macOS sandbox.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time

import torch
import experiment_mb060_r003_budget as c
import experiment_mb060_r004_decimal as old
import experiment_mb060_r005_gain as gain

SEED=6004
ARMS=("decimal_gain8","decimal_feedback")
DAMP=.25
POLICY=dict(
    method="Same r005 calibration, seed, KV-first allocation, transforms, FP16 row maxima and gain8 stream. "
           "Feedback corrects the next H128 group before rounding by a ridge solve over unencoded groups. "
           "Embedding, lm_head, vectors and first group unchanged. No calibration data needed at decode.",
    damping=DAMP,order="ascending input group",objective="squared token error + damp * trace(Z Z^T)/tokens * squared weight error",
    gate="Feedback must reach >=7/12 within 4300000000 bytes, every domain macro PPL <=1.30x same-run BF16. "
         "Report paired gains and losses. Claim improvement over gain8 only if also strictly more TTCA hits.",
    limits="Fixed reused 12 tasks and short PPL corpora, exploratory. Model weights only. "
           "Host streams decoded to BF16. Calibration error is in-sample. No packed inference or memory claim.")


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def sources():
    return {Path(f).name:gain.sha(Path(f).read_bytes()) for f in
            (__file__,gain.__file__,old.__file__,c.__file__,c.eval_gate.__file__,old.gate.__file__)}


def operators(z):
    """z[g] is T x 128. Each solve is T x T, independent of the input width.

    With residual R from earlier groups, minimize ||R - C Z_tail.T||^2 + lambda ||C||^2.
    The first 128 columns of C are R (lambda I + Z_tail Z_tail.T)^-1 Z_g.
    Re-solve after actual quantization of each group, without splitting individual codes.
    """
    gram=z @ z.transpose(1,2)
    suffix=gram.flip(0).cumsum(0).flip(0)
    ridge=(DAMP*z.square().sum()/z.size(1)).clamp_min(1e-12)
    suffix.diagonal(dim1=1,dim2=2).add_(ridge)
    L,info=torch.linalg.cholesky_ex(suffix)
    require(not info.any().item(),"non-positive calibration system")
    y=torch.linalg.solve_triangular(L,z,upper=False)
    return torch.linalg.solve_triangular(L.transpose(1,2),y,upper=True)


def packet(name,w,bits,scale,top,gains,indices):
    parts=[c.prefix(name,w,bits),c.raw(scale)]
    for i in range(0,len(w),c.CHUNK):
        s=slice(i,i+c.CHUNK)
        parts.extend((c.raw(top[s]),c.raw(gains[s]),c.pack(indices[s].contiguous(),bits)))
    buf=b"".join(parts)
    require(len(buf)==gain.lengths(c,name,w)[bits],"packet length "+name)
    return buf


def encode(name,w,bits,x,h,levels,gen):
    require(w.dtype==torch.bfloat16 and bits in gain.lengths(c,name,w),"layout "+name)
    if bits==16:
        return (c.prefix(name,w,bits)+c.raw(w),)*2
    if c.protected(name):
        # Chunked path for the two 778M-weight vocabulary matrices.
        buf=gain.encode(torch,c,name,w,bits,None,h,levels,gen)[0]
        return buf,buf
    require(x is not None and x.ndim==2 and x.size(1)==w.size(1) and len(x)>0,"calibration "+name)
    x=x.float()
    diag=x.square().mean(0)
    diag=diag/diag.mean().clamp_min(1e-12)
    signs=torch.randint(2,(w.size(1),),device=w.device,generator=gen)*2-1
    scale=(diag.pow(.25).clamp(.25,4)*signs).half()
    z=((x/scale.float()).reshape(-1,c.G) @ h).view(len(x),-1,c.G).transpose(0,1).contiguous()
    transform=operators(z)
    # Keep r005's chunk sizes for the control. The FP16 row maxima are fixed
    # before feedback, so its residual accounts for the exact stored gain code.
    chunks=[]
    for block in w.split(c.CHUNK):
        a=(block.float()*scale.float()).reshape(-1,c.G) @ h
        idx,_,g=gain.refine(torch,a,levels[bits])
        g=g.view(len(block),-1)
        top=g.amax(1,keepdim=True).half()
        codes=(g/top.float().clamp_min(1e-15)*255).round().clamp(0,255).byte()
        chunks.append((a.view(len(block),-1,c.G),top,codes,idx.view(len(block),-1,c.G).byte()))
    a,top,codes,idx=[torch.cat(v) for v in zip(*chunks)]
    del chunks
    plain=packet(name,w,bits,scale,top,codes,idx)
    a=a.transpose(0,1).contiguous()
    topf=top.float()
    residual=torch.zeros(len(w),len(x),device=w.device)
    for j in range(len(z)):
        if j:
            adjusted=a[j]+residual @ transform[j]
            index,_,g=gain.refine(torch,adjusted,levels[bits])
            code=(g/topf.clamp_min(1e-15)*255).round().clamp(0,255).byte()
            idx[:,j]=index
            codes[:,j:j+1]=code
        else:
            index=idx[:,0].int()
            code=codes[:,:1]
        actual=levels[bits][index]*(code.float()*topf/255)
        residual.addmm_(a[j]-actual,z[j].T)
    return plain,packet(name,w,bits,scale,top,codes,idx)


def build(state,samples,allocation,h,levels,seed):
    gen=torch.Generator(device=h.device).manual_seed(seed)
    streams={a:{} for a in ARMS}
    metrics={}
    for n,w in state.items():
        packets=encode(n,w,allocation[n],samples.get(n),h,levels,gen)
        for a,buf in zip(ARMS,packets,strict=True):
            streams[a][n]=buf
        if n in samples:
            # Independent audit on the actual serialized packets after BF16 roundtrip.
            x=samples[n].float()
            decoded=torch.empty_like(w)
            scores=[]
            for buf in packets:
                gain.restore(torch,c,n,buf,decoded,h,levels)
                error=decoded.float()-w.float()
                scores.extend([(error @ x.T).square().sum(),error.square().sum()])
            metrics[n]=torch.stack(scores)
    values=torch.stack(list(metrics.values())).cpu().tolist()
    audit={n:{arm:dict(output_sse=nums[2*i],weight_sse=nums[2*i+1]) for i,arm in enumerate(ARMS)}
           for n,nums in zip(metrics,values,strict=True)}
    return streams,audit


def shape_state():
    def tensor(*shape):
        return torch.empty(*shape,device="meta",dtype=torch.bfloat16)
    state={"model.embed_tokens.weight":tensor(152064,5120)}
    for i in range(48):
        key=f"model.layers.{i}."
        for proj,width in zip("qkvo",(5120,1024,1024,5120)):
            name=key+"self_attn."+proj+"_proj."
            state[name+"weight"]=tensor(width,5120)
            if proj!="o":
                state[name+"bias"]=tensor(width)
        for proj in ("gate","up","down"):
            state[key+"mlp."+proj+"_proj.weight"]=tensor(5120,13824) if proj=="down" else tensor(13824,5120)
        for norm in ("input_layernorm","post_attention_layernorm"):
            state[key+norm+".weight"]=tensor(5120)
    state.update({"model.norm.weight":tensor(5120),"lm_head.weight":tensor(152064,5120)})
    return state


def summary(metrics):
    result={}
    for metric in ("output_sse","weight_sse"):
        base,new=([row[arm][metric] for row in metrics.values()] for arm in ARMS)
        require(all(math.isfinite(v) and v>=0 for v in base+new) and sum(base)>0,"invalid SSE")
        result[metric]=dict(summed_ratio=math.fsum(new)/math.fsum(base),improved=sum(a<b for a,b in zip(new,base)),n=len(base))
    return result


def run(args):
    import transformers
    require(args.seed==SEED,"fixed seed")
    start = time.perf_counter()
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    report = dict(experiment="MB060_r006", model=c.MODEL, revision=gain.REV, seed=args.seed,
                  suite_hash=old.suite_hash(), system=old.SYSTEM, cap=old.CAP, limit=old.GB,
                  torch=str(torch.__version__), transformers=transformers.__version__,
                  gpu=torch.cuda.get_device_name(), packed_inference=False, calibration=gain.CAL, held_out=c.CORPORA,
                  policy=POLICY, phases={},arms={},generation_complete=False,verified=False,
                  verdict="PENDING_LOCAL_SANDBOX",source_sha256=sources())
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
    options = dict(revision=gain.REV,local_files_only=True)
    tok = transformers.AutoTokenizer.from_pretrained(c.MODEL,**options)
    model = phase("load",lambda:transformers.AutoModelForCausalLM.from_pretrained(
        c.MODEL,dtype=torch.bfloat16,device_map={"":0},low_cpu_mem_usage=True,**options).eval())
    state = model.state_dict()
    report["config"]=json.loads(model.config.to_json_string(use_diff=False))
    container = gain.header(c,report["config"],len(state))
    metadata,_ = c.unframe(container)
    allocation,size = gain.plan(c,state,len(container),len(model.model.layers))
    report.update(header_bytes=len(container), header_sha256=gain.sha(container), params=sum(w.numel() for w in state.values()),
                  weight_tensor_bytes=sum(w.nbytes for w in state.values()),planned_stream_bytes=size,
                  decoded_dtype="bfloat16", tensor_order=list(state), bits=allocation)
    print("plan",size,"bytes",flush=True)
    old.write(args.out,report)
    with torch.inference_mode():
        h = c.hadamard(model.device)
        levels = {int(k):torch.tensor(v,device=model.device) for k,v in metadata["levels"].items()}
        samples,report["calibration_tokens"] = phase("calibrate",lambda:gain.capture(torch,model,tok))
        streams,metrics = phase("encode_and_roundtrip",lambda:build(state,samples,allocation,h,levels,args.seed))
        report.update(calibration_errors=metrics,calibration_summary=summary(metrics))
        print(report["calibration_summary"],flush=True)
        for stream in streams.values():
            require(len(container)+sum(map(len,stream.values()))==size<=old.GB,"actual cap")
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
                    gain.restore(torch,c,n,packet,w,h,levels)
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
    validate(report)
    old.write(args.out,report)


def accounting(r):
    state=shape_state()
    header=gain.header(c,r["config"],len(state))
    bits,size=gain.plan(c,state,len(header),48)
    lengths={n:gain.lengths(c,n,w)[bits[n]] for n,w in state.items()}
    require(r["header_bytes"]==len(header) and r["header_sha256"]==gain.sha(header)
            and r["tensor_order"]==list(state) and r["bits"]==bits and r["planned_stream_bytes"]==size
            and size==len(header)+sum(lengths.values())<=old.GB,"stream plan")
    seen=set()
    for label in ARMS:
        a=r["arms"][label]
        require(a["tensor_bytes"]==lengths and list(a["tensor_bytes"])==list(state) and
                a["stream_bytes"]==size and a["bpp"]==8*size/r["params"] and a["decimal_gb"]==size/1e9
                and a["gib"]==size/2**30 and a["decoded_weight_bytes"]==r["weight_tensor_bytes"]
                and re.fullmatch("[0-9a-f]{64}",a["sha256"]) and a["sha256"] not in seen,"stream "+label)
        seen.add(a["sha256"])


def validate(r):
    expected=dict(experiment="MB060_r006",seed=SEED,policy=POLICY,model=c.MODEL,revision=gain.REV,
                  cap=old.CAP,system=old.SYSTEM,suite_hash=old.suite_hash(),limit=old.GB,
                  calibration=gain.CAL,held_out=c.CORPORA,params=14_770_033_664,weight_tensor_bytes=29_540_067_328,
                  generation_complete=True,decoded_dtype="bfloat16",packed_inference=False,source_sha256=sources())
    for k,v in expected.items():
        require(r[k]==v,"recipe "+k)
    accounting(r)
    require(set(r["arms"])=={"bf16",*ARMS},"arms")
    names={n for n,w in shape_state().items() if w.ndim==2 and not c.protected(n)}
    require(set(r["calibration_errors"])==names and r["calibration_summary"]==summary(r["calibration_errors"]),
            "calibration report")
    require(0<r["calibration_tokens"]<=1024,"calibration length")
    for label,a in r["arms"].items():
        require(set(a["ppl"])==set(c.CORPORA),"domains")
        for k,items in c.CORPORA.items():
            p=a["ppl"][k]
            data=p["samples"]
            require(data.keys()==items.keys(),"domain "+k)
            rows=list(data.values())
            require(all(type(t["tokens"]) is int and t["tokens"]>0 and 0<t["nll"]<100 for t in rows),"nll")
            n=sum(t["tokens"] for t in rows)
            loss=sum(t["tokens"]*t["nll"] for t in rows)/n
            macro=math.exp(sum(t["nll"] for t in rows)/len(rows))
            require(n==p["tokens"] and math.isclose(loss,p["token_nll"],rel_tol=1e-12)
                    and math.isclose(math.exp(loss),p["token_ppl"],rel_tol=1e-12)
                    and math.isclose(macro,p["macro_ppl"],rel_tol=1e-12),"PPL aggregation")
            base=r["arms"]["bf16"]["ppl"][k]["samples"]
            require(all(data[t]["tokens"]==base[t]["tokens"] for t in items),"different sequences")
        for row,t in zip(a["rows"],old.tasks(),strict=True):
            require(row["task_id"]==t.task_id and row["kind"]==t.kind and row["tier"]==t.tier
                    and type(row["tokens"]) is int and 0<row["tokens"]<=old.CAP
                    and row["at_cap"]==(row["tokens"]==old.CAP) and 0<row["wall_s"]<3600
                    and type(row["text"]) is str and len(row["text"])<=12000,"task "+t.task_id)
        require(sum(t["wall_s"] for t in a["rows"])<=r["phases"][label]["seconds"],"task timing")


def decide(arms):
    test=arms[ARMS[1]]
    control=arms[ARMS[0]]
    passed=test["guarded_pass"]
    return dict(guarded_pass=passed,improves_gain8=passed and test["ttca"]["passed"]>control["ttca"]["passed"],
                gained_vs_gain8=[r["task_id"] for r,b in zip(test["rows"],control["rows"]) if r["passed"] and not b["passed"]],
                lost_vs_gain8=[r["task_id"] for r,b in zip(test["rows"],control["rows"]) if b["passed"] and not r["passed"]])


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
        arm["ppl_pass"] = max(arm["ppl_ratio"].values())<=gain.PPL_RATIO
        arm["decimal_pass"] = label in ARMS and hits>=7
        arm["guarded_pass"] = arm["decimal_pass"] and arm["ppl_pass"]
        print(label,hits,arm["ppl_ratio"],flush=True)
    report.update(verified=True,verifier="macOS sandbox-exec rustc --test, TTCA frozen math extraction",
                  rustc=subprocess.check_output(["rustc","--version"],text=True).strip(),
                  raw_sha256=gain.sha(args.verify.read_bytes()),verdict=decide(report["arms"]))
    print(report["verdict"])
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
