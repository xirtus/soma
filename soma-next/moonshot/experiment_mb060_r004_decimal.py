"""MB060_r004. Explicit weight streams, BF16 reconstruction, frozen 12-task TTCA.

CUDA only generates text and measures PPL. The local --verify pass checks all
Rust answers with the original harness under mandatory macOS sandbox profiles.
Runtime GPU allocations include BF16 reconstruction and are not stream bytes.
"""
import argparse
import dataclasses
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

import ttca_gate as gate

GB = 4_300_000_000
GIB = 43 * (1 << 30) // 10
BUDGETS = {"decimal_fixed": GB, "decimal_kv": GB, "gib_fixed": GIB}
SYSTEM = "You are a precise Rust and mathematics problem solver. Think concisely, then output the exact final answer."
CAP = 256


def tasks():
    items = gate.get_frozen_suite()
    assert len(items) == len({t.task_id for t in items}) == 12
    assert sum(t.kind == "rust" for t in items) == 6
    return items


def suite_hash():
    return hashlib.sha256(json.dumps([dataclasses.asdict(t) for t in tasks()],sort_keys=True).encode()).hexdigest()


def write(path, data):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def sandbox():
    # Reuse soma-evals process group timeout and macOS compiler confinement.
    # The test executable receives a separate restricted policy.
    if sys.platform!="darwin" or not shutil.which("sandbox-exec"):
        raise RuntimeError("Use --verify on the local Mac. No unsandboxed fallback.")
    import shlex
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"reap-src"/"evals"))
    from soma_evals import verify as runner
    preset = runner.sandbox("macos")
    rustc = Path(subprocess.check_output(["rustup","which","rustc"],text=True).strip()).resolve()
    if not rustc.is_file():
        raise RuntimeError("rustc not available")
    policy = """(version 1)
(allow default)
(deny network*)
(deny process-fork)
(deny process-exec)
(allow process-exec (literal (param "TEST")))
(deny file-write*)
(deny file-read* (subpath "/Users") (subpath "/Volumes") (subpath "/private/tmp")
                 (subpath "/private/var/folders"))
(allow file-read* (literal (param "TEST")))
"""
    def check(task, text):
        code = gate.extract_rust_code(text)
        code = re.sub(r"#\[cfg\(test\)\]\s*mod\s+\w+\s*\{.*$", "",code,flags=re.S)
        # Pure function answers only. No crate directives, external modules,
        # compile-time reads, or alternate test entry points.
        if (len(code)>12000 or not code.strip() or re.search(
                r"#\s*!?\s*\[|\b(?:include(?:_str|_bytes)?|env|option_env|macro_rules|print|println|eprintln|eprint|dbg)\s*!|"
                r"\b(?:unsafe|extern|mod|process|thread|net|fs|io|asm|global_asm)\b",code)):
            return False,"outside_pure_function_policy"
        with tempfile.TemporaryDirectory(prefix="mb060-") as folder:
            work = Path(folder).resolve()
            source = work/"lib.rs"
            binary = work/"tests"
            source.write_text("#![forbid(unsafe_code)]\n#![allow(dead_code,unused_variables,unused_imports)]\n"
                              +code+"\n"+task.test_harness+"\n")
            env = dict(PATH="/usr/bin:/bin",HOME=str(work),TMPDIR=str(work),LANG="C",RUST_BACKTRACE="0")
            command = [str(rustc),"--test","--edition=2021",str(source),"-o",str(binary)]
            rc, output, _, timed = runner._run(command,work,env,15,preset["cmd"],rw=work)
            if timed or rc:
                return False,"compile_timeout" if timed else "compile_error"
            cmd = "sandbox-exec -D TEST="+shlex.quote(str(binary))+" -p "+shlex.quote(policy)
            rc, output, _, timed = runner._run([str(binary),"--test-threads=1"],work,env,5,cmd,rw=work)
            expected, = re.findall(r"#\[test\]\s*fn\s+(\w+)",task.test_harness)
            ok = rc==0 and f"test tests::{expected} ... ok" in output
            return ok,"" if ok else "test_timeout" if timed else "test_failed"
    return check


def check_reference(check):
    for t in tasks():
        if t.kind=="rust":
            ok, reason = check(t,t.reference_solution)
            if not ok:
                raise RuntimeError(f"Sandbox positive control failed {t.task_id}: {reason}")
        else:
            assert gate.verify_task(t,t.reference_solution).passed
    p = next(t for t in tasks() if t.task_id=="easy_rust_pow2")
    assert check(p,"pub fn is_pow2(_:u64)->bool {false}")== (False,"test_failed")
    assert check(p,'pub fn is_pow2(_:u64)->bool {env!("HOME")==""}')[1]=="outside_pure_function_policy"
    print("PASS: six Rust and six math reference controls, failed assertion and policy rejection",flush=True)


def allocate(codec, label, variants, scores, header_bytes, layers):
    if label!="decimal_kv":
        return codec.allocate(variants,scores,header_bytes,BUDGETS[label],layers,False)
    # GQA reuses K/V across query heads. Protect those compact projections
    # throughout the stack before edge-layer Q/O. Never rank on benchmark loss.
    plan = {name:min(options) for name,options in variants.items()}
    size = header_bytes + sum(len(variants[n][b]) for n,b in plan.items())
    if size>GB:
        raise ValueError("Budget below codec floor")
    def order(name):
        i = int(name.split(".")[2])
        priority = (0 if name.endswith(("k_proj.weight","v_proj.weight"))
                    else 1 if ".self_attn." in name else 2)
        return priority,min(i,layers-i-1),name
    for n in sorted(scores,key=order):
        delta = len(variants[n][3])-len(variants[n][2])
        if size+delta<=GB:
            size += delta
            plan[n]=3
    return plan,size


def ppl(model, tok, corpora):
    metrics = {}
    for kind, texts in corpora.items():
        samples = {}
        for name,text in texts.items():
            ids = tok(text,return_tensors="pt").input_ids.to(model.device)
            loss = model(input_ids=ids,labels=ids,use_cache=False).loss.item()
            samples[name] = dict(nll=loss,tokens=ids.numel()-1)
        total = sum(r["tokens"] for r in samples.values())
        avg = sum(r["tokens"]*r["nll"] for r in samples.values())/total
        metrics[kind] = dict(tokens=total,token_nll=avg,token_ppl=math.exp(avg),
                             macro_ppl=math.exp(sum(r["nll"] for r in samples.values())/len(samples)),
                             samples=samples)
    return metrics


def evaluate(torch,model,tok,codec):
    stats = ppl(model,tok,codec.CORPORA)
    warm = tok("A small timing warmup.",return_tensors="pt").input_ids.to(model.device)
    model.generate(warm,max_new_tokens=3,do_sample=False,pad_token_id=tok.eos_token_id)
    rows = []
    for t in tasks():
        prompt = tok.apply_chat_template([dict(role="system",content=SYSTEM),dict(role="user",content=t.prompt)],
                                         tokenize=False,add_generation_prompt=True)
        ids = tok(prompt,return_tensors="pt").input_ids.to(model.device)
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = model.generate(ids,max_new_tokens=CAP,do_sample=False,pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        generated = out[0,ids.shape[1]:]
        text = tok.decode(generated,skip_special_tokens=True)
        rows.append(dict(task_id=t.task_id,kind=t.kind,tier=t.tier,text=text,wall_s=elapsed,
                         tokens=generated.numel(),at_cap=generated.numel()==CAP,
                         passed=gate.verify_task(t,text).passed if t.kind=="math" else None))
    return dict(ppl=stats,rows=rows)


def verify(args):
    report = json.loads(args.verify.read_text())
    if (report["experiment"]!="MB060_r004" or report["suite_hash"]!=suite_hash()
            or not report["generation_complete"] or set(report["arms"])!={"bf16",*BUDGETS}):
        raise ValueError("Incomplete generation report or frozen suite mismatch")
    check = sandbox()
    check_reference(check)
    for label,arm in report["arms"].items():
        rows = arm["rows"]
        if label!="bf16":
            assert report["header_bytes"]+sum(arm["tensor_bytes"].values())==arm["stream_bytes"]<=BUDGETS[label]
        for row,t in zip(rows,tasks(),strict=True):
            if (row["task_id"]!=t.task_id or row["kind"]!=t.kind or not 0<row["wall_s"]<3600
                    or not 0<row["tokens"]<=CAP):
                raise ValueError("Unexpected task or timing")
            start = time.perf_counter()
            if t.kind=="math":
                result = gate.verify_task(t,row["text"])
                ok, reason = result.passed, result.error
                row["boxed"] = "\\boxed{" in row["text"]
            else:
                ok, reason = check(t,row["text"])
            row.update(passed=ok, reason=reason, verify_s=time.perf_counter()-start)
        hits = sum(r["passed"] for r in rows)
        seconds = sum(r["wall_s"] for r in rows)
        tokens = sum(r["tokens"] for r in rows)
        baseline = report["arms"]["bf16"]["rows"]
        arm["ttca"] = dict(passed=hits,total=12,pass_at_1=hits/12,
                           by_kind={k:sum(r["passed"] for r in rows if r["kind"]==k) for k in ("math","rust")},
                           by_tier={k:sum(r["passed"] for r in rows if r["tier"]==k) for k in ("easy","medium","hard")},
                           tokens=tokens,at_cap=sum(r["at_cap"] for r in rows),
                           seconds=seconds,end_to_end_tps=tokens/seconds,ttca_s=seconds/hits if hits else None,
                           verifier_seconds=sum(r["verify_s"] for r in rows),
                           gained=sum(r["passed"] and not b["passed"] for r,b in zip(rows,baseline)),
                           lost=sum(b["passed"] and not r["passed"] for r,b in zip(rows,baseline)))
        arm["decimal_pass"] = label.startswith("decimal_") and arm["stream_bytes"]<=GB and hits>=7
        print(label,arm["ttca"],flush=True)
    report.update(verified=True,verifier="macOS sandbox-exec rustc --test, TTCA frozen math extraction",
                  rustc=subprocess.check_output(["rustc","--version"],text=True).strip(),
                  verdict="PASS_WEIGHT_STREAM" if any(a["decimal_pass"] for a in report["arms"].values())
                  else "FAIL_WEIGHT_STREAM")
    write(args.out,report)


def run(args):
    import torch
    import transformers
    import experiment_mb060_r003_budget as codec
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    start = time.perf_counter()
    report = dict(experiment="MB060_r004",model=codec.MODEL,seed=args.seed,suite_hash=suite_hash(),
                  system=SYSTEM,cap=CAP,limits=BUDGETS,torch=str(torch.__version__),
                  transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),packed_inference=False,
                  calibration=codec.CAL,held_out=codec.CORPORA,generation_complete=False,verified=False,
                  verdict="PENDING_LOCAL_SANDBOX",phases={},arms={},
                  source_sha256={Path(p).name:hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                 for p in (__file__,codec.__file__,gate.__file__)})
    def phase(name,fn):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        value = fn()
        torch.cuda.synchronize()
        stats = dict(seconds=time.perf_counter()-begin,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                     peak_reserved_bytes=torch.cuda.max_memory_reserved(),end_allocated_bytes=torch.cuda.memory_allocated())
        report["phases"][name]=stats
        print(name,stats,flush=True)
        return value

    tok = transformers.AutoTokenizer.from_pretrained(codec.MODEL)
    model = phase("load",lambda:transformers.AutoModelForCausalLM.from_pretrained(
        codec.MODEL,dtype=torch.bfloat16,device_map={"":0},low_cpu_mem_usage=True).eval())
    state = model.state_dict()
    count = sum(w.numel() for w in state.values())
    container = codec.header(json.loads(model.config.to_json_string(use_diff=False)),len(state))
    report.update(params=count,header_bytes=len(container),weight_tensor_bytes=sum(w.nbytes for w in state.values()),
                  revision=getattr(model.config,"_commit_hash",None))
    with torch.inference_mode():
        report["arms"]["bf16"] = phase("bf16",lambda:evaluate(torch,model,tok,codec))
        write(args.out,report)
        h = codec.hadamard(model.device)
        variants,scores,levels = phase("encode",lambda:codec.build(
            state,codec.moment(model,tok),h,args.seed,container))
        report["floor_bytes"] = len(container)+sum(len(v[min(v)]) for v in variants.values())
        for label,limit in BUDGETS.items():
            plan,size = allocate(codec,label,variants,scores,len(container),len(model.model.layers))
            stream_hash = hashlib.sha256(container)
            sizes = {}
            def restore():
                for n,w in state.items():
                    packet = variants[n][plan[n]]
                    sizes[n] = len(packet)
                    stream_hash.update(packet)
                    codec.restore(n,packet,w,h,levels)
            phase(label+"_restore",restore)
            if len(container)+sum(sizes.values())!=size or size>limit or len(sizes)!=len(state):
                raise ValueError("Actual serialized stream size mismatch")
            result = phase(label,lambda:evaluate(torch,model,tok,codec))
            result.update(stream_bytes=size,decimal_gb=size/1e9,gib=size/2**30,limit_bytes=limit,
                          bpp=8*size/count,bits=plan,tensor_bytes=sizes,sha256=stream_hash.hexdigest(),
                          decimal_size_pass=size<=GB)
            report["arms"][label]=result
            print(label,size,{k:v["macro_ppl"] for k,v in result["ppl"].items()},flush=True)
            write(args.out,report)
    report.update(generation_complete=True,elapsed_s=time.perf_counter()-start,
                  peak_cuda_allocated_bytes=max(p["peak_allocated_bytes"] for p in report["phases"].values()))
    write(args.out,report)


def smoke(seed):
    import experiment_mb060_r003_budget as codec
    codec.smoke(seed)
    names = ["model.layers.0.self_attn.q_proj.weight","model.layers.2.self_attn.v_proj.weight",
             "model.layers.0.mlp.down_proj.weight"]
    class Packet:
        def __init__(self,n):
            self.n = n
        def __len__(self):
            return self.n
    variants = {n:{2:Packet(1),3:Packet(101)} for n in names}
    scores = {n:dict(extra_bytes=100) for n in names}
    for label,expected in (("decimal_fixed",names[0]),("decimal_kv",names[1])):
        plan,size = allocate(codec,label,variants,scores,GB-103,4)
        assert size==GB and [n for n,b in plan.items() if b==3]==[expected]
    assert GIB==codec.LIMIT and GB<GIB
    check_reference(sandbox())
    print("PASS: exact decimal allocation and KV priority")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=6004)
    p.add_argument("--out",type=Path,default=Path("/tmp/mb060_r004.json"))
    p.add_argument("--verify",type=Path)
    p.add_argument("--smoke",action="store_true")
    args = p.parse_args()
    if args.smoke:
        smoke(args.seed)
    elif args.verify:
        if args.verify.resolve()==args.out.resolve():
            raise ValueError("Use a separate scored output path")
        verify(args)
    else:
        run(args)
