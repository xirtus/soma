"""Offline MB072 r005 verification. Only Python's standard library is required.

Pass an archived job folder to enforce source, submission and receipt hashes.
--result-only FILE checks a complete standalone payload without archive provenance.
Neither mode imports the model runner, executes model code or remeasures GPU time.
"""
import argparse
import ast
from collections import Counter
from hashlib import sha256
import json
import math
import operator
from pathlib import Path
import random
import re
from statistics import median,mean
import zipfile

ROOT=Path(__file__).resolve().parent
JOB="009p-mb072-r005"
RUNNER="experiment_mb072_r005_monitor.py"
OLD="experiment_mb072_r004_paired_replay.py"
FILES={RUNNER:"0d9898f3903bfcdd5d7925993de83f5c1c57dae5bb1ed2f0b8e50b55bf9a4c5c",
       OLD:"62b759812c3be225855f0c449050b46f2d23a65771d06455a73a262739062b79",
       "eval_gate.py":"37fe228b3bf2eb4f6949cc99cedd7f3c268d9fc4bb9db991853bf5db3fde2926"}
FIXTURE_SHA={
    "train":"762d77561ef40be727ec5de714d757a49c43b61ebe4ad13dfc126bb58bc2d433",
    "monitor":"2bbb97d9568d11346733ba9d45ef1969130c3de304c1f71371f206d2ee8f2d2b",
    "validation":"52e6e16afed137fe8fe11e1cd26886cf7750c6eed2c92fb9247eed013125f449",
    "confirmation":"06f7b9a971154aa3b7c687dd17947b9baf0b7a66b818aa679fb9dbff4f5230f0"}
SEED=72050
PROTOCOL={"uniform22":[22,[1.]],"short6":[6,[1.]],"scaled22":[22,[.5,.75,1.]]}
PROBES=[[x,y] for x in (-23,-3.5,-1,0,1,4.5,27) for y in (-17,-2,0,2,19)]
SCHEDULE=[(SEED+d,a) for d in range(3) for a in (list(PROTOCOL)[d:]+list(PROTOCOL)[:d])]
LIMITS=[
    "Checks decoded answers on the submitted 35 probe pairs at tolerance 1e-5. No token IDs, logits or general program proof.",
    "NLL, losses, token counts, hardware and timing are recorded measurements. No model, tokenizer, optimizer or GPU rerun.",
    "No adapter payloads. Checks expected INT8 sizes, metadata digest links and selection. Cannot rehash weights or establish which weights generated a response.",
    "Checks source and observed ordered scale decisions. A final JSON file cannot prove execution order, blind custody or the absence of other trials.",
    "The same three seeds share one fixture. Speed is a ratio of medians, excludes load, warmup and audits, and is not a confidence bound.",
    "Separation covers exact task names, shapes, prompts, targets and whitespace-normalized Rust texts. The earlier monitor is deliberately reused. No pretraining contamination test.",
]


def require(ok,where):
    if not ok:
        raise ValueError(where)


def sha(raw):
    return sha256(raw).hexdigest()


def canonical(obj):
    return json.dumps(obj,sort_keys=True,allow_nan=False).encode()


def same(a,b,where):
    require(canonical(a)==canonical(b),where)


def loads(raw):
    def unique(pairs):
        obj=dict(pairs)
        require(len(obj)==len(pairs),"duplicate JSON field")
        return obj
    obj=json.loads(raw,object_pairs_hook=unique)
    canonical(obj)  # Reject NaN, Infinity and overflowed numeric literals everywhere.
    return obj


def number(x,where,positive=False):
    require(type(x) in (int,float) and math.isfinite(x) and (x>0 if positive else x>=0),where)
    return x


def close(a,b,where):
    require(type(a) in (int,float) and math.isfinite(a) and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),where)


def read_archive(folder):
    archive=loads((folder/"archive.json").read_bytes())
    names={"job.json","result.json","receipt.json","stdout.log"}
    outputs={k:(folder/k).read_bytes() for k in names}
    require(archive["job"]==folder.name==JOB and archive["complete"] is True and
            archive["outputs"]=={k:sha(v) for k,v in outputs.items()},"archive output identity")
    source=folder/"sources.zip"
    require(sha(source.read_bytes())==archive["inputs"],"archive input digest")
    job=loads(outputs["job.json"])
    require(job["hashes"]==FILES and job["outputs"]==["result.json"] and
            job["argv"]==[RUNNER,"--seed",str(SEED),"--out","result.json"],"submitted recipe")
    with zipfile.ZipFile(source) as z:
        require(sorted(z.namelist())==sorted(["job.json",*FILES]) and
                all(i.file_size<2**20 for i in z.infolist()),"archive source names or bounds")
        same(loads(z.read("job.json")),job,"source manifest")
        require(all(sha(z.read(k))==d for k,d in FILES.items()),"submitted source digest")
    w=loads(outputs["receipt.json"])
    require(w["job"]==job["id"]==JOB and w["code"]==0 and w["timeout"] is False and w["complete"] is True
            and w["errors"]==[] and w["output_hashes"]=={"result.json":sha(outputs["result.json"])}
            and w["elapsed"]==archive["elapsed_s"],"worker receipt")
    return outputs["result.json"],dict(job=JOB,sources_zip_sha256=archive["inputs"],
        receipt_sha256=sha(outputs["receipt.json"]),archive_sha256=sha((folder/"archive.json").read_bytes()),
        elapsed_s=number(w["elapsed"],"elapsed",True))


def constants():
    # Read only static literals in independently pinned local sources.
    values={}
    for name,digest in FILES.items():
        raw=(ROOT/name).read_bytes()
        require(sha(raw)==digest,"local source drift "+name)
        tree=ast.parse(raw)
        if name==RUNNER:
            for item in ast.walk(tree):
                if isinstance(item,ast.keyword) and item.arg in ("gate","timing"):
                    values[item.arg]=ast.literal_eval(item.value)
        for node in tree.body:
            if isinstance(node,(ast.Assign,ast.AnnAssign)):
                target=node.targets[0] if isinstance(node,ast.Assign) else node.target
                if isinstance(target,ast.Name) and target.id in ("SPEC","MODEL","REV","SHAPES","FRESH_RUST",
                                                                 "TRAIN_DOMAINS","HELD_OUT_DOMAINS"):
                    values[target.id]=ast.literal_eval(node.value)
    return values


def fixture(shapes):
    """Regenerate seeded IDs, arithmetic oracles and ordering, including omitted r004 validation."""
    data={}
    rng=random.Random(7203)
    taken=set()
    for split in ("train","monitor","validation","confirmation"):
        fresh=split=="confirmation"
        forms=[a+"+"+b for a in "ASP" for b in "|<>"] if fresh else shapes[split]
        rows=[]
        for form in forms:
            for j in range(3 if split=="monitor" else 4):
                name="calc_"+str(600+len(rows) if fresh else 100+len(taken))
                for _ in range(100):
                    if fresh:
                        c,k=((3,9),(5,13),(7,11),(8,17))[j]
                    else:
                        k,c=rng.randint(2,17),rng.randint(2,19)
                    sign,op,fn={"A":("+","ADD",operator.add),"S":("-","SUB",operator.sub),
                                "P":("*","MUL",operator.mul)}[form[0]]
                    y=[fn(x,z) for x,z in PROBES]
                    expr=f"(in0 {sign} in1)"
                    lines=[f"soma_ir {name} {{","  LD r0, in0","  LD r1, in1",f"  {op} r2, r0, r1"]
                    for idx,symbol in enumerate(form[1:],3):
                        if symbol=="|":
                            y=list(map(abs,y))
                            expr=f"abs({expr})"
                            lines.append(f"  ABS r{idx}, r{idx-1}")
                        else:
                            token,constant,func={"+":("ADDK",c,operator.add),"x":("MULK",k,operator.mul),
                                "<":("MINK",k if fresh else c,min),">":("MAXK",-k,max)}[symbol]
                            y=[func(v,constant) for v in y]
                            expr=(f"({expr} {'+' if symbol=='+' else '*'} {constant}.0)" if symbol in "+x"
                                  else f"{'min' if symbol=='<' else 'max'}({expr}, {constant}.0)")
                            lines.append(f"  {token} r{idx}, r{idx-1}, {constant}.0")
                    if tuple(y) not in taken:
                        break
                require(tuple(y) not in taken,"duplicate probe vector")
                taken.add(tuple(y))
                rows.append(dict(name=name,shape=form,targets=y,code="\n".join(lines+[f"  RET r{idx}","}"]),
                                 prompt=f"Compile soma_ir {name} returning {expr}.",edge=bool(set(form)&set("|<>"))))
        (random.Random(720500) if fresh else rng).shuffle(rows)
        require(sha(canonical(rows))==FIXTURE_SHA[split],"regenerated "+split+" digest")
        data[split]=rows
    return data


def vm(text,case):
    """Independent vector-register interpreter. No eval or generated Python."""
    require(type(text) is str and len(text)<=65536,"invalid answer text")
    match=re.fullmatch(r"soma_ir\s+(\w+)\s*\{([^{}]+)\}",text.strip())
    if not match or match[1]!=case["name"]:
        return "header"
    code=[re.split(r"[,\s]+",s.strip()) for s in match[2].splitlines() if s.strip()]
    if not 1<=len(code)<=16 or len(code[-1])!=2 or code[-1][0]!="RET":
        return "return"
    binary={"ADD":operator.add,"SUB":operator.sub,"MUL":operator.mul}
    immediate={"ADDK":operator.add,"MULK":operator.mul,"MINK":min,"MAXK":max}
    reg={}
    try:
        for ins in code[:-1]:
            op,dst,src,*extra=ins
            if not re.fullmatch(r"r[0-9]{1,2}",dst):
                return "register"
            if op=="LD" and not extra:
                vec=[p[{"in0":0,"in1":1}[src]] for p in PROBES]
            elif op=="ABS" and not extra:
                vec=list(map(abs,reg[src]))
            elif op in binary and len(extra)==1:
                vec=list(map(binary[op],reg[src],reg[extra[0]]))
            elif op in immediate and len(extra)==1 and re.fullmatch(r"-?\d+(?:\.\d+)?",extra[0]):
                vec=[immediate[op](x,float(extra[0])) for x in reg[src]]
            else:
                return "instruction"
            if not all(map(math.isfinite,vec)):
                return "nonfinite"
            reg[dst]=vec
        return "pass" if all(abs(x-y)<=1e-5 for x,y in zip(reg[code[-1][1]],case["targets"],strict=True)) else "value"
    except (KeyError,ValueError,OverflowError):
        return "operand"


def evaluate(value,cases,label):
    require(len(value["rows"])==len(cases),label+" coverage")
    rows=[]
    for row,case in zip(value["rows"],cases,strict=True):
        status=vm(row["text"],case)
        rows.append(dict(name=case["name"],shape=case["shape"],edge=case["edge"],text=row["text"],verdict=status))
    hits=sum(r["verdict"]=="pass" for r in rows)
    recomputed=dict(rows=rows,hits=hits,n=len(rows),edge_hits=sum(r["edge"] and r["verdict"]=="pass" for r in rows),
                    edge_n=sum(r["edge"] for r in rows))
    same(value,recomputed,label+" VM result, case order or count")
    return dict(hits=hits,n=len(rows),verdicts=dict(Counter(r["verdict"] for r in rows)),
                decoded_sha256=sha(canonical(rows)),missed=[r["name"] for r in rows if r["verdict"]!="pass"])


def corpus(record):
    c=constants()
    splits=fixture(c["SHAPES"])
    expected=dict(experiment="MB072_r005",status="COMPLETE",seed=SEED,reused_r004_seed=7203,
        model=c["MODEL"],revision=c["REV"],system=c["SPEC"],sources=FILES,probes=PROBES,protocol=PROTOCOL,
        layers=[12,15,18,21,24,27,30,33,35],rank=4,lr=.003,q4_tensors=252,gate=c["gate"],timing=c["timing"],
        confirmation_sha256=FIXTURE_SHA["confirmation"],rust=dict(exposed=c["HELD_OUT_DOMAINS"],fresh=c["FRESH_RUST"]))
    for field,value in expected.items():
        same(record[field],value,"wrong "+field)
    for field in ("name","shape","prompt","targets"):
        seen=set()
        for key,rows in splits.items():
            vals={canonical(t[field]) for t in rows}
            require(not vals&seen,key+" split overlap "+field)
            require(field=="shape" or len(vals)==len(rows),key+" duplicate "+field)
            seen.update(vals)
    for key,rows in splits.items():
        if key!="validation":
            same(record[key],rows,key+" fixture mismatch")
        require(all(vm(t["code"],t)=="pass" for t in rows),"oracle fails "+key)
    seen=set()
    rust={}
    for key,texts in {"basis":c["TRAIN_DOMAINS"],**expected["rust"]}.items():
        normalized={"".join(text.split()) for text in texts.values()}
        require(len(normalized)==len(texts) and not normalized&seen,"Rust corpus overlap "+key)
        seen.update(normalized)
        rust[key]={name:sha(v.encode()) for name,v in texts.items()}
    return splits,rust


def batches(seed,count):
    result=[]
    for block in range((count+5)//6):
        rng=random.Random(1000*seed+block)
        pool=rng.sample(range(48),24)
        order=rng.sample(pool,12)+rng.sample(pool,12)
        random.Random(5000*seed+block).shuffle(order)
        result.extend(order[j:j+4] for j in range(0,24,4))
    return result[:count]


def monitor(row,tests):
    arm=row["arm"]
    scales=PROTOCOL[arm][1]
    attempts=row["attempts"]
    require(1<=len(attempts)<=len(scales),"scale count")
    # Widths on the pinned 3B Qwen2 host. Rank-4 INT8 A and B, FP32 scales.
    # Header sizes cross-checked using the submitted serializer on zero tensors.
    tensor_params=9*4*(4096+2304+4096)
    expected_size=tensor_params+27*2*4*4+(8504 if arm=="short6" else 8512)+8
    require(row["fp32_bytes"]==4*tensor_params,"FP32 dimensions")
    total=0
    results=[]
    passed=arm!="scaled22"
    for idx,t in enumerate(attempts):
        same(t["scale"],scales[idx],"scale ordering")
        require(t["bytes"]==expected_size and re.fullmatch("[a-f0-9]{64}",t["sha256"]),"adapter size or digest")
        total+=number(t["pack_reload_s"],"serialization",True)+number(t["monitor_s"],"monitor time")
        if arm=="scaled22":
            number(t["monitor_s"],"monitor time",True)
            metrics=evaluate(t["monitor"],tests,"monitor")
            results.append(dict(scale=scales[idx],**metrics))
            passed=metrics["hits"]==12
            if passed:
                require(idx==len(attempts)-1,"continued after first monitor success")
        else:
            require(t["monitor"] is None,"unmonitored control used monitor")
    require(passed or len(attempts)==len(scales),"premature monitor fallback")
    for k in ("scale","bytes","sha256"):
        same(row[k],attempts[-1][k],"selected adapter mismatch "+k)
    require(total<=row["selection_and_serialization_s"]+1e-8,"uncharged monitor time")
    return passed,results


def rust_scores(base,actual,suites,stored):
    require(set(base)==set(actual)==set(suites)==set(stored),"wrong Rust sets")
    recalculated={}
    for label,domains in suites.items():
        before,after=base[label],actual[label]
        require(before.keys()==after.keys()==domains.keys(),"wrong domain set "+label)
        deltas={k:number(after[k],"after NLL",True)-number(before[k],"base NLL",True) for k in domains}
        score=dict(pct=100*math.expm1(mean(deltas.values())),
                   per_domain_pct={k:100*math.expm1(v) for k,v in deltas.items()})
        original=stored[label]
        require(set(original)==set(score) and original["per_domain_pct"].keys()==domains.keys(),"wrong drift fields")
        close(original["pct"],score["pct"],"geometric drift mismatch")
        for k in domains:
            close(original["per_domain_pct"][k],score["per_domain_pct"][k],"domain drift mismatch "+k)
        score["preserved"]=score["pct"]<=.25 and max(score["per_domain_pct"].values())<=1.
        recalculated[label]=score
    return recalculated


def audit(record,archive=None):
    splits,rust=corpus(record)
    for field in ("torch","transformers","gpu"):
        require(type(record[field]) is str and record[field],"missing runtime "+field)
    require(type(record["peak_cuda_bytes"]) is int and record["peak_cuda_bytes"]>0,"peak memory")
    stock={k:evaluate(record["stock_"+k],splits[k],"stock "+k) for k in ("monitor","confirmation")}
    total=sum(number(record[k],k,True) for k in ("load_and_init_s","shared_s","warmup_s","stock_audit_s"))
    require(len(record["runs"])==len(SCHEDULE),"expected exactly nine fits")
    details=[]
    deltas={}
    identities=set()
    steps={}
    for row,(seed,arm) in zip(record["runs"],SCHEDULE,strict=True):
        same([row["seed"],row["arm"]],[seed,arm],"incorrect paired seed or rotation")
        expected=batches(seed,PROTOCOL[arm][0])
        same([s["batch"] for s in row["steps"]],expected,"batch drift")
        for s in row["steps"]:
            number(s["loss"],"training loss")
            require(type(s["tokens"]) is int and s["tokens"]>0,"training token count")
        steps[seed,arm]=row["steps"]
        for field in ("train_setup_s","selection_and_serialization_s","fit_s","audit_s","ready_s"):
            number(row[field],field,True)
        fit=row["train_setup_s"]+row["selection_and_serialization_s"]
        close(row["fit_s"],fit,"fit components mismatch")
        ready=record["shared_s"]+fit
        close(row["ready_s"],ready,"ready components mismatch")
        total+=fit+row["audit_s"]
        monitor_ok,checks=monitor(row,splits["monitor"])
        for t in row["attempts"]:
            require(t["sha256"] not in identities,"reused adapter digest")
            identities.add(t["sha256"])
        confirmation=evaluate(row["confirmation"],splits["confirmation"],"confirmation")
        drift=rust_scores(record["base_nll"],row["nll"],record["rust"],row["rust"])
        details.append(dict(seed=seed,arm=arm,fit_s=fit,ready_s=ready,scale=row["scale"],sha256=row["sha256"],
                            bytes=row["bytes"],monitor=checks,monitor_ok=monitor_ok,confirmation=confirmation,
                            rust=drift,passed=monitor_ok and confirmation["hits"]==36 and
                            all(d["preserved"] for d in drift.values())))
    for seed in range(SEED,SEED+3):
        ref=steps[seed,"uniform22"]
        for arm in ("scaled22","short6"):
            alt=steps[seed,arm]
            require(all(x["tokens"]==y["tokens"] for x,y in zip(ref,alt)),"paired token count drift")
            deltas[f"{seed}-{arm}"]=max(abs(x["loss"]-y["loss"]) for x,y in zip(ref,alt))
    wall=number(record["job_wall_s"],"job wall",True)
    require(wall>=total-1e-7,"job wall shorter than nonoverlapping stages")
    if archive:
        require(wall<=archive["elapsed_s"]+.05,"worker duration too short")
    summary={}
    require(set(record["verdict"])==set(PROTOCOL),"verdict arm set")
    for arm in PROTOCOL:
        matches=[r for r in details if r["arm"]==arm]
        ok=all(r["passed"] for r in matches)
        fit=median(r["fit_s"] for r in matches)
        ready=median(r["ready_s"] for r in matches)
        speed=summary["uniform22"]["median_ready_s"]/ready if arm!="uniform22" else 1.
        derived=dict(quality_and_preservation=ok,median_fit_s=fit,median_ready_s=ready,speedup=speed,
                     faster_and_preserved=ok and speed>1.)
        original=record["verdict"][arm]
        require(set(derived)==set(original),"verdict fields")
        for k,v in derived.items():
            if type(v) is bool:
                require(original[k] is v,"verdict gate mismatch "+arm+" "+k)
            else:
                close(original[k],v,"verdict speed mismatch "+arm+" "+k)
        summary[arm]=derived
    return dict(schema="soma.mb072.r005.offline.v1",verified=True,archive=archive,source_sha256=FILES,
                fixture_sha256=FIXTURE_SHA,rust_sha256=rust,stock=stock,runs=details,verdict=summary,
                job_wall_s=wall,unattributed_wall_s=wall-total,paired_training_loss_max_delta=deltas,
                vm_generations_checked=48+9*36+sum(12*len(d["monitor"]) for d in details),
                limitations=LIMITS+([] if archive else ["Result-only mode. No worker receipt or archived submission evidence."]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",nargs="?",type=Path)
    parser.add_argument("--result-only",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if (args.folder is None)==(args.result_only is None):
        parser.error("provide one archive directory or --result-only FILE")
    try:
        raw,pins=read_archive(args.folder) if args.folder else (args.result_only.read_bytes(),None)
        report=audit(loads(raw),pins)
        report.update(input_sha256=sha(raw),verifier_sha256=sha(Path(__file__).read_bytes()))
        if args.out:
            with args.out.open("x") as f:
                json.dump(report,f,indent=2,allow_nan=False)
                f.write("\n")
            print(json.dumps({k:report[k] for k in ("input_sha256","archive","vm_generations_checked","verdict","limitations")},indent=2))
        else:
            print(json.dumps(report,indent=2,allow_nan=False))
    except (ValueError,KeyError,TypeError,IndexError,OSError,OverflowError,zipfile.BadZipFile) as e:
        parser.exit(1,f"Verification failed: {e}\n")


if __name__=="__main__":
    main()
