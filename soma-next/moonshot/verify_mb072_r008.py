"""R008 archive check. No submitted code is executed. Reconstruct the token-constrained
path, vector-interpret all accepted programs and independently recover symbolic structure."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import zipfile

import experiment_mb072_r008_grammar as e
from verify_mb072_r005 import PROBES,sha,loads,require,same,number,vm,rust_scores

RUNNER="experiment_mb072_r008_grammar.py"
PIN="a32f76b1ce3b8d065d5869a32e9be67045d7d2de5b07d328f287898ff0c38204"
CLOCKS=("generation_s","lowering_s","strict_vm_s","typed_vm_s","strict_tree_s","typed_tree_s")


def token_list(ids,stops):
    require(type(ids) is list and 1<=len(ids)<=100 and
            all(type(i) is int and 0<=i<151936 and i not in stops for i in ids),"token list")


def table(paths,stops):
    require(len(paths)==4,"grammar phases")
    result=[]
    for group,lines in zip(paths,e.alternatives(),strict=True):
        entries={}
        for ids,line in zip(group,lines,strict=True):
            token_list(ids,stops)
            require(tuple(ids) not in entries,"duplicate grammar path")
            entries[tuple(ids)]=line
        require(all(not any(k[:j] in entries for j in range(1,len(k))) for k in entries),"grammar prefix")
        result.append(entries)
    require([len(t) for t in result]==[3,796,796,1] and
            sum(max(map(len,t)) for t in result)<100,"grammar bounds")
    return result


def decode(entries,ids):
    # Independent from the worker's token-by-token next-token callback.
    rest=tuple(ids)
    text=[]
    for phase in entries:
        n=next((i for i in range(1,len(rest)+1) if rest[:i] in phase),None)
        require(n is not None,"not a grammar path")
        text.append(phase[rest[:n]])
        rest=rest[n:]
    require(not rest,"trailing tokens")
    return "".join(text)


def exact(text,expected):
    """Check final SSA dependency graph after VM acceptance, following def-use edges
    backward. Require exact literal digits (redundant decimal zeros allowed)."""
    body=text.split("{",1)[1].split("}",1)[0]
    instructions=[re.split(r"[,\s]+",s.strip()) for s in body.splitlines() if s.strip()]
    def match(reg,before,target):
        for i in range(before-1,-1,-1):
            op,out,*args=instructions[i]
            if out!=reg:
                continue
            if isinstance(target,str):
                return op=="LD" and args==[target]
            if op!=target[0] or len(args)!=2:
                return False
            if op in ("ADDK","MULK","MINK","MAXK"):
                digits,_,decimal=args[1].partition(".")
                right=(digits==target[2] and not decimal.strip("0"))
            else:
                right=match(args[1],i,target[2])
            return right and match(args[0],i,target[1])
        return False
    return match(instructions[-1][1],len(instructions)-1,expected)


def replay(block,arm,cases,stops,grammar):
    require(len(block["rows"])==len(cases),"row count")
    raw=[]
    for row,case in zip(block["rows"],cases,strict=True):
        fields={k:row[k] for k in ("text","stopped","ids","prefix","input_tokens")}
        if arm=="compiler":
            same(fields,dict(text=e.old.compile_prompt(case["prompt"]),stopped=True,
                             ids=[],prefix="",input_tokens=0),"compiler trace")
        else:
            ids=row["ids"]
            require(type(ids) is list and 1<=len(ids)<=100 and
                    type(row["input_tokens"]) is int and 1<=row["input_tokens"]<8192,"bounds")
            require(type(ids[-1]) is int and row["stopped"] is (ids[-1] in stops) and
                    (row["stopped"] or len(ids)==100),"stopped")
            if len(ids)>1 or not row["stopped"]:
                token_list(ids[:-1] if row["stopped"] else ids,stops)
            if arm=="grammar":
                pre="soma_ir "+case["name"]+" {\n  LD r0, in0\n  LD r1, in1\n"
                require(row["prefix"]==pre and row["stopped"] and
                        row["text"]==pre+decode(grammar,ids[:-1]),"grammar trace")
            else:
                require(row["prefix"]=="","unexpected scaffold")
        require(type(row["text"]) is str and len(row["text"])<=65536,"program size")
        raw.append(fields)
    computed=e.grade(raw,cases,vm)
    for key,value in computed.items():
        if key not in CLOCKS:
            same(block[key],value,"VM replay "+key)
    for row,case in zip(block["rows"],cases,strict=True):
        lines=row["text"].splitlines(keepends=True)
        for i,op in row["edits"]:
            require(op in ("ADD","MUL","MIN","MAX") and
                    re.fullmatch(r"\s*"+op+r" +r\d+, *r\d+, *-?\d+(?:\.\d+)?\s*",lines[i]),"typed edit")
            lines[i]=lines[i].replace(op,op+"K",1)
        require("".join(lines)==row["lowered"],"typed scope")
        for stage,name in (("strict","text"),("typed","lowered")):
            gold=row[stage]=="pass" and exact(row[name],case["tree"])
            require(row[stage+"_exact"] is gold,"operation tree mismatch")
    return sum(number(block[k],k,True) for k in CLOCKS)+number(block["attach_s"],"attachment")


def audit(r,raw):
    data=e.fixtures()
    require(e.sources()[RUNNER]==PIN and sha(e.encoded(data))==e.FIXTURE,"local drift")
    blobs=e.recover(raw)
    static=dict(experiment="MB072_r008",status="COMPLETE",sources=e.sources(),policy=e.POLICY,model=e.p.MODEL,
                revision=e.prior.REV,seed=e.SEED,probes=PROBES,fixtures=data,fixture_sha256=e.FIXTURE,
                bank_sha256=e.BANK_SHA,adapter_sha256={k:sha(b) for k,b in blobs.items()},system=e.p.SPEC,
                demos=e.demonstrations(),suites=e.SUITES,dtype="torch.bfloat16",q4_tensors=252)
    for key,value in static.items():
        same(r[key],value,key)
    for k in ("torch","gpu","transformers"):
        require(type(r[k]) is str and r[k],"runtime")
    number(r["peak_cuda_bytes"],"peak",True)
    require(sorted(r["stops"])==[151643,151645],"eos")
    grammar=table(r["grammar_paths"],r["stops"])
    require(r["nll"].keys()==r["rust"].keys()==set(e.ARMS),"arms")
    require(r["rust_lengths"].keys()==e.SUITES.keys(),"Rust suites")
    for label,domains in e.SUITES.items():
        lens=r["rust_lengths"][label]
        require(lens.keys()==domains.keys() and all(type(x) is int and 1<x<=256 for x in lens.values()),"length")
    scores={arm:rust_scores(r["base_nll"],r["nll"][arm],e.SUITES,r["rust"][arm]) for arm in e.ARMS}
    setup=("load_s","q4_s","grammar_s","warmup_s","bank_s","base_nll_s")
    wall=sum(number(r[k],k,True) for k in setup)
    require(len(r["rounds"])==2,"round count")
    costs={k:[] for k in (*e.ARMS,"compiler")}
    for i,(block,order) in enumerate(zip(r["rounds"],e.ROUNDS,strict=True)):
        require(list(block)==[*order,"compiler"],"order")
        for arm,b in block.items():
            wall+=replay(b,arm,data,r["stops"],grammar)
            if not i and arm!="compiler":
                wall+=number(b["rust_s"],"Rust wall",True)
            costs[arm].append(dict(attach_s=b["attach_s"],generation_s=b["generation_s"],
                prompt_tokens=sum(x["input_tokens"] for x in b["rows"]),
                generated_tokens=sum(len(x["ids"]) for x in b["rows"]),
                truncated=sum(not x["stopped"] for x in b["rows"]),
                lowered=sum(bool(x["edits"]) for x in b["rows"])))
    require(number(r["job_wall_s"],"wall",True)>=wall,"impossible job time")
    verdict=e.summarize(r)
    same(verdict,r["verdict"],"decision")
    for arm,summary in verdict["metrics"].items():
        for stage,stats in summary["stages"].items():
            all_ok=arm=="compiler" or all(score["preserved"] for score in scores[arm].values())
            require(stats["full_gate"] is (all_ok and all(n==48 for n in stats["verified"])),"gate")
    return dict(verified=True,verdict=verdict,rust=scores,costs=costs,job_wall_s=r["job_wall_s"],
                setup={k:r[k] for k in setup},peak_cuda_bytes=r["peak_cuda_bytes"],
                limits=["The archived Q4 spine is simulated in BF16. No optimizer or new fitting.",
                        "No GPU rerun. NLL, tokenizer paths, text and timing are archived observations.",
                        "Grammar path coverage uses the recorded token dictionary. No independent tokenizer download.",
                        "Exact certification requires the specified operation tree, conservatively excluding alternative algebra.",
                        "This bounded two-input DSL admits deterministic compilation. Timing excludes offline audit.",
                        "Repeated prompts do not give independent evidence. Rust NLL does not establish functional coding quality."])


def archive(folder):
    a=loads((folder/"archive.json").read_bytes())
    outputs={n:(folder/n).read_bytes() for n in ("result.json","job.json","receipt.json","stdout.log")}
    require(a["complete"] is True and a["job"]==folder.name and
            a["outputs"]=={n:sha(v) for n,v in outputs.items()},"archive outputs")
    job=loads(outputs["job.json"])
    sources={**e.sources(),e.BANK:e.BANK_SHA}
    require(job["id"]==folder.name and job["outputs"]==["result.json"] and
            job["argv"]==[RUNNER,"--seed",str(e.SEED),"--out","result.json"] and job["hashes"]==sources,"job")
    zpath=folder/"sources.zip"
    require(sha(zpath.read_bytes())==a["inputs"],"input archive")
    with zipfile.ZipFile(zpath) as z:
        require(sorted(z.namelist())==sorted(["job.json",*sources]) and
                all(i.file_size<4_000_000 for i in z.infolist()),"source list")
        same(loads(z.read("job.json")),job,"archived recipe")
        require(all(sha(z.read(k))==v for k,v in sources.items()),"source hashes")
        bank=z.read(e.BANK)
    receipt=loads(outputs["receipt.json"])
    r=loads(outputs["result.json"])
    require(receipt["job"]==folder.name and receipt["complete"] is True and receipt["code"]==0 and
            receipt["timeout"] is False and receipt["errors"]==[] and
            receipt["output_hashes"]=={"result.json":a["outputs"]["result.json"]} and
            receipt["elapsed"]==a["elapsed_s"]>=r["job_wall_s"],"receipt")
    return dict(job=folder.name,inputs=a["inputs"],outputs=a["outputs"],worker_s=a["elapsed_s"],**audit(r,bank))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",nargs="?",type=Path,default=Path("colab_20261214/015c-mb072-r008"))
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    result=archive(args.folder)
    if args.out:
        with args.out.open("x") as f:
            json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result["verdict"],indent=2))
