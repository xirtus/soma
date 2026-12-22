"""Offline archive verification. Imports only local helpers, never submitted Python."""
import argparse
import json
from pathlib import Path
import re
import zipfile
import torch
import experiment_mb072_r006_cover as e
from verify_mb072_r005 import require,same,number,close,loads,sha,evaluate,vm,rust_scores,PROBES

FIXTURE="775aad629eed76ee0d967be751836c109afdd4f0bd4c18e93c2ae07635219d6c"
RUNNER="experiment_mb072_r006_cover.py"


def archive(folder):
    files=e.sources()
    a=loads((folder/"archive.json").read_bytes())
    names=["result.json",e.BANK]
    data={n:(folder/n).read_bytes() for n in names+["job.json","receipt.json","stdout.log"]}
    require(a["complete"] is True and a["job"]==folder.name and
            a["outputs"]=={k:sha(v) for k,v in data.items()},"archive identity")
    job=loads(data["job.json"])
    require(job["outputs"]==names and job["hashes"]==files and
            job["argv"]==[RUNNER,"--seed",str(e.SEED),"--out","result.json"],"recipe")
    source=folder/"sources.zip"
    require(sha(source.read_bytes())==a["inputs"],"archive inputs")
    with zipfile.ZipFile(source) as z:
        require(sorted(z.namelist())==sorted(["job.json",*files]) and
                all(i.file_size<2**20 for i in z.infolist()),"source names or bounds")
        same(loads(z.read("job.json")),job,"source job")
        require(all(sha(z.read(k))==v for k,v in files.items()),"source bytes")
    w=loads(data["receipt.json"])
    require(w["job"]==job["id"]==folder.name and w["code"]==0 and w["timeout"] is False
            and w["complete"] is True and w["errors"]==[] and w["elapsed"]==a["elapsed_s"]
            and w["output_hashes"]=={k:sha(data[k]) for k in names},"receipt")
    record=loads(data["result.json"])
    require(number(w["elapsed"],"worker wall",True)>=record["job_wall_s"],"worker wall")
    return dict(job=folder.name,inputs=a["inputs"],outputs=a["outputs"],**audit(record,data[e.BANK]))


def tensors(raw,r):
    require(len(raw)==r["bank_bytes"]<4_000_000 and sha(raw)==r["bank_sha256"],"bank digest")
    h=loads(raw[8:8+int.from_bytes(raw[:8],"little")])
    same(h["__metadata__"],{"schema":e.SCHEMA},"bank schema")
    bank=e.unpack(raw)
    expected={}
    for seed,arm in e.ORDER:
        for i in e.p.LAYERS:
            for proj,n in (("q",2048),("v",256),("o",2048)):
                prefix=f"{e.tag(seed,arm)}.L{i}.{proj}_proj."
                expected.update({prefix+"A":(n,4),prefix+"B":(4,2048),
                                 prefix+"A.scale":(1,4),prefix+"B.scale":(4,1)})
    require(bank.keys()==expected.keys(),"bank keys")
    for k,v in bank.items():
        require(tuple(v.shape)==expected[k],"shape "+k)
        if k.endswith(".scale"):
            require(v.dtype==torch.float32 and torch.isfinite(v).all() and (v>0).all(),"scale "+k)
        else:
            require(v.dtype==torch.int8 and v.min()>=-127,"codes "+k)
    return bank


def audit(r,raw):
    data=e.fixtures()
    for k,v in dict(experiment="MB072_r006",policy=e.POLICY,status="COMPLETE",sources=e.sources(),
                    seed=e.SEED,model=e.p.MODEL,revision=e.prior.REV,system=e.p.SPEC,probes=PROBES,
                    fixtures=data,fixture_sha256=FIXTURE,calibration=e.eval_gate.TRAIN_DOMAINS,
                    rust=e.SUITES,q4_tensors=252).items():
        same(r[k],v,k)
    require(sha(e.encoded(data))==FIXTURE,"fixture drift")
    bank=tensors(raw,r)
    for k in ("torch","transformers","gpu"):
        require(type(r[k]) is str and r[k],"runtime "+k)
    number(r["peak_cuda_bytes"],"peak",True)
    for k,domains in e.SUITES.items():
        lens=r["rust_lengths"][k]
        require(lens.keys()==domains.keys() and all(type(n) is int and 2<=n<=256 for n in lens.values()),"rust lengths")
    lengths=r["training_lengths"]
    require(len(lengths)==len(data["train"]) and all(type(n) is int and n>0 for n in lengths),"train lengths")
    def check(row):
        return {k:evaluate(row[k],data[k],k) for k in ("monitor","confirmation")}
    stock=check(r["stock"])
    cases=data["monitor"]+data["confirmation"]
    same(r["symbolic"]["rows"],e.control(cases)["rows"],"compiler output")
    for row,case in zip(r["symbolic"]["rows"],cases,strict=True):
        require(vm(row["text"],case)=="pass","symbolic VM")
    total=number(r["symbolic"]["compile_only_s"],"compiler wall",True)
    total+=sum(number(r[k],k,True) for k in ("load_s","warmup_s","shared_s","stock_s"))
    paired={}
    identities=set()
    audited=[]
    require(len(r["runs"])==len(e.ORDER),"fits")
    for row,(seed,arm) in zip(r["runs"],e.ORDER,strict=True):
        same([row["seed"],row["arm"]],[seed,arm],"pair order")
        init=row["initial_sha256"]
        require(re.fullmatch("[a-f0-9]{64}",init) and paired.setdefault(seed,init)==init,"initial weights")
        e.recover(bank,row)
        require(row["tensor_sha256"] not in identities,"reused adapter")
        identities.add(row["tensor_sha256"])
        batches=e.schedule(data["train"],seed,arm)
        same([s["batch"] for s in row["steps"]],batches,"batches")
        for step in row["steps"]:
            number(step["loss"],"step loss")
            same(step["tokens"],sum(lengths[i] for i in step["batch"]),"token count")
        for k in ("train_s","serialize_reload_s","monitor_s","audit_s"):
            number(row[k],k,True)
        require(row["audit_s"]>=row["monitor_s"],"monitor outside audit")
        fit=row["train_s"]+row["serialize_reload_s"]
        ready=r["shared_s"]+fit
        checked=ready+row["monitor_s"]
        times=dict(fit_s=fit,ready_s=ready,checked_ready_s=checked,cold_checked_s=checked+r["load_s"])
        for k,v in times.items():
            close(row[k],v,k)
        total+=fit+row["audit_s"]
        scores=rust_scores(r["base_nll"],row["nll"],e.SUITES,row["rust"])
        audited.append(dict(seed=seed,arm=arm,sha256=row["sha256"],tensor_sha256=row["tensor_sha256"],
                            rust=scores,**times,**check(row)))
    require(len(set(paired.values()))==len(e.SEEDS),"initial seed collision")
    require(number(r["job_wall_s"],"job wall",True)>=total,"impossible job time")
    verdict=e.verdict(audited)
    same(r["verdict"],verdict,"gate")
    return dict(verified=True,verdict=verdict,runs=audited,stock=stock,symbolic_hits=len(cases),
                bank_sha256=sha(raw),job_wall_s=r["job_wall_s"],limits=[
        "Local source and receipt digest consistency, not signed proof of execution or causal attribution.",
        "Adapter payloads rehashed. Initial hashes, generated text, timing, token counts and NLL are observations.",
        "No GPU rerun. Startup is an additive projection. Warmup and offline archive handling excluded.",
        "One synthetic grammar, 48 shared prompts and 35 probe pairs. Rust NLL is a preservation proxy."])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    report=archive(args.folder)
    if args.out:
        with args.out.open("x") as f:
            json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report["verdict"],indent=2))
