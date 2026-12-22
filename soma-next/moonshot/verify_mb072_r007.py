"""Offline archive check and independent vector VM replay. Never execute archived scripts."""
import argparse
import json
from pathlib import Path
import re
from unittest.mock import patch
import experiment_mb072_r007_typed as e
import verify_mb072_r006 as previous
from verify_mb072_r005 import require,same,number,close,loads,sha,vm,rust_scores,PROBES

RUNNER="experiment_mb072_r007_typed.py"
PIN="94c607aa0b75b72d64a2564b12e257d4d09b2b1111f88d621d6c3997e5f74fdb"
CLOCKS=("generation_s","strict_vm_s","typed_vm_s","lowering_s")


def archive(folder):
    with patch.multiple(previous,e=e,RUNNER=RUNNER,audit=audit):
        return previous.archive(folder)


def replay(block,cases,stops):
    raw=[]
    for row in block["rows"]:
        ids=row["ids"]
        require(type(ids) is list and 1<=len(ids)<=100 and
                all(type(t) is int and 0<=t<151936 for t in ids),"IDs")
        require(not set(ids[:-1]).intersection(stops) and row["stopped"] is (ids[-1] in stops)
                and (row["stopped"] or len(ids)==100),"stop flags")
        require(type(row["text"]) is str and len(row["text"])<=65536,"text")
        raw.append(dict(text=row["text"],ids=ids,stopped=row["stopped"]))
    independently=e.grade(raw,cases,vm)
    def strip_times(d):
        return {k:v for k,v in d.items() if k not in CLOCKS}
    same(strip_times(block),strip_times(independently),"VM result")
    for row in block["rows"]:
        original=row["text"].splitlines(keepends=True)
        for i,op in row["edits"]:
            line=original[i]
            require(op in {"MIN","MAX","MUL","ADD"} and
                    re.fullmatch(r"\s*"+op+r" +r\d+, *r\d+, *-?\d+(?:\.\d+)?\s*",line),"edit scope")
            original[i]=line.replace(op,op+"K",1)
        same("".join(original),row["lowered"],"surgical lowering")
    return sum(number(block[k],k,True) for k in CLOCKS)


def exact_counts(rows,data):
    """Supplemental stronger evidence. Same v1 token sequence as trusted scalar compiler,
    ignoring only whitespace and separators that the VM itself ignores. Never an oracle for lowering."""
    def tokens(text):
        body=text.partition("{")[2].rpartition("}")[0]
        return [re.split(r"[,\s]+",line.strip()) for line in body.splitlines() if line.strip()]
    result={}
    for arm in e.ARMS:
        result[arm]={}
        for split in ("monitor","confirmation"):
            refs=[tokens(e.old.compile_prompt(case["prompt"])) for case in data[split]]
            pairs=[(item,ref) for r in rows if r["arm"]==arm
                   for item,ref in zip(r[split]["rows"],refs,strict=True)]
            result[arm][split]={stage:sum(item[stage]=="pass" and tokens(item[field])==ref
                                       for item,ref in pairs)
                              for stage,field in (("strict","text"),("typed","lowered"))}
    return result


def audit(r,raw):
    data=e.fixtures()
    require(e.sources()[RUNNER]==PIN and sha(e.encoded(data))==e.FIXTURE,"source or fixture drift")
    for k,v in dict(experiment="MB072_r007",policy=e.POLICY,status="COMPLETE",sources=e.sources(),
                    seed=e.SEED,model=e.p.MODEL,revision=e.prior.REV,systems=e.SYSTEM,probes=PROBES,
                    fixtures=data,fixture_sha256=e.FIXTURE,calibration=e.eval_gate.TRAIN_DOMAINS,
                    rust=e.SUITES,q4_tensors=252,dtype="torch.bfloat16").items():
        same(r[k],v,k)
    with patch.object(previous,"e",e):
        bank=previous.tensors(raw,r)
    for k in ("torch","transformers","gpu"):
        require(type(r[k]) is str and r[k],"runtime "+k)
    number(r["peak_cuda_bytes"],"peak",True)
    stops=r["stops"]
    require(type(stops) is list and 151645 in stops and set(stops)<={151643,151644,151645},"EOS")
    for k,domains in e.SUITES.items():
        lens=r["rust_lengths"][k]
        require(lens.keys()==domains.keys() and all(type(n) is int and 2<=n<=256 for n in lens.values()),"rust lengths")
    def check(row):
        return sum(replay(row[key],data[key],stops) for key in ("monitor","confirmation"))
    cases=data["monitor"]+data["confirmation"]
    same(r["symbolic"]["rows"],e.old.control(cases)["rows"],"compiler output")
    for row,case in zip(r["symbolic"]["rows"],cases,strict=True):
        require(vm(row["text"],case)=="pass","symbolic VM")
    total=number(r["symbolic"]["compile_only_s"],"compiler wall",True)
    total+=sum(number(r[k],k,True) for k in ("load_s","warmup_s","shared_s","stock_s"))
    require(sum(check(r["stock"][a]) for a in e.ARMS)<=r["stock_s"],"stock wall")
    for a in e.ARMS:
        total+=number(r["encode_s"][a],"encode",True)
        lengths=r["training_lengths"][a]
        require(len(lengths)==len(data["train"]) and all(type(n) is int and n>0 for n in lengths),"train lengths")
        labels=[c["code"] for c in e.train_rows(data,a)]
        same(r["labels_sha256"][a],sha(e.encoded(labels)),"labels")
        same([e.lower(s)[0] for s in labels],[c["code"] for c in data["train"]],"label semantics")
    paired={}
    identities=set()
    for row,(seed,arm) in zip(r["runs"],e.ORDER,strict=True):
        same([row["seed"],row["arm"]],[seed,arm],"pair order")
        init=row["initial_sha256"]
        require(re.fullmatch("[a-f0-9]{64}",init) and paired.setdefault(seed,init)==init,"initial weights")
        e.recover(bank,row)
        require(row["tensor_sha256"] not in identities,"reused adapter")
        identities.add(row["tensor_sha256"])
        same([s["batch"] for s in row["steps"]],e.schedule(data["train"],seed,arm),"batches")
        for step in row["steps"]:
            number(step["loss"],"step loss")
            same(step["tokens"],sum(r["training_lengths"][arm][i] for i in step["batch"]),"token count")
        fit=sum(number(row[k],k,True) for k in ("train_s","serialize_reload_s"))
        close(row["fit_s"],fit,"fit")
        close(row["ready_s"],r["shared_s"]+r["encode_s"][arm]+fit,"ready")
        require(number(row["audit_s"],"audit",True)>=check(row),"audit time")
        for stage in ("strict","typed"):
            close(row["cold_checked_s"][stage],r["load_s"]+e.checked(row,stage),"cold timing")
        total+=fit+row["audit_s"]
        rust_scores(r["base_nll"],row["nll"],e.SUITES,row["rust"])
    require(len(set(paired.values()))==len(e.SEEDS),"initial seed collision")
    require(number(r["job_wall_s"],"job wall",True)>=total,"impossible job time")
    verdict=e.verdict(r["runs"])
    same(r["verdict"],verdict,"gate")
    return dict(verified=True,identical_instruction_counts=exact_counts(r["runs"],data),verdict=verdict,runs=r["runs"],stock=r["stock"],symbolic_hits=len(cases),
                bank_sha256=sha(raw),job_wall_s=r["job_wall_s"],limits=[
        "Local source and receipt consistency only. No GPU rerun or independent detokenization.",
        "Timing, token IDs, text, initial weights hashes and NLL are worker observations.",
        "Four previously inspected seeds on shared synthetic tasks. VM tests 35 input pairs, not all reals.",
        "Typed lowering changes the interface. Strict v1 remains the direct comparison. Rust NLL is a proxy."])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path,nargs="?",default=Path("colab_20261214/014a-mb072-r007"))
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    report=archive(args.folder)
    if args.out:
        with args.out.open("x") as f:
            json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report["verdict"],indent=2))
