"""Offline trace verification for the prompt-lookup pilot."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import experiment_mb172_r003_shape_lookup as run


def require(ok, why):
    if not ok:
        raise ValueError(why)


def trace(row, batch, cap, stops, ar):
    ids = row["ids"]
    require(len(ids)==batch and all(0<len(seq)<=cap and
            all(type(t) is int and 0<=t<152064 for t in seq)
            and not any(t in stops for t in seq[:-1]) and
            (seq[-1] in stops or len(seq)==cap) for seq in ids),"generation")
    require(row["generated_tokens"]==sum(map(len,ids)) and
            row["eos_rows"]==sum(s[-1] in stops for s in ids),"tokens")
    position=1
    discarded=0
    for at,width,committed in row["steps"]:
        require(at==position and 1<=committed<=width<=min(run.WIDTH,cap-position),"step")
        require(not ar or width==committed==1,"autoregressive step")
        position+=committed
        discarded+=width-committed
    require(max(map(len,ids))<=position<=cap and row["calls"]==1+len(row["steps"]) and
            row["discarded_tokens"]==discarded*batch,"accounting")
    require(row["processed_positions"]>batch*sum(s[1] for s in row["steps"]) and
            row["processed_positions"]%batch==0,"token positions")


def verify(record):
    require(record["complete"] is True and record["experiment"]=="MB172_r003" and
            record["revision"]==run.REVISION and record["model"]==run.old.MODEL and
            record["source"]==hashlib.sha256(Path(run.__file__).read_bytes()).hexdigest() and
            record["archive_seed"]==172002 and record["cap"]==run.CAP,"run identity")
    rng=random.Random(record["seed"])
    stops=set(record["eos"])
    for (family,batch,rep,prompts),row in zip(run.fresh(record["seed"]),record["timings"],strict=True):
        order=["ar","lookup"]
        rng.shuffle(order)
        require((family,batch,rep,prompts,order)==(row["family"],row["batch"],row["rep"],
                row["prompts"],row["order"]),"frozen schedule")
        for arm in order:
            trace(row[arm],batch,run.CAP,stops,arm=="ar")
            require(math.isfinite(row[arm]["ms"]) and row[arm]["ms"]>0,"wall time")
    plan=[(backend,b,family,prompts) for backend in ("sdpa","eager")
          for b,family,_,prompts,_ in run.old.prompts(172002)
          if b in (4,16) and family in ("rust","arithmetic","python")]
    for (backend,b,family,prompts),row in zip(plan,record["probe"],strict=True):
        require((row["backend"],row["batch"],row["family"],row["prompts"])==(backend,b,family,prompts),
                "probe schedule")
        for arm in ("ar","verified8"):
            trace(row[arm],b,32,set(),arm=="ar")
        a,v=(row[k]["ids"] for k in ("ar","verified8"))
        require(row["exact"]==sum(x==y for x,y in zip(a,v,strict=True)) and
                (row["first"] is None)==(run.first_error(a,v) is None),"probe divergence")
    groups,decision=run.summarize(record["timings"])
    require(decision==record["decision"] and groups.keys()==record["groups"].keys(),"gate")
    for tag,result in groups.items():
        for name,value in result.items():
            seen=record["groups"][tag][name]
            require((isinstance(seen,float) and math.isclose(value,seen,rel_tol=1e-12)) if isinstance(value,float)
                    else type(value) is type(seen) and value==seen, "group metric")
    return dict(groups=groups,decision=decision,probe_batches=len(plan),
                parity_sequences=sum(v["n"] for v in groups.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("result",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    raw=a.result.read_bytes()
    d=verify(json.loads(raw))
    require(a.out.resolve()!=a.result.resolve(),"refusing to overwrite evidence")
    d["raw_sha256"]=hashlib.sha256(raw).hexdigest()
    d["verifier_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    a.out.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    print(d["decision"],d["parity_sequences"],d["probe_batches"])
