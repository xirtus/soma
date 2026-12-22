"""Replay discovery logits only. No production threshold or causal kernel inference."""
import json,hashlib,statistics
from pathlib import Path

BASE=Path(__file__).resolve().parent.parent/"colab_20261214"


def audit(job):
    d=BASE/job
    raw=(d/"result.json").read_bytes()
    receipt=json.loads((d/"receipt.json").read_bytes())
    if not receipt["complete"] or receipt["code"]!=0 or receipt["output_hashes"]["result.json"]!=hashlib.sha256(raw).hexdigest():
        raise ValueError("archive")
    report=json.loads(raw)
    runs={(x["rep"],x["module"],x["arm"]):x for x in report["runs"]}
    pairs=[("full1","cache1"),("full4","cache4")] if job.startswith("032") else [
        ("plain","gap"),("gap","cache"),("plain","cache"),("cache","admit")]
    out={}
    for a,b in pairs:
        for i0 in range(0,len(report["docs"]),8):
            deltas=[]
            changed=0
            flips=[]
            uncertain=[]
            extra=full=cache=0.
            for i in range(i0,i0+8):
                left,right=runs[0,i,a],runs[0,i,b]
                full+=left["total_s"]
                cache+=right["total_s"]
                for arm in (a,b):
                    if [q["scores"] for q in runs[0,i,arm]["batches"]]!=[q["scores"] for q in runs[1,i,arm]["batches"]]:
                        raise ValueError("repeats")
                for x,y in zip(left["batches"],right["batches"],strict=True):
                    if min(sorted(z)[-1]-sorted(z)[-2] for z in y["scores"])<=.5:
                        uncertain.append([i,y["start"]])
                        extra+=x["seconds"]
                    for j,(p,q) in enumerate(zip(x["scores"],y["scores"],strict=True)):
                        deltas.extend(abs(u-v) for u,v in zip(p,q))
                        changed+=int(p!=q)
                        if p.index(max(p))!=q.index(max(q)):
                            flips.append(dict(module=i,request=y["start"]+j,first=p,second=q))
            out[f"{a}/{b}/{i0}"]=dict(changed=changed,mean_abs=statistics.mean(deltas),
                max_abs=max(deltas),flips=flips,near=uncertain,
                additive_replay_ratio=(cache+extra)/full)
    return out

if __name__=="__main__":
    for job in ("032-mb058-r008","034-mb058-r009"):
        print(job,json.dumps(audit(job)))
