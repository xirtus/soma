"""Offline replay. No language labels, station mapping or hidden answers on the GPU."""
from pathlib import Path
import argparse,json,math,statistics,time
import panel as p
import worker as w

ROOT=Path(__file__).resolve().parent
check=w.check
PROTOCOL=(
    "Fixed high-level lookup experiment on a distinct catalog family. Both prompts use 10 letters and "
    "the same two orderings. Compare treatment with control using the sum of de-permuted logits. "
    "Each axis chooses one catalog option or a rejection. Exact row AND independent value required. "
    ">=346/384 positives, >=52/64 per language, >=44/48 per semantic kind, perfect key abstention, "
    ">=24 net semantic gains vs control, no more than four positive losses net, >=32 net correct total "
    "vs six-language canonical dictionary, positive net semantic gain in >=4/6 languages and <=128KiB "
    "index per arm. Report expanded test-lexicon ceiling separately. CPU deployment is preferred when "
    "this closed vocabulary is known. Synthetic dependent translations, no population inference."
)


def bank():
    keys,values,rows=p.fixture()
    lookup={x:i for i,x in enumerate(keys)}
    public=p.public(rows,lookup)
    check(w.wire(public)==(ROOT/"public.json").read_bytes() and w.sha(w.wire(public))==w.PUBLIC,"public pin")
    check(len(set(public))==len(public)==672 and len(rows)==768 and len(set(values))==16384,"counts")
    return keys,values,rows,lookup,public


def validate(data,public):
    check(data["complete"] is True and data["measured"]==w.BLOBS and data["revision"]==w.REV
          and data["public"]==w.PUBLIC and data["seed"]==w.SEED,"identity")
    check(len(data["letter_ids"])==len(set(data["letter_ids"]))==10 and
          all(isinstance(x,int) and 0<=x<151936 for x in data["letter_ids"]),"letter IDs")
    raw={arm:[] for arm in w.ARMS}
    times={arm:[] for arm in w.ARMS}
    for batch,(start,arm,items) in zip(data["batches"],w.schedule(public),strict=True):
        prompts=[w.messages(t,arm,a,v) for t in items for v in (0,1) for a in (0,1)]
        n=len(prompts)
        check((start,arm,w.sha(w.wire(prompts)))==(batch["start"],batch["arm"],batch["prompt_sha"]),"schedule")
        check(len(batch["scores"])==len(batch["lengths"])==n and 0<batch["seconds"]<math.inf
              and all(0<x<=256 for x in batch["lengths"]),"sizes")
        lengths=batch["lengths"]
        check(batch["padded"]==sum(max(lengths[j:j+w.BATCH])*w.BATCH for j in range(0,n,w.BATCH)),"padding")
        check(all(len(v)==10 and all(math.isfinite(x) for x in v) for v in batch["scores"]),"scores")
        times[arm].append(batch["seconds"])
        raw[arm].extend(batch["scores"])
    check(0<sum(map(sum,times.values()))<=data["wall_s"] and 0<data["peak"]<40*1024**3,"cost")
    return raw,{a:dict(seconds=sum(t),median16_s=statistics.median(t),prompts=len(raw[a]),
                    tokens=sum(sum(b["lengths"]) for b in data["batches"] if b["arm"]==a),
                    padded=sum(b["padded"] for b in data["batches"] if b["arm"]==a)) for a,t in times.items()}


def prediction(text,s,raw):
    if s<0:return [-1]*3
    axes=[]
    for axis in (0,1):
        views=[]
        for v in (0,1):
            scores=[0.]*10
            for i,label in enumerate(w.order(text,axis,v)):
                scores[label]=raw[v*2+axis][i]
            views.append(scores)
        views.append([a+b for a,b in zip(*views)])
        axes.append([max(range(10),key=scores.__getitem__) for scores in views])
    return [s*64+8*m+c if max(m,c)<8 else -1 for m,c in zip(*axes)]


def evaluate(rows):
    result={}
    for arm in rows[0]["pred"]:
        good=[r for r in rows if r["pred"][arm]==r["expected"] and r["answer"][arm]==r["value"]]
        result[arm]=dict(correct=len(good),positive=sum(r["kind"]=="positive" for r in good),
              by_language={l:sum(r["lang"]==l and r["kind"]=="positive" for r in good) for l in p.LANG},
              alias=sum(r["alias"] and r["kind"]=="positive" for r in good),
              rejected={k:sum(r["kind"]==k for r in good) for k in (*p.NEG,"unknown","ambiguous")})
    paired={}
    for base in ("control","canonical","ceiling"):
        def change(r):return int(r["pred"]["multiple"]==r["expected"])-int(r["pred"][base]==r["expected"])
        groups={"all":rows,"semantic":[r for r in rows if r["kind"] in p.NEG],
                "positive":[r for r in rows if r["kind"]=="positive"]}
        paired[base]={k:dict(gain=sum(change(r)>0 for r in rs),loss=sum(change(r)<0 for r in rs),
                              net=sum(map(change,rs))) for k,rs in groups.items()}
        paired[base]["semantic_by_language"]={l:sum(change(r) for r in groups["semantic"] if r["lang"]==l) for l in p.LANG}
    return result,paired


def score(data):
    keys,values,rows,lookup,public=bank()
    raw,timing=validate(data,public)
    payloads={a:p.payload(keys,values,a) for a in (*w.ARMS,"canonical","ceiling")}
    index={a:dict(bytes=len(b),sha256=w.sha(b)) for a,b in payloads.items()}
    i=0
    for row in rows:
        s,t=p.parse(row["query"],lookup)
        row["pred"]={}
        for a in w.ARMS:
            guesses=prediction(t,s,raw[a][i*4:i*4+4])
            for suffix,k in zip(("_first","_second",""),guesses):row["pred"][a+suffix]=k
        if s>=0:
            check(t==public[i],"query join")
            row["gpu_case"]=i
            i+=1
    check(i==len(public),"case count")
    for arm in ("canonical","ceiling"):
        groups=p.dictionary(arm=="ceiling")
        def cpu():
            ids=[p.lexical(groups,r["query"],lookup) for r in rows]
            return [(k,values[k] if k>=0 else None) for k in ids]
        cpu()
        trials=[]
        for _ in range(7):
            start=time.perf_counter()
            out=cpu()
            trials.append(time.perf_counter()-start)
        timing[arm]=dict(local_seconds=trials,median_s=statistics.median(trials))
        for r,(idx,value) in zip(rows,out,strict=True):r["pred"][arm]=idx
    for r in rows:
        r["value"]=values[r["expected"]] if r["expected"]>=0 else None
        r["answer"]={a:(values[idx] if idx>=0 else None) for a,idx in r["pred"].items()}
    results,paired=evaluate(rows)
    x=results["multiple"]
    pc=paired["control"]
    checks=dict(positive=x["positive"]>=346,floor=min(x["by_language"].values())>=52,
                station=all(x["rejected"][k]==48 for k in ("unknown","ambiguous")),
                rejects=min(x["rejected"][k] for k in p.NEG)>=44,
                net_semantic=pc["semantic"]["net"]>=24,positive_guard=pc["positive"]["net"]>=-4,
                repeats=sum(x>0 for x in pc["semantic_by_language"].values())>=4,
                beats_cpu=paired["canonical"]["all"]["net"]>=32,
                size=max(v["bytes"] for v in index.values())<=131072)
    return dict(protocol=PROTOCOL,checks=checks,passes=all(checks.values()),paired=paired,results=results,
                timings=timing,index=index,rows=rows,worker={k:v for k,v in data.items() if k!="batches"})


def main(path):
    raw=(path/"result.json").read_bytes()
    receipt,job=[json.loads((path/name).read_text()) for name in ("receipt.json","job.json")]
    check(receipt["complete"] and receipt["code"]==0 and receipt["job"]==job["id"]==path.name and
          receipt["output_hashes"]["result.json"]==w.sha(raw) and
          job["argv"]==["worker.py","--seed",str(w.SEED),"--out","result.json"] and
          job["hashes"]=={k:w.sha((ROOT/k).read_bytes()) for k in ("worker.py","public.json")},"archive")
    frozen=json.loads((ROOT/"freeze.json").read_bytes())
    check(frozen==freeze() and all(frozen[k]==v for k,v in w.LOCAL.items()),"evaluation pin")
    report=score(json.loads(raw))
    report.update(frozen=frozen,result_sha=w.sha(raw))
    with (path/"scored.json").open("xb") as stream:stream.write(w.wire(report)+b"\n")
    print(report["checks"],report["paired"],report["results"]["multiple"])


def freeze():
    return {k:w.sha((ROOT/k).read_bytes()) for k in ("panel.py","score.py","worker.py","public.json")}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("archive",type=Path)
    main(ap.parse_args().archive)
