"""Standalone precommit and offline replay using byte-verified local tokenizer."""
from pathlib import Path
import argparse,json,math,statistics,time
from tokenizers import Tokenizer
import worker as w
import bank

ROOT=Path(__file__).resolve().parent
PROXY=ROOT.parents[2]/"soma-repo/packages/mlx-recover/runs/compare-qwen3-0.6b/stages/u4/model/tokenizer.json"
check=w.check
POLICY=("Two complete, counterbalanced repetitions, with 8 different requests for each of 8 modules. "
        "Online cache1 vs full1 primary. Paired 4-way cache4 vs full4 separate gate. First token only, "
        "no following decode. Each width requires exact restricted top-1 identity, stable repeats, at "
        "least 48/64 correct and >=12 over strongest same-information CPU baseline. Retaining state must "
        "cut pretokenized aggregate service cost per correct by >=20% and win at least 7/8 module totals "
        "in BOTH repetitions including prefix construction and crop. Joint keep requires both widths. "
        "Require peak allocated <=38 GiB, logical cache <=1 GiB and physical retained <=1 GiB after crop. "
        "Tokenizer, load, warmup, host traces and time to first answer reported separately. No demand, "
        "throughput or general code ability claim outside this workload. Timings are descriptive.")


class Proxy:
    def __init__(self):
        check(w.sha(PROXY.read_bytes())=="be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506","tokenizer")
        self.t=Tokenizer.from_file(str(PROXY))
    def encode(self,text,**kw):
        return self.t.encode(text,**kw).ids
    def apply_chat_template(self,messages,**kw):
        return "".join("<|im_start|>"+m["role"]+"\n"+m["content"]+"<|im_end|>\n" for m in messages)+"<|im_start|>assistant\n"


def fixture():
    items,hidden=bank.build()
    check((ROOT/"public.json").read_bytes()==w.wire(items),"public data")
    tok=Proxy()
    docs=[w.encode(tok,item) for item in items]
    labels=[tok.encode(c,add_special_tokens=False)[0] for c in w.LETTERS]
    timed=[]
    for _ in range(5):
        t=time.perf_counter()
        rows=bank.baseline(hidden)
        timed.append(time.perf_counter()-t)
    cpu={key:sum(r["gold"]==r[key] for r in rows) for key in ("execution","lexical")}
    return docs,labels,rows,cpu,timed


def verify(data):
    docs,labels,rows,cpu,timed=fixture()
    check(data["revision"]==w.REV and data["measured"]==w.BLOBS and data["seed"]==w.SEED and
          data["public"]==w.PUBLIC==w.sha((ROOT/"public.json").read_bytes()) and
          data["labels"]==labels and data["complete"] is True,"pins")
    for doc,rec in zip(docs,data["docs"],strict=True):
        check(all(rec[k]==v for k,v in doc.items()) and rec["encode_s"]>0,"exact tokens")
    runs={}
    max_diff={}
    for run,key in zip(data["runs"],w.schedule(),strict=True):
        rep,i,arm=key
        doc=docs[i]
        k=len(doc["prefix"])
        width=int(arm[-1])
        cached=arm.startswith("cache")
        check((run["rep"],run["module"],run["arm"])==key,"sequence")
        check(0<run["peak"]<=run["reserved"] and 0<run["build_s"]<=run["total_s"]<math.inf,"cost")
        if cached:
            logical=48*8*128*2*2*k*width
            check(run["storage"]["logical"]==logical<=run["storage"]["retained"],"kv")
        else:check(run["storage"] is None,"unexpected state")
        scores=[]
        prefix_time=run["build_s"]
        elapsed=[]
        for batch,start in zip(run["batches"],range(0,8,width),strict=True):
            ids,mask,pos=w.pack(doc,start,width,data["pad"])
            check(batch["start"]==start and batch["padded"]==len(ids[0]) and 0<batch["seconds"]<math.inf,"batch")
            for j,z in enumerate(batch["scores"]):
                check(len(z)==8 and all(math.isfinite(x) for x in z),"scores")
                expected=doc["prefix"]+doc["suffixes"][start+j]
                check([x for x,m in zip(ids[j],mask[j]) if m]==expected and
                      [x for x,m in zip(pos[j],mask[j]) if m]==list(range(len(expected))),"mask")
                scores.append(z)
            check(len(batch["scores"])==width,"width")
            prefix_time+=batch["seconds"]
            elapsed.append(prefix_time)
        check(prefix_time<=run["total_s"]+1e-8,"clock")
        pred=[max(range(8),key=z.__getitem__) for z in scores]
        correct=sum(x==rows[i*8+j]["gold"] for j,x in enumerate(pred))
        runs[key]=dict(scores=scores,pred=pred,correct=correct,elapsed=elapsed,total=run["total_s"])
    check(sum(x["total"] for x in runs.values())<=data["worker_s"],"worker time")
    cost={}
    gates={}
    peak=max(r["peak"] for r in data["runs"])
    storage=max(r["storage"]["retained"] for r in data["runs"] if r["storage"])
    for width in (1,4):
        for rep in range(w.REPEATS):
            name=f"batch{width}_rep{rep}"
            arms=["full"+str(width),"cache"+str(width)]
            summary={}
            for a in arms:
                rs=[runs[rep,i,a] for i in range(8)]
                c=sum(x["correct"] for x in rs)
                total=sum(x["total"] for x in rs)
                cumulative=[sum(x["elapsed"][j] for x in rs) for j in range(8//width)]
                summary[a]=dict(correct=c,total_s=total,per_correct_s=total/c if c else None,
                                cumulative_s=cumulative,choices=[x["pred"] for x in rs])
            base,alt=(summary[a] for a in arms)
            wins=sum(runs[rep,i,arms[1]]["total"]<runs[rep,i,arms[0]]["total"] for i in range(8))
            parity=base["choices"]==alt["choices"]
            repeats=all(runs[rep,i,a]["pred"]==runs[0,i,a]["pred"] for i in range(8) for a in arms)
            max_diff[name]=max(abs(a-b) for i in range(8)
                for x,y in zip(*(runs[rep,i,t]["scores"] for t in arms)) for a,b in zip(x,y))
            cost[name]=dict(arms=summary,wins=wins,ratio=alt["total_s"]/base["total_s"])
            gates[name]=dict(parity=parity,repeat=repeats,accuracy=base["correct"]>=48,
                 cpu=base["correct"]>=max(cpu.values())+12,speed=alt["total_s"]<=.8*base["total_s"],wins=wins>=7,
                 budget=peak<=38*1024**3 and storage<=1024**3)
    return dict(policy=POLICY,checks=gates,passes=all(all(x.values()) for x in gates.values()),cost=cost,
                max_abs_logit_diff=max_diff,cpu=cpu,cpu_seconds=timed,rows=rows,peak=peak,retained=storage,
                startup={x:data[x] for x in ("load_s","checkpoint_s","warmup_s","worker_s")},
                tokenization_s=sum(d["encode_s"] for d in data["docs"]))


def seal():
    return {k:w.sha((ROOT/k).read_bytes()) for k in ("score.py","bank.py","sources.py")}


def main(path):
    raw=(path/"result.json").read_bytes()
    receipt,job=[json.loads((path/name).read_text()) for name in ("receipt.json","job.json")]
    check(receipt["complete"] and receipt["code"]==0 and receipt["job"]==job["id"]==path.name and
          receipt["output_hashes"]["result.json"]==w.sha(raw) and
          job["argv"]==["worker.py","--seed",str(w.SEED),"--out","result.json"] and
          job["hashes"]=={k:w.sha((ROOT/k).read_bytes()) for k in ("worker.py","public.json")} and
          seal()==w.LOCAL,"archive")
    report=verify(json.loads(raw))
    report.update(local=seal(),result_sha=w.sha(raw))
    with (path/"scored.json").open("xb") as stream:stream.write(w.wire(report)+b"\n")
    print(report["checks"],report["cpu"],report["passes"])


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("archive",type=Path)
    main(ap.parse_args().archive)
