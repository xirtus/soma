"""Standalone precommit and offline replay using byte-verified local tokenizer."""
from pathlib import Path
import argparse,json,math,statistics,time
from tokenizers import Tokenizer
import worker as w
import bank

ROOT=Path(__file__).resolve().parent
PROXY=ROOT.parents[2]/"soma-repo/packages/mlx-recover/runs/compare-qwen3-0.6b/stages/u4/model/tokenizer.json"
check=w.check
import controls,sys,zipfile,inspect
sys.path[:0]=[str(ROOT.parent),str(ROOT.parents[2]/"a100-forge")]
import moonshot_lane as lane
import pinned_qwen14b as pin
ASSETS={"worker.py":"431cc276cdaa14cdcdcac93e872e1777e799ab81a4f8c4644bb5cfd7db32d742","public.json":controls.PUBLIC}
POLICY="Known source families excluded. New synthetic SQL report selection only. Guard parity and actual correction separate. No promotion."
def fixture():
    check({k:w.sha(b) for k,b in lane.closure(ROOT,list(ASSETS)).items()}==ASSETS,"private payload")
    check((pin.MODEL,pin.REV,pin.expected())==(w.MODEL,w.REV,w.BLOBS),"checkpoint")
    original=(ROOT.parent/"mb058_r010/worker.py").read_bytes()
    check(w.sha(original)=="2b726f46407eeb3147a9aa009e50558035514dc0ebaef83905769eecf0ca0b2c","r010")
    for f in (w.pack,w.fallback,w.admit,w.service,w.snapshot,w.encode,w.run):
        check(inspect.getsource(f) in original.decode(),"changed "+f.__name__)
    items,rows=bank.build()
    check(w.sha(w.wire(items))==w.PUBLIC==controls.PUBLIC and w.SYSTEM==controls.SYSTEM,"public")
    current=controls.evaluate()
    fixed=json.loads((ROOT/"controls.json").read_bytes())
    timing={}
    for level in current["diagnostic"]:
        timing[level]=current["diagnostic"][level].pop("seconds")
        fixed["diagnostic"][level].pop("seconds")
    check(current==fixed and fixed["offline_gate"],"controls")
    cpu={level:r["scores"] for level,r in fixed["diagnostic"].items()}
    tok=Proxy()
    docs=[w.encode(tok,item) for item in items]
    check([len(d["prefix"]) for d in docs]==current["prefix_tokens"],"prefix")
    labels=[tok.encode(c,add_special_tokens=False)[0] for c in w.LETTERS]
    return docs,labels,rows,cpu,timing

class Proxy:
    def __init__(self):
        check(w.sha(PROXY.read_bytes())=="be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506","tokenizer")
        self.t=Tokenizer.from_file(str(PROXY))
    def encode(self,text,**kw):
        return self.t.encode(text,**kw).ids
    def apply_chat_template(self,messages,**kw):
        return "".join("<|im_start|>"+m["role"]+"\n"+m["content"]+"<|im_end|>\n" for m in messages)+"<|im_start|>assistant\n"


def verify(data):
    docs,labels,rows,cpu,timed=fixture()
    check(data["revision"]==w.REV and data["measured"]==w.BLOBS and data["seed"]==w.SEED and
          data["public"]==w.PUBLIC==w.sha((ROOT/"public.json").read_bytes()) and
          data["labels"]==labels and data["complete"] is True,"pins")
    for doc,rec in zip(docs,data["docs"],strict=True):
        check(all(rec[k]==v for k,v in doc.items()) and rec["encode_s"]>0,"exact tokens")
    check(data["gpu"].startswith("NVIDIA A100") and data["torch"]=="2.14.1+cu130" and data["transformers"]=="5.24.1","runtime")
    runs={}
    startup={k:data[k] for k in ("checkpoint_s","load_s","warmup_s")}
    check(all(0<t<math.inf for t in startup.values()) and data["pad"]==151643,"startup")
    offset=[0]
    for d in docs:offset.append(offset[-1]+len(d["suffixes"]))
    for run,key in zip(data["runs"],w.schedule(),strict=True):
        rep,i,arm=key
        doc=docs[i]
        k=len(doc["prefix"])
        width=w.WIDTHS[i]
        cached=arm=="cache" or (arm=="guard" and w.admit(width,k))
        check(run["cached"]==cached and run["width"]==width,"admission policy")
        check((run["rep"],run["module"],run["arm"])==key,"sequence")
        check(0<run["peak"]<=run["reserved"] and 0<run["build_s"]<=run["total_s"]<math.inf,"cost")
        if cached:
            logical=48*8*128*2*2*k*width
            check(run["storage"]["logical"]==logical<=run["storage"]["retained"],"kv")
        else:check(run["storage"] is None,"unexpected state")
        scores=[]
        drafts=[]
        replay=[]
        prefix_time=run["build_s"]
        elapsed=[]
        for batch,start in zip(run["batches"],range(0,len(doc["suffixes"]),width),strict=True):
            ids,mask,pos=w.pack(doc,start,width,data["pad"],left=not cached and arm!="gap")
            check(batch["start"]==start and batch["padded"]==len(ids[0]) and 0<batch["seconds"]<math.inf,"batch")
            draft=batch["draft"]
            check(len(draft)==width and all(len(z)==8 and all(math.isfinite(x) for x in z) for z in draft),"draft")
            near=any(sorted(z)[-1]-sorted(z)[-2]<=.5 for z in draft)
            retry=arm=="guard" and cached and near
            check(batch["retry"] is retry,"fallback decision")
            if retry:
                check(0<batch["retry_s"]<batch["seconds"],"uncharged retry")
            else:
                check(batch["retry_s"]==0 and draft==batch["scores"],"unused replay")
            replay.append(dict(retry=retry,seconds=batch["retry_s"],start=start))
            drafts.extend(draft)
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
        correct=sum(x==rows[offset[i]+j]["gold"] for j,x in enumerate(pred))
        runs[key]=dict(scores=scores,drafts=drafts,replay=replay,pred=pred,correct=correct,elapsed=elapsed,total=run["total_s"])
    check(sum(x["total"] for x in runs.values())<=data["worker_s"],"worker time")
    startup["encode_s"]=sum(d["encode_s"] for d in data["docs"])
    check(sum(startup.values())+sum(r["total"] for r in runs.values())<=data["worker_s"]+.001,"overall")
    peak=max(r["peak"] for r in data["runs"])
    storage=max(r["storage"]["retained"] for r in data["runs"] if r["storage"])
    costs=[]
    gates=[]
    corrections=[]
    for rep in range(2):
        ids=range(8)
        def arm(a):return [runs[rep,i,a] for i in ids]
        cold=sum(startup.values())
        table={}
        for a in w.ARMS:
            group=arm(a)
            cost=sum(v["total"] for v in group)
            table[a]=dict(correct=sum(v["correct"] for v in group),service_s=cost,lifecycle_s=cold+cost,
                 per_session_s=[v["total"] for v in group],first_release_s=[v["elapsed"][0] for v in group],
                 choices=[z for v in group for z in v["pred"]])
        base=table["plain"]["choices"]
        guard=table["guard"]
        retries=[]
        parity=[]
        probes=[]
        changed=[]
        corrected=[]
        for i in ids:
            plain=runs[rep,i,"plain"]
            raw=runs[rep,i,"cache"]
            g=runs[rep,i,"guard"]
            admitted=w.admit(w.WIDTHS[i],len(docs[i]["prefix"]))
            parity.append(g["drafts"]==(raw if admitted else plain)["scores"])
            for row in g["replay"]:
                j=row["start"]
                draft=g["drafts"][j:j+4]
                margins=[sorted(z)[-1]-sorted(z)[-2] for z in draft]
                probes.append(dict(module=i,admitted=admitted,margins=margins,**row))
                if row["retry"]:
                    parity.append(g["scores"][j:j+4]==plain["scores"][j:j+4])
                    retries.append(dict(module=i,**row))
            for j,(before,target,after) in enumerate(zip(raw["pred"],plain["pred"],g["pred"],strict=True)):
                if before==target:continue
                truth=rows[offset[i]+j]["gold"]
                caught=admitted and g["replay"][j//4]["retry"]
                changed.append(dict(module=i,request=j,plain=target,raw=before,guard=after,gold=truth,
                     margin=sorted(raw["scores"][j])[-1]-sorted(raw["scores"][j])[-2],retried=caught))
                if caught and before!=truth and after==truth:corrected.append((i,j))
        wins=sum(a<b for a,b in zip(guard["per_session_s"],table["plain"]["per_session_s"],strict=True))
        eligible_wins=sum(runs[rep,i,"guard"]["total"]<runs[rep,i,"plain"]["total"] for i in ids
                          if w.admit(4,len(docs[i]["prefix"])))
        gates.append(dict(parity=guard["choices"]==base,control_logits=all(parity),
             stable=all(runs[rep,i,a]["pred"]==runs[0,i,a]["pred"] for i in ids for a in w.ARMS),
             memory=peak<=38*1024**3 and storage<=1024**3,
             quality=guard["correct"]>=max(48,8+max(max(cpu[k].values()) for k in ("1","4"))),
             warm=all(guard["service_s"]<=.8*table[a]["service_s"] for a in ("plain","gap")),
             sessions=wins>=7,cold=all(guard["lifecycle_s"]<table[a]["lifecycle_s"] for a in ("plain","gap"))))
        costs.append(dict(arms=table,probes=probes,retries=retries,retry_s=sum(r["seconds"] for r in retries),
                    changes=changed,wins=wins,eligible_wins=eligible_wins,corrected=corrected))
        corrections.append(set(corrected))
    passed=all(all(x.values()) for x in gates)
    return dict(policy=POLICY,panel_pass=passed,correction_pass=passed and bool(set.intersection(*corrections)),
                production=False,promotion=False,checks=gates,cost=costs,cpu=cpu,cpu_s=timed,
                rows=rows,startup=startup,peak=peak,retained=storage)

def seal():
    return dict(assets=ASSETS,local={n:w.sha((ROOT/n).read_bytes()) for n in
         ("bank.py","catalog.py","cpu.py","controls.py","controls.json","screen.json","PROTOCOL.md","score.py","test_prefill.py")})

def main(path):
    check(json.loads((ROOT/"registration.json").read_bytes())==seal(),"local pins")
    if path is None:
        docs,_,rows,cpu,_=fixture()
        print(len(rows),[len(x["prefix"]) for x in docs],cpu,ASSETS)
        return
    raw=(path/"result.json").read_bytes()
    receipt,job=[json.loads((path/name).read_text()) for name in ("receipt.json","job.json")]
    check(receipt["complete"] and receipt["code"]==0 and receipt["job"]==job["id"]==path.name and
          receipt["output_hashes"]["result.json"]==w.sha(raw) and not receipt["errors"] and not receipt["timeout"]
          and job["argv"]==["worker.py","--seed",str(w.SEED),"--out","result.json"] and
          job["hashes"]==ASSETS and job["outputs"]==["result.json"],"archive")
    with zipfile.ZipFile(path/"sources.zip") as z:
        check(sorted(z.namelist())==sorted(["job.json",*ASSETS]) and
              all(w.sha(z.read(k))==v for k,v in ASSETS.items()) and json.loads(z.read("job.json"))==job,"archive members")
    data=json.loads(raw)
    check(data["worker_s"]<=receipt["elapsed"]+.1,"receipt")
    report=verify(data)
    report.update(local=seal(),result_sha=w.sha(raw))
    with (path/"scored.json").open("xb") as stream:stream.write(w.wire(report)+b"\n")
    print(report["checks"],report["panel_pass"],report["correction_pass"])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",nargs="?",type=Path)
    main(p.parse_args().archive)
