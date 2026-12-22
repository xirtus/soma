"""Standalone precommit and offline replay using byte-verified local tokenizer."""
from pathlib import Path
import argparse,json,math,statistics,time
from tokenizers import Tokenizer
import worker as w
import bank

ROOT=Path(__file__).resolve().parent
PROXY=ROOT.parents[2]/"soma-repo/packages/mlx-recover/runs/compare-qwen3-0.6b/stages/u4/model/tokenizer.json"
check=w.check
POLICY=("An empirical BF16 guard. Never deploy on this evidence. No worst-case margin guarantee. "
        "Two disjoint-from-discovery Rust source panels, eight sessions of two four-way arrivals per panel. "
        "Reused public Rust code, not a fresh coding-quality test. Eight additional one-shot arrival stress "
        "sessions of widths 4/2/1 reuse 22 questions and are not independent samples. "
        "Cache only if width four and prefix >=256. If any cached top-two margin <=0.5 recompute the entire "
        "batch with plain full prefill. Require zero guarded-vs-plain decision disagreements and stable "
        "repeats across all sessions, raw cache draft identity for all probes, actual charged replay, "
        "38 GiB peak allocated and 1 GiB retained. For EACH main panel in EACH repeat require >=48/64 "
        "correct and >=8 above strongest CPU, total guard service <=80% of both full layouts, >=7/8 "
        "session wins vs plain, lower cold lifecycle vs both full layouts. Combined main plus sparse cost "
        "must also be <=80% of plain and lower cold lifecycle, no sparse-only claim. Separate fallback "
        "exercise and correction flags. Timing includes cache construction and retries. Cold charges "
        "all shared startup once per method, no independent restarts. Only restricted label parity here.")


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
    cpu={key:sum(r["gold"]==r[key] for r in rows) for key in ("signature","lexical")}
    return docs,labels,rows,cpu,timed


def verify(data):
    docs,labels,rows,cpu,timed=fixture()
    check(data["revision"]==w.REV and data["measured"]==w.BLOBS and data["seed"]==w.SEED and
          data["public"]==w.PUBLIC==w.sha((ROOT/"public.json").read_bytes()) and
          data["labels"]==labels and data["complete"] is True,"pins")
    for doc,rec in zip(docs,data["docs"],strict=True):
        check(all(rec[k]==v for k,v in doc.items()) and rec["encode_s"]>0,"exact tokens")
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
    costs={}
    checks={}
    counts=[]
    for rep in range(w.REPEATS):
        results={}
        gates={}
        for name,ids in (("first",range(8)),("second",range(8,16)),("sparse4",range(16,20)),
                         ("sparse2",range(20,22)),("sparse1",range(22,24)),("combined",range(24))):
            cold=sum(startup[k] for k in ("checkpoint_s","load_s","warmup_s"))+sum(data["docs"][i]["encode_s"] for i in ids)
            subset=[r for i in ids for r in rows[offset[i]:offset[i+1]]]
            cpu={key:sum(r["gold"]==r[key] for r in subset) for key in ("signature","lexical")}
            table={}
            for a in w.ARMS:
                group=[runs[rep,i,a] for i in ids]
                correct=sum(x["correct"] for x in group)
                total=sum(x["total"] for x in group)
                flips=[[i,j] for i in ids for j,t in enumerate(runs[rep,i,a]["pred"]) if t!=runs[rep,i,"plain"]["pred"][j]]
                table[a]=dict(correct=correct,total=total,cold_s=cold+total,changes=flips,
                    first_release_s=sum(x["elapsed"][0] for x in group),
                    per_correct_s=total/correct if correct else None,cold_per_correct_s=(cold+total)/correct if correct else None,
                    max_abs_logit_delta=max(abs(x-y) for i in ids for left,right in zip(runs[rep,i,"plain"]["scores"],runs[rep,i,a]["scores"])
                                            for x,y in zip(left,right)),
                    choices=[x["pred"] for x in group])
            retries=[]
            for i in ids:
                g=runs[rep,i,"guard"]
                for row in g["replay"]:
                    if row["retry"]:
                        retries.append(dict(module=i,**row))
            wins=sum(runs[rep,i,"guard"]["total"]<runs[rep,i,"plain"]["total"] for i in ids)
            results[name]=dict(arms=table,cpu=cpu,retries=retries,retry_s=sum(x["seconds"] for x in retries),wins=wins)
            guard=table["guard"]
            full=table["plain"]
            gates[name]=dict(parity=not guard["changes"] and all(runs[rep,i,"plain"]["pred"]==runs[0,i,"plain"]["pred"] for i in ids),
                draft=all(runs[rep,i,"guard"]["drafts"]==runs[rep,i,"cache" if w.admit(w.WIDTHS[i],len(docs[i]["prefix"])) else "plain"]["scores"] for i in ids))
            gates[name]["plain_replay"]=all(
                runs[rep,i,"guard"]["scores"][a:a+w.WIDTHS[i]]==runs[rep,i,"plain"]["scores"][a:a+w.WIDTHS[i]]
                for i in ids for row in runs[rep,i,"guard"]["replay"] if row["retry"] for a in [row["start"]])
            if name in ("first","second"):
                gates[name].update(quality=guard["correct"]>=max(48,max(cpu.values())+8),
                    speed=all(guard["total"]<=.80*table[a]["total"] for a in ("plain","gap")),
                    wins=wins>=7,cold=all(guard["cold_s"]<table[a]["cold_s"] for a in ("plain","gap")))
            if name=="combined":
                gates[name].update(speed=guard["total"]<=.8*full["total"],cold=guard["cold_s"]<full["cold_s"],
                                   memory=peak<=38*1024**3 and storage<=1024**3)
        checks[rep]=gates
        costs[rep]=results
        counts.append(dict(retries=sum(len(results[k]["retries"]) for k in ("first","second")),
            raw_changes=sum(len(results[k]["arms"]["cache"]["changes"]) for k in ("first","second"))))
    passed=all(all(g.values()) for c in checks.values() for g in c.values())
    return dict(policy=POLICY,checks=checks,panel_pass=passed,production=False,counts=counts,cost=costs,
                corrected_on_main=passed and all(x["raw_changes"]>0 for x in counts),cpu_seconds=timed,rows=rows,
                startup=startup,peak=peak,retained=storage)
def seal():
    return {k:w.sha((ROOT/k).read_bytes()) for k in ("score.py","bank.py","PROTOCOL.md")}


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
    print(report["checks"],report["panel_pass"],report["counts"])


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("archive",type=Path)
    main(ap.parse_args().archive)
