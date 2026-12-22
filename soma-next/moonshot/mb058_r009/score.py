"""Standalone precommit and offline replay using byte-verified local tokenizer."""
from pathlib import Path
import argparse,json,math,statistics,time
from tokenizers import Tokenizer
import worker as w
import bank

ROOT=Path(__file__).resolve().parent
PROXY=ROOT.parents[2]/"soma-repo/packages/mlx-recover/runs/compare-qwen3-0.6b/stages/u4/model/tokenizer.json"
check=w.check
POLICY=("Separate predeclared confirmation and admission gates. Original 8-session four-way replication on "
        "8 disjoint source families (64 requests). Always-cache must match all plain and gap full decisions, "
        "be repeat-stable, >=48 correct and >=12 above CPU, <=0.80 total service cost vs each full "
        "with >=7/8 session wins, >=7/8 first-batch wins vs plain, and lower charged cold lifecycle. "
        "Admission = ready width 4 and prefix >=256, no future arrivals. All 16 sessions (86 requests) "
        "include short one-shot 4/2/1 controls. Require replication, admission parity vs plain, repeat "
        "stability, >=65 correct, >=12 above CPU, <=0.8 plain and <=0.95 always-cache total service wall, "
        "lower charged lifecycle vs both and no more than 5% aggregate service slowdown on short vs plain. "
        "All tests per repetition, allocated peak <=38 GiB and post-crop KV storage <=1 GiB. Cold cost "
        "charges full measured checkpoint, model load, tokenizer, and shared warmup once to each method. "
        "Shared startup estimate, not multiple cold starts. Restricted top-1 only. No demand inference.")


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
    startup={k:data[k] for k in ("checkpoint_s","load_s","warmup_s")}
    check(all(0<t<math.inf for t in startup.values()) and data["pad"]==151643,"startup")
    offset=[0]
    for d in docs:offset.append(offset[-1]+len(d["suffixes"]))
    for run,key in zip(data["runs"],w.schedule(),strict=True):
        rep,i,arm=key
        doc=docs[i]
        k=len(doc["prefix"])
        width=w.WIDTHS[i]
        cached=arm=="cache" or (arm=="admit" and w.admit(width,k))
        check(run["cached"]==cached and run["width"]==width,"admission policy")
        check((run["rep"],run["module"],run["arm"])==key,"sequence")
        check(0<run["peak"]<=run["reserved"] and 0<run["build_s"]<=run["total_s"]<math.inf,"cost")
        if cached:
            logical=48*8*128*2*2*k*width
            check(run["storage"]["logical"]==logical<=run["storage"]["retained"],"kv")
        else:check(run["storage"] is None,"unexpected state")
        scores=[]
        prefix_time=run["build_s"]
        elapsed=[]
        for batch,start in zip(run["batches"],range(0,len(doc["suffixes"]),width),strict=True):
            ids,mask,pos=w.pack(doc,start,width,data["pad"],left=not cached and arm!="gap")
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
        correct=sum(x==rows[offset[i]+j]["gold"] for j,x in enumerate(pred))
        runs[key]=dict(scores=scores,pred=pred,correct=correct,elapsed=elapsed,total=run["total_s"])
    check(sum(x["total"] for x in runs.values())<=data["worker_s"],"worker time")
    cost={}
    gates={}
    peak=max(r["peak"] for r in data["runs"])
    storage=max(r["storage"]["retained"] for r in data["runs"] if r["storage"])
    startup["tokenize_s"]=sum(d["encode_s"] for d in data["docs"])
    service=sum(x["total"] for x in runs.values())
    check(service+sum(startup.values())<=data["worker_s"]+1e-6,"job timing")
    cpu_long={key:sum(r["gold"]==r[key] for r in rows[:64]) for key in cpu}
    for rep in range(w.REPEATS):
        profiles={}
        for name,ids in (("repeat",range(8)),("short",range(8,16)),("mix",range(16)),
                         ("short4",range(8,12)),("short2",range(12,14)),("short1",range(14,16))):
            cold=sum(startup[k] for k in ("load_s","checkpoint_s","warmup_s"))+sum(data["docs"][i]["encode_s"] for i in ids)
            by_arm={}
            for arm in w.ARMS:
                a=[runs[rep,i,arm] for i in ids]
                total=sum(r["total"] for r in a)
                correct=sum(r["correct"] for r in a)
                first=sum(r["elapsed"][0] for r in a)
                by_arm[arm]=dict(total=total,cold_s=cold+total,correct=correct,
                    warm_per_correct=total/correct if correct else None,cold_per_correct=(total+cold)/correct if correct else None,
                    first_batches_s=first,choices=[r["pred"] for r in a],
                    max_abs_logit_change=max(abs(x-y) for i in ids for m,n in zip(runs[rep,i,"plain"]["scores"],runs[rep,i,arm]["scores"])
                                               for x,y in zip(m,n)))
            profiles[name]=by_arm
        cost[rep]=profiles
        def wins(a,b,first=False):
            def metric(i,arm):
                r=runs[rep,i,arm]
                return r["elapsed"][0] if first else r["total"]
            return sum(metric(i,a)<metric(i,b) for i in range(8))
        def parity(arms,ids):
            return all(runs[rep,i,a]["pred"]==runs[0,i,"plain"]["pred"] for a in arms for i in ids)
        a=profiles["repeat"]
        c=a["cache"]
        cost[rep]["wins"]={arm:wins("cache",arm) for arm in ("plain","gap")}
        cost[rep]["first_wins"]=wins("cache","plain",True)
        primary=dict(parity=parity(("plain","gap","cache"),range(8)),
                     quality=c["correct"]>=max(48,max(cpu_long.values())+12),
                     speed=all(c["total"]<=.80*a[k]["total"] for k in ("plain","gap")),
                     wins=min(cost[rep]["wins"].values())>=7,
                     first=cost[rep]["first_wins"]>=7,
                     cold=all(c["cold_s"]<a[k]["cold_s"] for k in ("plain","gap")),
                     budget=peak<=38*1024**3 and storage<=1024**3)
        a=profiles["mix"]
        c=a["admit"]
        mixed=dict(parity=parity(("plain","admit","cache"),range(16)),
                   quality=c["correct"]>=max(65,max(cpu.values())+12),
                   plain=c["total"]<=.80*a["plain"]["total"],
                   unconditional=c["total"]<=.95*a["cache"]["total"],
                   cold=all(c["cold_s"]<a[k]["cold_s"] for k in ("plain","cache")),
                   short=profiles["short"]["admit"]["total"]<=1.05*profiles["short"]["plain"]["total"])
        gates[rep]=dict(primary=primary,mixed=mixed)
    passed=all(all(r["primary"].values()) for r in gates.values())
    return dict(policy=POLICY,checks=gates,repeat_pass=passed,
                admission_pass=passed and all(all(r["mixed"].values()) for r in gates.values()),
                startup=startup,cost=cost,cpu=cpu,cpu_long=cpu_long,cpu_seconds=timed,rows=rows,peak=peak,retained=storage)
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
    print(report["checks"],report["cpu"],report["repeat_pass"],report["admission_pass"])


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("archive",type=Path)
    main(ap.parse_args().archive)
