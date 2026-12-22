"""Local regression replay only. Reuse r010 batch and clock checks with r009 discovery tokens."""
import argparse,math,zipfile,json
from pathlib import Path
from preflight import w,fixture,check,load,ARCHIVE,ROOT,ASSETS,digest
POLICY="Known r009 regression. Correction and cost tracked separately. No independent validation or promotion."

def verify(data):
    docs,labels,rows,cpu,timed=fixture()
    check(data["revision"]==w.REV and data["measured"]==w.BLOBS and data["seed"]==w.SEED and
          data["public"]==w.PUBLIC==w.sha((ROOT/"public.json").read_bytes()) and
          data["labels"]==labels and data["complete"] is True,"pins")
    for doc,rec in zip(docs,data["docs"],strict=True):
        check(all(rec[k]==v for k,v in doc.items()) and rec["encode_s"]>0,"exact tokens")
    ref=load(ARCHIVE/"result.json")
    check(data["gpu"].startswith("NVIDIA A100") and all(data[key]==ref[key] for key in ("torch","transformers","pad")),"runtime")
    discovery={(r["rep"],r["module"],r["arm"]):r for r in ref["runs"]}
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
        for name,ids in (("long",range(8)),("short",range(8,16)),("sparse4",range(8,12)),
                         ("sparse2",range(12,14)),("sparse1",range(14,16)),("combined",range(16))):
            cold=sum(startup[k] for k in ("checkpoint_s","load_s","warmup_s"))+sum(data["docs"][i]["encode_s"] for i in ids)
            subset=[r for i in ids for r in rows[offset[i]:offset[i+1]]]
            cpu={key:sum(r["gold"]==r[key] for r in subset) for key in ("execution","lexical")}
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
            if name=="long":
                gates[name].update(quality=guard["correct"]>=max(48,max(cpu.values())+8),
                    speed=all(guard["total"]<=.80*table[a]["total"] for a in ("plain","gap")),
                    wins=wins>=7,cold=all(guard["cold_s"]<table[a]["cold_s"] for a in ("plain","gap")))
            if name=="combined":
                gates[name].update(speed=guard["total"]<=.8*full["total"],cold=guard["cold_s"]<full["cold_s"],
                                   memory=peak<=38*1024**3 and storage<=1024**3)
        checks[rep]=gates
        costs[rep]=results
        def previous(i,a):
            return [z for b in discovery[rep,i,a]["batches"] for z in b["scores"]]
        def arg(z):return z.index(max(z))
        active=runs[rep,3,"guard"]
        z={a:runs[rep,3,a]["scores"][1] for a in w.ARMS}
        first=active["replay"][0]
        proof=dict(
            historical_controls=all([arg(z) for z in previous(i,a)]==runs[rep,i,a]["pred"]
                                    for i in range(16) for a in ("plain","gap","cache")),
            same_logits=all(z[a]==previous(3,a)[1] for a in ("plain","gap","cache")),
            tie=all(z[a][6:]==[19.125,19.125] and arg(z[a])==6 for a in ("plain","gap")),
            wrong=z["cache"][6:]==[19.125,19.25] and arg(z["cache"])==7,
            recovered=first["start"]==0 and first["retry"] and first["seconds"]>0
                      and active["drafts"][1]==z["cache"] and z["guard"]==z["plain"] and arg(z["guard"])==6,
            **gates["combined"])
        proof.pop("speed")
        proof.pop("cold")
        checks[rep]["regression"]=proof
        all_runs=results["combined"]
        counts.append(dict(retries=len(all_runs["retries"]),raw_changes=all_runs["arms"]["cache"]["changes"],
                     guard_changes=all_runs["arms"]["guard"]["changes"],tie=z,tie_retry=first,
                     replay_s=all_runs["retry_s"],guard_total_s=all_runs["arms"]["guard"]["total"]))
    passed=all(all(c["regression"].values()) for c in checks.values())
    cost_pass=all(all(c["long"][k] for k in ("speed","wins","cold")) and
                  all(c["combined"][k] for k in ("speed","cold")) for c in checks.values())
    return dict(policy=POLICY,gpu=data["gpu"],same_gpu_model=data["gpu"]==ref["gpu"],checks=checks,regression_pass=passed,cost_pass=cost_pass,
                independent_quality=False,production=False,promotion=False,counts=counts,cost=costs,
                cpu_seconds=timed,rows=rows,startup=startup,peak=peak,retained=storage)


def local():
    return {k:digest(ROOT/k) for k in ("score.py","preflight.py","PROTOCOL.md","test_prefill.py")}


def main(path):
    check(load(ROOT/"registration.json")==dict(local=local(),assets=ASSETS),"registration")
    raw=(path/"result.json").read_bytes()
    receipt,job=[load(path/name) for name in ("receipt.json","job.json")]
    check(receipt["complete"] and receipt["code"]==0 and receipt["job"]==job["id"]==path.name and
          not receipt["errors"] and not receipt["timeout"] and
          receipt["output_hashes"]["result.json"]==w.sha(raw) and
          job["argv"]==["worker.py","--seed",str(w.SEED),"--out","result.json"] and
          job["hashes"]==ASSETS and job["outputs"]==["result.json"],"archive")
    with zipfile.ZipFile(path/"sources.zip") as z:
        check(sorted(z.namelist())==sorted(["job.json",*ASSETS]) and
              all(w.sha(z.read(k))==v for k,v in ASSETS.items()) and json.loads(z.read("job.json"))==job,"private payload")
    data=json.loads(raw)
    check(data["worker_s"]<=receipt["elapsed"]+.1,"receipt time")
    report=verify(data)
    report.update(local=local(),result_sha=w.sha(raw))
    with (path/"scored.json").open("xb") as stream:stream.write(w.wire(report)+b"\n")
    print(report["regression_pass"],report["cost_pass"],report["counts"])


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("archive",type=Path)
    main(ap.parse_args().archive)
