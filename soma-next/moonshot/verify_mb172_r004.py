"""Standard-library verifier. Replays the acceptance policy without loading model code."""
import argparse
from collections import Counter
import difflib
import json
import math
from pathlib import Path
import statistics
import experiment_mb172_r004_edits as exp

bank=exp.bank
FIXTURE="5260dc9c145077b0cf54497ddd6663098911ffd3f8e82e2406dfe21aa3865288"


def require(ok,label):
    if not ok:
        raise ValueError(label)


def byte_map():
    base=list(range(33,127))+list(range(161,173))+list(range(174,256))
    missing=sorted(set(range(256))-set(base))
    return {chr(x):x for x in base}|{chr(256+i):x for i,x in enumerate(missing)}


BYTE=byte_map()


def text(r,ids,output):
    raw=bytearray()
    for t in ids:
        piece=r["pieces"][str(t)]
        if t in r["special"]:
            if not output:
                raw.extend(piece.encode())
        else:
            raw.extend(BYTE[c] for c in piece)
    return raw.decode(errors="replace")


def prompt(user):
    return ("<|im_start|>system\n"+bank.SYSTEM+"<|im_end|>\n<|im_start|>user\n"+user+
            "<|im_end|>\n<|im_start|>assistant\n")


def propose(src,out,limit,blocked):
    if limit<=0:
        return []
    for k in range(min(12,len(out)),3,-1):
        for pos in range(len(src)-1,k-1,-1):
            if src[pos] in blocked or src[pos-k:pos]!=out[-k:]:
                continue
            result=[]
            for t in src[pos:pos+limit]:
                if t in blocked:break
                result.append(t)
            return result
    return []


def tokens(seq,n):
    return len(seq)==n and all(type(t) is int and 0<=t<152064 for t in seq)


def replay(mode,out,src,padded,stops,blocked,cap=exp.CAP,layers=36):
    b=len(src)
    require(mode in ("ar","lookup") and len(out["initial"])==b and
            all(tokens(r,1) for r in out["initial"]),"prefill")
    committed=[list(y) for y in out["initial"]]
    count=1
    crops=0
    accepted=[]
    widths=[]
    for offset,w,k,g,p in out["traces"]:
        require(offset==count<cap and len(g)==len(p)==b and 1<=k<=w<=min(exp.WINDOW,cap-count)
                and all(tokens(line,w) for line in p),"step")
        active=[j for j,o in enumerate(committed) if o[-1] not in stops]
        require(active,"continuing beyond EOS")
        guesses={j:propose(src[j],committed[j],min(7,cap-count-1),blocked) if mode=="lookup" else []
                 for j in active}
        require(w==1+min(map(len,guesses.values())),"lookup width")
        for j in range(b):
            require(g[j]==(guesses[j][:w-1] if j in active else [0]*(w-1)),"draft content")
        first=min((pos+1 for j in active for pos in range(w-1) if g[j][pos]!=p[j][pos]),default=w)
        require(first==k,"certified span")
        for j in active:
            committed[j]+=p[j][:first]
            require(not set(committed[j][:-1]).intersection(stops),"post-EOS")
        count+=first
        widths.append(w)
        if w>1:
            accepted.append(k-1)
        crops+=(w-k)*b
    require(committed==out["ids"] and (count==cap or all(y[-1] in stops for y in committed)),"final sequence")
    require(out["kv_lengths"]==[[padded+count-1]*2]*layers,"KV length")
    return dict(calls=1+len(widths),verification_calls=len(accepted),drafted_steps=sum(w-1 for w in widths),
                accepted_steps=sum(accepted),discarded_positions=crops,accepted_histogram=dict(Counter(accepted)),
                committed_steps=count,processed_positions=b*(padded+sum(widths)),
                generated_tokens=sum(map(len,committed)))


def profile(source,output):
    # Descriptive source overlap, ordered matching blocks of >=8 characters. Not the token draft criterion.
    blocks=[b for b in difflib.SequenceMatcher(None,source,output,autojunk=False).get_matching_blocks() if b.size>=8]
    return dict(lengths=[b.size for b in blocks],matched_chars=sum(b.size for b in blocks),output_chars=len(output),
                separated_spans=sum(x.b+x.size<y.b for x,y in zip(blocks,blocks[1:])))


def check_batch(r,j,row,scheduled):
    group,cases,order=scheduled
    b=len(cases)
    require(row["cases"]==[t["id"] for t in cases] and row["group"]==group and row["order"]==order,"batch schedule")
    x=row["input_ids"]
    w=len(x[0])
    src=[]
    require(len(x)==b and 1<=w<=1024,"prompt width")
    for t,seq,mask in zip(cases,x,row["mask"],strict=True):
        n=sum(mask)
        require(tokens(seq,w) and 0<n<=w and mask==[0]*(w-n)+[1]*n and seq[:w-n]==[r["pad"]]*(w-n),"padding")
        src.append(seq[w-n:])
        require(text(r,src[-1],False)==prompt(t["user"]),"prompt reconstruction")
    require(max(map(len,src))==w,"unexpected padding")
    stops=set(r["eos"])
    blocked=set(r["special"])|stops
    metrics={}
    for mode in order:
        out=row[mode]
        metrics[mode]=replay(mode,out,src,w,stops,blocked)
        require(out["texts"]==[text(r,y,True) for y in out["ids"]],"decoded text")
        for field in ("tokenize_s","setup_s","prefill_s","decode_s","inference_s","wall_s","peak_allocated_bytes"):
            require(0<out[field]<math.inf,field)
        require(out["setup_s"]+out["prefill_s"]+out["decode_s"]<=out["inference_s"]+1e-8 and
                out["inference_s"]+out["tokenize_s"]<=out["wall_s"]+1e-8,"timing components")
    results=[]
    for lane,t in enumerate(cases):
        a,l=(row[mode]["ids"][lane] for mode in ("ar","lookup"))
        k=next((i for i in range(max(len(a),len(l))) if a[i:i+1]!=l[i:i+1]),None)
        def quality(mode):
            out=row[mode]
            finished=out["ids"][lane][-1] in stops
            answer=out["texts"][lane].strip()
            return dict(finished=finished,nonempty=bool(answer),
                        edit_exact=bool(finished and t["target"] is not None and answer==t["target"]),
                        overlap=profile(t["source"],answer))
        results.append(dict(batch=j,lane=lane,id=t["id"],kind=t["kind"],language=t["language"],family=t["family"],
            parity=a==l,first_difference=k,ar=quality("ar"),lookup=quality("lookup")))
    return dict(batch=j,group=group,rows=results,accounting=metrics)


def describe(xs):
    return dict(total=math.fsum(xs),p50=statistics.median(xs),p95=sorted(xs)[math.ceil(.95*len(xs))-1])


def summarize(r,checks):
    allrows=[x for block in checks for x in block["rows"]]
    exact=sum(x["parity"] for x in allrows)
    paired=exact==len(allrows)
    startup=math.fsum(r["startup_s"].values())
    groups={}
    for group in ("mixed4","edit4","novel4","edit1","novel1"):
        batches=[r["batches"][block["batch"]] for block in checks if block["group"]==group]
        item=dict(batches=len(batches))
        for mode in ("ar","lookup"):
            lat={field:describe([b[mode][field] for b in batches])
                 for field in ("wall_s","inference_s","tokenize_s","prefill_s","decode_s","setup_s")}
            lat["cold_total_s"]=startup+lat["wall_s"]["total"]
            lat["peak_allocated_bytes"]=max(b[mode]["peak_allocated_bytes"] for b in batches)
            item[mode]=lat
        if paired:
            item["speedup"]={k:item["ar"]["wall_s"][k]/item["lookup"]["wall_s"][k] for k in ("total","p50","p95")}
        groups[group]=item
    distinct=[x for b in checks if b["group"].endswith("4") for x in b["rows"]]
    require(len(distinct)==len(set(x["id"] for x in distinct))==144,"unique four-row coverage")
    quality={}
    for mode in ("ar","lookup"):
        edits=[x[mode] for x in distinct if x["kind"]=="edit"]
        new=[x[mode] for x in distinct if x["kind"]=="novel"]
        quality[mode]=dict(exact_edits=sum(x["edit_exact"] for x in edits),edit_n=len(edits),
            novel_complete=sum(x["finished"] and x["nonempty"] for x in new),novel_n=len(new),
            edits_with_interleaving=sum(x["overlap"]["separated_spans"]>0 for x in edits),
            edit_overlap_chars=sum(x["overlap"]["matched_chars"] for x in edits),
            edit_output_chars=sum(x["overlap"]["output_chars"] for x in edits))
    gates=dict(parity=paired,quality=quality["ar"]["exact_edits"]>=48 and quality["ar"]["novel_complete"]>=44)
    if paired:
        a=groups["mixed4"]
        gates.update(mixed_aggregate=a["speedup"]["total"]>=1.1,mixed_p50=a["speedup"]["p50"]>=1.1,
                     tail=a["speedup"]["p95"]>=1/1.05,cold=a["ar"]["cold_total_s"]>a["lookup"]["cold_total_s"],
                     novel=all(groups[k]["speedup"]["total"]>=1/1.05 for k in ("novel1","novel4")))
    return dict(observed_sequences=len(allrows),exact_sequences=exact,groups=groups,quality=quality,
                gates=gates,passes=all(gates.values()),first_mismatch=next((x for x in allrows if not x["parity"]),None))


def audit(r):
    require(r["contract"]==exp.contract() and r["contract"]["fixture"]==FIXTURE and r["complete"] is True and
            r["matrices"]==252 and set(r["startup_s"])=={"tokenizer","load","q4"} and
            set(r["warmup_s"])=={"ar1","ar4","lookup1","lookup4"} and
            all(0<x<math.inf for x in [*r["startup_s"].values(),*r["warmup_s"].values()]),"contract")
    require(r["evidence_sha256"]==exp.digest([r["pieces"],r["batches"]]) and len(r["batches"])==56,"evidence digest")
    require(set(r["eos"])=={151643,151645} and set(r["eos"])<=set(r["special"]) and r["pad"] in r["special"],"EOS")
    checks=[check_batch(r,j,row,expected) for j,(row,expected) in enumerate(zip(r["batches"],bank.schedule(),strict=True))]
    total=sum(r["startup_s"].values())+sum(r["warmup_s"].values())+sum(
        row[m]["wall_s"] for row in r["batches"] for m in ("ar","lookup"))
    require(total<=r["job_s"]<math.inf,"job wall")
    return dict(verified=True,summary=summarize(r,checks),batches=checks,policy=exp.POLICY,
                startup_s=r["startup_s"],warmup_s=r["warmup_s"],job_s=r["job_s"],
                limits="Observed model IDs, lookup proposals, triggers, joint commits, EOS, KV lengths, text and gate checked. "
                       "The audit does not regenerate model logits, tokenizer vocabulary, measured times or source behavior.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("result",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    raw=args.result.read_bytes()
    receipt=json.loads(args.result.with_name("receipt.json").read_bytes())
    job=json.loads(args.result.with_name("job.json").read_bytes())
    require(job["hashes"]==exp.contract()["sources"] and job["id"]==receipt["job"]==args.result.parent.name and
            job["argv"]==["experiment_mb172_r004_edits.py","--seed","172004","--out","result.json"] and
            receipt["complete"] is True and receipt["code"]==0 and receipt["output_hashes"]["result.json"]==exp.sha(raw),
            "receipt")
    report=audit(json.loads(raw))
    report.update(job=job["id"],result_sha256=exp.sha(raw),verifier_sha256=exp.sha(Path(__file__).read_bytes()))
    with args.out.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    s=report["summary"]
    print(s["exact_sequences"],s["observed_sequences"],s["gates"],s["quality"])
