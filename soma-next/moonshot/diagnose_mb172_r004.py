"""Post-hoc r004 audit. Never rewrites archived outputs or invokes generated source.
The optional patch control is an explicit lexical job, not natural-language editing.
"""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import time

import verify_mb172_r004 as audit
import mb172_r004_cases as bank


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def normalize(s,language):
    clean=s.strip()
    match=re.fullmatch(r"`{3}"+language+r"[ \t]*\r?\n([\s\S]+?)\r?\n`{3}",clean)
    if match and "```" not in match[1]:
        return match[1].strip(),True
    return clean,False


def apply_literals(source,source_hash,rules):
    """Apply exact counted nonoverlapping replacements simultaneously or reject."""
    if not isinstance(source,str) or len(source)>65536 or sha(source)!=source_hash or not 1<=len(rules)<=32:
        raise ValueError("stale or oversized source, or invalid rule count")
    spans=[]
    for old,new,n in rules:
        if (not old or type(old)!=str or type(new)!=str or type(n)!=int or not 1<=n<=256
                or len(new)>4096 or old==new):
            raise ValueError("invalid literal rule")
        positions=[]
        start=0
        while True:
            idx=source.find(old,start)
            if idx<0:break
            positions.append(idx)
            if len(positions)>n:raise ValueError("ambiguous literal")
            start=idx+1
        if len(positions)!=n:raise ValueError("missing literal")
        spans.extend((i,i+len(old),new) for i in positions)
    parts=[]
    last=0
    for left,right,repl in sorted(spans):
        if left<last:raise ValueError("overlap")
        parts.extend((source[last:left],repl))
        last=right
    parts.append(source[last:])
    if sum(map(len,parts))>65536:raise ValueError("oversized result")
    return "".join(parts)


def supplied_jobs():
    # Explicit patch instructions come from the bank's authored operation templates.
    # No model answer or target is read. This is intentionally privileged input.
    rng=random.Random(bank.SEED)
    for _,key,template,patterns,_ in bank.EDITS:
        for rep in range(8):
            n=11+rep*8+rng.randrange(7)
            m=n+30+rng.randrange(23)
            def fill(s):return s.replace("@N",str(n)).replace("@M",str(m))
            source=fill(template)
            rules=[(fill(a),fill(b),template.count(a)) for a,b in patterns]
            yield f"edit-{key}-{rep}",(source,sha(source),rules)


def benchmark(jobs,targets):
    results={k:apply_literals(*v) for k,v in jobs.items()}
    if results!=targets:raise ValueError("explicit patch mismatch")
    samples=[]
    for _ in range(101):
        start=time.perf_counter_ns()
        for args in jobs.values():
            apply_literals(*args)
        samples.append(time.perf_counter_ns()-start)
    return dict(exact=len(results),rounds=len(samples),median_batch_us=statistics.median(samples)/1000,
                p95_batch_us=sorted(samples)[95]/1000,rule_payload_bytes=sum(
                    len(json.dumps([h,rules],separators=(",",":")).encode()) for _,h,rules in jobs.values()),
                scope="96 in-memory explicit patches including source digest and exact occurrence validation. "
                      "The rules are supplied from the benchmark's authored templates, not inferred. "
                      "Timing excludes rule creation, transport, reference checking and I/O. No speedup vs generation.")


def where(row,lane,pos):
    wide=[]
    selected=None
    for count,width,k,guesses,pred in row["lookup"]["traces"]:
        if count>pos:break
        if width>1:
            wide.append(dict(offset=count,width=width,committed=k,crop=width-k))
        if count<=pos<count+k:
            selected=dict(offset=count,width=width,committed=k,column=pos-count,
                          copied_prediction=pos-count<k-1)
    return dict(call=selected,wide_history=wide,same_first_ids=row["ar"]["initial"]==row["lookup"]["initial"],
                first_token_ids={m:row[m]["ids"][lane][pos:pos+1] for m in ("ar","lookup")})


def diagnose(path):
    raw=path.read_bytes()
    info=json.loads(raw)
    receipt=json.loads(path.with_name("receipt.json").read_bytes())
    job=json.loads(path.with_name("job.json").read_bytes())
    if (job["hashes"]!=audit.exp.contract()["sources"] or job["id"]!=receipt["job"] or
            receipt["code"]!=0 or not receipt["complete"] or receipt["output_hashes"][path.name]!=audit.exp.sha(raw)):
        raise ValueError("archive")
    report=audit.audit(info)
    explicit=dict(supplied_jobs())
    targets={t["id"]:t["target"] for t in bank.cases()[0]}
    mismatches=[]
    scores={}
    for mode in ("ar","lookup"):
        rows=[]
        for batch,check,(_,cases,_) in zip(info["batches"],report["batches"],bank.schedule(),strict=True):
            for t,result in zip(cases,check["rows"],strict=True):
                i=result["lane"]
                if mode=="ar" and not result["parity"]:
                    pos=result["first_difference"]
                    mismatches.append(dict(id=t["id"],group=check["group"],batch=check["batch"],lane=i,
                        first_difference=pos,**where(batch,i,pos),texts={m:batch[m]["texts"][i] for m in ("ar","lookup")}))
                if len(cases)==1 or t["kind"]!="edit":continue
                text=batch[mode]["texts"][i]
                clean,fenced=normalize(text,t["language"])
                omitted=[a for a,b,count in explicit[t["id"]][2] if clean.count(b)<count]
                rows.append(dict(id=t["id"],family=t["family"],wrapper=fenced,
                    exact=result[mode]["edit_exact"],normalized_exact=result[mode]["finished"] and clean==t["target"],
                    missing_replacement_text=omitted))
        scores[mode]=dict(n=len(rows),raw=sum(r["exact"] for r in rows),fenced=sum(r["wrapper"] for r in rows),
            normalized_exact=sum(r["normalized_exact"] for r in rows),
            residual_errors=dict(Counter(r["family"] for r in rows if not r["normalized_exact"])),rows=rows)
    return dict(job=job["id"],raw_sha256=audit.exp.sha(raw),post_hoc=True,original_gates=report["summary"]["gates"],
                mismatch=mismatches,edit_scores=scores,explicit_rules=benchmark(explicit,targets),
                limits="Same first tokens do not establish identical prefill logits. Width-one divergences "
                       "after wider calls are consistent with history dependence. No counterfactual logits "
                       "were recorded. Single-fence normalization is diagnostic only and cannot alter the original gate.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("result",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    report=diagnose(args.result)
    if args.out:
        with args.out.open("x") as f:
            json.dump(report,f,indent=2,allow_nan=False)
    for m,v in report["edit_scores"].items():print(m,{k:x for k,x in v.items() if k!="rows"})
    for r in report["mismatch"]:print(r["id"],r["first_difference"],r["call"],r["first_token_ids"])
    print(report["explicit_rules"])
