"""Audit the wire and answer traces. Also measure a parser-only task ceiling."""
import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import random
import re
import experiment_mb057_r004_text_handoff as run


def check(ok,why):
    if not ok:
        raise ValueError(why)


def solve(text,target):
    """Deliberately bounded constant-table subset. No compiler or eval."""
    if len(text)>8192 or not text.startswith(run.PREFIX):
        return None
    records={}
    for line in text[len(run.PREFIX):].splitlines():
        m=re.fullmatch(r"pub const ((?:CLUSTER_TOKEN|ROUTE|SERVICE)_[0-9]{3}): u32 = ([^;]+);",line)
        if m is None or m[1] in records or len(records)>=128:
            return None
        rhs=m[2]
        if rhs.startswith("(") and rhs.endswith(")"):
            rhs=rhs[1:-1]
        if not re.fullmatch(r"[0-9]{6}|(?:CLUSTER_TOKEN|ROUTE)_[0-9]{3}",rhs):
            return None
        records[m[1]]=rhs
    seen=set()
    for _ in range(3):
        if target in seen or target not in records:
            return None
        seen.add(target)
        target=records[target]
        if target.isdigit():
            return target
    return None


def payload_size(doc,arm,case,text):
    tokens=doc["tokens"]
    if arm=="kv4":
        # K,V are 4-bit payloads with half-precision offset and scale.
        return 21+36*2*(128*tokens+4*(128+tokens)),"whole"
    if arm=="ids18":
        return 4+math.ceil(18*tokens/8),"whole"
    if arm=="utf8":
        return len(text.encode()),"whole"
    sliced,reason=run.select(text,case["kind"],case["key"],arm=="guarded")
    return len(sliced.encode()),reason


def audit(d):
    check(d["complete"] and d["experiment"]=="MB057_r004" and d["seed"]==5704 and d["model"]==run.MODEL,
          "run identity")
    for k,module in (("script_sha256",run),("codec_sha256",run.old)):
        check(hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()==d[k],"changed worker")
    check(d["rtt_ms"]==20 and tuple(d["rate_mbps"])==run.SPEEDS,"network assumptions")
    draws=list(run.documents(5704))[1:]
    check(len(d["rows"])==96 and len(draws)==len(d["documents"])==6,"coverage")
    rng=random.Random(5704+19)
    parser_cases=[]
    ambiguous=0
    for j,((index,text,queries),meta) in enumerate(zip(draws,d["documents"])):
        digest=hashlib.sha256(text.encode()).digest()
        check(digest.hex()==meta["sha256"] and index==meta["doc"] and len(text.encode())==meta["text_bytes"],
              "document")
        for pos,q in enumerate(queries):
            row=d["rows"][16*j+pos]
            check(pos==row["position"] and index==row["doc"] and all(row[k]==v for k,v in q.items())
                  and row["order"]==rng.sample(run.ARMS,len(run.ARMS)),"schedule")
            parser_cases.append((text,run.symbol(q["kind"],q["key"]),q["expected"]))
            for scenario in ("cold","session"):
                check(set(row[scenario])==set(run.ARMS),"arms")
                for arm,x in row[scenario].items():
                    check(1<=x["steps"]<=10 and x["correct"] is (x["answer"]==q["expected"]),"correctness")
                    allowed={run.old.parse(x["text"],eos) for eos in ([True,False] if x["steps"]==10 else [True])}
                    check(x["answer"] in allowed,"answer parse")
                    ambiguous+=int(len(allowed)>1)
                    stay=(scenario=="session" and pos>0 and arm in run.WHOLE)
                    if stay:
                        size,why=0,"retained"
                        check(x["answer"]==row["cold"][arm]["answer"],"reuse altered answer")
                    else:
                        size,why=payload_size(meta,arm,q,text)
                        if scenario=="session":
                            check(x==row["cold"][arm],"unmatched same transfer")
                    check(x["reason"]==why and x["requests"]==int(not stay)
                          and x["request_bytes"]==(0 if stay else 40)
                          and x["response_bytes"]==(0 if stay else size+45)
                          and x["bytes"]==x["request_bytes"]+x["response_bytes"],"packet size")
                    if arm in run.WHOLE or why.startswith("fallback"):
                        check(x["prefix_tokens"]==meta["tokens"],"token count")
                    parts=[x[k+"_ms"] for k in ("send","receive","prefill","answer")]
                    check(all(math.isfinite(t) and t>=0 for t in parts) and parts[-1]>0 and
                          math.isclose(sum(parts),x["compute_ms"]),"timer")
                    if stay:
                        check(parts[:3]==[0,0,0],"retained compute")
                check(row[scenario]["utf8"]["text"]==row[scenario]["ids18"]["text"],"lossless mismatch")
        example=d["handoff_example"]
        if example["doc"]==index:
            packet=base64.b64decode(example["response_base64"],validate=True)
            original=run.unwrap(packet,"guarded",digest)
            body,reason=run.select(text,example["kind"],example["key"],True)
            check(reason=="closure" and body.encode()==original,"wire example")
    check(any(example["doc"]==i for i,_,_ in draws),"example identity")
    for scenario in ("cold","session"):
        check(run.summarize(d["rows"],scenario)==d[scenario],"summary")
    check(run.gate(d["cold"],d["session"])==d["verdict"],"gate")
    base=[solve(t,s)==y for t,s,y in parser_cases]
    check(len(base)==96,"parser cohort")
    return dict(verified=True,verdict=d["verdict"],records=960,ambiguous_eos=ambiguous,
                cpu_lookup_correct=sum(base),lookup_cases=len(base),
                scope="Cold and retained share some measurements. CPU lookup is retrospective for this grammar only. "
                      "Network times are modeled. No upstream revision or per-token EOS evidence was retained.")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("path",type=Path)
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    raw=args.path.read_bytes()
    d=json.loads(raw)
    report=audit(d)
    report.update(result_sha256=hashlib.sha256(raw).hexdigest(),
                  verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    print(report)
    if args.out:
        check(args.out.resolve()!=args.path.resolve(),"refusing replacement")
        args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
