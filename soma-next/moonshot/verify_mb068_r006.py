"""Local-only labels and sandboxed scorer. Do not include this file in the GPU bundle."""
import argparse
import json
import math
from pathlib import Path
import re
import time
import subprocess

import experiment_mb068_r006_practical as e
from experiment_mb068_r006_practical import panel,old,require,sha

INPUT_HASH="40e2fbb473380f63419326f9e23235db17f27ddddb70e1277e1ad1e2fa9f0e82"
MATH=[31,32,38,9,72,84,48,28,65,34,15,12]
# Bodies and test calls independent from the packets. One compiled test per task.
RUST=[
("xs.iter().filter(|&&x| x < 0 && x % 2 == 0).count()",[
("&[]","0"),("&[-1,0,1,2]","0"),("&[-2,-4,-4,-5,4,i32::MIN]","4")]),
("a.abs_diff(b)",[("0,0","0"),("8,3","5"),("3,8","5"),("0,u32::MAX","u32::MAX"),("u32::MAX,1","u32::MAX-1")]),
("""s.split_once(':').map(|(_,t)| t)""",[
('""',"None"),('"plain"',"None"),('":"','Some("")'),('"x:one:two"','Some("one:two")'),('"é:β"','Some("β")')]),
("n/24+usize::from(n%24!=0)",[("0","0"),("24","1"),("25","2"),("1","1"),("usize::MAX","usize::MAX/24+1")]),
("xs.windows(2).position(|p| p[0]==p[1]).map(|i|i+1)",[
("&[]","None"),("&[3]","None"),("&[3,4,3]","None"),("&[1,1]","Some(1)"),("&[3,2,4,4,5,5]","Some(3)")]),
("""let mut out=String::new(); for c in s.chars() { if c!='!' || !out.ends_with('!') {out.push(c);} } out""",[
('""','""'),('"!!"','"!"'),('"aa!!b!!!c!"','"aa!b!c!"'),('"😺!!! !éé"','"😺! !éé"')]),
("let mut v=xs.to_vec(); if !v.is_empty() {v.rotate_left(k%xs.len());} v",[
("&[],7","Vec::<u16>::new()"),("&[5],99","vec![5]"),("&[1,2,3],4","vec![2,3,1]"),("&[2,2,4,0],2","vec![4,0,2,2]")]),
("let mut n=usize::from(!xs.is_empty()); let mut best=n; for p in xs.windows(2){n=if p[1]>p[0]{n+1}else{1};best=best.max(n);} best",[
("&[]","0"),("&[7]","1"),("&[7,7,7]","1"),("&[0,3,1,2,4,4,5]","3"),("&[9,1,0,3,5,7,8]","5")]),
("let mut x=0i64; let mut low=0; for &a in xs {x+=i64::from(a);low=low.min(x);} -low",[
("&[]","0"),("&[4,-3,1]","0"),("&[-4,7,-8,99]","5"),("&[i32::MIN,i32::MIN,i32::MAX]","4294967296")]),
("""let mut v:Vec<(u8,usize)>=vec![];for &x in xs {if let Some(p)=v.last_mut(){if p.0==x {p.1+=1;continue;}}v.push((x,1));}v""",[
("&[]","Vec::<(u8,usize)>::new()"),("&[0]","vec![(0,1)]"),("&[2,2,3,2,2,2,255]","vec![(2,2),(3,1),(2,3),(255,1)]"),("&[8;300]","vec![(8,300)]")]),
("""s.bytes().filter(|b| b.is_ascii_digit()).enumerate().map(|(i,d)|(i as u32+1)*(d-b'0') as u32).sum::<u32>()%97""",[
('"abc"',"0"),('"7a1?"',"9"),('"0-3-4"',"18"),('"٥!9９999"',"90"),('"99999"',"38")]),
("""if goal==0{return Some(0)} let(mut i,mut total,mut best)=(0,0u32,usize::MAX);
for (j,&a) in xs.iter().enumerate(){total+=a as u32;while total>=goal{best=best.min(j+1-i);total-=xs[i] as u32;i+=1;}}
(best!=usize::MAX).then_some(best)""",[
("&[],0","Some(0)"),("&[1,2],0","Some(0)"),("&[],1","None"),("&[2,3,0,4,5],8","Some(2)"),
("&[9,1,1,1],6","Some(1)"),("&[0,3,0,3,0],6","Some(3)"),("&[255,255],511","None")])]
 

def task(i):
    body,tests=RUST[i]
    sig=panel.RUST[i][0]
    fn=sig.split("(")[0].split()[-1]
    checks="\n".join(f"::std::assert_eq!(super::{fn}({args}),{expected});" for args,expected in tests)
    harness="#[cfg(test)]\nmod tests {\n#[test] fn check() {\n"+checks+"\n}\n}"
    return old.gate.TTCATask(f"r{i:02}","new","rust",panel.cases()[i]["prompt"],sig+"{"+body+"}",test_harness=harness)


def math_ok(i,text):
    boxes=re.findall(r"\\boxed\s*\{\s*(-?\d{1,12})\s*\}",text)
    return len(boxes)==1 and text.count(r"\boxed")==1 and int(boxes[0])==MATH[i] and bool(
        re.search(r"\\boxed\s*\{\s*-?\d{1,12}\s*\}[\s.$\\\])]*$",text))


def controls(check):
    for i in range(len(RUST)):
        t=task(i)
        ok,why=check(t,t.reference_solution)
        require(ok,f"reference {i} {why}")
        require(check(t,panel.RUST[i][0]+"{panic!()}")== (False,"test_failed"),"negative control")
    require(check(task(0),'pub fn even_debt(_: &[i32]) -> usize {env!("HOME").len()}')[1]=="outside_pure_function_policy",
            "sandbox policy")
    for i,v in enumerate(MATH):
        require(math_ok(i,f"\\boxed{{{v}}}") and not math_ok(i,str(v)) and not math_ok(i,f"\\boxed{{{v+1}}}"),"math")


def validate(r):
    expected=dict(experiment="MB068_r006",revision=e.REV,model=e.MODEL,seed=e.SEED,policy=e.POLICY,
                  system=e.SYSTEM,limit=e.LIMIT,batch=e.BATCH,cap=e.CAP,complete=True,sources=e.sources())
    for k,v in expected.items():
        require(r[k]==v,"recipe "+k)
    require(r["data"]==e.inputs() and sha(e.c.frame(r["data"]))==INPUT_HASH,"inputs")
    cfg=r["config"]
    require(cfg["hidden_size"]==2048 and cfg["intermediate_size"]==11008 and cfg["num_hidden_layers"]==36
            and cfg["num_key_value_heads"]==2 and cfg["num_attention_heads"]==16 and
            cfg["vocab_size"] in (151936,152064) and type(cfg["tie_word_embeddings"]) is bool,"shape")
    arms=r["arms"]
    require(list(arms)==list(e.ARMS),"arm order")
    baseline=arms["bf16"]
    cache={}
    for arm,run in arms.items():
        header,manifest=e.manifest(cfg,arm)
        for k,v in manifest.items():
            require(v==run[k],"plan "+arm+" "+k)
        require(re.fullmatch("[a-f0-9]{64}",run["sha256"]),"stream hash")
        digests=run["packet_sha256"]
        require(list(digests)==list(run["tensor_bytes"]),"packet order")
        for n,s,b in e.c.unframe(header)[0]["entries"]:
            d=digests[n]
            require(re.fullmatch("[a-f0-9]{64}",d) and cache.setdefault((n,b),d)==d,"shared packet "+n)
        require(list(run["ppl"])==list(e.corpora()),"domains")
        for domain,corpus in e.corpora().items():
            v=run["ppl"][domain]
            samples=v["samples"]
            require(list(samples)==list(corpus),"sample order")
            for name,t in samples.items():
                require(0<t["nll"]<100 and type(t["tokens"]) is int and t["tokens"]>0 and
                        t["tokens"]==baseline["ppl"][domain]["samples"][name]["tokens"],"PPL input")
            n=sum(s["tokens"] for s in samples.values())
            loss=sum(s["nll"]*s["tokens"] for s in samples.values())/n
            macro=math.exp(sum(s["nll"] for s in samples.values())/len(samples))
            require(v["tokens"]==n and math.isclose(loss,v["token_nll"],rel_tol=1e-12)
                    and math.isclose(math.exp(loss),v["token_ppl"],rel_tol=1e-12)
                    and math.isclose(macro,v["macro_ppl"],rel_tol=1e-12),"PPL aggregation")
        g=run["generation"]
        require(g["stops"]==baseline["generation"]["stops"] and g["stops"],"stop ids")
        for i,(t,row) in enumerate(zip(panel.cases(),g["rows"],strict=True)):
            y=row["generated_ids"]
            require(row["id"]==t["id"] and type(row["text"]) is str and len(row["text"])<=12000
                    and row["input_ids"]==baseline["generation"]["rows"][i]["input_ids"] and row["input_ids"]
                    and all(type(j) is int and 0<=j<cfg["vocab_size"] for j in y+row["input_ids"])
                    and 0<len(y)<=e.CAP and (len(y)==e.CAP or y[-1] in g["stops"])
                    and not set(y[:-1]).intersection(g["stops"]),"generation row")
        for i,b in zip(range(0,len(panel.cases()),e.BATCH),g["batches"],strict=True):
            require(b["offset"]==i and 0<b["seconds"]<3600 and b["steps"]==max(
                len(t["generated_ids"]) for t in g["rows"][i:i+e.BATCH]),"generation batch")
    require(len(set(a["sha256"] for a in arms.values()))==len(arms),"duplicate stream")
    require(arms["edge"]["stream_bytes"]==arms["shuffle"]["stream_bytes"],"placement bytes")


def gate(a,baseline):
    return (a["within_limit"] and a["hits"]>=max(14,baseline["hits"]-2)
            and all(a["by_kind"][k]>=max(5,baseline["by_kind"][k]-2) for k in ("rust","math"))
            and all(a["ppl_ratio"][k]<=1.30 for k in panel.FRESH))


def score(r,check):
    validate(r)
    controls(check)
    results={}
    for arm,row in r["arms"].items():
        g=row["generation"]
        answers=[]
        for raw,case in zip(g["rows"],panel.cases(),strict=True):
            i=int(raw["id"][1:])
            start=time.perf_counter()
            if case["kind"]=="rust":
                ok,reason=check(task(i),raw["text"])
            else:
                ok=math_ok(i,raw["text"])
                reason="" if ok else "expected one correct final boxed integer"
            answers.append(dict(id=raw["id"],passed=ok,kind=case["kind"],reason=reason,
                                verify_s=time.perf_counter()-start,text_sha256=sha(raw["text"].encode())))
        hits=sum(a["passed"] for a in answers)
        wall=sum(b["seconds"] for b in g["batches"])
        stats=dict(hits=hits,total=len(answers),answers=answers,generation_s=wall,
                   batch_seconds_per_hit=wall/hits if hits else None,
                   generated_tokens=sum(len(t["generated_ids"]) for t in g["rows"]),
                   at_cap=sum(len(t["generated_ids"])==e.CAP for t in g["rows"]),
                   by_kind={k:sum(a["passed"] for a in answers if a["kind"]==k) for k in ("rust","math")},
                   ppl_ratio={k:v["macro_ppl"]/r["arms"]["bf16"]["ppl"][k]["macro_ppl"] for k,v in row["ppl"].items()},
                   **{k:row[k] for k in ("projection_bpp","projection_bytes","stream_bytes","bpp","within_limit")})
        results[arm]=stats
        stats["passes"]=gate(stats,results["bf16"])
        print(arm,hits,stats["by_kind"],stats["passes"],flush=True)
    for a,v in results.items():
        v["paired"]={}
        for b,base in results.items():
            pairs=list(zip(v["answers"],base["answers"]))
            v["paired"][b]=dict(gain=[x["id"] for x,y in pairs if x["passed"] and not y["passed"]],
                                loss=[x["id"] for x,y in pairs if not x["passed"] and y["passed"]])
    return dict(experiment=r["experiment"],policy=e.POLICY,arms=results,primary_pass=results["q2"]["passes"],
                scorer_sha256=sha(Path(__file__).read_bytes()),inputs_sha256=INPUT_HASH,
                rustc=subprocess.check_output(["rustc","--version"],text=True).strip(),
                limitations="Lengths and packet reuse checked. Streams, tokenizer, timings and losses not independently regenerated.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("result",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    raw=args.result.read_bytes()
    receipt=args.result.with_name("receipt.json")
    if receipt.exists():
        w=json.loads(receipt.read_bytes())
        require(w["code"]==0 and w["complete"] is True and w["output_hashes"]["result.json"]==sha(raw),"receipt")
    report=score(json.loads(raw),old.sandbox())
    report.update(result_sha256=sha(raw),receipt_checked=receipt.exists())
    with args.out.open("x") as f:
        json.dump(report,f,allow_nan=False,indent=2)
