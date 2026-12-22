"""Read-only headroom audit with traffic-aligned and future-informed controls."""
from pathlib import Path
import time,json,itertools,statistics
from collections import Counter
import bank,cpu,catalog
from bank import wire,sha,check,ROOT

SYSTEM=("Select the SQLite report that implements the requested metric for every valid database. "
        "The example lists rows in schema column order. Its scalar result matches multiple reports, "
        "so use the ticket to distinguish them. Return exactly one uppercase letter A through H.\n")
PUBLIC="d770bc27d604a32be874bb7555920e4d4ed325da862701090d25466931113bab"
METHODS=("literal","operations","character","fusion","execution")

def options(source,q):
    r=cpu.score(source,q)
    t=q.split("\nExample")[0]
    docs=[s[3:] for s in source.split("Reports\n")[1].splitlines()]
    allowed=r["allowed"]
    vals={}
    for method,scores in (
        ("literal",cpu.bm25(list(map(cpu.tokens,docs)),cpu.tokens(t))),
        ("operations",cpu.bm25(list(map(cpu.features,docs)),cpu.features(t))),
        ("character",[cpu.cosine(cpu.tri(t.lower()),cpu.tri(y.lower())) for y in docs])):
        vals[method]={a:1/(1+sum(scores[b]>scores[a] for b in allowed)+.5*sum(scores[b]==scores[a] for b in allowed)) for a in allowed}
    vals["fusion"]={a:vals["literal"][a]+2*vals["operations"][a]+vals["character"][a] for a in allowed}
    vals["execution"]={a:0.0 for a in allowed}
    return vals

def match(modules,width):
    predictions={k:[] for k in METHODS}
    for m in modules:
        for start in range(0,8,width):
            states=[options(m["source"],q) for q in m["queries"][start:start+width]]
            for method in METHODS:
                opts=[o[method] for o in states]
                valid=(p for p in itertools.product(*opts) if len(set(p))==width)
                pred=max(valid,key=lambda p:sum(d[i] for d,i in zip(opts,p,strict=True)))
                predictions[method].extend(pred)
    return predictions

def evaluate():
    from tokenizers import Tokenizer
    modules,keys=bank.build()
    check(sha(wire(modules))==sha((ROOT/"public.json").read_bytes())==PUBLIC,"prompts changed")
    pre=json.loads((ROOT/"screen.json").read_bytes())
    check(pre["truth"]==sha(wire(keys)) and all(v==sha((ROOT/k).read_bytes()) for k,v in pre["code"].items()),"screen")
    results={}
    for n in (1,4,8):
        t=time.perf_counter()
        p=match(modules,n)
        cost=time.perf_counter()-t
        scores={k:sum(x==r["gold"] for x,r in zip(v,keys,strict=True)) for k,v in p.items()}
        results[str(n)]=dict(seconds=cost,scores=scores,choices=p)
    proxy=ROOT.parents[2]/"soma-repo/packages/mlx-recover/runs/compare-qwen3-0.6b/stages/u4/model/tokenizer.json"
    check(sha(proxy.read_bytes())=="be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506","tokenizer")
    tok=Tokenizer.from_file(str(proxy))
    counts=[]
    for m in modules:
        text="<|im_start|>system\n"+SYSTEM+m["source"]+"<|im_end|>"
        prefix=tok.encode(text,add_special_tokens=False).ids
        counts.append(len(prefix))
        for q in m["queries"]:
            end="\n<|im_start|>user\n"+q+"<|im_end|>\n<|im_start|>assistant\n"
            tail=tok.encode(end,add_special_tokens=False).ids
            check(tok.encode(text+end,add_special_tokens=False).ids==prefix+tail and len(tail)<=256,"seam")
    check(all(results["1"]["scores"][k]==v for k,v in pre["scores"].items()),"rank verification")
    ready=max(v for k in ("1","4") for v in results[k]["scores"].values())
    eligible=sum(n>=256 for n in counts)
    return dict(prefix_tokens=counts,ready_best=ready,minimum_quality=max(48,ready+8),eligible=eligible,
                offline_gate=ready<=52 and eligible>=6,diagnostic=results,system=SYSTEM,
                protocol=pre["code"]["PROTOCOL.md"],public=PUBLIC,driver=sha(Path(__file__).read_bytes()))

if __name__=="__main__":
    r=evaluate()
    with (ROOT/"controls.json").open("xb") as f:f.write(wire(r))
    print(r["prefix_tokens"],r["offline_gate"],{k:v["scores"] for k,v in r["diagnostic"].items()})
