"""Build static prompts and verify every candidate with independent local calculations."""
from pathlib import Path
from collections import Counter
import random,json,time,hashlib,statistics
import catalog,cpu
ROOT=Path(__file__).resolve().parent
SEED=58012
def check(x,why):
    if not x:raise ValueError(why)
def wire(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()

def build():
    modules=[]
    keys=[]
    for family,(schema,note,sql,requests) in catalog.CATALOG.items():
        rng=random.Random(f"{SEED}-{family}")
        order=list(range(8))
        attendance=list(range(8))
        rng.shuffle(order)
        rng.shuffle(attendance)
        statements=[sql[i] for i in order]
        source=note+"\nSchema\n"+json.dumps(schema)+"\nReports\n"+"\n".join(chr(65+i)+": "+s for i,s in enumerate(statements))
        seen=set()
        hidden_rng=random.Random(f"{SEED}-{family}-hidden")
        def sample(r):
            while True:
                x=catalog.draw(family,r)
                key=wire([sorted(row,key=wire) for row in x])
                if key not in seen:break
            seen.add(key)
            vals=catalog.reference(family,x)
            data=dict(zip(schema,x,strict=True))
            return data,[vals[j] for j in order]
        queries=[]
        public=[]
        for i in attendance:
            target=order.index(i)
            for _ in range(4096):
                data,values=sample(rng)
                if 2<=values.count(values[target])<=4:break
            else:raise ValueError("no collision "+family)
            check(cpu.execute(schema,data,statements)==values,"public oracle")
            q=requests[i]+"\nExample\n"+json.dumps(data,separators=(",",":"))+"\nResult "+str(values[target])
            queries.append(q)
            public.append(dict(family=family,gold=target,outcomes=values))
        hold=[]
        for _ in range(128):
            data,values=sample(hidden_rng)
            check(cpu.execute(schema,data,statements)==values,"hidden oracle")
            hold.append(values)
        signatures=list(zip(*hold))
        check(len(set(signatures))==8,"indistinguishable "+family)
        modules.append(dict(source=source,queries=queries))
        keys.extend(dict(**r,signature=sha(wire(signatures[r["gold"]]))) for r in public)
    return modules,keys

def controls(modules):
    times=[]
    for _ in range(3):
        start=time.perf_counter()
        current=[cpu.score(m["source"],q) for m in modules for q in m["queries"]]
        times.append(time.perf_counter()-start)
    return current,times

def preflight():
    from tokenizers import Tokenizer
    proxy=ROOT.parents[2]/"soma-repo/packages/mlx-recover/runs/compare-qwen3-0.6b/stages/u4/model/tokenizer.json"
    check(sha(proxy.read_bytes())=="be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506","proxy")
    tok=Tokenizer.from_file(str(proxy))
    modules,keys=build()
    current,times=controls(modules)
    check(all(k["outcomes"]==p["answers"] and k["gold"] in p["allowed"] for k,p in zip(keys,current,strict=True)),"public reconstruction")
    scores={arm:sum(p["decisions"][arm]==k["gold"] for k,p in zip(keys,current)) for arm in current[0]["decisions"]}
    widths=[len(tok.encode(m["source"]).ids) for m in modules]
    qmax=max(len(tok.encode(q).ids) for m in modules for q in m["queries"])
    return modules,dict(seed=SEED,public=sha(wire(modules)),truth=sha(wire(keys)),scores=scores,
        cpu_s=times,ambiguity=Counter(len(v["allowed"]) for v in current),sources=widths,max_query=qmax,
        code={k:sha((ROOT/k).read_bytes()) for k in ("PROTOCOL.md","bank.py","catalog.py","cpu.py")})

if __name__=="__main__":
    m,r=preflight()
    print(r)
    for k,obj in (("public.json",m),("screen.json",r)):
        with (ROOT/k).open("xb") as f:f.write(wire(obj))
