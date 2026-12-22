"""Local evaluator for the precommitted MB107 framing ablation."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import re
import time
import experiment_mb107_r003_transfer as r3
from experiment_mb107_r003_transfer import prev,sha,wire,require

HERE=Path(__file__).resolve().parent
PACK=HERE/"mb107_r004_prompts.json"
SEED=107004
PATTERNS="THA DAH HTA AHD ATHT HTDA DTHT TAHD ATDAT HTATH TDATDH DHTATH".split()
STYLES=("prose","alternate")
SCHEMA="""Syntax: soma_game NAME { SPAWN e0 AT (x, y) VEL (vx, vy) HP h; EVENTS QUERY e0; }
Replace EVENTS with one statement per event, in order. Set acceleration: ACCEL e0 (ax, ay); advance time: TICK dt; damage: DMG e0 amount; restore health: HEAL e0 amount; Output only the raw program."""


def diagnose():
    path=HERE/"colab_20261214/015b-mb107-r003/result.json"
    raw=path.read_bytes()
    require(sha(raw)=="acc0fffab23fd821caa598e3a1a93aaef35fd115c0a7d65b8f9bb1fd0aa04e7e","archive pin")
    d=r3.fixture()
    counts=Counter()
    for b in json.loads(raw)["batches"]:
        if b["style"]=="literal" or b["arm"]=="stock":
            continue
        for c,s in zip(r3.batch_rows(d,b["style"],b["index"]),b["rows"],strict=True):
            text=s["text"].strip()
            counts["rows"]+=1
            counts["raw_header_failure"]+=prev.score(text,c,s["truncated"])["reason"]=="header"
            counts["complete_spawn"]+=bool(re.search(prev.RULES["SPAWN"]+r"\s*;",text))
            counts["fenced"]+=text.startswith("```")
            cleaned=text.removeprefix("```").removesuffix("```").strip()
            if cleaned.startswith(c["name"]+" "):
                cleaned="soma_game "+cleaned
            counts["simple_header_recovery"]+=prev.score(cleaned,c,s["truncated"])["strict"]
    return counts


def questions(name,start,events):
    pattern="".join(e for e,_ in events)
    original=r3.render(name,start,events,pattern)[1]
    def val(x):
        return str(x/8)
    x,y,u,v,h=map(val,start)
    log=[]
    for kind,args in events:
        n=val(args[0])
        if kind=="A":
            log.append(f"change acceleration to ({n}, {val(args[1])})")
        else:
            log.append({"H":f"regain {n} health points","D":f"take {n} damage","T":f"let {n} seconds pass"}[kind])
    alt=(f"Name the simulation {name}. Entity e0 starts with {h} health at ({x}, {y}) and velocity ({u}, {v}). "
         "Keep this sequence: "+" / ".join(log)+". End by querying e0.")
    return original["code"],dict(prose=original["question"],alternate=alt)


def build():
    src=prev.literals()
    past=prev.fixture()["fresh"]+r3.fixture()["panels"]["prose"]
    def key(code,n):
        return "".join(op[0] for op,_ in prev.parse(code,n)[1:-1])
    seen={key(c,n) for _,_,c,n in src["GAME_TRAIN"]+src["GAME_UNSEEN"]}
    seen.update(key(c["code"],c["name"]) for c in past)
    require(len(set(PATTERNS))==12 and not (set(PATTERNS)&(seen|{"ATHD"})),"event order overlap")
    answer,demos=questions("demo_cloud",(24,-8,16,32,800),[("A",(8,-24)),("T",(8,)),("H",(64,)),("D",(96,))])
    data=dict(system=src["GAMEDSL_SPEC"],schema=SCHEMA,demos={s:[demos[s],answer] for s in STYLES},rows=[])
    rng=random.Random(SEED)
    keys={}
    for pattern in PATTERNS:
        for setting in range(3):
            name=f"echo_{rng.randrange(100000,1000000)}"
            def vec():
                k=[8,4,1][setting]
                return tuple(z*k for z in rng.sample([v for v in range(-18,19) if v],2))
            start=(*vec(),*vec(),8*rng.randint(18,69))
            events=[]
            for op in pattern:
                if op=="A":
                    args=vec()
                elif op=="T":
                    args=(rng.choice([2,4,6,8,10,12]),)
                else:
                    args=(8*rng.randint(77,95) if setting==2 and op=="D" else 8*rng.randint(3,16),)
                events.append((op,args))
            code,prompts=questions(name,start,events)
            require(name not in keys and key(code,name)==pattern,"case drift")
            require(prev.state(prev.parse(code,name))==r3.reference(start,events),"state")
            keys[name]=dict(code=code,name=name,pattern=pattern)
            data["rows"].append(dict(name=name,prompts=prompts))
    rng.shuffle(data["rows"])
    return data,keys


# A deliberately narrow, input-only compiler for the two generated sublanguages.
N=r"(-?[0-9]{1,5}(?:\.[0-9]{1,4})?)"
V=r"\("+N+", "+N+r"\)"
NAME=r"([a-z][a-z0-9_]{0,30})"
FORMS=[
    (re.compile("Write program "+NAME+r"\. Create entity e0 at "+V+" moving with velocity "+V+
     " and health "+N+r"\. Perform each action in order: (.+)\. Finally query e0\."),
     "; then ",[("ACCEL e0 ","set acceleration to "+V),("HEAL e0 ","restore "+N+" health"),
     ("TICK ","advance time by "+N),("DMG e0 ","deal "+N+" damage")]),
    (re.compile("Name the simulation "+NAME+r"\. Entity e0 starts with "+N+" health at "+V+" and velocity "+V+
     r"\. Keep this sequence: (.+)\. End by querying e0\."),
     " / ",[("ACCEL e0 ","change acceleration to "+V),("HEAL e0 ","regain "+N+" health points"),
     ("TICK ","let "+N+" seconds pass"),("DMG e0 ","take "+N+" damage")])]


def compile_public(text):
    require(type(text) is str and 0<len(text)<=2048,"question")
    for i,(header,sep,rules) in enumerate(FORMS):
        match=header.fullmatch(text)
        if match is None:
            continue
        name,*nums,log=match.groups()
        if i:
            nums=nums[1:]+nums[:1]
        spawn="SPAWN e0 AT ({}, {}) VEL ({}, {}) HP {}".format(*nums)
        statements=[spawn]
        for event in log.split(sep):
            for opcode,regex in rules:
                m=re.fullmatch(regex,event)
                if m:
                    statements.append(opcode+(m[1] if len(m.groups())==1 else f"({m[1]}, {m[2]})"))
                    break
            else:
                raise ValueError("event")
        code=f"soma_game {name} {{ "+"; ".join(statements)+"; QUERY e0; }"
        prev.parse(code,name)
        return code
    raise ValueError("header")


def cpu(data,keys):
    queries=[(r["name"],r["prompts"][s]) for r in data["rows"] for s in STYLES]
    totals=[]
    for _ in range(5):
        start=time.perf_counter_ns()
        replies=[compile_public(q) for _,q in queries]
        totals.append(time.perf_counter_ns()-start)
    return dict(n=len(queries),strict=sum(prev.score(code,keys[n],False)["strict"]
               for code,(n,_) in zip(replies,queries,strict=True)),times_ns=totals,
               output_sha=sha(wire(replies)))


def sealed():
    import experiment_mb107_r004_frame as w
    d,keys=build()
    require(sha((HERE/"MB107_R004.md").read_bytes())==w.PROTOCOL,"protocol")
    require(sha(wire(keys))=="673f9457c4ae237f30428c76925c1a3209a18c8c56863b9c0a89316f422a0e90","answer drift")
    require(d==w.public() and w.SEED==SEED and w.STYLES==STYLES,"prompt reconstruction")
    return d,keys


def verify(raw):
    import experiment_mb107_r004_frame as w
    d,keys=sealed()
    require(all(raw[k]==v for k,v in w.metadata().items()),"worker or input mismatch")
    require(raw["complete"] is True and raw["gpu"].startswith("NVIDIA A100") and raw["peak_bytes"]>0
            and 0<raw["encoded_s"]<=raw["load_s"]<=raw["setup_s"]<=raw["elapsed_s"]<math.inf,"run")
    wall=raw["setup_s"]
    outcomes=[]
    widths={}
    lengths={}
    for b,(i,style,arm,frame) in zip(raw["batches"],w.plan(),strict=True):
        require((i,style,arm,frame)==(b["index"],b["style"],b["arm"],b["frame"]),"order")
        for k in ("reset_s","install_s","encode_s","generate_s","wall_s"):
            require(0<b[k]<math.inf,"timing")
        require(b["wall_s"]>=b["encode_s"]+b["generate_s"]-.00001,"elapsed")
        wall+=b["wall_s"]+b["reset_s"]+b["install_s"]
        require(max(r["input"] for r in b["rows"])==b["width"] and
                b["input_tokens"]==sum(r["input"] for r in b["rows"]) and
                b["generated_tokens"]==sum(r["tokens"] for r in b["rows"]),"totals")
        require(widths.setdefault((i,style,frame),b["width"])==b["width"],"padding drift")
        for r,c in zip(b["rows"],w.selected(d,i),strict=True):
            chat=w.messages(d,c,style,frame)
            require(r["name"]==c["name"] and sha(wire(chat))==r["prompt_sha"] and
                type(r["tokens"]) is int and 0<r["tokens"]<=w.CAP and type(r["input"]) is int and
                0<r["input"]<=w.LIMIT and type(r["text"]) is str and len(r["text"])<=8192 and
                type(r["truncated"]) is bool and (not r["truncated"] or r["tokens"]==w.CAP),"reply")
            require(lengths.setdefault(r["prompt_sha"],r["input"])==r["input"],"token count drift")
            outcome=prev.score(r["text"],keys[r["name"]],r["truncated"])
            outcomes.append(dict(name=r["name"],pattern=keys[r["name"]]["pattern"],arm=arm,frame=frame,
                style=style,cut=r["truncated"],text_sha=sha(r["text"].encode()),
                complete_spawn=bool(re.search(prev.RULES["SPAWN"]+r"\s*;",r["text"])),**outcome))
    require(wall<=raw["elapsed_s"]+.02 and max(widths.values())==raw["max_width"],"worker totals")
    def subset(a,f,s):
        return [r for r in outcomes if r["arm"]==a and r["frame"]==f and (s=="all" or r["style"]==s)]
    def totals(a,f,s):
        rows=subset(a,f,s)
        batches=[b for b in raw["batches"] if b["arm"]==a and b["frame"]==f and (s=="all" or b["style"]==s)]
        sums={k:math.fsum(b[k] for b in batches) for k in ("reset_s","install_s","encode_s","generate_s","wall_s")}
        counts={k:sum(r[k] for r in rows) for k in ("strict","semantic","valid","cut","complete_spawn")}
        times=sums["wall_s"]+sums["install_s"]
        costs={k:sum(b[k] for b in batches) for k in ("input_tokens","generated_tokens")}
        return dict(n=len(rows),**counts,**sums,**costs,with_install_s=times,strict_per_s=counts["strict"]/times,
            reason=Counter(r["reason"] for r in rows),
            by_order={p:sum(r["strict"] for r in rows if r["pattern"]==p) for p in PATTERNS})
    stats={a:{f:{s:totals(a,f,s) for s in (*STYLES,"all")} for f in w.FRAMES} for a in w.ARMS}
    effects={}
    for arm in w.ARMS:
        compare={}
        for s in (*STYLES,"all"):
            x,y=[subset(arm,f,s) for f in ("example","schema")]
            require([(r["name"],r["style"]) for r in x]==[(r["name"],r["style"]) for r in y],"pairing")
            pairs=prev.contrast(x,y)
            pairs.pop("p") # Same scenarios recur across styles. No iid inference.
            compare[s]=pairs
        improved=sum(stats[arm]["example"]["all"]["by_order"][p]>stats[arm]["schema"]["all"]["by_order"][p]
                     for p in PATTERNS)
        effects[arm]=dict(example_vs_schema=compare,improved_patterns=improved,
            example_advantage=compare["all"]["net"]>=12 and improved>=6 and all(compare[s]["net"]>0 for s in STYLES),
            half_both={f:all(stats[arm][f][s]["strict"]>=18 for s in STYLES) for f in w.FRAMES})
    return dict(metrics=stats,effects=effects,rows=outcomes,complete=True,promotion=False,
                key_sha256=sha(wire(keys)),sources=raw["sources"],scorer_sha=sha(Path(__file__).read_bytes()),
                cpu=cpu(d,keys),r003=diagnose())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("result",type=Path,nargs="?")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if args.result:
        blob=args.result.read_bytes()
        report=dict(result_sha256=sha(blob),**verify(json.loads(blob)))
        for a,frames in report["metrics"].items():
            print(a,{k:(v["all"]["strict"],v["all"]["valid"]) for k,v in frames.items()},report["effects"][a])
    else:
        data,keys=sealed()
        report=dict(r003=diagnose(),cpu=cpu(data,keys),pack=sha(wire(data)),key_sha256=sha(wire(keys)))
    print(report["r003"],report["cpu"])
    if args.out:
        with args.out.open("xb") as file:
            file.write(wire(report)+b"\n")
