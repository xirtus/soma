"""MB107 r003. Matched literal/prose/telemetry transfer and real syntax-triggered fallback."""
import argparse
from decimal import Decimal
from fractions import Fraction
import json
import math
from pathlib import Path
import random
import struct
import time
import zlib
import experiment_mb107_r002_pairs as prev
from experiment_mb107_r002_pairs import require,sha

SEED,CAP,BATCH = 107003,192,12
PATTERNS = "HAT DTA THD TDA HATD DTAT AHTD TDAH ATATD HDTAH ATDATH TAHDTAT".split()
STYLES = ("literal","prose","telemetry")
ARMS = ("stock","pair","full")
PAIR = (23,28)
REST = tuple(i for i in prev.LAYERS if i not in PAIR)
HERE = Path(__file__).resolve().parent
COMMIT = "a271dc620ba098a0e615fcf0774901b0ef7bb8dfb23525f8fdd08765fcf43d99"
PARENT = "397a14321e5b6c93d985f00572ee282c8286f512c8bf1203e670dfca7cd90001"
FROZEN = "19c0f9d80c3569b477d8a98dca19bb18b28d84704ca5bb9fcb4b217a63bb2aaf"


def wire(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()


def pins():
    files = prev.sources()
    require(files[Path(prev.__file__).name]==PARENT,"parent drift")
    return dict(**files,**{Path(__file__).name:sha(Path(__file__).read_bytes())})


def transfer():
    streams = prev.streams()
    pair,full = streams[prev.TARGET],streams["full"]
    def pack(table):
        raw = b"SOMA4BC1"+struct.pack("<I",len(table))+b"".join(table.values())
        return raw+struct.pack("<I",zlib.crc32(raw))
    original = prev.records(full)
    complement = pack({k:v for k,v in original.items() if k[0] in REST})
    a,b = prev.records(pair),prev.records(complement)
    require(not set(a)&set(b) and a|b==original and len(pair)==42480 and len(complement)==84944,
            "record coverage")
    return dict(pair=pair,complement=complement,full=full)


def manifest():
    return {k:dict(bytes=len(blob),sha256=sha(blob)) for k,blob in transfer().items()}


def reference(start,events):
    # Fixed-point integers: eighths of time and acceleration, 64ths of velocity,
    # 512ths of position. Independent from the rational source interpreter.
    x,y,u,v,hp = start
    px,py,vx,vy = 64*x,64*y,8*u,8*v
    ax=ay=0
    for event,args in events:
        if event=="A":
            ax,ay=args
        elif event=="T":
            t=args[0]
            vx+=ax*t
            vy+=ay*t
            px+=vx*t
            py+=vy*t
        elif event=="D":
            hp=max(0,hp-args[0])
        else:
            require(event=="H","unknown event")
            hp+=args[0]
    return tuple(str(Fraction(n,d)) for n,d in zip((px,py,vx,vy,hp),(512,512,64,64,8)))


def render(name,start,events,pattern):
    def value(i):
        t=str(Decimal(i)/8)
        return t if "." in t else t+".0"
    x,y,u,v,hp=map(value,start)
    xy,uv=f"({x}, {y})",f"({u}, {v})"
    spawn=f"SPAWN e0 AT {xy} VEL {uv} HP {hp}"
    commands,prose,telemetry=[],[],[]
    for op,args in events:
        arg=value(args[0]) if len(args)==1 else "("+", ".join(map(value,args))+")"
        commands.append({"H":"HEAL e0 ","D":"DMG e0 ","T":"TICK ","A":"ACCEL e0 "}[op]+arg)
        prose.append({"H":"restore "+arg+" health","D":"deal "+arg+" damage",
                      "T":"advance time by "+arg,"A":"set acceleration to "+arg}[op])
        telemetry.append(dict(H="health increase",D="health loss",T="elapsed",A="acceleration set")[op]+"="+arg)
    code=f"soma_game {name} {{\n  "+";\n  ".join([spawn,*commands,"QUERY e0"])+";\n}"
    require(prev.state(prev.parse(code,name))==reference(start,events),"independent state mismatch")
    prompts = [
        f"Compile `soma_game {name}` spawning `e0` at `{xy}` with vel `{uv}` and HP `{hp}`, "+
            ", ".join(f"`{c}`" for c in commands)+", then `QUERY e0`.",
        f"Write program {name}. Create entity e0 at {xy} moving with velocity {uv} and health {hp}. "+
            "Perform each action in order: "+"; then ".join(prose)+". Finally query e0.",
        f"Program {name} | entity=e0 | initial position={xy} | velocity={uv} | health={hp}\n"+
            "Emit each event in this log from left to right, then query the entity.\n"+" -> ".join(telemetry)]
    return [dict(name=name,style=s,pattern=pattern,question=q,code=code) for s,q in zip(STYLES,prompts)]


def fixture():
    original=prev.fixture()
    src=prev.literals()
    def signature(code,name):
        return "".join(k[0] for k,_ in prev.parse(code,name)[1:-1])
    seen={signature(c,n) for _,_,c,n in src["GAME_TRAIN"]+src["GAME_UNSEEN"]}
    seen.update(signature(c["code"],c["name"]) for c in original["fresh"])
    require(not seen.intersection(PATTERNS),"seen event order")
    rng=random.Random(SEED)
    keyed={}
    for pattern in PATTERNS:
        for j in range(4):
            name=f"nova_{rng.randrange(100000,1000000)}"
            def vector():
                unit=[8,4,2,1][j]
                return tuple(unit*k for k in rng.sample([v for v in range(-17,18) if v],2))
            start=(*vector(),*vector(),8*rng.randint(15,55))
            events=[]
            for op in pattern:
                args=vector() if op=="A" else (rng.choice([2,4,6,8,10,12]),) if op=="T" else (
                    8*rng.randint(4,22) if op=="H" else 8*rng.randint(80,95) if j%2 else 8*rng.randint(4,17),)
                events.append((op,args))
            rows=render(name,start,events,pattern)
            require(signature(rows[0]["code"],name)==pattern,"render")
            keyed[name]=rows
    require(len(keyed)==48,"scenario collision")
    names=list(keyed)
    rng.shuffle(names)
    return dict(system=original["system"],panels={style:[keyed[n][i] for n in names] for i,style in enumerate(STYLES)})


def plan():
    for i in range(4):
        for j in range(3):
            style=STYLES[(j+i)%3]
            shift=(2*i+j)%3
            for arm in ARMS[shift:]+ARMS[:shift]:
                yield style,i,arm


def route(text,name,cut):
    # This function has no access to target code, input instructions or labels.
    if cut:
        return True
    try:
        prev.parse(text,name)
        return False
    except ValueError:
        return True


def digest(f):
    require(sha(wire(f))==FROZEN,"fixture drift")
    return FROZEN


def metadata():
    return dict(schema="soma.mb107.transfer.3",sources=pins(),fixture_sha=digest(fixture()),gate_sha=COMMIT,
                seed=SEED,model=prev.MODEL,revision=prev.REV,cap=CAP,batch=BATCH,streams=manifest())


def batch_rows(d,style,index):
    return d["panels"][style][index*BATCH:(index+1)*BATCH]


def summary(rec):
    data=fixture()
    examples={style:{a:[] for a in (*ARMS,"fallback")} for style in STYLES}
    costs=[]
    def checked(batch,cases):
        require(batch["input_tokens"]==sum(r["input"] for r in batch["rows"]) and
                batch["generated_tokens"]==sum(r["tokens"] for r in batch["rows"]) and
                max(r["input"] for r in batch["rows"])==batch["width"],"counters")
        for row,c in zip(batch["rows"],cases,strict=True):
            require(row["name"]==c["name"] and row["prompt_sha"]==sha(c["question"].encode())
                and row["pattern"]==c["pattern"] and type(row["input"]) is int and row["input"]>0 and
                type(row["tokens"]) is int and 0<row["tokens"]<=CAP and type(row["truncated"]) is bool and
                (not row["truncated"] or row["tokens"]==CAP),"sample drift")
            require(row["retry"] is route(row["text"],c["name"],row["truncated"]),"route")
        return batch["rows"]
    def evaluate(row,case):
        return dict(name=row["name"],pattern=row["pattern"],cut=row["truncated"],
                    **prev.score(row["text"],case,row["truncated"]))
    def account(arm,style,batch,extra=None):
        cost=dict(arm=arm,style=style,retries=0,tokens=batch["generated_tokens"],inputs=batch["input_tokens"],
                  calls=1,install=batch["install_s"],decode=batch["wall_s"],reset=batch["reset_s"],proof=0.)
        if extra:
            cost["tokens"]+=extra["generated_tokens"]
            cost["inputs"]+=extra["input_tokens"]
            cost.update(install=cost["install"]+extra["install_s"]+extra["restore_s"],calls=2,
                        decode=cost["decode"]+extra["wall_s"],retries=len(extra["rows"]),proof=extra["proof_s"])
        costs.append(cost)
    for b,(style,index,arm) in zip(rec["batches"],plan(),strict=True):
        require((b["style"],b["index"],b["arm"])==(style,index,arm),"plan")
        cases=batch_rows(data,style,index)
        raw=checked(b,cases)
        scored=[evaluate(r,c) for r,c in zip(raw,cases,strict=True)]
        examples[style][arm].extend(scored)
        account(arm,style,b)
        eligible=[c for c,r in zip(cases,raw) if r["retry"] and arm=="pair"]
        extra=b["extra"]
        require(bool(eligible)==(extra is not None),"unexpected fallback")
        if arm=="pair":
            final={r["name"]:r for r in scored}
            if eligible:
                require(extra["exact_full"] is True,"fallback weights")
                for r,c in zip(checked(extra,eligible),eligible,strict=True):
                    final[c["name"]]=evaluate(r,c)
            examples[style]["fallback"].extend(final.values())
            account("fallback",style,b,extra)
    def totals(selected,arm):
        rows=[r for s in selected for r in examples[s][arm]]
        charge=[r for r in costs if r["style"] in selected and r["arm"]==arm]
        t={k:(math.fsum if k in ("install","decode","reset","proof") else sum)(c[k] for c in charge) for k in ("retries","tokens","inputs","calls","install","decode","reset","proof")}
        hits=sum(r["strict"] for r in rows)
        wall=t["install"]+t["decode"]
        stream=rec["streams"]
        amount={"stock":0,"full":stream["full"]["bytes"],"pair":stream["pair"]["bytes"],
                "fallback":stream["pair"]["bytes"]+(stream["complement"]["bytes"] if t["retries"] else 0)}[arm]
        return dict(n=len(rows),strict=hits,valid=sum(r["valid"] for r in rows),semantic=sum(r["semantic"] for r in rows),
            valid_wrong=sum(r["valid"] and not r["strict"] for r in rows),truncated=sum(r["cut"] for r in rows),
            by_pattern={p:sum(r["pattern"]==p and r["strict"] for r in rows) for p in PATTERNS},
            serving_s=wall,interleaved_s=wall+t["reset"]+t["proof"],seconds_per_hit=wall/hits if hits else None,
            cached_transfer_bytes=amount,**t)
    tables={name:{a:totals(selected,a) for a in (*ARMS,"fallback")} for name,selected in
            [(s,[s]) for s in STYLES]+[("primary",STYLES[1:]),("all",STYLES)]}
    def primary(a):
        return examples["prose"][a]+examples["telemetry"][a]
    effects={s:{a:prev.contrast(examples[s][a],examples["literal"][a]) for a in (*ARMS,"fallback")} for s in STYLES[1:]}
    compare={other:prev.contrast(primary("pair"),primary(other)) for other in ("full","stock")}
    pair,full,fallback=[tables["primary"][a] for a in ("pair","full","fallback")]
    return dict(metrics=tables,style_vs_literal=effects,pair_vs=compare,
        live_vs_pair=prev.contrast(primary("fallback"),primary("pair")),
        pair_gate=all(tables[s]["pair"]["strict"]>=12 for s in STYLES[1:]) and
            compare["stock"]["net"]>=24 and full["strict"]>0 and pair["strict"]*5>=full["strict"]*3 and
            pair["cached_transfer_bytes"]<=43000,
        fallback_gate=full["strict"]>0 and fallback["strict"]>0 and fallback["strict"]>=full["strict"]-6
            and fallback["seconds_per_hit"]<=1.10*full["seconds_per_hit"],promotion=False)


def verify(rec):
    require(all(rec[k]==v for k,v in metadata().items()),"metadata drift")
    require(rec["complete"] and rec["gpu"].startswith("NVIDIA A100") and rec["peak_bytes"]>0,"incomplete")
    def pos(x):
        return type(x) in (float,int) and math.isfinite(x) and x>0
    require(pos(rec["load_s"]) and pos(rec["setup_s"]) and rec["load_s"]<=rec["setup_s"],"setup")
    elapsed=rec["setup_s"]
    for b in rec["batches"]:
        keys=("reset_s","install_s","wall_s")
        require(all(pos(b[k]) for k in keys),"time")
        elapsed+=sum(b[k] for k in keys)
        if b["extra"] is not None:
            e=b["extra"]
            keys=("install_s","wall_s","proof_s","restore_s")
            require(all(pos(e[k]) for k in keys),"retry time")
            elapsed+=sum(e[k] for k in keys)
    require(pos(rec["elapsed_s"]) and elapsed<=rec["elapsed_s"]+.02,"worker elapsed")
    answer=summary(rec)
    require(wire(answer)==wire(rec["summary"]),"recomputed score mismatch")
    return answer


def run(path):
    import torch
    import transformers
    rec=metadata()
    import experiment_p7_1_rustc_cartridge_export as p7
    require(not path.exists(),"use a fresh output path")
    def now():
        torch.cuda.synchronize()
        return time.perf_counter()
    def save():
        tmp=path.with_suffix(".partial")
        tmp.write_bytes(wire(rec)+b"\n")
        tmp.replace(path)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    torch.set_grad_enabled(False)
    rec.update(complete=False,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
               transformers=transformers.__version__,batches=[])
    start=now()
    blobs=transfer()
    data=fixture()
    opts=dict(revision=prev.REV,local_files_only=True)
    tok=transformers.AutoTokenizer.from_pretrained(prev.MODEL,padding_side="left",**opts)
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    model=transformers.AutoModelForCausalLM.from_pretrained(prev.MODEL,dtype=torch.bfloat16,
          attn_implementation="sdpa",**opts).cuda().eval()
    rec["load_s"]=now()-start
    rec["quantized"]=p7.quantize_spine_asym_4bit_inplace(model,64)
    cfg=model.config
    require((cfg.hidden_size,cfg.num_attention_heads,cfg.num_key_value_heads,cfg.num_hidden_layers)==(2048,16,2,36)
            and getattr(cfg,"_commit_hash",None) in (None,prev.REV),"host")
    for i,layer in enumerate(model.model.layers):
        if i not in (0,4,8,12,16,20,24,28,35):
            layer.register_forward_pre_hook(lambda m,args,kw:(args,prev.mask(torch,args[0],kw)),with_kwargs=True)
    weights={(l,i):getattr(model.model.layers[l].self_attn,n).weight for l in prev.LAYERS
             for i,n in enumerate(("q_proj","v_proj","o_proj"))}
    base={k:w.detach().clone() for k,w in weights.items()}
    zero={k:p7.quantize_asym_q4_g64(w,64).to(w.dtype) for k,w in base.items()}
    def reset():
        for k,w in weights.items():
            w.copy_(base[k])
    def install(arm):
        if arm!="stock":
            if arm=="pair":
                for k in weights:
                    if k[0] in REST:
                        weights[k].copy_(zero[k])
            for k,(a,b) in prev.decode(torch,blobs[arm],model.device).items():
                weights[k].copy_(p7.quantize_asym_q4_g64(base[k].float()+a@b,64))
    install("full")
    proof={k:w.detach().clone() for k,w in weights.items()}
    reset()
    eos=model.generation_config.eos_token_id
    stops=set(eos if isinstance(eos,list) else [eos])
    def generate(cases):
        t=now()
        chats=[tok.apply_chat_template([dict(role="system",content=data["system"]),
            dict(role="user",content=c["question"])],tokenize=False,add_generation_prompt=True) for c in cases]
        enc=tok(chats,padding=True,add_special_tokens=False,return_tensors="pt").to(model.device)
        width=enc.input_ids.shape[1]
        pred=model.generate(**enc,max_new_tokens=CAP,do_sample=False,num_beams=1,pad_token_id=tok.pad_token_id)
        rows=[]
        for c,seq,n in zip(cases,pred[:,width:].tolist(),enc.attention_mask.sum(1).tolist(),strict=True):
            end=next((j+1 for j,v in enumerate(seq) if v in stops),None)
            text=tok.decode(seq[:end],skip_special_tokens=True)
            rows.append(dict(name=c["name"],pattern=c["pattern"],prompt_sha=sha(c["question"].encode()),
                text=text,tokens=len(seq[:end]),input=n,truncated=end is None,retry=route(text,c["name"],end is None)))
        return dict(input_tokens=sum(r["input"] for r in rows),generated_tokens=sum(r["tokens"] for r in rows),
                    width=width,rows=rows,wall_s=now()-t)
    rec["setup_s"]=now()-start
    for style,i,arm in plan():
        cases=batch_rows(data,style,i)
        t=now()
        reset()
        u=now()
        install(arm)
        v=now()
        first=generate(cases)
        extra=None
        if arm=="pair":
            retry=[c for c,r in zip(cases,first["rows"]) if r["retry"]]
            if retry:
                f=now()
                install("complement")
                g=now()
                require(all(torch.equal(proof[k],w) for k,w in weights.items()),"complement drift")
                h=now()
                extra=generate(retry)
                j=now()
                for k,w in weights.items():
                    if k[0] in REST:
                        w.copy_(zero[k])
                extra.update(install_s=g-f,proof_s=h-g,restore_s=now()-j,exact_full=True)
        rec["batches"].append(dict(style=style,index=i,arm=arm,reset_s=u-t,install_s=v-u,extra=extra,**first))
        print(style,i,arm,"retries",len(extra["rows"]) if extra else 0,round(now()-start,2),flush=True)
        save()
    rec.update(elapsed_s=now()-start,peak_bytes=torch.cuda.max_memory_allocated(),complete=True)
    rec["summary"]=summary(rec)
    verify(rec)
    save()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=[SEED],default=SEED)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--verify",type=Path)
    parser.add_argument("--export",type=Path)
    args=parser.parse_args()
    if args.verify:
        print(json.dumps(verify(json.loads(args.verify.read_bytes())),indent=2))
    elif args.export:
        args.export.mkdir(exist_ok=False)
        for name,blob in transfer().items():
            (args.export/(name+".soma_cart")).write_bytes(blob)
        (args.export/"manifest.json").write_bytes(wire(manifest()))
    elif args.out:
        run(args.out)
    else:
        parser.error("provide --out, --verify or --export")
