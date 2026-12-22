"""MB107 r002. Precommitted two-layer SOMA-GAME cartridge audit. See MB107_R002.md."""
import argparse
import ast
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
import statistics
import struct
import time
import zlib

ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
REV = "488639f1ff808d1d3d0ba301aef8c11461451ec5"
DONOR = "soma-game-v1-ecs-14b-r4.soma_cart"
SF = "experiment_sf65_zero_prior_soma_game_ecs_dsl.py"
P7 = "experiment_p7_1_rustc_cartridge_export.py"
HASHES = {DONOR:"731f3247640a08ee07f9de51e45ffe1cc997cfa2c33cf3e18ed048b7a84a5be9",
          SF:"9f6395c0e362d0523ff24ba0426ed8711b9628a90a2d5ca7197cd38de929f363",
          P7:"f5594d6274712c33b7b12838c6590586e338b0728a22d77f6452932d6d25a719",
          "eval_gate.py":"37fe228b3bf2eb4f6949cc99cedd7f3c268d9fc4bb9db991853bf5db3fde2926"}
LAYERS = (8,13,18,23,28,32)
TARGET = "pair_23_28"
PAIR = {f"pair_{i}_{j}":(i,j) for i,j in itertools.combinations(LAYERS,2)}
ARMS = {"stock":(),"zero":(),"full":LAYERS,**PAIR}
SEED = 107002
CAP = 120
BATCH = 12
FROZEN = "bf57b4dbf395cd9913f6eea14d458301dcdacc1cfc9001a6cf86f455695a23be"
GATE = ("Reported pair (23,28) only. On 48 fresh tasks >=8 net strict wins and one-sided "
        "paired sign p<.05 against both stock and zero. Also beat median of all 14 other pairs "
        "by >=3 strict hits. Require actual stream <90000 B and absolute geometric PPL drift "
        "<=0.50% against both controls on eight fresh Rust texts. Historical 12 diagnostic only.")
DRIFT = {
    "partition": "pub fn split_at_marker(data: &[u8], marker: u8) -> Option<(&[u8], &[u8])> {\n    let at = data.iter().position(|&v| v == marker)?;\n    Some((&data[..at], &data[at + 1..]))\n}",
    "arena": "struct Arena<T> { slots: Vec<Option<T>> }\nimpl<T> Arena<T> {\n    fn take(&mut self, handle: usize) -> Option<T> {\n        self.slots.get_mut(handle)?.take()\n    }\n}",
    "tick": "use std::time::{Instant, Duration};\nfn remaining(start: Instant, budget: Duration) -> Duration {\n    budget.checked_sub(start.elapsed()).unwrap_or(Duration::ZERO)\n}",
    "lanes": "pub fn lane_mask(active: &[bool]) -> u32 {\n    active.iter().take(32).enumerate().fold(0, |mask, (lane, &on)| {\n        mask | ((on as u32) << lane)\n    })\n}",
    "lines": "fn prefixed(input: &str, prefix: &str) -> String {\n    let mut buffer = String::new();\n    for line in input.lines() {\n        buffer.push_str(prefix);\n        buffer.push_str(line);\n        buffer.push('\\n');\n    }\n    buffer\n}",
    "ledger": "enum Change { Credit(u64), Debit(u64) }\nfn update(balance: u64, event: Change) -> Option<u64> {\n    match event {\n        Change::Credit(x) => balance.checked_add(x),\n        Change::Debit(x) => balance.checked_sub(x),\n    }\n}",
    "queue": "use std::sync::mpsc::Sender;\nfn dispatch(tx: &Sender<Vec<u8>>, payload: &[u8]) -> bool {\n    for chunk in payload.chunks(64) {\n        if tx.send(chunk.to_vec()).is_err() { return false; }\n    }\n    true\n}",
    "slope": "pub fn largest_drop(values: &[i32]) -> Option<i64> {\n    values.windows(2).map(|pair| i64::from(pair[0]) - i64::from(pair[1])).max()\n}",
}


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sources():
    got = {k:sha((ROOT/k).read_bytes()) for k in HASHES}
    require(got==HASHES,"unrecognized source or cartridge")
    return {**got,Path(__file__).name:sha(Path(__file__).read_bytes())}


def records(blob):
    require(blob[:8]==b"SOMA4BC1" and len(blob)>=16 and zlib.crc32(blob[:-4])==int.from_bytes(blob[-4:],"little"),"cartridge CRC")
    offset = 12
    out = {}
    for _ in range(struct.unpack_from("<I",blob,8)[0]):
        require(offset+16<=len(blob)-4,"truncated")
        layer,pid,pad,m,n,r = struct.unpack_from("<HBBIII",blob,offset)
        require(layer in LAYERS and pid in (0,1,2) and pad==0 and m==(256 if pid==1 else 2048)
                and n==2048 and r==4 and (layer,pid) not in out,"projection header")
        end = offset+16+16*r+r*(m+n)//2
        out[layer,pid] = blob[offset:end]
        offset = end
    require(offset==len(blob)-4 and out and len(out)==3*len({k[0] for k in out}),"length or coverage")
    return out


def streams():
    raw = (ROOT/DONOR).read_bytes()
    require(sha(raw)==HASHES[DONOR],"donor mismatch")
    table = records(raw)
    result = {}
    for name,layers in ARMS.items():
        if not layers:
            continue
        body = b"SOMA4BC1"+struct.pack("<I",3*len(layers))+b"".join(v for (layer,_),v in table.items() if layer in layers)
        result[name] = body+struct.pack("<I",zlib.crc32(body))
        require(records(result[name])=={k:v for k,v in table.items() if k[0] in layers},"serialization")
    require(result["full"]==raw and len({len(result[a]) for a in PAIR})==1,"size mismatch")
    return result


def decode(torch,blob,device):
    out = {}
    for key,raw in records(blob).items():
        cursor = 16
        def factor(n):
            nonlocal cursor
            params = torch.tensor(struct.unpack_from("<8f",raw,cursor),dtype=torch.float64).view(4,2)
            cursor += 32
            data = torch.frombuffer(bytearray(raw[cursor:cursor+2*n]),dtype=torch.uint8).view(4,-1)
            cursor += 2*n
            codes = torch.stack((data&15,data>>4),dim=2).reshape(4,n)
            return (params[:,0:1]+params[:,1:]*codes).float().to(device)
        a = factor(256 if key[1]==1 else 2048).T.contiguous()
        b = factor(2048)
        require(cursor==len(raw),"projection length")
        out[key] = (a,b)
    return out


def literals():
    names = {"GAMEDSL_SPEC","GAME_TRAIN","GAME_UNSEEN"}
    return {n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse((ROOT/SF).read_text()).body
            if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in names}


NUMBER = r"(-?\d{1,5}(?:\.\d{1,4})?)"
XY = r"\(\s*"+NUMBER+r"\s*,\s*"+NUMBER+r"\s*\)"
RULES = {"SPAWN":r"SPAWN\s+e0\s+AT\s*"+XY+r"\s+VEL\s*"+XY+r"\s+HP\s+"+NUMBER,
         "ACCEL":r"ACCEL\s+e0\s*"+XY, "TICK":r"TICK\s+"+NUMBER,
         "DMG":r"DMG\s+e0\s+"+NUMBER,"HEAL":r"HEAL\s+e0\s+"+NUMBER,"QUERY":r"QUERY\s+e0"}


def parse(text,name):
    require(type(text) is str and 0<len(text)<=2048,"length")
    match = re.fullmatch(r"soma_game\s+"+re.escape(name)+r"\s*\{([^{}]+)\}",text.strip())
    require(match,"header")
    lines = match[1].strip().removesuffix(";").split(";")
    require(2<=len(lines)<=12,"count")
    ops = []
    for i,line in enumerate(lines):
        t = line.strip()
        kind = t.split()[0] if t else ""
        m = re.fullmatch(RULES[kind],t) if kind in RULES else None
        require(m and (kind=="SPAWN")==(i==0) and (kind=="QUERY")==(i==len(lines)-1),"syntax")
        values = tuple(Fraction(v) for v in m.groups())
        if kind in ("DMG","HEAL","TICK","SPAWN"):
            require(values[-1]>=0,"negative")
        ops.append((kind,values))
    return ops


def state(ops):
    x,y,u,v,h = ops[0][1]
    a = b = 0
    for op,t in ops[1:-1]:
        if op=="ACCEL":
            a,b = t
        elif op=="DMG":
            h = max(0,h-t[0])
        elif op=="HEAL":
            h += t[0]
        elif op=="TICK":
            u,v = u+a*t[0],v+b*t[0]
            x,y = x+u*t[0],y+v*t[0]
    return tuple(map(str,(x,y,u,v,h)))


def score(text,c,cut):
    try:
        ops = parse(text,c["name"])
    except ValueError as e:
        return dict(valid=False,semantic=False,strict=False,reason=str(e))
    gold = parse(c["code"],c["name"])
    ok = state(ops)==state(gold) and not cut
    strict = ok and ops==gold
    return dict(valid=not cut,semantic=ok,strict=strict,reason="cap" if cut else "pass" if strict else "trace" if ok else "state")


def fixture():
    src = literals()
    seen = set()
    for _,_,code,name in src["GAME_TRAIN"]+src["GAME_UNSEEN"]:
        seen.add(tuple(k for k,_ in parse(code,name)[1:-1]))
    legacy = [dict(name=n,question=q,code=g,family="legacy") for _,q,g,n in src["GAME_UNSEEN"]]
    rng = random.Random(SEED)
    fresh = []
    for j in range(6):
        for pattern in ("HD","HT","DT","TAT","TDH","ADT","AHT","DHT"):
            name = f"orb_{rng.randrange(100000,999999)}"
            x,y,u,v,ax,ay = rng.sample([z for z in range(-12,13) if z],6)
            hp,d,h = rng.randint(23,98),rng.randint(30,100),rng.randint(9,32)
            commands = [dict(H=f"HEAL e0 {h}.0",D=f"DMG e0 {d}.0",A=f"ACCEL e0 ({ax}.0, {ay}.0)",
                             T=f"TICK {0.5 if j%2 else 1.0}")[k] for k in pattern]
            prompt = (f"Compile `soma_game {name}` spawning `e0` at `({x}.0, {y}.0)` with vel "
                      f"`({u}.0, {v}.0)` and HP `{hp}.0`, "+", ".join(f"`{t}`" for t in commands)+", then `QUERY e0`.")
            spawn = f"SPAWN e0 AT ({x}.0, {y}.0) VEL ({u}.0, {v}.0) HP {hp}.0"
            code = f"soma_game {name} {{\n  "+";\n  ".join([spawn,*commands,"QUERY e0"])+";\n}"
            trace = tuple(k for k,_ in parse(code,name)[1:-1])
            require(trace not in seen,"training overlap")
            fresh.append(dict(name=name,question=prompt,code=code,family=pattern))
    require(len({c["name"] for c in fresh})==48,"collision")
    rng.shuffle(fresh)
    return dict(legacy=legacy,fresh=fresh,system=src["GAMEDSL_SPEC"],drift=DRIFT)


def plan():
    arms = list(ARMS)
    random.Random(SEED).shuffle(arms)
    for i in range(4):
        for a in arms[i*5:]+arms[:i*5]:
            yield "fresh",i,a
    for a in ("stock","zero",TARGET,"full"):
        yield "legacy",0,a


def contrast(a,b):
    wins = sum(x["strict"] and not y["strict"] for x,y in zip(a,b,strict=True))
    losses = sum(y["strict"] and not x["strict"] for x,y in zip(a,b,strict=True))
    n = wins+losses
    return dict(wins=wins,losses=losses,net=wins-losses,p=sum(math.comb(n,k) for k in range(wins,n+1))/2**n)


def summarize(rec):
    fresh = {}
    legacy = {}
    for b in rec["batches"]:
        split = fresh if b["split"]=="fresh" else legacy
        split.setdefault(b["arm"],[]).extend(b["rows"])
    def totals(data):
        return {a:{k:sum(r[k] for r in rows) for k in ("strict","semantic","valid","truncated")}
                for a,rows in data.items()}
    fresh_totals = totals(fresh)
    paired = {a:contrast(fresh[TARGET],fresh[a]) for a in ARMS if a!=TARGET}
    scores = [fresh_totals[a]["strict"] for a in PAIR if a!=TARGET]
    target = fresh_totals[TARGET]["strict"]
    drift = {}
    for ref in ("stock","zero"):
        drift[ref] = {}
        for arm in ARMS:
            diff = {k:rec["nll"][arm][k]-rec["nll"][ref][k] for k in DRIFT}
            drift[ref][arm] = dict(pct=100*math.expm1(statistics.mean(diff.values())),
                                   per_text={k:100*math.expm1(v) for k,v in diff.items()})
    basic = all(paired[a]["net"]>=8 and paired[a]["p"]<.05 and abs(drift[a][TARGET]["pct"])<=.50
                for a in ("stock","zero")) and rec["streams"][TARGET]["bytes"]<90000
    better = target-statistics.median(scores)>=3
    group = {a:{k:sum(r["strict"] for r in fresh[a] if r["family"]==k)
                for k in sorted({r["family"] for r in fresh[a]})} for a in ARMS}
    return dict(fresh=fresh_totals,legacy=totals(legacy),strict_by_family=group,paired=paired,
                fresh_wall_s={a:math.fsum(b["wall_s"] for b in rec["batches"] if b["arm"]==a and b["split"]=="fresh") for a in ARMS},
                drift=drift,other_pair_median=statistics.median(scores),
                fraction_pairs_at_least_as_good=(1+sum(v>=target for v in scores))/15,
                utility_gate=basic,specificity_gate=better,
                verdict="KEEP_TWO_LAYER_SUBSET" if basic and better else "NOT_CONFIRMED")


def manifest(blobs):
    return {k:dict(bytes=len(v),sha256=sha(v),layers=list(ARMS[k])) for k,v in blobs.items()}


def verify(r):
    data = fixture()
    require(r["sources"]==sources() and r["seed"]==SEED and r["model"]==MODEL and r["revision"]==REV
            and r["fixture"]==data and sha(json.dumps(data,sort_keys=True).encode())==FROZEN
            and r["gate"]==GATE and r["streams"]==manifest(streams()) and r["cap"]==CAP
            and r["quantized"]==252,"run identity")
    require(set(r["nll"])==set(ARMS) and all(set(x)==set(DRIFT) and all(0<v<100 for v in x.values())
            for x in r["nll"].values()),"drift")
    require(set(r["ranking"])=={f"{l}_{g}" for l in LAYERS for g in (0,1)},"calibration")
    for (split,i,a),b in zip(plan(),r["batches"],strict=True):
        require((split,i,a)==(b["split"],b["index"],b["arm"]) and 0<b["wall_s"]<math.inf
                and 0<b["load_s"]<math.inf,"batch order or timing")
        for case,row in zip(data[split][i*BATCH:(i+1)*BATCH],b["rows"],strict=True):
            require(row["name"]==case["name"] and type(row["truncated"]) is bool
                    and 1<=row["tokens"]<=CAP and (not row["truncated"] or row["tokens"]==CAP)
                    and row["family"]==case["family"] and row["prompt_sha"]==sha(case["question"].encode()),
                    "row identity")
            require(all(row[k]==v for k,v in score(row["text"],case,row["truncated"]).items()),"score")
    require(r["summary"]==summarize(r),"verdict")
    print("PASS bounded rescoring",len(r["batches"])*BATCH,r["summary"]["verdict"])


def mask(torch,h,kw):
    # P7.1 uses the local mask for forwards wider than 132 only. Respect padding
    # by counting sink positions from each sequence's first non-padding token.
    if h.shape[1]<=132:
        return kw
    n = h.shape[1]
    positions = kw.get("position_ids")
    if positions is None:
        positions = torch.arange(n,device=h.device)[None,:]
    i = torch.arange(n,device=h.device)
    allow = (i[None,:]<=i[:,None]) & (((i[:,None]-i[None,:])<128) | (positions[:,None,:]<4))
    local = torch.zeros_like(allow,dtype=h.dtype).masked_fill(~allow,torch.finfo(h.dtype).min)[:,None,:,:]
    original = kw.get("attention_mask")
    if original is not None:
        require(original.ndim==4,"unexpected attention backend")
        local = (allow[:,None,:,:] & original if original.dtype==torch.bool
                 else torch.minimum(local,original))
    return dict(kw,attention_mask=local)


def run(path):
    import torch
    import transformers
    pins = sources()
    import experiment_p7_1_rustc_cartridge_export as p7
    torch.set_grad_enabled(False)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    data = fixture()
    require(sha(json.dumps(data,sort_keys=True).encode())==FROZEN,"fixture hash")
    path.parent.mkdir(exist_ok=True,parents=True)
    def now():
        torch.cuda.synchronize()
        return time.perf_counter()
    start = now()
    blobs = streams()
    rec = dict(experiment="MB107_r002",sources=pins,fixture=data,gate=GATE,model=MODEL,revision=REV,seed=SEED,
                cap=CAP,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),transformers=transformers.__version__,
                streams=manifest(blobs),nll={},batches=[],timing="Batch wall includes prompt through scoring, "
                "excludes measured reset and fold. Q4 is simulated in BF16. All fresh batches precede historical.")
    def flush():
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps(rec,allow_nan=False))
        tmp.replace(path)
    opts = dict(revision=REV,local_files_only=True)
    tok = transformers.AutoTokenizer.from_pretrained(MODEL,padding_side="left",**opts)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,
            attn_implementation="sdpa",**opts).cuda().eval()
    rec["load_s"] = now()-start
    rec["quantized"] = p7.quantize_spine_asym_4bit_inplace(model,64)
    config = model.config
    require((config.hidden_size,config.num_attention_heads,config.num_key_value_heads,
             config.num_hidden_layers)==(2048,16,2,36),"wrong host")
    for i,layer in enumerate(model.model.layers):
        if i not in (0,4,8,12,16,20,24,28,35):
            layer.register_forward_pre_hook(lambda m,args,kw:(args,mask(torch,args[0],kw)),with_kwargs=True)
    weights = {(l,i):getattr(model.model.layers[l].self_attn,n).weight for l in LAYERS
               for i,n in enumerate(("q_proj","v_proj","o_proj"))}
    base = {k:w.detach().clone() for k,w in weights.items()}
    zero = {k:p7.quantize_asym_q4_g64(w,64).to(w.dtype) for k,w in base.items()}
    rec["requant_changed_values"] = sum(int((base[k]!=zero[k]).sum()) for k in weights)
    rec["setup_s"] = now()-start
    def load(arm,group=None):
        if arm in ("stock","zero"):
            factors = {}
        else:
            factors = decode(torch,blobs[arm],model.device)
        for k,w in weights.items():
            if k not in factors or (group is not None and group[0]!=k[0]):
                w.copy_((base if arm=="stock" else zero)[k])
                continue
            a,b = factors[k]
            if group is not None:
                scale = b if k[1]==2 else a.T
                scale.chunk(2,dim=1)[1-group[1]].zero_()
            w.copy_(p7.quantize_asym_q4_g64(base[k].float()+a@b,64))
    def chat(q):
        return tok.apply_chat_template([dict(role="system",content=data["system"]),dict(role="user",content=q)],
                                       tokenize=False,add_generation_prompt=True)
    cal = []
    for _,q,gt,_ in literals()["GAME_TRAIN"][:4]:
        p = tok(chat(q),add_special_tokens=False).input_ids
        t = tok(gt+tok.eos_token,add_special_tokens=False).input_ids
        cal.append((torch.tensor([p+t],device=model.device),torch.tensor([[-100]*len(p)+t],device=model.device)))
    def loss():
        return statistics.mean(model(input_ids=x,labels=y,use_cache=False).loss.item() for x,y in cal)
    t = now()
    load("stock")
    rec["stock_cal_nll"] = loss()
    load("zero")
    ref = rec["zero_cal_nll"] = loss()
    rec["ranking"] = {}
    for layer in LAYERS:
        for g in (0,1):
            load("full",(layer,g))
            rec["ranking"][f"{layer}_{g}"] = ref-loss()
    rec["reranked"] = sorted(rec["ranking"],key=rec["ranking"].get,reverse=True)[:4]
    rec["cal_s"] = now()-t
    print("diagnostic rank",rec["reranked"],flush=True)
    t = now()
    for arm in ARMS:
        load(arm)
        metrics = {}
        for k,text in DRIFT.items():
            ids = tok(text,return_tensors="pt").input_ids.to(model.device)
            metrics[k] = model(input_ids=ids,labels=ids,use_cache=False).loss.item()
        rec["nll"][arm] = metrics
    rec["drift_s"] = now()-t
    flush()
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos,list) else [eos])
    for split,i,a in plan():
        t = now()
        load(a)
        begin = now()
        cases = data[split][BATCH*i:BATCH*(i+1)]
        enc = tok([chat(c["question"]) for c in cases],padding=True,add_special_tokens=False,
                  return_tensors="pt").to(model.device)
        result = model.generate(**enc,max_new_tokens=CAP,do_sample=False,pad_token_id=tok.pad_token_id)
        rows = []
        for case,ids in zip(cases,result[:,enc.input_ids.shape[1]:].tolist(),strict=True):
            stop = next((j+1 for j,v in enumerate(ids) if v in stops),None)
            text = tok.decode(ids[:stop],skip_special_tokens=True)
            rows.append(dict(name=case["name"],family=case["family"],prompt_sha=sha(case["question"].encode()),
                             text=text,tokens=len(ids[:stop]),truncated=stop is None,**score(text,case,stop is None)))
        rec["batches"].append(dict(split=split,index=i,arm=a,load_s=begin-t,wall_s=now()-begin,rows=rows))
        print(split,i,a,sum(r["strict"] for r in rows),round(now()-start,2),flush=True)
        flush()
    rec["summary"] = summarize(rec)
    rec.update(elapsed_s=now()-start,peak_bytes=torch.cuda.max_memory_allocated())
    flush()
    verify(rec)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=[SEED],default=SEED)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--verify",type=Path)
    parser.add_argument("--export",type=Path,help="Write the exact reported layer subset locally, exclusive create.")
    args = parser.parse_args()
    if args.verify:
        verify(json.loads(args.verify.read_text()))
    elif args.export:
        with args.export.open("xb") as f:
            f.write(streams()[TARGET])
    elif args.out:
        run(args.out)
    else:
        parser.error("select --verify, --export or --out")
