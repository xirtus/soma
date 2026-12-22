"""MB113_r002, prospective 3B reversible-overlays falsification. Local --verify requires no torch."""
import argparse
import itertools
import json
import math
from pathlib import Path
import time

import experiment_mb107_r002_pairs as base
import mb113_r002_cases as panel
from mb113_r002_cases import ROOT,DOMAINS,SEED,CAP,require,digest,sha

CARTS = {
    "metal":("apple-metal-msl","5e3934e4340ce38b930c0e123998cddbb20ba6d966b646d11cc4204db41175b6"),
    "cuda":("nvidia-cuda-kernel","fe83f3e1cc38f969dc15d5a184985750db023d725ebdfecc54f955fa0d3f8345"),
    "swift":("swiftui-macos-app","639adcb92e5a74f8a9ed716d5ca4ce0b8ec7b435824e89c57c4af82a2bde2b61"),
    "gql":("graphql-schema-query","bfb3553dbeb5f49128f938230918972a522429ae0a0f530fb406534099a356d7"),
    "sql":("sql-cte-window","2b32be8a837b38782cc47b174365f0d301ab76d21ed08255e346246b6a250511"),
}
ARMS = ("stock","metal5","mixed")
AUDIT = "e533a7465e741cf9a3f7bcc1bc18e67f9419a0dcde51c533a0fece4adf4f9b8c"
GATE = ("Oracle coverage only. On 60 new tasks after one optional whole-response fence removal, "
        "mixed needs >=6 net gains, one-sided paired and block sign-flip p<.05 against BOTH controls, "
        "no fewer raw hits, <=1.10x measured service wall vs each, exact byte restoration and identical anchor logits.")


def sources():
    files = (Path(__file__),Path(panel.__file__),Path(base.__file__),ROOT/base.P7,ROOT/"eval_gate.py")
    out = {p.name:sha(p.read_bytes()) for p in files}
    require(out[Path(base.__file__).name]=="397a14321e5b6c93d985f00572ee282c8286f512c8bf1203e670dfca7cd90001"
            and all(out[p]==base.HASHES[p] for p in (base.P7,"eval_gate.py")),"sealed helper mismatch")
    return out


def assets():
    blobs = {}
    for name,(stem,h) in CARTS.items():
        blob = (ROOT/(stem+"-14b-r4.soma_cart")).read_bytes()
        require(sha(blob)==h and len(base.records(blob))==18,"unrecognized data "+name)
        blobs[name] = blob
    return blobs


def plan():
    cases = panel.fixture()
    require(digest(cases)==panel.FROZEN,"fixture drift")
    for i,d in enumerate(DOMAINS):
        batch = [c for c in cases if c["domain"]==d]
        for arm in ARMS[i%3:]+ARMS[:i%3]:
            yield d,arm,batch


def design(d,arm,j):
    selected = DOMAINS[j] if arm=="mixed" else ("stock" if arm=="stock" else "metal")
    return dict(overlay=selected,seed=SEED+10*DOMAINS.index(d)+j,sample=arm!="mixed" and j>0)


def compare(mixed,control,cases):
    delta = [a-b for a,b in zip(mixed,control,strict=True)]
    wins,losses = delta.count(1),delta.count(-1)
    n = wins+losses
    blocks = [sum(v for v,c in zip(delta,cases,strict=True) if (c["domain"],c["form"])==(d,f))
              for d in DOMAINS for f in range(3)]
    nz = [x for x in blocks if x]
    p = sum(sum(a*b for a,b in zip(nz,s))>=sum(delta) for s in itertools.product((-1,1),repeat=len(nz)))/2**len(nz)
    return dict(net=sum(delta),wins=wins,losses=losses,block_delta=blocks,block_p=p,
                paired_p=sum(math.comb(n,j) for j in range(wins,n+1))/2**n)


def summary(rec):
    cases = panel.fixture()
    totals,coverage = {},{}
    for arm in ARMS:
        blocks = [g for g in rec["groups"] if g["arm"]==arm]
        batches = [b for g in blocks for b in g["batches"]]
        trials = [[b["rows"][i] for b in g["batches"]] for g in blocks for i in range(12)]
        coverage[arm] = {k:[any(v[k] for v in row) for row in trials] for k in ("raw","normalized")}
        by_domain = {g["domain"]:{k:sum(coverage[arm][k][12*i:12*i+12]) for k in coverage[arm]}
                     for i,g in enumerate(blocks)}
        totals[arm] = dict(**{k:sum(vals) for k,vals in coverage[arm].items()},by_domain=by_domain,
            single_normalized=[sum(row[j]["normalized"] for row in trials) for j in range(5)],
            new_at_attempt=[sum(row[j]["normalized"] and not any(r["normalized"] for r in row[:j])
                                for row in trials) for j in range(5)],
            tokens=sum(v["tokens"] for row in trials for v in row),
            truncated=sum(v["cut"] for row in trials for v in row),fenced=sum(v["fenced"] for row in trials for v in row),
            service_s=math.fsum(g["wall_s"] for g in blocks)+math.fsum(
                rec["decode_s"][name] for name in DOMAINS if arm=="mixed" or (arm=="metal5" and name=="metal")),
            fold_s=math.fsum(b["fold_s"] for b in batches),restore_s=math.fsum(g["restore_s"] for g in blocks),
            verification_s=math.fsum(b["score_s"] for b in batches),generate_s=math.fsum(b["generate_s"] for b in batches))
    contrasts = {a:compare(coverage["mixed"]["normalized"],coverage[a]["normalized"],cases) for a in ARMS[:2]}
    useful = all(x["net"]>=6 and x["paired_p"]<.05 and x["block_p"]<.05 and totals["mixed"]["raw"]>=totals[a]["raw"]
                 for a,x in contrasts.items())
    speed = all(totals["mixed"]["service_s"]<=1.10*totals[a]["service_s"] for a in ARMS[:2])
    exact = rec["anchor_before"]==rec["anchor_after"] and all(g["restored"] for g in rec["groups"])
    return dict(arms=totals,normalized_contrasts=contrasts,coverage_gate=useful,cost_gate=speed,restore_gate=exact,
                raw_original_scale_lift=totals["mixed"]["raw"]-totals["stock"]["raw"]>=30,
                verdict="KEEP_ORACLE_COVERAGE" if useful and speed and exact else "NOT_CONFIRMED")


def verify(rec,local=True):
    require(rec["revision"]==base.REV and rec["model"]==base.MODEL and rec["seed"]==SEED and rec["cap"]==CAP
            and rec["sources"]==sources() and rec["gate"]==GATE and rec["simulated_q4_matrices"]==252
            and rec["fixture"]==panel.FROZEN and rec["overlays"]=={k:sha(v) for k,v in assets().items()}
            and all(0<rec["decode_s"][k]<math.inf for k in DOMAINS),"identity")
    if local:
        require(digest(panel.audit(panel.fixture()))==AUDIT,"historical data drift")
    for (d,a,cases),g in zip(plan(),rec["groups"],strict=True):
        require(g["domain"]==d and g["arm"]==a and 0<g["wall_s"]<math.inf and len(g["batches"])==5,"group")
        total = g["restore_s"]
        require(total>=0 and (a=="stock" or total>0),"restore")
        for j,b in enumerate(g["batches"]):
            for k,v in design(d,a,j).items():
                require(b[k]==v,"strategy")
            require(b["generate_s"]>0 and b["score_s"]>0 and b["fold_s"]>=0
                    and (b["fold_s"]>0)==(a=="mixed" or (a=="metal5" and j==0)),"attempt")
            total += b["generate_s"]+b["score_s"]+b["fold_s"]
            for c,r in zip(cases,b["rows"],strict=True):
                require(r["id"]==c["id"] and r["prompt"]==digest([c["system"],c["question"]])
                        and 1<=r["tokens"]<=CAP and type(r["cut"]) is bool and (not r["cut"] or r["tokens"]==CAP)
                        and all(r[k]==v for k,v in panel.score(c,r["text"],r["cut"]).items()),"score mismatch")
        require(total<=g["wall_s"]+.001,"clock")
    require(sum(g["wall_s"] for g in rec["groups"])<=rec["elapsed_s"]<math.inf,"job timing")
    require(rec["summary"]==summary(rec),"gate")
    print("PASS 900 candidates, full protocol and bounded scores",rec["summary"]["verdict"])


def install(torch,weights,baseline,cart):
    for key,p in weights.items():
        p.copy_(baseline[key])
        if cart is not None:
            a,b = cart[key]
            p.add_((a@b).to(p.dtype))


def same(torch,weights,baseline):
    return all(torch.equal(p.view(torch.uint8),baseline[k].view(torch.uint8)) for k,p in weights.items())


def run(path):
    import torch
    import transformers
    pins = sources()
    import experiment_p7_1_rustc_cartridge_export as p7
    torch.set_grad_enabled(False)
    torch.manual_seed(SEED)
    def stamp():
        torch.cuda.synchronize()
        return time.perf_counter()
    start = stamp()
    blobs = assets()
    jobs = list(plan())
    path.parent.mkdir(exist_ok=True,parents=True)
    rec = dict(experiment="MB113_r002",seed=SEED,cap=CAP,model=base.MODEL,revision=base.REV,sources=pins,
               torch=str(torch.__version__),transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),
               fixture=panel.FROZEN,gate=GATE,overlays={k:sha(v) for k,v in blobs.items()},
               cartridge_bytes={k:len(v) for k,v in blobs.items()},groups=[],decode_s={},
               timing="Shared host setup and restore audit excluded from service cost. Each strategy charged "
                      "once per used donor decode plus rendering, all five generations, scoring and weight copies.")
    def save():
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps(rec,allow_nan=False))
        tmp.replace(path)
    opts = dict(local_files_only=True,revision=base.REV)
    tok = transformers.AutoTokenizer.from_pretrained(base.MODEL,padding_side="left",**opts)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = transformers.AutoModelForCausalLM.from_pretrained(base.MODEL,dtype=torch.bfloat16,
             attn_implementation="sdpa",**opts).cuda().eval()
    rec["simulated_q4_matrices"] = p7.quantize_spine_asym_4bit_inplace(model,64)
    weights = {(l,i):getattr(model.model.layers[l].self_attn,n).weight for l in base.LAYERS
               for i,n in enumerate(("q_proj","v_proj","o_proj"))}
    baseline = {k:p.clone() for k,p in weights.items()}
    rec["backup_bytes"] = sum(t.nbytes for t in baseline.values())
    for i,layer in enumerate(model.model.layers):
        if i not in (0,4,8,12,16,20,24,28,35):
            layer.register_forward_pre_hook(lambda m,args,kw:(args,base.mask(torch,args[0],kw)),with_kwargs=True)
    rec["host_setup_s"] = stamp()-start
    overlays = {}
    for name,blob in blobs.items():
        t = stamp()
        overlays[name] = base.decode(torch,blob,model.device)
        rec["decode_s"][name] = stamp()-t
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos,list) else [eos])
    def anchor():
        ids = tok("A lantern on the roof of a station can be seen for",return_tensors="pt").input_ids.to(model.device)
        out = model(input_ids=ids,use_cache=False,logits_to_keep=1).logits.float()
        return sha(out.cpu().numpy().tobytes())
    rec["anchor_before"] = anchor()
    def generate(cases,plan,cap):
        torch.manual_seed(plan["seed"])
        prompts = [tok.apply_chat_template([dict(role="system",content=c["system"]),dict(role="user",content=c["question"])],
                    tokenize=False,add_generation_prompt=True) for c in cases]
        enc = tok(prompts,return_tensors="pt",padding=True,add_special_tokens=False).to(model.device)
        extra = dict(top_p=.92,temperature=.7) if plan["sample"] else {}
        ids = model.generate(**enc,max_new_tokens=cap,do_sample=plan["sample"],use_cache=True,
                  pad_token_id=tok.pad_token_id,**extra)
        return ids[:,enc.input_ids.shape[1]:].tolist(),enc.attention_mask.sum(1).tolist()
    for option in (False,True):
        generate([dict(system="Return one number.",question="What is one plus one?")]*12,
                 dict(seed=SEED,sample=option),4)
    for d,arm,cases in jobs:
        require(same(torch,weights,baseline),"dirty baseline")
        start_group = stamp()
        group = dict(arm=arm,domain=d,batches=[])
        try:
            for j in range(5):
                mode = design(d,arm,j)
                fold = 0.
                if arm=="mixed" or (arm=="metal5" and j==0):
                    t = stamp()
                    install(torch,weights,baseline,overlays[mode["overlay"]])
                    fold = stamp()-t
                begin = stamp()
                results,lengths = generate(cases,mode,CAP)
                end = stamp()
                rows = []
                for c,ids,n in zip(cases,results,lengths,strict=True):
                    stop = next((i+1 for i,v in enumerate(ids) if v in stops),None)
                    text = tok.decode(ids[:stop],skip_special_tokens=True)
                    rows.append(dict(id=c["id"],prompt=digest([c["system"],c["question"]]),text=text,
                                tokens=len(ids[:stop]),cut=stop is None,prompt_tokens=n,**panel.score(c,text,stop is None)))
                group["batches"].append(dict(**mode,fold_s=fold,generate_s=end-begin,score_s=stamp()-end,rows=rows))
        finally:
            t = stamp()
            if arm!="stock":
                install(torch,weights,baseline,None)
            end = stamp()
            group.update(restore_s=end-t if arm!="stock" else 0.,wall_s=end-start_group,
                         restored=same(torch,weights,baseline))
        rec["groups"].append(group)
        save()
        print(d,arm,round(group["wall_s"],2),group["restored"],flush=True)
    rec["anchor_after"] = anchor()
    rec.update(elapsed_s=stamp()-start,peak_cuda_bytes=torch.cuda.max_memory_allocated(),summary=summary(rec))
    save()
    verify(rec,local=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=[SEED],default=SEED)
    p.add_argument("--out",type=Path)
    p.add_argument("--verify",type=Path)
    args = p.parse_args()
    if args.verify:
        verify(json.loads(args.verify.read_text()))
    elif args.out:
        run(args.out)
    else:
        p.error("choose --verify or --out")
