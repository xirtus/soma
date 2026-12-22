"""MB019/020/022 r003. Fixed r002 tasks, replay implementation, arms and gates.
Only the program interface, bounded verifier, and batch scheduling change.
Six queries per homogeneous length bucket, identical peers in each live arm.
Timings are batch throughput with scoring, not single-request latency.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
import transformers
from transformers import DynamicCache
import experiment_mb019_r002_isolated_depth as old
import experiment_mb179_r003_bounded as practical

BATCH = 6
BENCH = practical.base
CAP = practical.CAP
ARMS = old.ARMS
BAND = old.BAND
OLD_HASH = "73be96d78c388a50466735425121608fb9e99cb23932142da31c25642a9cf8b7"
CALC_HASH = "e227c0dfb22dcf2a834d44d3c67ddeef81a58ce2de7f245c11ecf2874c3fe4c3"


def digest(module):
    return hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()


def dependencies():
    practical.frozen()
    if digest(old)!=OLD_HASH or digest(practical)!=CALC_HASH:
        raise ValueError("unfrozen replay or calculator")
    return {Path(m.__file__).name:digest(m) for m in (old,practical,practical.pilot,BENCH)}


def plan(seed):
    if seed!=1902:
        raise ValueError("fixed pilot and confirmation seed 1902")
    jobs = list(old.schedule(seed))
    result = []
    for stage in ("pilot","validation"):
        cases = [case for split,case,arm in jobs if split==stage and arm=="stock"]
        # Same public length buckets for every arm. No outcomes or family labels
        # enter the route. Each routed decision is computed again inside timing.
        blocks = []
        for longer in (False,True):
            group = [c for c in cases if (len(c["question"])>=95)==longer]
            if len(group)%BATCH:
                raise ValueError("incomplete matched block")
            blocks.extend(group[j:j+BATCH] for j in range(0,len(group),BATCH))
        for j,block in enumerate(blocks):
            k = j%len(ARMS)
            for arm in ARMS[k:]+ARMS[:k]:
                result.append((stage,block,arm))
    return result


def bank_proof(dual,physical_length,batch):
    proof = dual.proof(physical_length)
    for i in range(*dual.band):
        for cache in (dual.first,dual.second):
            for attr in ("keys","values"):
                x = getattr(cache.layers[i],attr)
                if x.shape[0]!=batch or x.shape[-2]!=physical_length:
                    raise RuntimeError("history shape mismatch")
    proof["batch"] = batch
    return proof


@torch.no_grad()
def check_cache(model,tokens,mask,band,bridge):
    """Compare a left-padded cached batch to six independent, unpadded uncached forwards."""
    width = tokens.shape[1]
    split = width-3
    positions = (mask.cumsum(1)-1).clamp_min(0)
    cache = DynamicCache(config=model.config)
    outputs = []
    with old.Replay(model,band,bridge) as dual:
        for n in range(split,width+1):
            start = 0 if n==split else n-1
            logits = model(input_ids=tokens[:,start:n],attention_mask=mask[:,:n],
                           position_ids=positions[:,start:n],cache=cache,use_cache=True,
                           logits_to_keep=1).logits
            outputs.append(logits[:,-1].float())
        proof = bank_proof(dual,width,tokens.shape[0])
        # Distinct tensors should also hold different content in the two passes.
        if torch.equal(cache.layers[band[0]].keys,dual.second.layers[band[0]].keys):
            raise RuntimeError("replayed history identical to first history")
    errors,agreements = [],[]
    for j in range(len(tokens)):
        padding = width-int(mask[j].sum())
        for k,cached in enumerate(outputs):
            seq = tokens[j:j+1,padding:split+k]
            with old.Replay(model,band,bridge):
                ref = model(input_ids=seq,use_cache=False,logits_to_keep=1).logits[0,-1].float()
            errors.append(float((cached[j]-ref).abs().max()))
            agreements.append(bool(cached[j].argmax()==ref.argmax()))
    if not all(math.isfinite(n) for n in errors):
        raise RuntimeError("nonfinite logits")
    proof.update(max_logit_error=max(errors),top1_agreement=sum(agreements),comparisons=len(errors),
                 unpadded_lengths=mask.sum(1).tolist())
    return proof


def generate(model,inputs,bridge,band,cap,**kwargs):
    def decode():
        return model.generate(**inputs,do_sample=False,max_new_tokens=cap,use_cache=True,**kwargs)
    if bridge is None:
        return decode(),None
    with old.Replay(model,band,bridge) as dual:
        generated = decode()
    return generated,bank_proof(dual,generated.shape[1]-1,generated.shape[0])


@torch.no_grad()
def smoke(seed):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    cfg = transformers.Qwen2Config(vocab_size=113,hidden_size=32,intermediate_size=64,num_hidden_layers=5,
             num_attention_heads=4,num_key_value_heads=2,head_dim=8,pad_token_id=0,bos_token_id=1,eos_token_id=2)
    cfg._attn_implementation = "eager"
    model = transformers.Qwen2ForCausalLM(cfg).eval()
    tokens = torch.randint(3,110,(BATCH,15))
    mask = (torch.arange(15)[None,:]>=torch.arange(BATCH)[:,None]).long()
    tokens = tokens*mask
    h = model.model(input_ids=tokens[:1],output_hidden_states=True,use_cache=False).hidden_states
    for affine in (False,True):
        bridge = old.fit(h[1][0],h[4][0],affine)(torch.float32)
        proof = check_cache(model,tokens,mask,(1,4),bridge)
        assert proof["top1_agreement"]==24 and proof["max_logit_error"]<1e-5,proof
        batch,cache = generate(model,dict(input_ids=tokens,attention_mask=mask),bridge,(1,4),4,min_new_tokens=4)
        assert cache["history_each"]==18 and cache["batch"]==6
        for j in range(BATCH):
            single = tokens[j:j+1,j:]
            direct,_ = generate(model,dict(input_ids=single,attention_mask=torch.ones_like(single)),bridge,(1,4),4,min_new_tokens=4)
            assert torch.equal(direct[0,-4:],batch[j,-4:])
        print("PASS cached batch vs uncached singleton logits and singleton generation",proof)
    jobs = plan(seed)
    assert len(jobs)==60
    for i in range(0,len(jobs),5):
        chunk = jobs[i:i+5]
        assert len({a for _,_,a in chunk})==5 and all(cases==chunk[0][1] for _,cases,_ in chunk)
        assert len({old.route(c["question"]) for c in chunk[0][1]})==1
    for j in range(5):
        assert sorted(a for _,_,a in jobs[10+j::5])==sorted(list(ARMS)*2)
    assert practical.score("sum(i*i for i in range(4))","program")["parsed"]==14
    assert practical.score("open(0)","program")["parsed"] is None
    print("PASS 12 pilot, 60 validation, matched batch peers and rotation")


def verify(record):
    if record["dependencies"]!=dependencies() or record["script_sha256"]!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError("inconsistent source hashes")
    rows,stats = record["rows"],record["batches"]
    jobs = plan(record["seed"])
    stop = 10 if record["verdict"]=="INVALID_PILOT" else len(jobs)
    if len(stats)!=stop or len(rows)!=stop*BATCH:
        raise ValueError("missing batches")
    proof = record["proof"]
    if proof["top1_agreement"]<18 or proof["comparisons"]!=24 or not math.isfinite(proof["max_logit_error"]):
        raise ValueError("cache equivalence check")
    for i,(stage,cases,arm) in enumerate(jobs[:stop]):
        stat = stats[i]
        if stat["arm"]!=arm or not 0<stat["wall_s"]<math.inf:
            raise ValueError("batch timing")
        if stat["chosen"]!="stock":
            check = stat["cache"]
            if (check["history_each"]!=stat["input_width"]+stat["generated_width"]-1
                or check["steps"]!=stat["generated_width"] or check["independent_kv_layers"]!=10
                or check["batch"]!=BATCH):
                raise ValueError("cache proof")
        for c,row in zip(cases,rows[i*BATCH:(i+1)*BATCH],strict=True):
            chosen = old.route(c["question"]) if arm=="route" else arm
            parsed = practical.score(row["text"],"program")
            ok = parsed["parsed"]==c["expected"] and not row["truncated"]
            expected = dict(**c,stage=stage,arm=arm,chosen=chosen,batch=i,passed=ok,**parsed)
            if (chosen!=stat["chosen"] or any(row[k]!=v for k,v in expected.items())
                or row["seconds"]!=stat["wall_s"]/BATCH or not 0<row["tokens"]<=CAP):
                raise ValueError(f"invalid row {c['id']} {arm}")
    pilot = old.summary(rows[:60])
    if pilot!=record["pilot_summary"] or old.pilot_gate(pilot)!=(stop==len(jobs)):
        raise ValueError("pilot mismatch")
    if stop==len(jobs):
        summary = old.summary(rows[60:])
        gates = old.validation_gate(summary,record["heldout_geometry"])
        if summary!=record["validation_summary"] or any(record[k]!=v for k,v in gates.items()):
            raise ValueError("validation mismatch")
    print("PASS paired order, bounded rescoring, gates and cache dimensions",len(rows),"rows")


@torch.no_grad()
def run(seed,path):
    jobs = plan(seed)
    torch.manual_seed(seed)
    tok = transformers.AutoTokenizer.from_pretrained(BENCH.MODEL,padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = transformers.AutoModelForCausalLM.from_pretrained(BENCH.MODEL,dtype=torch.bfloat16).cuda().eval()
    rows,stats = [],[]
    record = dict(experiment="MB019_020_022_r003",seed=seed,model=BENCH.MODEL,dependencies=dependencies(),
        gpu=torch.cuda.get_device_name(),revision=getattr(model.config,"_commit_hash",None) or tok.init_kwargs.get("_commit_hash"),
        torch=torch.__version__,transformers=transformers.__version__,band=BAND,rank=8,blend=old.BLEND,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        simulated_q4="P7.1 group64, BF16 storage and execution. Orth and affine fit Q4, transfer fit BF16.",
        interface="MB179 r002 program messages and r003 bounded interpreter",cap=CAP,batch_size=BATCH,
        route="affine for raw question length >=95, otherwise stock. Same 6 peers per batch for all arms.",
        timing="Live batch wall seconds include routing, rendering, tokenization, generation and verification. Row seconds are amortized batch/6, not single-item latency. Common offline scheduling excluded.",
        pilot_families=sorted(old.PILOT),pilot="stock >=8 valid and >=1 hit, 0 routed output mismatches. Stop on failure.",
        validation="Frozen r002 gates. Require >=48/60 stock valid and no routed output mismatch. Primary affine >=48 valid, >=6 net wins vs stock and paired one-sided p<0.05.",
        verdict="INCOMPLETE",rows=rows,batches=stats)
    print(record,flush=True)
    bf16 = old.fit(*old.collect(model,tok,old.CAL),True)
    record["quantized_matrices"] = old.quantize_spine_asym_4bit_inplace(model,64)
    x,y = old.collect(model,tok,old.CAL)
    fits = {"affine":old.fit(x,y,True),"orth":old.fit(x,y,False),"transfer":bf16}
    a,b = old.collect(model,tok,old.HOLD)
    metrics,bridges = {},{}
    for label,factory in fits.items():
        mapped = factory(torch.float32,blend=1.)(b.float())
        metrics[label] = dict(l2=(mapped-a.float()).norm(dim=-1).mean().item(),
                              cos=torch.nn.functional.cosine_similarity(mapped,a.float(),dim=-1).mean().item())
        bridges[label] = factory(model.dtype)
    record["heldout_geometry"] = metrics
    prompts = ["Explain "+("very "*i)+"briefly how a sorted array can be searched for a number." for i in range(BATCH)]
    inputs = tok(prompts,padding=True,return_tensors="pt").to("cuda")
    proof = check_cache(model,inputs.input_ids,inputs.attention_mask,BAND,bridges["affine"])
    record["proof"] = proof
    BENCH.save(path,record)
    print("A100 proof",proof,metrics,flush=True)
    if proof["top1_agreement"]<18:
        record["verdict"]="INVALID_CACHE_CHECK"
        BENCH.save(path,record)
        return
    eos = model.generation_config.eos_token_id
    stops = eos if isinstance(eos,(tuple,list)) else [eos]
    for bridge in (None,*bridges.values()):
        generate(model,inputs,bridge,BAND,6,pad_token_id=tok.pad_token_id)
    for i,(stage,cases,arm) in enumerate(jobs):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        choices = {old.route(c["question"]) if arm=="route" else arm for c in cases}
        if len(choices)!=1:
            raise RuntimeError("mixed routes")
        chosen = choices.pop()
        prompts = [tok.apply_chat_template(practical.messages(c["question"],"program"),tokenize=False,
                                           add_generation_prompt=True) for c in cases]
        inputs = tok(prompts,padding=True,return_tensors="pt",add_special_tokens=False).to("cuda")
        width = inputs.input_ids.shape[1]
        generated,check = generate(model,inputs,bridges.get(chosen),BAND,CAP,pad_token_id=tok.pad_token_id)
        torch.cuda.synchronize()
        pending = []
        for case,ids,length in zip(cases,generated[:,width:].tolist(),inputs.attention_mask.sum(1).tolist(),strict=True):
            stop = next((j+1 for j,t in enumerate(ids) if t in stops),None)
            output = ids[:stop]
            text = tok.decode(output,skip_special_tokens=True)
            parsed = practical.score(text,"program")
            truncated = stop is None and len(output)==CAP
            pending.append(dict(**case,arm=arm,stage=stage,chosen=chosen,batch=i,text=text,tokens=len(output),
                                prompt_tokens=length,truncated=truncated,passed=parsed["parsed"]==case["expected"] and not truncated,**parsed))
        wall = time.perf_counter()-begin
        stats.append(dict(arm=arm,stage=stage,chosen=chosen,wall_s=wall,input_width=width,
                          generated_width=generated.shape[1]-width,cache=check))
        rows.extend(dict(r,seconds=wall/BATCH) for r in pending)
        print(i,stage,arm,chosen,sum(r["passed"] for r in pending),round(wall,3),flush=True)
        if len(rows)==60:
            record["pilot_summary"] = old.summary(rows)
            print("pilot",record["pilot_summary"],flush=True)
            if not old.pilot_gate(record["pilot_summary"]):
                record["verdict"]="INVALID_PILOT"
                verify(record)
                BENCH.save(path,record)
                return
        BENCH.save(path,record)
    record["validation_summary"] = old.summary(rows[60:])
    record.update(old.validation_gate(record["validation_summary"],metrics))
    verify(record)
    BENCH.save(path,record)
    print(record["verdict"],record["validation_summary"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=1902)
    parser.add_argument("--out",type=Path,default=Path("/tmp/mb019_r003.json"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke","--self-test",action="store_true")
    mode.add_argument("--verify",type=Path)
    args = parser.parse_args()
    dependencies()
    if args.smoke:
        smoke(args.seed)
    elif args.verify:
        verify(json.loads(args.verify.read_text()))
    else:
        run(args.seed,args.out)
