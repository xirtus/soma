"""Prompt-only source lookup with variable-length left-padded request batches.
No execution of generated code. Offline verifier owns quality and speed verdicts.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import mb172_r004_cases as bank

os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
MODEL="Qwen/Qwen2.5-Coder-3B-Instruct"
REV="488639f1ff808d1d3d0ba301aef8c11461451ec5"
CAP=160
WINDOW=8
POLICY=dict(
    draft="Current row's original unpadded prompt only. Longest 4..12 token suffix, newest tie. "
          "Never use targets, other requests or their completions. Shared width min across living rows. "
          "Joint certified prefix plus one model token, immediate per-lane EOS, crop speculative tail.",
    gate="Require exact IDs all 164 paired sequences, >=50% whole-text edits exact after stripping outer whitespace "
         "on 96 distinct batch-four edits, no cap on >=90% of batch-four novel requests. "
         "Mixed batches require aggregate and p50 end-to-end speedups >=1.10, p95 lookup latency <=1.05x AR, "
         "aggregate novel-only latency <=1.05x AR at each batch size and mixed aggregate stock-plus-load "
         "wall greater than lookup-plus-load wall. No claim on any mismatch.",
    scope="24 mixed batches, 6 all-edit and 6 all-new batches, plus 20 repeated singleton controls. "
          "12 edit templates with 8 settings and 8 new tasks with 6 settings. "
          "Nearest-rank p95, descriptive only. No general numerical equivalence claim. "
          "New code is not compiled or semantically scored. Text edit score is exact preservation, not correctness.",
    timing="Synchronized wall. End-to-end includes prompt rendering, tokenization, lookup setup, prefill, "
           "decoding, CPU acceptance/trace construction, rollback, early termination and text conversion. "
           "Excludes output persistence, diagnostics and offline verification. Cold projections add measured "
           "model/tokenizer initialization and Q4 once to each arm separately. Warmup shown separately.")


def sha(b):return hashlib.sha256(b).hexdigest()


def digest(obj):
    return sha(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode())


def contract():
    sources={f:sha(Path(__file__).with_name(f).read_bytes()) for f in (
        Path(__file__).name,"mb172_r004_cases.py","experiment_p7_1_rustc_cartridge_export.py","eval_gate.py")}
    return dict(experiment="MB172_r004",seed=bank.SEED,model=MODEL,revision=REV,cap=CAP,window=WINDOW,
                policy=POLICY,sources=sources,fixture=digest([bank.SYSTEM,list(bank.schedule())]))


def messages(user):
    return [dict(role="system",content=bank.SYSTEM),dict(role="user",content=user)]


def stamp():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def index(prompt):
    d={}
    for j in range(4,len(prompt)):
        d.setdefault(tuple(prompt[j-4:j]),[]).append(j)
    return d


def draft(prompt,table,output,limit,blocked):
    # Work from the emitted suffix only. A short assistant prefix cannot seed copying.
    if len(output)<4 or limit<=0:
        return []
    best=[]
    length=0
    for end in reversed(table.get(tuple(output[-4:]),())):
        n=4
        while n<min(12,end,len(output)) and prompt[end-1-n]==output[-1-n]:
            n+=1
        if n<=length:
            continue
        part=prompt[end:end+limit]
        if part and part[0] not in blocked:
            best=part[:next((i for i,t in enumerate(part) if t in blocked),len(part))]
            length=n
    return best


def decode(model,x,mask,mode,stops,blocked,cap):
    import torch
    b,n=x.shape
    begin=stamp()
    history=[seq[n-int(valid):] for seq,valid in zip(x.tolist(),mask.sum(1).tolist(),strict=True)]
    tables=[index(h) for h in history] if mode=="lookup" else None
    mask=torch.nn.functional.pad(mask,(0,cap),value=1)
    positions=(mask.cumsum(-1)-1).clamp_min(0)
    prep=stamp()
    def call(seq,offset,cache):
        width=seq.shape[1]
        r=model(input_ids=seq,attention_mask=mask[:,:offset+width],position_ids=positions[:,offset:offset+width],
                use_cache=True,logits_to_keep=1 if cache is None else width,**({} if cache is None else {"cache":cache}))
        return r.logits.argmax(-1).tolist(),r.cache
    first,cache=call(x,0,None)
    output=[list(y) for y in first]
    after_prefill=stamp()
    count=1
    traces=[]
    while count<cap:
        active=[i for i in range(b) if output[i][-1] not in stops]
        if not active:break
        proposals=[[] for _ in range(b)]
        if mode=="lookup":
            for i in active:
                proposals[i]=draft(history[i],tables[i],output[i],min(WINDOW-1,cap-count-1),blocked)
        width=1+min(len(proposals[i]) for i in active)
        guesses=[parts[:width-1] if i in active else [0]*(width-1) for i,parts in enumerate(proposals)]
        seq=x.new_tensor([[row[-1]]+g for row,g in zip(output,guesses,strict=True)])
        pred,cache=call(seq,n+count-1,cache)
        k=1
        while k<width and all(guesses[i][k-1]==pred[i][k-1] for i in active):
            k+=1
        for i in active:
            output[i].extend(pred[i][:k])
        # No draft contains an EOS, so the only possible new stop is the last certified token.
        if k<width:
            cache.crop(k-width)
        if cache.get_seq_length()!=n+count+k-1:
            raise ValueError("cache occupancy")
        traces.append([count,width,k,guesses,pred])
        count+=k
    lengths=[[int(layer.keys.shape[-2]),int(layer.values.shape[-2])] for layer in cache.layers]
    if any(a!=n+count-1 or d!=a for a,d in lengths):
        raise ValueError("KV rollback")
    end=stamp()
    return dict(ids=output,initial=first,traces=traces,kv_lengths=lengths,setup_s=prep-begin,
                prefill_s=after_prefill-prep,decode_s=end-after_prefill)


def measure(model,tok,requests,mode,stops,blocked):
    import torch
    torch.cuda.reset_peak_memory_stats()
    start=stamp()
    prompts=[tok.apply_chat_template(messages(user),tokenize=False,add_generation_prompt=True) for user in requests]
    inp=tok(prompts,add_special_tokens=False,return_tensors="pt",padding=True).to(model.device)
    encoded=stamp()
    out=decode(model,inp.input_ids,inp.attention_mask,mode,stops,blocked,CAP)
    decoded=stamp()
    texts=tok.batch_decode(out["ids"],skip_special_tokens=True,clean_up_tokenization_spaces=False)
    wall=stamp()-start
    out.update(wall_s=wall,tokenize_s=encoded-start,inference_s=decoded-encoded,texts=texts,
               peak_allocated_bytes=torch.cuda.max_memory_allocated())
    return inp.input_ids.tolist(),inp.attention_mask.tolist(),out


def save(path,record):
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(record,allow_nan=False,separators=(",",":")))
    tmp.replace(path)


def run(seed,path):
    import torch
    import transformers
    from experiment_p7_1_rustc_cartridge_export import quantize_spine_asym_4bit_inplace
    if seed!=bank.SEED:raise ValueError("fixture seed")
    start=time.perf_counter()
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    opts=dict(revision=REV,local_files_only=True)
    tok=transformers.AutoTokenizer.from_pretrained(MODEL,padding_side="left",**opts)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    ready=stamp()
    model=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,
        attn_implementation="sdpa",**opts).cuda().eval().requires_grad_(False)
    loaded=stamp()
    matrices=quantize_spine_asym_4bit_inplace(model)
    quant=stamp()
    eos=model.generation_config.eos_token_id
    stops=set(eos if isinstance(eos,list) else [eos])
    blocked=stops|set(tok.all_special_ids)
    report=dict(contract=contract(),torch=str(torch.__version__),transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(),matrices=matrices,eos=sorted(stops),special=sorted(tok.all_special_ids),
                pad=tok.pad_token_id,pieces={},startup_s=dict(tokenizer=ready-start,load=loaded-ready,q4=quant-loaded),
                warmup_s={},batches=[],complete=False)
    path.parent.mkdir(parents=True,exist_ok=True)
    save(path,report)
    with torch.inference_mode():
        for b in (1,4):
            # Separate synthetic warm-up exercises both widths, padding and rollback independently of the bank.
            warm=tok(["Warmup "+str(i)+" example.\n"+"def f(x):\n    return x + 1\n"*3+"def f(" for i in range(b)],
                     return_tensors="pt",padding=True,add_special_tokens=False).to(model.device)
            for mode in ("ar","lookup"):
                then=stamp()
                decode(model,warm.input_ids,warm.attention_mask,mode,stops,blocked,24)
                report["warmup_s"][f"{mode}{b}"]=stamp()-then
        for j,(group,cases,order) in enumerate(bank.schedule()):
            row=dict(group=group,cases=[t["id"] for t in cases],order=order)
            requests=[t["user"] for t in cases]
            for mode in order:
                x,mask,output=measure(model,tok,requests,mode,stops,blocked)
                if row.setdefault("input_ids",x)!=x or row.setdefault("mask",mask)!=mask:
                    raise ValueError("unequal input")
                row[mode]=output
            for seq in row["input_ids"]+row["ar"]["ids"]+row["lookup"]["ids"]:
                for t in set(seq):
                    if str(t) not in report["pieces"]:
                        report["pieces"][str(t)]=tok.convert_ids_to_tokens(t)
            report["batches"].append(row)
            print(j,group,row["ar"]["ids"]==row["lookup"]["ids"],round(row["ar"]["wall_s"],3),
                  round(row["lookup"]["wall_s"],3),flush=True)
            if j%2:save(path,report)
    report.update(complete=True,job_s=stamp()-start,evidence_sha256=digest([report["pieces"],report["batches"]]))
    save(path,report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=bank.SEED)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args.seed,args.out)
