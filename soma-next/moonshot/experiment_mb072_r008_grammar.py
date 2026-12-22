"""MB072 r008. Zero-update language inference versus a bounded CPU compiler.

No optimizer. The constrained path copies only the public function name into
a fixed two-input scaffold. Grammar alternatives do not depend on the prompt.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import random
import re
import time
import torch
import transformers
import experiment_mb072_r007_typed as prev
from experiment_mb072_r007_typed import p,prior,old,sha,require,encoded,unpack

SEED=72080
BANK=prev.BANK
BANK_SHA="4649b3df09159645663528f4206b4dd34b2bffc0c4111b360ee62145d855f464"
ADAPTERS={f"short6_{s}":s for s in prev.SEEDS}
ARMS=("stock","fewshot","grammar",*ADAPTERS)
ORDER=("stock","short6_72060","grammar","short6_72061","fewshot","short6_72062","short6_72063")
ROUNDS=(ORDER,ORDER[::-1])
DOMAINS=("arithmetic_then_min","arithmetic_then_max","min_then_arithmetic","max_then_arithmetic")
SUITES={**prev.SUITES,"unseen":{
    "byte_index":"""pub fn byte_index(line: &str, column: usize) -> Option<usize> {
    line.char_indices().map(|(i, _)| i).chain(std::iter::once(line.len())).nth(column)
}""",
    "bands":"""pub fn bands(samples: &[i64], cutoff: i64) -> (usize, usize) {
    let low = samples.iter().filter(|&&s| s < cutoff).count();
    (low, samples.len() - low)
}""",
    "clamp_sum":"""pub fn clamp_sum(input: &[i16], lo: i16, hi: i16) -> i64 {
    input.iter().map(|&n| i64::from(n.clamp(lo, hi))).sum()
}""",
    "toggle":"""pub fn toggle(bits: &mut [u64], i: usize) -> Option<bool> {
    let word = bits.get_mut(i / 64)?;
    let mask = 1u64 << (i % 64);
    *word ^= mask;
    Some(*word & mask != 0)
}"""}}
DEMO_IDS=(8,16,4,40,6,24)
GUIDE=p.SPEC+"""
Load in0 into r0 and in1 into r1. Operands are destination first. Compile the
innermost arithmetic to ADD, SUB or MUL r2, r0, r1. Work inside out. Use one
new register for each operation. ADDK means add a number, MULK means multiply
by a number, MINK means min and MAXK means max. Keep the literal's sign and
decimal part. End with RET of the final register, then a closing brace."""
POLICY=dict(seed=SEED,arms=ARMS,rounds=ROUNDS,domains=DOMAINS,demos=DEMO_IDS,guide=GUIDE,
    design="Zero updates. Fewshot and grammar use identical six r004 train demonstrations. "
           "Grammar additionally prefills the fixed header, public name and two loads, then constrains "
           "a binary operation and two immediate operations via a universal finite token grammar. "
           "No prompt-derived opcode or number restrictions, answer-side repair, retries or reranking.",
    grammar="3 binary choices; each immediate chooses ADDK,MULK,MINK,MAXK with signed integer literal "
            "from -99.0 through 99.0, ending in RET r4 and EOS. LM still chooses among 1,900,848 paths.",
    quality="Report raw v1 and typed separately. Need both rounds 48/48 including observed stop, "
            "35 scalar and vector probes, exact operation tree match and all five Rust suites <=+0.25% "
            "geometric PPL and every snippet <=+1%. Primary grammar strict; four archived short6 typed "
            "are individually reported. No picking a seed, stage or successful repeat.",
    timing="Two synchronized whole-panel passes in reverse orders, batch 12. Measured generation "
           "includes prompt construction, tokenizer, prefill, constrained callbacks if used, decode, "
           "output transfer and detokenization. Stage time adds its VM, operation audit and typed lowering "
           "only when used. Seconds per verified result divides all elapsed time by total successes. "
           "Cold setup, bank attachment, grammar construction, warmup, Rust scoring and I/O separate.",
    claim="A speed win requires primary quality and strictly lower cost per success than each "
          "short6 typed with positive yield. Practical win additionally beats CPU compiler strict. "
          "No expansion to general-purpose compilation. Rust is unprompted NLL drift, not generated Rust.")


def sources():
    files=prev.sources()
    require(files[Path(prev.__file__).name]=="94c607aa0b75b72d64a2564b12e257d4d09b2b1111f88d621d6c3997e5f74fdb","r007 pin")
    return {**files,Path(__file__).name:sha(Path(__file__).read_bytes())}


def demonstrations():
    train=p.fixture(7203)["train"]
    return [dict(prompt=train[i]["prompt"],answer=train[i]["code"]) for i in DEMO_IDS]


def fixtures():
    original=p.fixture(7203)
    history=[r for group in original.values() for r in group]+prior.fresh(original)
    for data in (old.fixtures(),prev.fixtures()):
        history+=data["monitor"]+data["confirmation"]
    used={tuple(r["targets"]) for r in history}
    rng=random.Random(SEED)
    names=rng.sample([i for i in range(200,1000) if f"calc_{i}" not in {r["name"] for r in history}],48)
    cases=[]
    for index,domain in enumerate(DOMAINS):
        clamp="max" if index%2 else "min"
        fn=max if index%2 else min
        for start,op in zip("ASP","+-*"):
            for step in "+*":
                for rep in range(2):
                    name=f"calc_{names.pop()}"
                    for attempt in range(256):
                        k=rng.randint(2,17)
                        bound=rng.randint(3,19)*(-1 if index%2 else 1)
                        if abs(bound)==k:
                            continue
                        base=f"(in0 {op} in1)"
                        expr=(f"{clamp}(({base} {step} {k}.0), {bound}.0)" if index<2 else
                              f"({clamp}({base}, {bound}.0) {step} {k}.0)")
                        targets=[]
                        for a,b in p.PROBES:
                            val={"A":a+b,"S":a-b,"P":a*b}[start]
                            if index<2:
                                result=fn(val+k if step=="+" else val*k,bound)
                            else:
                                inner=fn(val,bound)
                                result=inner+k if step=="+" else inner*k
                            targets.append(result)
                        if tuple(targets) not in used:
                            break
                    else:
                        raise ValueError("overlap")
                    used.add(tuple(targets))
                    c=">" if index%2 else "<"
                    suffix="x" if step=="*" else "+"
                    shape=start+(suffix+c if index<2 else c+suffix)
                    binary=[{"A":"ADD","S":"SUB","P":"MUL"}[start],"in0","in1"]
                    arithmetic=("ADDK" if step=="+" else "MULK",str(k))
                    limit=(clamp.upper()+"K",str(bound))
                    for code,num in ([arithmetic,limit] if index<2 else [limit,arithmetic]):
                        binary=[code,binary,num]
                    cases.append(dict(tree=binary,domain=domain,shape=shape,name=name,targets=targets,
                                      prompt=f"Compile soma_ir {name} returning {expr}."))
    rng.shuffle(cases)
    require(len({r["name"] for r in cases})==48 and
            not {r["name"] for r in cases}.intersection(r["name"] for r in history),"name collision")
    snippets=["".join(text.split()) for suite in (prev.eval_gate.TRAIN_DOMAINS,*SUITES.values())
              for text in suite.values()]
    require(len(snippets)==len(set(snippets)),"Rust overlap")
    return cases


def prefix(prompt):
    m=re.match(r"Compile soma_ir (calc_[0-9]{3}) returning ",prompt)
    require(m is not None,"public identifier")
    return "soma_ir "+m[1]+" {\n  LD r0, in0\n  LD r1, in1\n"


def alternatives():
    return [[f"  {op} r2, r0, r1\n" for op in ("ADD","SUB","MUL")],
            *[[f"  {op} r{i}, r{i-1}, {k}.0\n" for op in ("ADDK","MULK","MINK","MAXK")
               for k in range(-99,100)] for i in (3,4)],["  RET r4\n}"]]


class Grammar:
    """Concatenated prefix-free token tries. The constraint is the same for every case."""
    def __init__(self,tok,stops):
        self.tries=[]
        self.stops=stops
        self.paths=[]
        for lines in alternatives():
            trie={}
            paths=tok(lines,add_special_tokens=False).input_ids
            for line,ids in zip(lines,paths,strict=True):
                require(ids and not set(ids).intersection(stops) and
                        tok.decode(ids,clean_up_tokenization_spaces=False)==line,"grammar roundtrip")
                node=trie
                for token in ids:
                    require(None not in node,"prefix ambiguity")
                    node=node.setdefault(token,{})
                require(not node,"duplicate or prefix")
                node[None]=True
            self.tries.append(trie)
            self.paths.append(paths)
        require(sum(max(map(len,paths)) for paths in self.paths)<100,"grammar length")

    def allowed(self,ids):
        phase=0
        node=self.tries[phase]
        for token in ids:
            if phase==len(self.tries):
                require(token in self.stops,"missing EOS")
                return self.stops  # completed rows may be left in a padded generation batch
            require(token in node,"invalid grammar prefix")
            node=node[token]
            if None in node:
                phase+=1
                node=None if phase==len(self.tries) else self.tries[phase]
        return self.stops if node is None else list(node)


def render(tok,arm,prompt,demos):
    guided=arm in ("fewshot","grammar")
    messages=[dict(role="system",content=GUIDE if guided else p.SPEC)]
    if guided:
        for demo in demos:
            messages.extend([dict(role="user",content=demo["prompt"]),dict(role="assistant",content=demo["answer"])])
    messages.append(dict(role="user",content=prompt))
    extra=prefix(prompt) if arm=="grammar" else ""
    return tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)+extra,extra


@torch.no_grad()
def generate(model,tok,arm,prompts,demos,grammar,stops):
    output=[]
    for off in range(0,len(prompts),12):
        texts,pre=zip(*(render(tok,arm,m,demos) for m in prompts[off:off+12]))
        batch=tok(list(texts),return_tensors="pt",padding=True,add_special_tokens=False).to(model.device)
        width=batch.input_ids.shape[1]
        opts={}
        if arm=="grammar":
            opts["prefix_allowed_tokens_fn"]=lambda _,ids:grammar.allowed(ids[width:].tolist())
        y=model.generate(**batch,max_new_tokens=100,do_sample=False,use_cache=True,
                         pad_token_id=tok.pad_token_id,**opts)
        for ids,pref,length in zip(y[:,width:].cpu().tolist(),pre,batch.attention_mask.sum(1).tolist(),strict=True):
            stop=next((i for i,t in enumerate(ids) if t in stops),None)
            ids=ids if stop is None else ids[:stop+1]
            text=pref+tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            output.append(dict(text=text,ids=ids,stopped=stop is not None,prefix=pref,input_tokens=length))
    return output


def operation_tree(text):
    """Only called after the bounded VM accepts. No code execution or float rounding of literals."""
    reg={}
    body=text.partition("{")[2].rpartition("}")[0]
    for line in body.splitlines():
        if not line.strip():
            continue
        op,*args=re.split(r"[,\s]+",line.strip())
        if op=="RET":
            return reg[args[0]]
        dst,left,*rhs=args
        if op=="LD":
            reg[dst]=left
        elif op=="ABS":
            reg[dst]=[op,reg[left]]
        elif op.endswith("K"):
            number=rhs[0].rstrip("0").rstrip(".") if "." in rhs[0] else rhs[0]
            reg[dst]=[op,reg[left],number]
        else:
            reg[dst]=[op,reg[left],reg[rhs[0]]]
    raise ValueError("missing RET")


def grade(outputs,cases,vm):
    r=prev.grade(outputs,cases,vm)
    for stage in ("strict","typed"):
        begin=time.perf_counter()
        field="text" if stage=="strict" else "lowered"
        for row,case in zip(r["rows"],cases,strict=True):
            row[stage+"_exact"]=row[stage]=="pass" and operation_tree(row[field])==case["tree"]
        r[stage+"_tree_s"]=time.perf_counter()-begin
        r[stage+"_verified"]=sum(row[stage+"_exact"] for row in r["rows"])
        r[stage+"_domains"]={d:sum(row[stage+"_exact"] for row,case in zip(r["rows"],cases)
                                    if case["domain"]==d) for d in DOMAINS}
    return r


def elapsed(report,stage):
    return (report["generation_s"]+report[stage+"_vm_s"]+report[stage+"_tree_s"]+
            (report["lowering_s"] if stage=="typed" else 0.))


def summarize(r):
    metrics={}
    for arm in (*ARMS,"compiler"):
        runs=[part[arm] for part in r["rounds"]]
        rust_ok=arm=="compiler" or all(p.preserved(r["rust"][arm][suite]) for suite in SUITES)
        stages={}
        for stage in ("strict","typed"):
            hits=[x[stage+"_verified"] for x in runs]
            times=[elapsed(x,stage) for x in runs]
            stages[stage]=dict(probe_hits=[x[stage+"_hits"] for x in runs],verified=hits,
                               domains=[x[stage+"_domains"] for x in runs],
                               full_gate=hits==[48,48] and rust_ok,wall_s=times,
                               seconds_per_verified=sum(times)/sum(hits) if sum(hits) else None)
        metrics[arm]=dict(stages=stages,rust_ok=rust_ok if arm!="compiler" else None,
            repeat_text_matches=sum(a["text"]==b["text"] for a,b in zip(runs[0]["rows"],runs[1]["rows"],strict=True)))
    g=metrics["grammar"]["stages"]["strict"]
    speed=g["full_gate"] and all(
        x["seconds_per_verified"] is not None and g["seconds_per_verified"]<x["seconds_per_verified"]
        for x in (metrics[a]["stages"]["typed"] for a in ADAPTERS))
    c=metrics["compiler"]["stages"]["strict"]
    require(c["full_gate"],"compiler reference failed")
    return dict(metrics=metrics,beats_adapters=speed,
                practical_win=speed and g["seconds_per_verified"]<c["seconds_per_verified"])


def recover(raw):
    require(sha(raw)==BANK_SHA,"r007 bank")
    tensors=unpack(raw)
    blobs={}
    for arm,seed in ADAPTERS.items():
        prefix=prev.tag(seed,"short6")+"."
        subset={k[len(prefix):]:v for k,v in tensors.items() if k.startswith(prefix)}
        blobs[arm]=prev.pack(subset,metadata=prev.metadata(seed,"short6"))
    return blobs


def assess(model,tok,arm,cases,demos,grammar,stops):
    prompts=[c["prompt"] for c in cases]
    clock=time.perf_counter if arm=="compiler" else p.stamp
    start=clock()
    if arm=="compiler":
        rows=[dict(text=old.compile_prompt(s),stopped=True,ids=[],prefix="",input_tokens=0) for s in prompts]
    else:
        rows=generate(model,tok,arm,prompts,demos,grammar,stops)
    dt=clock()-start
    return dict(grade(rows,cases,p.verify),generation_s=dt)


FIXTURE="797b2ab4f08d9b2ade5dbacf2f10c83d752b47eca4ab4caff269c283c2b608b3"


def run(seed,out):
    require(seed==SEED and out.name!=BANK,"recipe")
    begin=p.stamp()
    out.parent.mkdir(parents=True,exist_ok=True)
    cases=fixtures()
    demos=demonstrations()
    require(sha(encoded(cases))==FIXTURE,"fixture drift")
    s=p.stamp()
    blobs=recover(Path(BANK).read_bytes())
    r=dict(experiment="MB072_r008",sources=sources(),policy=POLICY,status="INCOMPLETE",model=p.MODEL,
           revision=prior.REV,seed=seed,probes=p.PROBES,fixtures=cases,fixture_sha256=FIXTURE,
           bank_sha256=BANK_SHA,adapter_sha256={a:sha(b) for a,b in blobs.items()},bank_s=p.stamp()-s,
           system=p.SPEC,demos=demos,suites=SUITES,gpu=torch.cuda.get_device_name(),
           torch=str(torch.__version__),transformers=transformers.__version__,rounds=[],rust={},nll={})
    p.save(out,r)
    s=p.stamp()
    torch.manual_seed(seed)
    opts=dict(revision=prior.REV,local_files_only=True)
    tok=transformers.AutoTokenizer.from_pretrained(p.MODEL,padding_side="left",**opts)
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    model=transformers.AutoModelForCausalLM.from_pretrained(
        p.MODEL,dtype=torch.bfloat16,**opts).cuda().eval().requires_grad_(False)
    eos=model.generation_config.eos_token_id
    stops=eos if isinstance(eos,list) else [eos]
    r.update(stops=stops,dtype=str(model.dtype),load_s=p.stamp()-s)
    s=p.stamp()
    r["q4_tensors"]=p.quantize_spine_asym_4bit_inplace(model)
    modules=p.projections(model)
    r["q4_s"]=p.stamp()-s
    s=p.stamp()
    grammar=Grammar(tok,stops)
    r.update(grammar_paths=grammar.paths,grammar_s=p.stamp()-s)
    s=p.stamp()
    ids={k:{n:tok(v,return_tensors="pt").input_ids.cuda() for n,v in texts.items()} for k,texts in SUITES.items()}
    r["rust_lengths"]={k:{n:x.numel() for n,x in group.items()} for k,group in ids.items()}
    require(all(1<n<=256 for lengths in r["rust_lengths"].values() for n in lengths.values()),"Rust length")
    def measure():
        return {k:p.drift_nll(model,d) for k,d in ids.items()}
    r["base_nll"]=measure()
    r["base_nll_s"]=p.stamp()-s
    s=p.stamp()
    # A train-only example for warmup, never chosen using monitor or held-out outcomes.
    warm=next(x for x in p.fixture(7203)["train"] if x["shape"]=="Ax+")
    for arm in ("compiler","stock","fewshot","grammar"):
        if arm=="compiler":
            old.compile_prompt(warm["prompt"])
        else:
            generate(model,tok,arm,[warm["prompt"]]*12,demos,grammar,stops)
    r["warmup_s"]=p.stamp()-s
    p.save(out,r)
    for i,order in enumerate(ROUNDS):
        block={}
        r["rounds"].append(block)
        for arm in (*order,"compiler"):
            adapter=None
            start=p.stamp()
            if arm in ADAPTERS:
                # All A/B tensors are overwritten by the frozen INT8 bank, so no training projection is needed.
                adapter=p.Adapter(modules,{},ADAPTERS[arm])
                p.restore_int8(adapter.params,blobs[arm])
            attach=p.stamp()-start
            try:
                result=assess(model,tok,arm,cases,demos,grammar,stops)
                block[arm]=dict(result,attach_s=attach)
                if i==0 and arm!="compiler":
                    s=p.stamp()
                    r["nll"][arm]=measure()
                    r["rust"][arm]={k:p.drift(r["base_nll"][k],r["nll"][arm][k]) for k in SUITES}
                    block[arm]["rust_s"]=p.stamp()-s
            finally:
                if adapter is not None:
                    adapter.close()
            p.save(out,r)
            print(i,arm,result["strict_verified"],result["typed_verified"],round(result["generation_s"],3),flush=True)
    r.update(status="COMPLETE",verdict=summarize(r),job_wall_s=p.stamp()-begin,
             peak_cuda_bytes=torch.cuda.max_memory_allocated())
    p.save(out,r)
    print("speed vs short6 / practical",r["verdict"]["beats_adapters"],r["verdict"]["practical_win"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=SEED)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args.seed,args.out)
