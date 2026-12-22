"""Confirm a single fixed replay rule. No pilot, live routing, case filtering or fallback.
Remote: --seed 19004 --out result.json. Local: --verify result.json.
"""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
import time

import torch
import transformers
import experiment_mb019_r003_batched_depth as prev
import pinned_qwen14b as checkpoint

old, calc, bench = prev.old, prev.practical, prev.BENCH
REV = "aedcc2d42b622764e023cf882b6652e646b95671"
ARMS = ("stock","orth","affine","transfer")
SEED = 19004
FIXTURE = "5d16bf1203e53ea2b934eb5be6d89fbec12e3711dcd6cf8a4e187a4e38aaca22"
GATE = ("Primary Q4 affine vs Q4 stock. >=192/240 valid for each, >=24 net wins, positive "
        "in both wording strata, matched one-sided exact p<.05 and family sign-flip p<.05. "
        "Orth and BF16-fit transfer are descriptive only. All 240 cases, including invalid outputs.")
BATCH, CAP = prev.BATCH, prev.CAP
FORMS = ("original","rewrite")


def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def dependencies():
    if prev.digest(prev)!="099a9d554b7554bceec9a3f60dcb3c9a9fda6689f56b21c6ce470bbba5609a9e":
        raise ValueError("replay source changed")
    return {**prev.dependencies(),Path(prev.__file__).name:prev.digest(prev),
            Path(checkpoint.__file__).name:prev.digest(checkpoint),
            Path(__file__).name:hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def rewrite(f, q):
    # Preserve the original mathematical keys, with new surface forms.
    nums = list(map(int,re.findall(r"\d+",q)))
    if f=="squares":
        n,a,d = nums
        return f"A sequence starts with {a}. Add {d} at each step. Square each of its first {n} values and add those squares. What total do you get?"
    if f=="paths":
        _,_,w,h,u,v = nums
        return f"On a grid travel from the origin to x={w}, y={h} in steps east or north of length one. With the point ({u},{v}) blocked, how many routes are possible?"
    if f=="coins":
        _,a,b,n = nums
        return f"An exact payment of {n} cents uses denominations {b}, {a}, and 1 cent in any quantities. Count distinct triples of nonnegative coin counts, ignoring order."
    if f=="divisibility":
        _,n,a,b,c = nums
        return f"Among positive integers at most {n}, include all multiples of {b} or {a}, counting overlaps once. Remove all multiples of {c}. How many remain?"
    if f=="checksum":
        x,a,b,k,m = nums
        return f"Initialize state to {x}. For consecutive integers j = {a}, ..., {b}, replace state by the remainder of ({k} times state plus j squared) divided by {m}. Give the last state."
    if f=="rotate":
        a,b,_,s = nums
        return f"In a 16-bit register, take the bitwise exclusive OR of {b} and {a}. Shift left cyclically by {s} positions. Read the register as an unsigned integer in base ten."
    if f=="recurrence":
        _,_,_,a,c,_,b,_,_,n = nums
        if a!=c:
            raise ValueError(q)
        return f"Terms are indexed starting at zero. The first two are 1 and {a}. Each next term equals {b} times the term two places back plus {a} times the previous term. Find the term at index {n}."
    if f=="digits":
        a,again,m = nums
        if a!=again:
            raise ValueError(q)
        return f"Take N = {a}. Let R be its decimal expansion read backwards as an integer. What is the least nonnegative residue of N times R modulo {m}?"
    if f=="pairs":
        a,b,n = nums
        return f"A ticket costs {a} credits and a badge costs {b} credits. With a budget of {n} credits, how many different pairs (ticket count, badge count) can be bought? Either or both counts may be zero."
    if f=="stack":
        a,b,c,d = nums
        return f"Evaluate this postfix sequence: {a} {b} * {c} - DUP {d} + *. DUP makes an extra copy of the top value. For subtraction pop right before left and push left minus right. Give the result."
    raise ValueError(f)


def fixture():
    def key(c):
        return (c["family"], *re.findall(r"\d+",c["question"]))
    seen = {key(c) for s in (179,188,1902) for c in bench.suite(s)}
    counters, cases = {}, []
    for seed in range(SEED,SEED+20):
        for c in bench.suite(seed):
            f = c["family"]
            j = counters.get(f,0)
            if f in old.PILOT or j==24 or key(c) in seen:
                continue
            seen.add(key(c))
            counters[f] = j+1
            question = rewrite(f,c["question"]) if j%2 else c["question"]
            cases.append(dict(id=f"{f}-{j}",source_seed=seed,source_id=c["id"],family=f,
                              form=FORMS[j%2],question=question,expected=c["expected"],check=c["check"]))
        if len(cases)==240:
            break
    if len({c["question"] for c in cases})!=240 or sorted(counters.values())!=[24]*10:
        raise ValueError("incomplete split")
    random.Random(SEED).shuffle(cases)
    return cases


def plan():
    cases = fixture()
    if digest(cases)!=FIXTURE:
        raise ValueError("changed fixture")
    for j in range(0,len(cases),BATCH):
        i = j//BATCH % 4
        for arm in ARMS[i:]+ARMS[:i]:
            yield arm,cases[j:j+BATCH]


def contrast(rows, left, right):
    data = {a:{r["id"]:r for r in rows if r["arm"]==a} for a in (left,right)}
    pairs = [(r,int(r["passed"])-int(data[right][k]["passed"])) for k,r in data[left].items()]
    wins = sum(d==1 for _,d in pairs)
    losses = sum(d==-1 for _,d in pairs)
    diffs = {f:sum(d for r,d in pairs if r["family"]==f) for f in sorted({r["family"] for r,_ in pairs})}
    # Flip each family as a single block. Ties remain in the permutation distribution.
    signs = itertools.product((-1,1),repeat=len(diffs))
    p = sum(sum(x*y for x,y in zip(s,diffs.values()))>=wins-losses for s in signs)/2**len(diffs)
    return dict(wins=wins,losses=losses,net=wins-losses,by_family=diffs,
                by_form={f:sum(d for r,d in pairs if r["form"]==f) for f in FORMS},
                one_sided_p=sum(math.comb(wins+losses,j) for j in range(wins,wins+losses+1))/2**(wins+losses),
                family_sign_flip_p=p)


def summary(rec):
    rows = rec["rows"]
    result = {}
    for arm in ARMS:
        subset = [r for r in rows if r["arm"]==arm]
        hits = sum(r["passed"] for r in subset)
        stats = [s for s in rec["batches"] if s["arm"]==arm]
        wall = math.fsum(s["wall_s"] for s in stats)
        startup = rec["startup_s"]
        setup = startup["snapshot"]+startup["load"]+startup["q4"]
        if arm!="stock":
            setup += startup["bf16_collect" if arm=="transfer" else "q4_collect"]+startup[arm+"_fit"]
        result[arm] = dict(hits=hits,valid=sum(r["parsed"] is not None and not r["truncated"] for r in subset),
            truncated=sum(r["truncated"] for r in subset),tokens=sum(len(r["ids"]) for r in subset),
            by_family={f:sum(r["passed"] for r in subset if r["family"]==f) for f in sorted({r["family"] for r in subset})},
            by_form={f:sum(r["passed"] for r in subset if r["form"]==f) for f in FORMS},
            setup_s=setup,wall_s=wall,prefill_and_decode_s=math.fsum(s["generate_s"] for s in stats),
            amortized_wall_s=wall/len(subset),wall_per_correct_s=wall/hits if hits else None,
            cold_per_correct_s=(setup+wall)/hits if hits else None)
    for a,b in (("affine","stock"),("orth","stock"),("affine","orth"),("transfer","affine")):
        result[a+"_vs_"+b] = contrast(rows,a,b)
    c = result["affine_vs_stock"]
    passed = (result["affine"]["valid"]>=192 and c["net"]>=24 and min(c["by_form"].values())>0
              and c["one_sided_p"]<.05 and c["family_sign_flip_p"]<.05)
    result["verdict"] = "INVALID_STOCK" if result["stock"]["valid"]<192 else (
        "REPLICATED_FIXED" if passed else "NOT_REPLICATED")
    return result


def save(path,record):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(record,separators=(",",":"),allow_nan=False)+"\n")
    tmp.replace(path)


def snapshot():
    # The worker cache holds model artifacts, without repository metadata.
    # Resolve the pinned config and continue hashing every required shard.
    from huggingface_hub import try_to_load_from_cache
    config = try_to_load_from_cache(bench.MODEL,"config.json",revision=REV)
    if not isinstance(config,(Path,str)):
        raise ValueError("missing model config")
    root = Path(config).parent
    if REV!=checkpoint.REV or bench.MODEL!=checkpoint.MODEL:
        raise ValueError("checkpoint identity changed")
    # A 64-character cache symlink can be a Xet object ID. Compare raw
    # bytes against the revision's independent SHA-256 values on all paths.
    files=checkpoint.measure(root)
    index = "model.safetensors.index.json"
    names = set(json.loads((root/index).read_text())["weight_map"].values())
    if names!={name for name in files if name.endswith(".safetensors")}:
        raise ValueError("checkpoint shard list changed")
    return root,files


def prompt(q):
    return "".join("<|im_start|>"+m["role"]+"\n"+m["content"]+"<|im_end|>\n"
                   for m in calc.messages(q,"program"))+"<|im_start|>assistant\n"


def byte_map():
    plain = list(range(33,127))+list(range(161,173))+list(range(174,256))
    missing = [i for i in range(256) if i not in plain]
    return {chr(i):i for i in plain} | {chr(i+256):v for i,v in enumerate(missing)}


BYTE = byte_map()


def reconstruct(rec, ids, output=False):
    # ByteLevel tokenizer pieces witnessed on the pinned runtime. Allows an offline
    # audit without copying the entire HF tokenizer or model to the scoring host.
    pieces = rec["pieces"]
    special = rec["special"]
    buf = bytearray()
    for i in ids:
        piece = pieces[str(i)]
        if i in special:
            if not output:
                buf.extend(piece.encode())
        else:
            buf.extend(BYTE[ch] for ch in piece)
    return buf.decode("utf-8",errors="replace")


def check_proof(p):
    if (p["comparisons"]!=24 or not 18<=p["top1_agreement"]<=24 or p["batch"]!=BATCH
            or p["independent_kv_layers"]!=10 or not 0<=p["max_logit_error"]<math.inf):
        raise ValueError("cache proof failed")


def verify(rec):
    if (rec["dependencies"]!=dependencies() or rec["revision"]!=REV or rec["seed"]!=SEED
        or rec["fixture"]!=FIXTURE or rec["model"]!=bench.MODEL or rec["gate"]!=GATE
        or rec["band"]!=list(old.BAND) or rec["blend"]!=old.BLEND or rec["cap"]!=CAP
        or rec["quantized_matrices"]!=336 or rec["rank"]!=8 or rec["calibration"]!=list(old.CAL)
        or len(rec["rows"])!=960 or len(rec["batches"])!=160
        or not all(0<t<math.inf for t in rec["startup_s"].values())):
        raise ValueError("bad run identity")
    checkpoint.check_record(rec["files"])
    if digest([rec[k] for k in ("rows","batches","pieces","files","eos","special")])!=rec["evidence_sha256"]:
        raise ValueError("evidence changed")
    seen = {}
    for a in ARMS[1:]:
        check_proof(rec["proof"][a])
    for j,((a,cases),stat) in enumerate(zip(plan(),rec["batches"],strict=True)):
        w,n = stat["input_width"],stat["generated_width"]
        if stat["arm"]!=a or not 0<stat["generate_s"]<=stat["wall_s"]<math.inf:
            raise ValueError("invalid timing")
        proof = stat["cache"]
        if a=="stock":
            if proof is not None:
                raise ValueError("unexpected replay")
        elif (proof["history_each"]!=w+n-1 or proof["steps"]!=n or proof["batch"]!=BATCH
              or proof["independent_kv_layers"]!=10 or proof["extra_kv_bytes"]!=BATCH*(w+n-1)*10*2*1024*2):
            raise ValueError("incorrect history")
        block = rec["rows"][j*BATCH:(j+1)*BATCH]
        if max(map(lambda r:len(r["input_ids"]),block))!=w or max(len(r["ids"]) for r in block)!=n:
            raise ValueError("invalid batch width")
        for case,row in zip(cases,block,strict=True):
            seq,ids = row["input_ids"],row["ids"]
            if (not 0<len(ids)<=CAP or any(i in rec["eos"] for i in ids[:-1])
                or (ids[-1] not in rec["eos"] and len(ids)!=CAP)
                or reconstruct(rec,seq)!=prompt(case["question"]) or seen.setdefault(case["id"],seq)!=seq):
                raise ValueError("prompt or stopping mismatch")
            text = reconstruct(rec,ids,True)
            score = calc.score(text,"program")
            truncated = ids[-1] not in rec["eos"]
            if row!=dict(**case,batch=j,arm=a,input_ids=seq,ids=ids,text=text,truncated=truncated,
                         passed=score["parsed"]==case["expected"] and not truncated,**score):
                raise ValueError("row or score mismatch")
    if summary(rec)!=rec["summary"]:
        raise ValueError("gate mismatch")
    print("PASS 960 prompt/output reconstructions, bounded scores, matched batches, KV and gates",flush=True)


@torch.no_grad()
def run(path):
    start = time.perf_counter()
    jobs = list(plan())
    torch.manual_seed(SEED)
    startup = {}
    def stamp():
        torch.cuda.synchronize()
        return time.perf_counter()
    def timed(label, fn):
        t = stamp()
        result = fn()
        startup[label] = stamp()-t
        print(label,startup[label],flush=True)
        return result
    root,files = timed("snapshot",snapshot)
    def load():
        tok = transformers.AutoTokenizer.from_pretrained(root,local_files_only=True,padding_side="left")
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = transformers.AutoModelForCausalLM.from_pretrained(root,local_files_only=True,
                     dtype=torch.bfloat16).cuda().eval()
        return model,tok
    model,tok = timed("load",load)
    eos = model.generation_config.eos_token_id
    rec = dict(experiment="MB019_r004",model=bench.MODEL,revision=REV,files=files,seed=SEED,
        fixture=FIXTURE,gate=GATE,band=list(old.BAND),blend=old.BLEND,calibration=list(old.CAL),rank=8,
        cap=CAP,dependencies=dependencies(),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        transformers=transformers.__version__,startup_s=startup,rows=[],batches=[],proof={},pieces={},
        special=list(tok.all_special_ids),eos=list(eos) if isinstance(eos,(list,tuple)) else [eos],
        scope="Q4 group64 simulation in BF16. Same old 10 families, fresh numerical instances, half reworded. "
              "Transfer fits BF16 and executes Q4. No adaptive decisions.",
        timing="Cold setup sums observed snapshot hashing + load + Q4 + relevant collect and fit. "
               "Wall includes rendering, tokenization, generation, decoding and score. Prefill included in generate. "
               "Proof, warmup, vocabulary attestation, saving and other arms excluded; job time includes them through last batch.")
    path.parent.mkdir(exist_ok=True,parents=True)
    bridges = {}
    u,v = timed("bf16_collect",lambda:old.collect(model,tok,old.CAL))
    bridges["transfer"] = timed("transfer_fit",lambda:old.fit(u,v,True)(model.dtype))
    rec["quantized_matrices"] = timed("q4",lambda:old.quantize_spine_asym_4bit_inplace(model,64))
    x,y = timed("q4_collect",lambda:old.collect(model,tok,old.CAL))
    for arm in ("orth","affine"):
        bridges[arm] = timed(arm+"_fit",lambda:old.fit(x,y,arm=="affine")(model.dtype))
    prompts = ["Explain "+("very "*i)+"briefly how a sorted array can be searched for a number." for i in range(BATCH)]
    inputs = tok(prompts,padding=True,return_tensors="pt").to("cuda")
    for arm in ARMS[1:]:
        p = timed(arm+"_proof",lambda:prev.check_cache(model,inputs.input_ids,inputs.attention_mask,old.BAND,bridges[arm]))
        rec["proof"][arm] = p
        save(path,rec)
        check_proof(p)
    for arm in ARMS:
        timed(arm+"_warm",lambda:prev.generate(model,inputs,bridges.get(arm),old.BAND,6,pad_token_id=tok.pad_token_id))
    for j,(arm,cases) in enumerate(jobs):
        begin = stamp()
        prompts = [tok.apply_chat_template(calc.messages(c["question"],"program"),tokenize=False,
                                          add_generation_prompt=True) for c in cases]
        inputs = tok(prompts,padding=True,return_tensors="pt",add_special_tokens=False).to("cuda")
        w = inputs.input_ids.shape[1]
        g = stamp()
        generated,cache = prev.generate(model,inputs,bridges.get(arm),old.BAND,CAP,pad_token_id=tok.pad_token_id)
        gen_s = stamp()-g
        block = []
        for case,seq,length in zip(cases,generated.tolist(),inputs.attention_mask.sum(1).tolist(),strict=True):
            ids = seq[w:]
            stop = next((i+1 for i,t in enumerate(ids) if t in rec["eos"]),None)
            ids = ids[:stop]
            text = tok.decode(ids,skip_special_tokens=True)
            score = calc.score(text,"program")
            block.append(dict(**case,batch=j,arm=arm,input_ids=seq[w-length:w],ids=ids,text=text,
                              truncated=stop is None,passed=score["parsed"]==case["expected"] and stop is not None,**score))
        wall = stamp()-begin
        for r in block:
            for i in set(r["input_ids"]+r["ids"]):
                if str(i) not in rec["pieces"]:
                    rec["pieces"][str(i)] = tok.convert_ids_to_tokens(i)
            if reconstruct(rec,r["input_ids"])!=prompt(r["question"]) or reconstruct(rec,r["ids"],True)!=r["text"]:
                raise ValueError("tokenizer evidence mismatch")
        rec["rows"].extend(block)
        rec["batches"].append(dict(arm=arm,input_width=w,generated_width=generated.shape[1]-w,
                                    cache=cache,generate_s=gen_s,wall_s=wall))
        print(j,arm,round(wall,3),flush=True)
        if j%4==3:
            save(path,rec)
    rec["job_s"] = stamp()-start
    rec["peak_bytes"] = torch.cuda.max_memory_allocated()
    rec["summary"] = summary(rec)
    rec["evidence_sha256"] = digest([rec[k] for k in ("rows","batches","pieces","files","eos","special")])
    save(path,rec)
    verify(rec)
    print(rec["summary"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=[SEED],default=SEED)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--verify",type=Path)
    args = parser.parse_args()
    if args.verify:
        verify(json.loads(args.verify.read_text()))
    elif args.out:
        run(args.out)
    else:
        parser.error("provide --out or --verify")
