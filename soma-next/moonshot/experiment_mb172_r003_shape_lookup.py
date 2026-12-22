"""MB172_r003. Isolate BF16 shape sensitivity and test copy-oriented draft verification.

Reproduce selected r002 prompts separately from a fresh latency bank. At the
first divergent verification call, cross the identical token prefix with both
cache histories and both call widths. Backends are compared within, never
across, timing gates. No semantic or unconditional exactness claim.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
import experiment_mb172_r002_verify as old

REVISION = "488639f1ff808d1d3d0ba301aef8c11461451ec5"
CAP = 48
WIDTH = 8


def step(model, ids, cache=None):
    kw = {} if cache is None else {"past_key_values":cache}
    out = model(input_ids=ids,use_cache=True,logits_to_keep=1 if cache is None else ids.shape[1],**kw)
    return out.logits, out.past_key_values


def trim(cache, length):
    if cache.get_seq_length()>length:
        cache.crop(length-cache.get_seq_length())
    if any(layer.keys.shape[-2]!=length or layer.values.shape[-2]!=length for layer in cache.layers):
        raise ValueError("Incorrect committed KV length")


def lookup(history, maximum):
    """Newest matching prompt or generated n-gram, allowing overlapping copies."""
    for size in range(min(12,len(history)-1),3,-1):
        suffix = history[-size:]
        for i in range(len(history)-size-1,-1,-1):
            if history[i:i+size] == suffix:
                period = history[i+size:]
                return (period*maximum)[:maximum]
    return []


def commit(outputs, proposed, stops):
    """All rows stay aligned. Stop individually at EOS, even within accepted chunks."""
    for out, part in zip(outputs,proposed,strict=True):
        if out and out[-1] in stops:
            continue
        for t in part:
            out.append(t)
            if t in stops:
                break


def decode(model,x,mode,stops,cap):
    """Shared endpoint. Includes lookup, sync, stale prediction reuse and rollback."""
    batch, n = x.shape
    history = x.tolist() if mode=="lookup" else None
    logits,cache = step(model,x)
    first = logits[:,-1:].argmax(-1)
    out = first.tolist()
    last = first
    traces = []
    count = 1
    discarded = 0
    draft = x.new_zeros(batch,WIDTH-1)
    while count<cap:
        alive = [i for i in range(batch) if out[i][-1] not in stops]
        if not alive:
            break
        w = min(WIDTH,cap-count)
        if mode=="lookup":
            guesses = [lookup(history[i]+out[i],w-1) if i in alive else [0]*(w-1) for i in range(batch)]
            w = min(map(len,guesses))+1
            if w>1:
                draft = x.new_tensor([g[:w-1] for g in guesses])
        elif mode=="ar":
            w = 1
        guess = draft[:,:w-1]
        ids = last if w==1 else torch.cat((last,guess),1)
        logits,cache = step(model,ids,cache)
        pred = logits.argmax(-1)
        k = 1 if w==1 else old.certified_span(guess,pred)
        chunk = pred[:,:k].tolist()
        commit(out,chunk,stops)
        if k<w:
            trim(cache,n+count+k-1)
            discarded += w-k
        if mode=="verified8":
            draft = torch.nn.functional.pad(pred[:,k:],(0,WIDTH-1-(w-k)))
        traces.append([count,w,k])
        count += k
        last = pred[:,k-1:k]
    trim(cache,n+count-1)
    return dict(ids=out,calls=1+len(traces),steps=traces,discarded_tokens=discarded*batch,
                generated_tokens=sum(map(len,out)),processed_positions=(n+sum(s[1] for s in traces))*batch,
                eos_rows=sum(o[-1] in stops for o in out))


def top(logits):
    values,indices = logits.float().topk(5)
    return dict(winner=int(logits.argmax()),top_ids=indices.tolist(),top_logits=values.tolist(),
                margin=float(values[0]-values[1]))


def first_error(a,b):
    hits = []
    for i,(u,v) in enumerate(zip(a,b,strict=True)):
        if u!=v:
            hits.append((next((j for j,(x,y) in enumerate(zip(u,v)) if x!=y),min(len(u),len(v))),i))
    return min(hits) if hits else None


def counterfactual(model,x,ar,wide,divergence):
    """Rebuild both histories from scratch. Keep batch members and positions fixed."""
    j,lane = divergence
    start,width,k = next(t for t in wide["steps"] if t[0]<=j<t[0]+t[2])
    ref = x.new_tensor(ar["ids"])
    offset = j-start
    n = x.shape[1]
    # The verifier's stale draft comes from earlier calls, never from the answer.
    draft = x.new_zeros(len(x),WIDTH-1)
    _,window_cache = step(model,x)
    for s,w,a in wide["steps"]:
        if s==start:
            break
        ids = torch.cat((ref[:,s-1:s],draft[:,:w-1]),1)
        z,window_cache = step(model,ids,window_cache)
        pred = z.argmax(-1)
        assert torch.equal(pred[:,:a],ref[:,s:s+a])
        trim(window_cache,n+s+a-1)
        draft = torch.nn.functional.pad(pred[:,a:],(0,WIDTH-1-(w-a)))
    _,ar_cache = step(model,x)
    for s in range(1,start):
        _,ar_cache = step(model,ref[:,s-1:s],ar_cache)
    block = torch.cat((ref[:,start-1:start],draft[:,:width-1]),1)
    assert torch.equal(block[:,:offset+1],ref[:,start-1:j])
    result = dict(index=j,lane=lane,start=start,width=width,accepted=k,offset=offset,
                  ar_token=ar["ids"][lane][j],verified_token=wide["ids"][lane][j],
                  block=block[lane].tolist(),cells={})
    for label, cache in (("ar_history",ar_cache),("window_history",window_cache)):
        prefix = n+start-1
        trim(cache,prefix)
        z,_ = step(model,block,cache)
        full = z[lane,offset].clone()
        trim(cache,prefix)
        changed = block.clone()
        changed[:,offset+1:] = 0
        z,_ = step(model,changed,cache)
        suffix = z[lane,offset].clone()
        trim(cache,prefix)
        for token in range(offset+1):
            z,cache = step(model,block[:,token:token+1],cache)
        one = z[lane,0]
        result["cells"][label] = dict(wide=top(full),single=top(one),
                    width_max_abs=float((full.float()-one.float()).abs().max()),
                    unused_suffix_max_abs=float((full.float()-suffix.float()).abs().max()))
    cells = result["cells"]
    result["reproduced"] = (cells["ar_history"]["single"]["winner"]==result["ar_token"] and
                             cells["window_history"]["wide"]["winner"]==result["verified_token"])
    return result


def fresh(seed):
    rng = random.Random(seed)
    for b in (1,4):
        for family in ("copy_rust","copy_python","new_rust","new_python"):
            for rep in range(3 if b==1 else 2):
                batch = []
                for i in rng.sample(range(100,990),b):
                    if family.startswith("copy"):
                        suffix = ("pub fn value_" if family=="copy_rust" else "def value_")
                        line = (f"{suffix}{i}(data: &[u32]) -> u32 {{\n    data.iter().copied().take(4).sum()\n}}\n"
                                if family=="copy_rust" else
                                f"{suffix}{i}(rows):\n    return [row.strip().lower() for row in rows if row.strip()]\n")
                        text = "Repeat the following source twice verbatim.\n" + line + line + suffix
                    elif family=="new_rust":
                        text = f"// Task {i}: sum adjacent positive differences without overflow.\npub fn rises_{i}(values: &[u8]) -> u64 {{\n"
                    else:
                        text = f"# Example {i}: group records by the lowercased first character of the key.\ndef buckets_{i}(records):\n"
                    batch.append(text)
                yield family,b,rep,batch


def timed(model,x,mode,stops,cap):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    output = decode(model,x,mode,stops,cap)
    torch.cuda.synchronize()
    output.update(ms=1000*(time.perf_counter()-start),peak_bytes=torch.cuda.max_memory_allocated())
    return output


def summarize(rows):
    groups = {}
    for b in (1,4):
        for scope in ("copy","new"):
            data = [r for r in rows if r["batch"]==b and r["family"].startswith(scope)]
            ratios = [r["ar"]["ms"]/r["lookup"]["ms"] for r in data]
            ok = all(r["ar"]["ids"]==r["lookup"]["ids"] for r in data)
            groups[f"{scope}_b{b}"] = dict(parity=ok,n=b*len(data),
                aggregate_ratio=sum(r["ar"]["ms"] for r in data)/sum(r["lookup"]["ms"] for r in data) if ok else None,
                median_ratio=statistics.median(ratios) if ok else None)
    passed = all(v["parity"] for v in groups.values()) and all(
        min(v["aggregate_ratio"],v["median_ratio"]) >= (1.15 if name.startswith("copy") else .95)
        for name,v in groups.items())
    return groups,"COPY_ONLY_PILOT" if passed else "RETIRE_LOOKUP"


def save(report,path):
    temp = path.with_suffix(path.suffix+".partial")
    temp.write_text(json.dumps(report,allow_nan=False))
    temp.replace(path)


@torch.inference_mode()
def run(seed,path):
    import transformers
    from experiment_p7_1_rustc_cartridge_export import quantize_spine_asym_4bit_inplace
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    tok = transformers.AutoTokenizer.from_pretrained(old.MODEL,revision=REVISION)
    model = transformers.AutoModelForCausalLM.from_pretrained(old.MODEL,revision=REVISION,
                    dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval()
    n = quantize_spine_asym_4bit_inplace(model)
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos,list) else [eos])
    report = dict(experiment="MB172_r003",model=old.MODEL,revision=REVISION,seed=seed,archive_seed=172002,
                  matrices=n,quantization="P7 group64 reconstructed BF16",torch=str(torch.__version__),
                  transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),probe=[],timings=[],
                  eos=sorted(stops),source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  cap=CAP,complete=False)
    def tokenize(prompts):
        return tok(prompts,add_special_tokens=False,return_tensors="pt").input_ids.cuda()
    # Archive diagnostics retain the original no-stop cap to match r002.
    for backend in ("sdpa","eager"):
        model.set_attn_implementation(backend)
        assert model.config._attn_implementation==backend
        for b,family,rep,prompts,_ in old.prompts(172002):
            if b not in (4,16) or family not in ("rust","arithmetic","python"):
                continue
            x = tokenize(prompts)
            a = decode(model,x,"ar",set(),32)
            v = decode(model,x,"verified8",set(),32)
            first = first_error(a["ids"],v["ids"])
            detail = None
            if first:
                detail = counterfactual(model,x,a,v,first)
                lane = first[1]
                detail.update(ar_text=tok.decode(a["ids"][lane]),verified_text=tok.decode(v["ids"][lane]))
            exact = sum(u==w for u,w in zip(a["ids"],v["ids"]))
            report["probe"].append(dict(backend=backend,family=family,batch=b,exact=exact,
                                prompts=prompts,ar=a,verified8=v,first=detail))
            save(report,path)
            print(backend,family,b,exact,first,flush=True)
    model.set_attn_implementation("sdpa")
    rng = random.Random(seed)
    warmed = set()
    for family,b,rep,prompts in fresh(seed):
        x = tokenize(prompts)
        if b not in warmed:
            for mode in ("ar","lookup"):
                decode(model,x,mode,stops,12)
            warmed.add(b)
        order = ["ar","lookup"]
        rng.shuffle(order)
        row = dict(family=family,batch=b,rep=rep,prompts=prompts,order=order)
        for mode in order:
            row[mode] = timed(model,x,mode,stops,CAP)
        first = first_error(row["ar"]["ids"],row["lookup"]["ids"])
        if first:
            j,lane = first
            row["first"] = dict(index=j,lane=lane,ar_text=tok.decode(row["ar"]["ids"][lane]),
                                lookup_text=tok.decode(row["lookup"]["ids"][lane]))
        report["timings"].append(row)
        save(report,path)
        print(family,b,first,round(row["ar"]["ms"]),round(row["lookup"]["ms"]),flush=True)
    report["groups"],report["decision"] = summarize(report["timings"])
    report["complete"] = True
    save(report,path)
    print(report["groups"],report["decision"],flush=True)


@torch.inference_mode()
def smoke():
    from transformers import Qwen2Config,Qwen2ForCausalLM
    torch.set_num_threads(1)
    torch.manual_seed(172003)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=64,hidden_size=48,intermediate_size=96,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128)).eval()
    assert lookup([1,2,3,4,5,6,1,2,3,4],7)==[5,6,1,2,3,4,5]
    samples = [[3],[4]]
    commit(samples,[[6,7,8],[2,3,4]],{7})
    commit(samples,[[1],[7]],{7})
    assert samples==[[3,6,7],[4,2,3,4,7]]
    for backend in ("sdpa","eager"):
        model.set_attn_implementation(backend)
        for b in (1,4):
            x = torch.randint(0,64,(b,12))
            a = decode(model,x,"ar",set(),17)
            v = decode(model,x,"verified8",set(),17)
            assert a["ids"]==v["ids"]==decode(model,x,"lookup",set(),17)["ids"]
            assert v["discarded_tokens"]>0
            probe = counterfactual(model,x,a,v,(11,0))
            assert probe["reproduced"]
            stop = {a["ids"][0][1]}
            short = decode(model,x,"verified8",stop,17)
            assert short["ids"]==decode(model,x,"ar",stop,17)["ids"]
            assert len(short["ids"][0])<=2
    assert first_error([[1,2],[2,3]],[[1,3],[2,3]])==(1,0)
    assert len(list(fresh(172003)))==20
    print("CPU_PASS: two attention modes, independent histories, cache crops, EOS and lookup")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=172003)
    p.add_argument("--out",type=Path,default=Path("/tmp/mb172_r003.json"))
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    smoke() if args.self_test else run(args.seed,args.out)
