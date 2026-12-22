"""MB057 r004: trusted receiver, identical model and tokenizer, local questions.

The sender already has immutable text and full document KV. The receiver has a
document digest, model, tokenizer, and query. Cold = request and transfer every
time. Session = 16 queries per document. Whole-document arms retain the first
received prefix cache locally; selective and lexical remain stateless. Local
answers do not cross the network. Timings are synchronized, sequential,
batch-one. Transport is simulated, with no TLS, framing or overlap.
Checksums detect corruption; they do not authenticate an untrusted sender.
"""
from __future__ import annotations
import argparse
import base64
import hashlib
import json
import math
import random
import re
import statistics
import struct
import time
import zlib
from pathlib import Path

import torch
import experiment_mb057_r003_nested as old

MODEL = old.MODEL
ARMS = ("kv4","utf8","ids18","lexical","guarded")
WHOLE = ARMS[:3]
SPEEDS = (1,10,50,100,1000,10000,100000)
RTT = 20.
HEADER = struct.Struct("<4sB32sII")
REQUEST = struct.Struct("<4sB32sBH")
PREFIX = """// Distributed Configuration Table:
// Follow Rust constant aliases. Return the final six-digit decimal value.
// Example: pub const CLUSTER_TOKEN_010: u32 = 651238;
// pub const ROUTE_011: u32 = CLUSTER_TOKEN_010;
// pub const SERVICE_012: u32 = ROUTE_011;
// Numeric value of SERVICE_012 is 651238;
"""
DECL = re.compile(r"pub const ((?:CLUSTER_TOKEN|ROUTE|SERVICE)_\d{3}): u32 = ([0-9]{6}|(?:CLUSTER_TOKEN|ROUTE)_\d{3});")


def documents(seed):
    rng = random.Random(seed+821)
    used_labels = set()
    # Preserve the previous 32-key table generator. The eight relational targets
    # within a document are distinct from all eight direct targets.
    for doc,table,direct in old.documents(seed):
        if 0<doc<4:
            continue
        pairs = [(int(k),v) for k,v in re.findall(r"CLUSTER_TOKEN_(\d+): u32 = (\d+);",table)]
        indirect = rng.sample([p for p in pairs if p not in direct],8)
        routes,services = [],[]
        queries = [dict(kind="direct",key=k,expected=v) for k,v in direct]
        fresh = rng.sample([i for i in range(100,1000) if i not in dict(pairs) and i not in used_labels],16)
        used_labels.update(fresh)
        labels = iter(fresh)
        for i,(key,value) in enumerate(indirect):
            a,b = next(labels),next(labels)
            routes.append(f"pub const ROUTE_{a}: u32 = CLUSTER_TOKEN_{key};")
            ref = f"ROUTE_{a}" if i else f"(ROUTE_{a})"  # one valid but unsupported alias per document
            services.append(f"pub const SERVICE_{b}: u32 = {ref};")
            queries.append(dict(kind="alias",key=b,expected=value))
        rng.shuffle(routes)
        rng.shuffle(services)
        rng.shuffle(queries)
        text = PREFIX+table.split("\n",1)[1]+"\n".join(routes+services)+"\n"
        yield doc,text,queries


def symbol(kind,key):
    return ("SERVICE_" if kind=="alias" else "CLUSTER_TOKEN_")+str(key)


def select(text,kind,key,guard):
    """Source-only dependency closure. Never consult the generated answer or test labels."""
    target = symbol(kind,key)
    if not text.startswith(PREFIX):
        return text,"fallback_schema"
    lines = text[len(PREFIX):].splitlines()
    if not guard:
        # Literal one-key retrieval. It deliberately does not resolve dependencies.
        hits = [s for s in lines if target in s]
        return PREFIX+"\n".join(hits)+"\n","lexical"
    index = {}
    for line in lines:
        match = DECL.fullmatch(line)
        if not match:
            # Preserve unknown declaration heads so an unsupported reachable
            # expression causes full-text fallback, never partial evidence.
            header = re.fullmatch(r"pub const (\w+): u32 = [^;]+;",line)
            if not header:
                return text,"fallback_schema"
            name,rhs = header[1],None
        else:
            name,rhs = match.groups()
        if name in index:
            return text,"fallback_duplicate"
        index[name] = (line,rhs)
    required = set()
    name = target
    for _ in range(3):
        if name in required or name not in index:
            return text,"fallback_reference"
        required.add(name)
        line,rhs = index[name]
        if rhs is None:
            return text,"fallback_expression"
        if rhs.isdigit():
            # Keep two deterministic unrelated numeric declarations. The receiver
            # cannot solve the alias task simply by copying the only numeric value.
            distractors = [k for k,(_,v) in index.items() if k not in required and v and v.isdigit()]
            required.update(random.Random(key).sample(distractors,min(2,len(distractors))))
            relevant = [s for k,(s,_) in index.items() if k in required]
            return PREFIX+"\n".join(relevant)+"\n","closure"
        name = rhs
    return text,"fallback_depth"


def pack_ids(ids):
    out = bytearray()
    word = bits = 0
    for t in ids:
        if not 0<=t<2**18:
            raise ValueError("token outside 18-bit range")
        word |= t<<bits
        bits += 18
        while bits>=8:
            out.append(word&255)
            bits -= 8
            word >>= 8
    if bits:
        out.append(word)
    return struct.pack("<I",len(ids))+out


def unpack_ids(data):
    n, = struct.unpack_from("<I",data)
    if n<1 or len(data)!=4+(18*n+7)//8:
        raise ValueError("bad token length")
    result = []
    word = bits = 0
    for val in data[4:]:
        word |= val<<bits
        bits += 8
        if bits>=18:
            result.append(word&0x3ffff)
            word >>= 18
            bits -= 18
    if word or len(result)!=n:
        raise ValueError("bad token padding")
    return result


def request(arm,digest,kind,key):
    return REQUEST.pack(b"REQ4",ARMS.index(arm),digest,int(kind=="alias"),key)


def send(req,digest,text,raw,tok):
    magic,idx,source,alias,key = REQUEST.unpack(req)
    if magic!=b"REQ4" or source!=digest or idx>=len(ARMS) or alias>1 or not 100<=key<=999:
        raise ValueError("invalid request")
    arm = ARMS[idx]
    reason = "whole"
    if arm=="kv4":
        payload = old.encode(*raw,4)[0]
    elif arm=="ids18":
        payload = pack_ids(tok(text,add_special_tokens=False).input_ids)
    else:
        if arm in ("guarded","lexical"):
            text,reason = select(text,"alias" if alias else "direct",key,arm=="guarded")
        payload = text.encode("utf8")
    return HEADER.pack(b"HOF4",idx,digest,len(payload),zlib.crc32(payload))+payload,reason


def unwrap(packet,arm,digest):
    magic,idx,doc,length,crc = HEADER.unpack_from(packet)
    body = packet[HEADER.size:]
    if (magic!=b"HOF4" or idx!=ARMS.index(arm) or doc!=digest or length!=len(body)
        or crc!=zlib.crc32(body)):
        raise ValueError("bad handoff packet")
    return body


def latency(row,mbps,rtt=RTT):
    return row["compute_ms"]+row["bytes"]*8/(mbps*1000)+row["requests"]*rtt


def summarize(rows,scenario):
    result = {}
    for arm in ARMS:
        samples = [r[scenario][arm] for r in rows]
        full = [r[scenario]["kv4"] for r in rows]
        avg = statistics.mean
        rec = dict(n=len(samples),correct=sum(x["correct"] for x in samples),
                   bytes=avg(x["bytes"] for x in samples),compute_ms=avg(x["compute_ms"] for x in samples),
                   ms_by_mbps={str(b):avg(latency(x,b) for x in samples) for b in SPEEDS})
        for kind in ("direct","alias"):
            sub = [(a,b) for r,a,b in zip(rows,samples,full) if r["kind"]==kind]
            rec[kind] = dict(n=len(sub),correct=sum(a["correct"] for a,b in sub),
                             lost=sum(b["correct"] and not a["correct"] for a,b in sub),
                             gained=sum(a["correct"] and not b["correct"] for a,b in sub))
        rec["cut_vs_kv_pct"] = 100*(1-rec["ms_by_mbps"]["50"]/avg(latency(x,50) for x in full))
        rec["fallbacks"] = sum(x["reason"].startswith("fallback") for x in samples)
        # At 50 Mbps every response counts, including failed ones.
        rec["ms_per_correct_50"] = sum(latency(x,50) for x in samples)/rec["correct"] if rec["correct"] else None
        result[arm] = rec
    return result


def gate(cold,session):
    def reliable(candidate,ref):
        return (candidate["direct"]["correct"]>=max(44,ref["direct"]["correct"]) and
                candidate["alias"]["correct"]>=max(36,ref["alias"]["correct"]))
    transport = {}
    for arm in ("utf8","ids18","guarded"):
        transport[arm] = all(reliable(s[arm],s["kv4"]) and s[arm]["cut_vs_kv_pct"]>=40 for s in (cold,session))
    evidence = (reliable(cold["guarded"],cold["utf8"]) and
                cold["guarded"]["alias"]["correct"]>=cold["lexical"]["alias"]["correct"]+12 and
                cold["guarded"]["bytes"]<=.5*cold["utf8"]["bytes"] and
                cold["guarded"]["ms_by_mbps"]["50"]<=1.05*cold["utf8"]["ms_by_mbps"]["50"])
    return dict(primary="KEEP_UTF8" if transport["utf8"] else "KILL_UTF8",
                transport_vs_kv=transport,selective_vs_text_cold=evidence)


# Same P7.1 projection-weight simulation as the r003 runner. No other experiment imports.
def quantize_asym_q4_g64(w: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    orig_shape = w.shape
    wf = w.float().reshape(-1, group_size)
    w_min = wf.amin(dim=1, keepdim=True)
    w_max = wf.amax(dim=1, keepdim=True)
    mid = 0.5 * (w_max + w_min)
    half_orig = 0.5 * (w_max - w_min)
    best_q = wf
    best_err = torch.full((wf.shape[0], 1), float("inf"), device=wf.device)
    for shrink in (1.0, 0.96, 0.92):
        half = half_orig * shrink
        lo = mid - half
        sc = (2.0 * half).clamp(min=1e-8) / 15.0
        q = torch.round((wf - lo) / sc).clamp(0.0, 15.0) * sc + lo
        err = (q - wf).pow(2).sum(dim=1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_q = torch.where(better, q, best_q)
    return best_q.reshape(orig_shape)


def quantize_spine_asym_4bit_inplace(model, group_size: int = 64) -> int:
    n = 0
    for name, p in model.named_parameters():
        if p.ndim == 2 and p.shape[1] % group_size == 0 and "embed" not in name and "lm_head" not in name:
            p.copy_(quantize_asym_q4_g64(p.data, group_size).to(p.dtype))
            n += 1
    return n


def save(path,record):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def cache_tensors(cache,n_layers):
    return tuple(torch.stack([getattr(cache.layers[i],name)[0] for i in range(n_layers)])
                 for name in ("keys","values"))


def fill_cache(tensors,config):
    from transformers import DynamicCache
    cache = DynamicCache(config=config)
    for i,(k,v) in enumerate(zip(*tensors)):
        cache.update(k.unsqueeze(0),v.unsqueeze(0),i)
    return cache


def answer(model,tok,raw,query):
    cache = fill_cache(raw,model.config)
    prompt = "\n// Numeric value of "+symbol(query["kind"],query["key"])+" is "
    ids = tok(prompt,add_special_tokens=False,return_tensors="pt").input_ids.to(model.device)
    text = ""
    generated = []
    for step in range(1,11):
        output = model(input_ids=ids,cache=cache,use_cache=True,logits_to_keep=1)
        ids = output.logits[:,-1].argmax(-1,keepdim=True)
        cache = output.cache
        token = ids.item()
        eos = token==tok.eos_token_id
        if eos:
            break
        generated.append(token)
        text = tok.decode(generated,skip_special_tokens=False)
        if ";" in text or "\n" in text:
            break
    return dict(text=text,answer=old.parse(text,eos),steps=step)


@torch.inference_mode()
def run(seed,path):
    import transformers
    torch.manual_seed(seed)
    tok = transformers.AutoTokenizer.from_pretrained(MODEL)
    model = transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).cuda().eval()
    quantize_spine_asym_4bit_inplace(model)
    n_layers = len(model.model.layers)
    order = random.Random(seed+19)
    rows = []
    record = dict(experiment="MB057_r004",seed=seed,model=MODEL,assumptions=__doc__,
                  gpu=torch.cuda.get_device_name(),torch=torch.__version__,transformers=transformers.__version__,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  codec_sha256=hashlib.sha256(Path(old.__file__).read_bytes()).hexdigest(),
                  gate="At 50 Mbps / 20 ms, UTF8 >=44/48 direct and >=36/48 aliases, match or exceed kv4 in each stratum, >=40% lower all-query mean in both cold and 16-query session.",
                  secondary="Same transport gates per alternative. Guarded cold vs UTF8: match each quality, alias >= lexical+12, <=50% bytes and <=105% latency.",
                  setup="Q4 group64 simulated projection weights / BF16, batch 1. Corpus and sender KV prepared before measurement. Receiver has only identifier and query initially.",
                  rate_mbps=SPEEDS,rtt_ms=RTT,documents=[],rows=rows,complete=False)
    print(record,flush=True)

    def prefill(ids):
        output = model.model(input_ids=torch.tensor([ids],device=model.device),use_cache=True)
        return cache_tensors(output.cache,n_layers)

    def decode_packet(packet,arm):
        payload = unwrap(packet,arm,digest)
        if arm=="kv4":
            return old.reconstruct(old.receive(payload,model.device)),None
        ids = unpack_ids(payload) if arm=="ids18" else tok(payload.decode("utf8"),add_special_tokens=False).input_ids
        if not ids or len(ids)>8192 or any(t<0 or t>=model.config.vocab_size for t in ids):
            raise ValueError("token range")
        return None,ids

    def measure(arm,query,local_cache=None):
        request_bytes = response_bytes = send_ms = receive_ms = prefill_ms = 0
        reason = "retained"
        packet = None
        if local_cache is None:
            def transfer():
                req = request(arm,digest,query["kind"],query["key"])
                data,why = send(req,digest,text,source,tok)
                return req,data,why
            (req,packet,reason),send_ms = old.timed(transfer)
            request_bytes,response_bytes = len(req),len(packet)
            (local_cache,ids),receive_ms = old.timed(lambda: decode_packet(packet,arm))
            if ids is not None:
                if (arm in WHOLE or reason.startswith("fallback")) and ids!=reference_ids:
                    raise RuntimeError("lossless transport altered prefix tokens")
                local_cache,prefill_ms = old.timed(lambda: prefill(ids))
        reply,answer_ms = old.timed(lambda: answer(model,tok,local_cache,query))
        reply.update(correct=reply["answer"]==query["expected"],reason=reason,
                     bytes=request_bytes+response_bytes,request_bytes=request_bytes,response_bytes=response_bytes,
                     requests=int(packet is not None),send_ms=send_ms,receive_ms=receive_ms,
                     prefill_ms=prefill_ms,answer_ms=answer_ms,prefix_tokens=local_cache[0].shape[-2],
                     compute_ms=send_ms+receive_ms+prefill_ms+answer_ms)
        return reply,local_cache,packet

    for doc,text,queries in documents(seed):
        digest = hashlib.sha256(text.encode()).digest()
        reference_ids = tok(text,add_special_tokens=False).input_ids
        source,source_ms = old.timed(lambda: prefill(reference_ids))
        if doc==0:
            for arm in ARMS:
                measure(arm,queries[0])
            continue
        record["documents"].append(dict(doc=doc,sha256=digest.hex(),tokens=len(reference_ids),
                                        text_bytes=len(text.encode()),excluded_sender_prefill_ms=source_ms))
        held = {}
        for index,q in enumerate(queries):
            row = dict(doc=doc,position=index,**q,cold={},session={})
            sequence = order.sample(ARMS,len(ARMS))
            row["order"] = sequence
            for arm in sequence:
                cold,cache,packet = measure(arm,q)
                row["cold"][arm] = cold
                if arm in WHOLE:
                    if index==0:
                        held[arm] = cache
                        row["session"][arm] = cold
                    else:
                        hot,_,_ = measure(arm,q,held[arm])
                        if hot["answer"]!=cold["answer"]:
                            raise RuntimeError("cache reuse changed output")
                        row["session"][arm] = hot
                else:
                    row["session"][arm] = cold
                if (arm=="guarded" and q["kind"]=="alias" and cold["reason"]=="closure"
                        and "handoff_example" not in record):
                    record["handoff_example"] = dict(doc=doc,key=q["key"],kind=q["kind"],
                                                     response_base64=base64.b64encode(packet).decode())
            if row["cold"]["ids18"]["text"]!=row["cold"]["utf8"]["text"]:
                raise RuntimeError("lossless transport output mismatch")
            rows.append(row)
            if len(rows)%4==0:
                save(path,record)
                print("rows",len(rows),{a:sum(r["cold"][a]["correct"] for r in rows) for a in ARMS},flush=True)
        del held
    record["cold"] = summarize(rows,"cold")
    record["session"] = summarize(rows,"session")
    record["verdict"] = gate(record["cold"],record["session"])
    record["complete"] = True
    save(path,record)
    print(record["verdict"],flush=True)


def smoke(seed):
    rng = random.Random(seed)
    for n in range(1,131):
        ids = [rng.randint(0,262143) for _ in range(n)]
        blob = pack_ids(ids)
        assert unpack_ids(blob)==ids and len(blob)==4+math.ceil(18*n/8)
    keys,answers = set(),set()
    fallbacks = 0
    for doc,text,queries in documents(seed):
        digest = hashlib.sha256(text.encode()).digest()
        for query in queries:
            kind,key = query["kind"],query["key"]
            req = request("guarded",digest,kind,key)
            packet,reason = send(req,digest,text,None,None)
            selected = unwrap(packet,"guarded",digest).decode()
            assert query["expected"] in selected and symbol(kind,key) in selected
            if reason.startswith("fallback"):
                assert selected==text and kind=="alias"
                fallbacks += int(doc>0)
            else:
                assert len(re.findall(r"^pub const CLUSTER_TOKEN_",selected,re.M))==3
            naive,_ = select(text,kind,key,False)
            assert (query["expected"] in naive)==(kind=="direct")
            if doc>0:
                keys.add((kind,key))
                answers.add(query["expected"])
            for bad in (packet[:-1],packet+b"extra",packet[:-1]+b"!"):
                try:
                    unwrap(bad,"guarded",digest)
                except ValueError:
                    continue
                raise AssertionError("bad packet")
    assert len(keys)==len(answers)==96 and fallbacks==6
    for text in (PREFIX+"pub const SERVICE_100: u32 = ROUTE_101;\n"*2,
                 PREFIX+"pub const SERVICE_100: u32 = ROUTE_101;\n",
                 PREFIX+"pub const SERVICE_100: u32 = ROUTE_101;\npub const ROUTE_101: u32 = ROUTE_101;\n"):
        assert select(text,"alias",100,True)[1].startswith("fallback")
    assert latency(dict(bytes=125000,requests=1,compute_ms=10),50)==50
    assert latency(dict(bytes=0,requests=0,compute_ms=10),50)==10
    from transformers import Qwen2Config,Qwen2ForCausalLM
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    cfg = Qwen2Config(vocab_size=97,hidden_size=64,intermediate_size=96,num_hidden_layers=3,
                      num_attention_heads=4,num_key_value_heads=2,head_dim=16)
    tiny = Qwen2ForCausalLM(cfg).eval()
    with torch.no_grad():
        quantize_spine_asym_4bit_inplace(tiny)
        ids = torch.randint(0,97,(1,18))
        raw = cache_tensors(tiny.model(input_ids=ids[:,:-1],use_cache=True).cache,3)
        direct = tiny(input_ids=ids,use_cache=False,logits_to_keep=1).logits
        repeated = [tiny(input_ids=ids[:,-1:],cache=fill_cache(raw,cfg),use_cache=True,logits_to_keep=1).logits
                    for _ in range(2)]
        assert torch.equal(*repeated) and torch.allclose(direct,repeated[0],atol=1e-5)
        packet,_ = old.encode(*raw,4)
        cache = fill_cache(old.reconstruct(old.receive(packet,"cpu")),cfg)
        assert cache.get_seq_length()==17 and raw[0].shape[-2]==17
    print("PASS 96 disjoint keys and answers, 48 two-hop aliases, six fallbacks, lossless 18-bit IDs, CRC, cold/hot cost")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=5704)
    parser.add_argument("--out",type=Path,default=Path("/tmp/mb057_r004.json"))
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    if args.smoke:
        smoke(args.seed)
    else:
        run(args.seed,args.out)
