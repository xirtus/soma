"""G149/MB-118 r002. Classification of five fields in a finite kernel specification grammar.

This is distinct from the journal's Track L NCM baseline. No execution, code
generation, language discovery, tokenizer replacement or network speed claim.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
import statistics
import time

MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
REVISION = "488639f1ff808d1d3d0ba301aef8c11461451ec5"
ORIGINAL = "19f9d1152989106d1e431538523ac8348e58704b11bbf804bc8a5890689a7550"
RAW = "d56874ec3688d12bbd5375fb15cd846e60d9ec9e09f95a7f736bea2ca60c55df"
AXES = (("gain","clamp","relu","lerp","mix","rms"),("f32","f64","i32","u8"),
        ("inplace","pure"),("checked","unchecked"),("rust_wasm","cuda_kernel"))
SIZES = tuple(map(len,AXES))
DOMAIN = tuple(itertools.product(*(range(n) for n in SIZES)))
SEEDS = (42,314,2718)
FORMATS = ("original","reordered","terse")
SPLITS = ("seed42","pair")
PRIMARY = (32,64)
EPOCHS = 250
REPEATS = 3
GATE = ("Descriptive reproduction at seed 42 on the old split, not an independent confirmation. "
        "Transfer requires 46/48 or more exact tuples at both 32 and 64 bytes for each of three "
        "training seeds and each surface on the pair holdout. Require all wire roundtrips, "
        "no float-vs-byte classification change and at most 2/48 after cyclic packet shuffle. "
        "One-byte public grammar and learned controls are separate. Never claim compression "
        "advantage over the fixed public grammar or replace generation with a virtual token.")


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def wire(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def labels(split):
    if split=="seed42":
        rows = list(DOMAIN)
        random.Random(42).shuffle(rows)
        return rows[:144],rows[144:]
    check(split=="pair","invalid split")
    held = {(i,(i+1)%4) for i in range(6)}
    train = [c for c in DOMAIN if c[:2] not in held]
    test = [c for c in DOMAIN if c[:2] in held]
    random.Random(118002).shuffle(train)
    random.Random(118003).shuffle(test)
    return train,test


def fields(c):
    check(len(c)==5 and all(type(v) is int and 0<=v<n for v,n in zip(c,SIZES)),"bad tuple")
    return tuple(AXES[i][v] for i,v in enumerate(c))


def render(c,surface):
    op,dt,mode,edge,tgt = fields(c)
    if surface=="original":
        return (f"Synthesize a deterministic high-performance `{tgt}` numerical kernel implementing the `{op}` "
                f"operator over contiguous `{dt}` memory buffers using `{mode}` buffer semantics with `{edge}` "
                f"boundary validation and zero dynamic heap allocations.")
    if surface=="reordered":
        return (f"Use {edge} bounds and {mode} storage. For contiguous arrays of {dt}, "
                f"implement {op} on {tgt}. Allocate no heap memory.")
    check(surface=="terse","surface")
    return f"{dt} | {op} | {tgt} | {edge} | {mode}"


# This public-schema parser sees only the text. No table of generated cases,
# case positions, train labels, target order or held-out templates is used.
LEXICON = {value:(axis,j) for axis,values in enumerate(AXES) for j,value in enumerate(values)}


def parse(text):
    slots = [None]*len(AXES)
    for token in re.findall("[A-Za-z0-9_]+",text):
        if token in LEXICON:
            axis,j = LEXICON[token]
            check(slots[axis] is None,"duplicated or conflicting field")
            slots[axis] = j
    check(None not in slots,"missing field")
    return tuple(slots)


def pack(c):
    fields(c)
    code = 0
    for value,n in zip(c,SIZES):
        code = code*n+value
    return bytes([code])


def unpack(blob):
    check(type(blob) is bytes and len(blob)==1 and blob[0]<len(DOMAIN),"reserved or malformed packet")
    code = blob[0]
    out = []
    for n in reversed(SIZES):
        code,k = divmod(code,n)
        out.append(k)
    return tuple(reversed(out))


def specs():
    for split in SPLITS:
        for seed in SEEDS:
            widths = (8,16,32,64,128) if split=="seed42" and seed==42 else PRIMARY
            for width in (1,*widths):
                yield split,seed,width


def fixture():
    result = {}
    for split in SPLITS:
        train,test = labels(split)
        check(len(train)==144 and len(test)==48 and set(train).isdisjoint(test)
              and set(train+test)==set(DOMAIN),"coverage")
        if split=="pair":
            check({c[:2] for c in train}.isdisjoint(c[:2] for c in test),"pair leak")
        stats = {}
        for fmt in FORMATS:
            texts = [render(c,fmt) for c in test]
            stats[fmt]=dict(sha256=sha(wire(texts)),mean_bytes=statistics.mean(len(t.encode()) for t in texts))
        result[split] = dict(train=sha(wire(train)),test=sha(wire(test)),surfaces=stats,
                             held_out_pairs=sorted([list(p) for p in {c[:2] for c in test}-{c[:2] for c in train}]))
    return result


def score(gold,preds):
    check(len(gold)==len(preds)==48,"test count")
    for c in preds:
        fields(c)
    return dict(n=len(gold),correct=sum(a==tuple(b) for a,b in zip(gold,preds)),
                axis_correct=[sum(a[i]==b[i] for a,b in zip(gold,preds)) for i in range(5)])


def dictionary(texts):
    return [pack(parse(t)) for t in texts]


def compact(predictions):
    return [pack(c) for c in predictions]


def hard_receiver(blobs):
    return [unpack(blob) for blob in blobs]


def int8_packets(q,width):
    import torch
    check(q.ndim==2 and q.shape[1]==width,"wrong latent size")
    # A true cast, GPU -> CPU copy and owned immutable bytes.
    payload = q.to(torch.int8).contiguous().cpu().numpy().tobytes()
    return [payload[i:i+width] for i in range(0,len(payload),width)]


def read_packets(packets,width):
    import torch
    check(width in (8,16,32,64,128) and packets and
          all(type(x) is bytes and len(x)==width and b"\x80" not in x for x in packets),"bad int8 packet")
    return torch.frombuffer(bytearray(b"".join(packets)),dtype=torch.int8).reshape(len(packets),width).float()


def build(dim,width):
    import torch
    from torch import nn
    class Protocol(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(nn.Linear(dim,256),nn.GELU())
            if width!=1:
                self.enc.append(nn.Linear(256,width))
                self.dec = nn.Sequential(nn.Linear(width,256),nn.GELU())
            self.heads = nn.ModuleList(nn.Linear(256,k) for k in SIZES)

        def forward(self,h):
            z = self.enc(h)
            if width==1:
                return [head(z) for head in self.heads],None
            scaled = z.tanh()*127.
            q = scaled+(scaled.round()-scaled).detach()
            x = self.dec(q/127.)
            return [head(x) for head in self.heads],q
    return Protocol()


def predictions(logits):
    import torch
    return [tuple(c) for c in torch.stack([x.argmax(-1) for x in logits],-1).cpu().tolist()]


def fit(h,train,seed,width):
    import torch
    from torch.nn.functional import cross_entropy
    check(len(train)==len(h)==144,"training split")
    torch.manual_seed(seed+width)
    model = build(h.shape[1],width).to(h.device)
    y = torch.tensor(train,device=h.device)
    mu = h.mean(0,keepdim=True)
    sd = h.std(0,keepdim=True).clamp(min=1e-5)
    inputs = (h-mu)/sd
    opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.0001)
    for _ in range(EPOCHS):
        logits,_ = model(inputs)
        loss = sum(cross_entropy(lg,y[:,i]) for i,lg in enumerate(logits))
        opt.zero_grad()
        loss.backward()
        opt.step()
    check(math.isfinite(loss.item()),"training loss")
    return model.eval(),mu,sd,loss.item()


def serialize_receiver(model,width):
    if width==1:
        return {}
    # Save receiver weights only, so audit can decode actual stored byte
    # strings without any sender, Qwen checkpoint, label or training data.
    return {k:base64.b64encode(v.detach().cpu().contiguous().numpy().tobytes()).decode()
            for k,v in model.state_dict().items() if not k.startswith("enc.")}


def receiver(width,weights):
    import torch
    from torch import nn
    if width==1:
        check(not weights,"unexpected one-byte weights")
        return hard_receiver
    dec=nn.Sequential(nn.Linear(width,256),nn.GELU())
    heads=nn.ModuleList(nn.Linear(256,k) for k in SIZES)
    net=nn.ModuleDict(dict(dec=dec,heads=heads))
    check(set(weights)==set(net.state_dict()),"receiver keys")
    params = {}
    for k,v in net.state_dict().items():
        raw = base64.b64decode(weights[k],validate=True)
        check(len(raw)==v.numel()*4,"receiver weight size")
        params[k] = torch.frombuffer(bytearray(raw),dtype=torch.float32).reshape(v.shape)
        check(torch.isfinite(params[k]).all().item(),"receiver weights")
    net.load_state_dict(params)
    net.eval()
    @torch.inference_mode()
    def decode(packets):
        x = dec(read_packets(packets,width)/127.)
        return predictions([head(x) for head in heads])
    return decode


def sender(model,width,h):
    if width==1:
        return compact(predictions(model(h)[0]))
    q = (model.enc(h).tanh()*127.).round()
    return int8_packets(q,width)


def metrics(gold,packets,decode,reference=None):
    preds = decode(packets)
    shuffled = decode(packets[1:]+packets[:1])
    result = score(gold,preds)
    return dict(result,packets=base64.b64encode(b"".join(packets)).decode(),
                predictions=preds,distinct_packets=len(set(packets)),
                rotated_correct=score(gold,shuffled)["correct"],
                original_logits_disagreement=(sum(a!=tuple(b) for a,b in zip(preds,reference,strict=True))
                                              if reference is not None else None))


def query(host,tok,text):
    batch = tok(text,return_tensors="pt").to(host.device)
    output = host.model(**batch,output_hidden_states=True,use_cache=False)
    return output.hidden_states[18].float().mean(1),batch["input_ids"].shape[1]


def extract(host,tok,texts):
    import torch
    with torch.no_grad():
        features,lengths=zip(*(query(host,tok,t) for t in texts))
        return torch.cat(features),list(lengths)


def timed(fn,gpu):
    import torch
    if gpu:
        torch.cuda.synchronize()
    t = time.perf_counter_ns()
    out = fn()
    if gpu:
        torch.cuda.synchronize()
    return out,(time.perf_counter_ns()-t)/1e6


def latency(texts,exchange,gpu):
    # One synchronous request at a time. Include displayable audit tuple in all arms.
    def one(t):
        return "|".join(fields(exchange(t)))
    one(texts[0])
    times = []
    outputs = []
    emitted = []
    for _ in range(REPEATS):
        result = []
        durations = []
        for text in texts:
            decoded,ms = timed(lambda:one(text),gpu)
            result.append(decoded)
            durations.append(ms)
        emitted.append(result)
        outputs.append(sha(wire(result)))
        times.append(durations)
    flat = sorted(sum(times,[]))
    return dict(ms=times,median_ms=statistics.median(flat),p95_ms=flat[math.ceil(.95*len(flat))-1],
                emitted=emitted,outputs_sha256=outputs)


def positives(cases):
    return sha(wire(["|".join(fields(c)) for c in cases]))


def latency_stats(timing,gold,predictions):
    decoded = timing["emitted"]
    check(len(decoded)==len(timing["ms"])==REPEATS and
          all(len(t)==12 and all(0<v<math.inf for v in t) for t in timing["ms"]) and
          all(len(r)==12 for r in decoded) and timing["outputs_sha256"]==[sha(wire(r)) for r in decoded],"timing")
    targets = ["|".join(fields(c)) for c in gold[:12]]
    batch = ["|".join(fields(c)) for c in predictions[:12]]
    return dict(correct_per_12=[sum(a==b for a,b in zip(r,targets)) for r in decoded],
                changes_vs_batch=[sum(a!=b for a,b in zip(r,batch)) for r in decoded])


def gate(rows):
    expected = list(specs())
    check([(r["split"],r["seed"],r["width"]) for r in rows]==expected,"missing run")
    subsets = {}
    for split in SPLITS:
        for fmt in FORMATS:
            for width in PRIMARY:
                results = [r["scores"][fmt] for r in rows if r["split"]==split and r["width"]==width]
                subsets[f"{split}/{fmt}/{width}"] = dict(
                    correct=[s["correct"] for s in results],
                    passed=all(s["correct"]>=46 and s["rotated_correct"]<=2 and
                               s["original_logits_disagreement"]==0 for s in results))
    return dict(groups=subsets,paired_transfer=all(s["passed"] for k,s in subsets.items() if k.startswith("pair/")),
                compression_over_schema=False)


def audit(report):
    import torch
    torch.set_num_threads(1)
    check(report["complete"] and report["runner_sha256"]==sha(Path(__file__).read_bytes()) and
          report["model"]==MODEL and report["revision"]==REVISION and report["fixture"]==fixture()
          and report["gate"]==GATE,"report identity")
    for split in SPLITS:
        _,gold = labels(split)
        for fmt in FORMATS:
            texts = [render(c,fmt) for c in gold]
            expected = metrics(gold,dictionary(texts),hard_receiver)
            recorded = report["controls"][split][fmt]
            check(wire(expected)==wire(recorded["score"]) and expected["correct"]==48 and
                  expected["rotated_correct"]==0 and recorded["latency"]["outputs_sha256"]==[positives(gold[:12])]*REPEATS,
                  "grammar control failed")
    check(gate(report["runs"])==report["decision"],"gate")
    changes = []
    for row in report["runs"]:
        width = row["width"]
        decode = receiver(width,row["decoder"])
        _,gold = labels(row["split"])
        for fmt in FORMATS:
            result = row["scores"][fmt]
            buf = base64.b64decode(result["packets"],validate=True)
            check(len(buf)==48*width,"wire length")
            packets = [buf[i:i+width] for i in range(0,len(buf),width)]
            check(sha(buf)==result["wire_sha256"],"payload drift")
            proof = metrics(gold,packets,decode,row["float_prediction"][fmt])
            for k,v in proof.items():
                if wire(result[k])!=wire(v):
                    changes.append([row["split"],row["seed"],width,fmt,k])
            if "latency" in result:
                check(latency_stats(result["latency"],gold,result["predictions"])==result["live_comparison"],"latency result")
    check(not changes,f"receiver replay differs {changes[:6]}")
    return report["decision"]


def save(path,report):
    temp = path.with_suffix(".partial")
    temp.write_bytes(wire(report)+b"\n")
    temp.replace(path)


def run(path):
    import torch
    import transformers
    start = time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    check(torch.cuda.is_available(),"CUDA required for historical replication")
    tok = transformers.AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
    host = transformers.AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,local_files_only=True,
            dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa").eval().requires_grad_(False)
    check(host.config.hidden_size==2048 and getattr(host.config,"_commit_hash",None) in (None,REVISION),"host shape")
    torch.cuda.synchronize()
    report = dict(id="MB118_r002_G149",model=MODEL,revision=REVISION,runner_sha256=sha(Path(__file__).read_bytes()),
        historical_source=ORIGINAL,historical_results=RAW,complete=False,fixture=fixture(),gate=GATE,
        host_hidden=host.config.hidden_size,layer=18,setup_s=time.perf_counter()-start,
        host_parameter_bytes=sum(p.numel()*p.element_size() for p in host.parameters()),
        host_parameters=sum(p.numel() for p in host.parameters()),gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),transformers=transformers.__version__,backend="sdpa",host_dtype=str(host.dtype),
        domain_size=len(DOMAIN),uniform_bits=math.log2(len(DOMAIN)),lexicon_bytes=len(wire(AXES)),controls={},
        runs=[],scope="Closed grammar, fully lexical fields. Pair holdout excludes six op/dtype pairs. "
        "Training sees original wording only. Seeds and surface variants are correlated. A tuple is "
        "the complete classification target. B means payload bytes. Common schema, framing and any "
        "network cost excluded. Timings cover tokenization, full frozen backbone (no LM head), mean "
        "pool, normalization, learned coding, device-to-host bytes and independent CPU tuple audit. "
        "Measured at batch one for seed 42 pair holdout, first 12 per format; setup and training separate.")
    save(path,report)
    for split in SPLITS:
        train,gold = labels(split)
        train_text = [render(c,"original") for c in train]
        (features,train_lens),train_ms = timed(lambda:extract(host,tok,train_text),True)
        report["controls"][split] = {}
        tests = {}
        for fmt in FORMATS:
            texts = [render(c,fmt) for c in gold]
            (hidden,lens),ex_ms = timed(lambda:extract(host,tok,texts),True)
            tests[fmt] = texts,hidden
            symbolic = metrics(gold,dictionary(texts),hard_receiver)
            check(symbolic["correct"]==48 and symbolic["rotated_correct"]==0,"symbolic control")
            report["controls"][split][fmt] = dict(score=symbolic,mean_tokens=statistics.mean(lens),
                extraction_ms=ex_ms,wire_bytes=1,latency=latency(texts[:12],lambda t:unpack(pack(parse(t))),False))
        for subset,seed,width in specs():
            if subset!=split:
                continue
            (model,mu,sd,loss),fit_ms = timed(lambda:fit(features,train,seed,width),True)
            weights = serialize_receiver(model,width)
            decode = receiver(width,weights)
            enc = sum(p.numel() for k,p in model.named_parameters() if width==1 or k.startswith("enc."))
            dec = sum(p.numel() for p in model.parameters())-enc
            row = dict(split=split,seed=seed,width=width,epochs=EPOCHS,train_nll_sum=loss,fit_ms=fit_ms,
                train_features_ms=train_ms,train_mean_tokens=statistics.mean(train_lens),
                protocol="learned categorical sender" if width==1 else "int8 STE",
                encoder_parameters=enc,encoder_bytes=4*enc,normalization_bytes=8*mu.numel(),
                receiver_parameters=dec,receiver_bytes=4*dec,decoder=weights,scores={},float_prediction={})
            with torch.no_grad():
                for fmt,(texts,h) in tests.items():
                    x = (h-mu)/sd
                    logits,q = model(x)
                    baseline = predictions(logits)
                    row["float_prediction"][fmt] = baseline
                    packets = sender(model,width,x)
                    check(all(type(p) is bytes and len(p)==width for p in packets),"packet size")
                    if width!=1:
                        check(torch.equal(read_packets(packets,width),q.cpu()),"int8 reconstruction drift")
                    result = metrics(gold,packets,decode,baseline)
                    result.update(wire_sha256=sha(b"".join(packets)),
                            ratio_vs_text=report["fixture"][split]["surfaces"][fmt]["mean_bytes"]/width)
                    if split=="pair" and seed==42 and width in (1,32,64):
                        def exchange(text):
                            features_one,_ = query(host,tok,text)
                            return decode(sender(model,width,(features_one-mu)/sd))[0]
                        result["latency"] = latency(texts[:12],exchange,True)
                        result["live_comparison"] = latency_stats(result["latency"],gold,result["predictions"])
                    row["scores"][fmt] = result
            report["runs"].append(row)
            save(path,report)
            print(split,seed,width,{f:r["correct"] for f,r in row["scores"].items()},round(fit_ms),flush=True)
    report.update(complete=True,decision=gate(report["runs"]),elapsed_s=time.perf_counter()-start,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    save(path,report)
    print(report["decision"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out",type=Path)
    group.add_argument("--verify",type=Path)
    args = parser.parse_args()
    if args.verify:
        print(audit(json.loads(args.verify.read_bytes())))
    else:
        run(args.out)
