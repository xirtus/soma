"""MB019/020/022 repair: pass-isolated 14B replay and live, predeclared routing.

Requires experiment_mb179_verified_math_code.py. No generated source is executed.
Native Q4 means simulated quantization of projection weights, with BF16 execution.
Run --self-test on CPU to compare cached replay against uncached recomputation.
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

import experiment_mb179_verified_math_code as bench

ARMS = ("stock", "orth", "affine", "transfer", "route")
PILOT = {"bits", "crt"}  # contains all overlapping prompts from MB179 seeds 179/188
BAND = (14,24)
BLEND = 0.85
CAL = (
    "Return a function checking if two strings are anagrams.",
    "Describe a safe algorithm for merging sorted lists.",
    "Find the volume of a sphere given its radius.",
    "How do I reverse a singly linked list?",
    "Calculate the hypotenuse of a right triangle.",
    "What is the derivative of a product of functions?",
    "Write a Python function for binary search.",
    "Given a file of sorted timestamps, count distinct days.",
)
HOLD = (
    "How do I normalize a three-dimensional vector?",
    "Explain line buffering in file I/O.",
    "How many seconds are there in 27 minutes?",
    "Find the index of the maximum item of a tuple.",
)


def route(prompt):
    # A prompt-length baseline only. No ground truth or per-task performance feature.
    return "affine" if len(prompt) >= 95 else "stock"


def schedule(seed):
    cases = bench.suite(seed)
    historical = {q["question"] for s in (179,188) for q in bench.suite(s)}
    for stage in ("pilot","validation"):
        group = [c for c in cases if (c["family"] in PILOT)==(stage=="pilot")]
        if stage=="validation" and any(c["question"] in historical for c in group):
            raise ValueError("validation prompt overlaps prior MB179 runs")
        for i,case in enumerate(group):
            # Balanced Latin rotation across 60 validation cases.
            k = i % len(ARMS)
            for arm in ARMS[k:]+ARMS[:k]:
                yield stage, case, arm


class Replay:
    """A single sequence only. Pass 1 lives in the model cache, pass 2 in a fresh cache."""
    def __init__(self, model, band, bridge):
        self.model, self.band, self.bridge = model, band, bridge
        self.second = DynamicCache(config=model.config)
        self.first = None
        self.running = False
        self.positions = 0
        self.calls = 0

    def __enter__(self):
        if self.calls:
            raise RuntimeError("reusing replay across sequences")
        self.handle = self.model.model.layers[self.band[1]-1].register_forward_hook(
            self.hook, with_kwargs=True)
        return self

    def __exit__(self, *exc):
        self.handle.remove()

    def hook(self, module, args, kwargs, out):
        if self.running:
            return
        self.running = True
        try:
            start, stop = self.band
            h = out[0] if isinstance(out,tuple) else out
            n = h.shape[1]
            kw = dict(kwargs)
            cache = kw.get("cache")
            if cache is not None:
                if self.first is None:
                    self.first = cache
                if (cache is not self.first or cache is self.second
                    or cache.get_seq_length(start)!=self.positions+n
                    or self.second.get_seq_length(start)!=self.positions):
                    raise RuntimeError("pass history misalignment")
                kw["cache"] = self.second
            elif kw.get("use_cache") or self.first is not None:
                raise RuntimeError("cache missing; expected Qwen2 Transformers 5.24 API")
            # Identical positions and causal mask, independent key/value history.
            h = self.bridge(h)
            for i in range(start,stop):
                layer_out = self.model.model.layers[i](h,*args[1:],**kw)
                h = layer_out[0] if isinstance(layer_out,tuple) else layer_out
            self.positions += n
            self.calls += 1
            return (h,*out[1:]) if isinstance(out,tuple) else h
        finally:
            self.running = False

    def proof(self, length):
        if self.first is None or self.positions!=length:
            raise RuntimeError("missing cached replay")
        start, stop = self.band
        extra = 0
        for i in range(len(self.model.model.layers)):
            inside = start<=i<stop
            if self.first.get_seq_length(i)!=length or self.second.get_seq_length(i)!=(length if inside else 0):
                raise RuntimeError(f"invalid KV timeline at layer {i}")
            if inside:
                for key in ("keys","values"):
                    first = getattr(self.first.layers[i],key)
                    second = getattr(self.second.layers[i],key)
                    if first.untyped_storage().data_ptr()==second.untyped_storage().data_ptr():
                        raise RuntimeError("aliased pass storage")
                    extra += second.numel()*second.element_size()
        return dict(history_each=length, steps=self.calls, extra_kv_bytes=extra,
                    independent_kv_layers=stop-start)


def fit(x, y, affine):
    """Fit Y -> X using rank-8 PCA and an orthogonal subspace transform."""
    x,y = x.float(),y.float()
    scale = ((x.square().mean(0)+1e-6)/(y.square().mean(0)+1e-6)).sqrt().clamp(.35,2.5) if affine else torch.ones_like(x[0])
    z = y*scale
    joint = torch.cat((x,z))
    basis = torch.linalg.svd(joint-joint.mean(0), full_matrices=False).Vh[:8].T.contiguous()
    u,_,vh = torch.linalg.svd((z@basis).T@(x@basis))
    delta = u@vh-torch.eye(8,device=x.device)
    bias = (x-z-((z@basis)@delta)@basis.T).mean(0) if affine else torch.zeros_like(x[0])

    def create(dtype, blend=BLEND):
        s,q,d,b = (t.to(dtype) for t in (scale,basis,delta,bias))
        def bridge(h):
            u = h*s
            return torch.lerp(h,u+((u@q)@d)@q.T+b,blend)
        return bridge
    return create


def compare_cached(model, ids, band, bridge):
    with Replay(model,band,bridge) as dual:
        cache = DynamicCache(config=model.config)
        split = ids.shape[1]-3
        parts = [ids[:,:split], *ids[:,split:].split(1,dim=1)]
        outputs = []
        for tokens in parts:
            outputs.append(model(input_ids=tokens,cache=cache,use_cache=True).logits[:,-1].float())
        proof = dual.proof(ids.shape[1])
    errors, agrees = [], []
    for i, got in enumerate(outputs):
        with Replay(model,band,bridge):
            ref = model(input_ids=ids[:,:split+i],use_cache=False).logits[:,-1].float()
        errors.append((ref-got).abs().max().item())
        agrees.append(bool(torch.equal(ref.argmax(-1),got.argmax(-1))))
    proof.update(max_logit_error=max(errors), top1_agreement=sum(agrees), comparisons=len(outputs))
    return proof


@torch.no_grad()
def self_test(seed):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    config = transformers.Qwen2Config(vocab_size=113, hidden_size=32, intermediate_size=64,
        num_hidden_layers=5, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, use_cache=True)
    config._attn_implementation = "eager"
    model = transformers.Qwen2ForCausalLM(config).eval()
    ids = torch.randint(3,110,(1,11))
    h = model.model(input_ids=ids,use_cache=False,output_hidden_states=True).hidden_states
    initial_hooks = tuple(model.model.layers[3]._forward_hooks)
    for affine in (False,True):
        bridge = fit(h[1][0],h[4][0],affine)(torch.float32)
        proof = compare_cached(model,ids,(1,4),bridge)
        if proof["max_logit_error"]>1e-5 or proof["top1_agreement"]!=4:
            raise AssertionError(proof)
        print("cache vs no-cache", affine, proof)
        with Replay(model,(1,4),bridge) as dual:
            generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                       max_new_tokens=4, min_new_tokens=4, do_sample=False)
            assert generated.shape[1]==15
            print("generate",dual.proof(14))
    schedule_rows = list(schedule(seed))
    assert len(schedule_rows)==360
    assert {route(c["question"]) for _,c,_ in schedule_rows}=={"stock","affine"}
    assert tuple(model.model.layers[3]._forward_hooks)==initial_hooks
    fixture = []
    for stage,case,arm in schedule_rows:
        chosen = route(case["question"]) if arm=="route" else arm
        fixture.append(dict(id=case["id"], chosen=chosen, arm=arm, passed=True, seconds=1.,
                            parsed=1, truncated=False, text=chosen))
    assert pilot_gate(summary(fixture[:60]))
    assert not pilot_gate(summary(fixture[:55]))
    metrics = {k:dict(l2=1.,cos=.8) for k in ("orth","affine","transfer")}
    tied = validation_gate(summary(fixture[60:]),metrics)
    assert tied["verdict"]=="KILL_FIXED" and not tied["MB019_live_route"]
    for row in [r for r in fixture[60:] if r["arm"]=="stock"][:6]:
        row["passed"] = False
    assert validation_gate(summary(fixture[60:]),metrics)["verdict"]=="KEEP_FIXED"
    next(r for r in fixture[60:] if r["arm"]=="route")["text"] = "mismatch"
    assert validation_gate(summary(fixture[60:]),metrics)["verdict"]=="INVALID"
    print("PASS",torch.__version__,transformers.__version__)

# Wave 20B / P7.1 equivalent fake-quant, stored as BF16 weights.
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


def collect(model, tok, strings):
    entries, exits = [], []
    for text in strings:
        ids = tok(text,return_tensors="pt").input_ids.cuda()
        states = model.model(input_ids=ids,use_cache=False,output_hidden_states=True).hidden_states
        entries.append(states[BAND[0]][0])
        exits.append(states[BAND[1]][0])
    return torch.cat(entries),torch.cat(exits)


def summary(rows):
    result = {}
    for arm in ARMS:
        records = [r for r in rows if r["arm"]==arm]
        n = len(records)
        good = sum(r["passed"] for r in records)
        elapsed = math.fsum(r["seconds"] for r in records)
        result[arm] = dict(n=n,hits=good,valid=sum(r["parsed"] is not None and not r["truncated"] for r in records),
                           truncated=sum(r["truncated"] for r in records),seconds=elapsed,
                           seconds_per_correct=elapsed/good if good else None,
                           replays=sum(r["chosen"]!="stock" for r in records))
    index = {(r["id"],r["arm"]):r for r in rows}
    routed = [r for r in rows if r["arm"]=="route"]
    result["route_output_mismatch"] = sum(r["text"]!=index[r["id"],r["chosen"]]["text"] for r in routed)
    pairs = [(r["passed"],index[r["id"],"affine"]["passed"]) for r in rows if r["arm"]=="stock"]
    wins = sum(b and not a for a,b in pairs)
    losses = sum(a and not b for a,b in pairs)
    result.update(fixed_wins=wins, fixed_losses=losses,
                  fixed_one_sided_p=sum(math.comb(wins+losses,i) for i in range(wins,wins+losses+1))/2**(wins+losses))
    return result


def pilot_gate(pilot):
    # Never promote a pilot result or use the pilot to choose an arm.
    return (all(pilot[a]["n"]==12 for a in ARMS) and pilot["stock"]["valid"]>=8
            and pilot["stock"]["hits"]>=1 and pilot["route_output_mismatch"]==0)


def validation_gate(s, metrics):
    if any(s[a]["n"]!=60 for a in ARMS) or s["route_output_mismatch"] or s["stock"]["valid"]<48:
        return {"verdict":"INVALID"}
    stock, orth, fixed, transfer, routed = [s[a] for a in ARMS]
    def cost(r):
        return r["seconds_per_correct"] or math.inf
    quality = (fixed["valid"]>=48 and fixed["hits"]>=stock["hits"]+6 and s["fixed_one_sided_p"]<.05)
    router = (min(stock["hits"],fixed["hits"])>0 and routed["valid"]>=48 and
              0<routed["replays"]<60 and routed["hits"]>=max(stock["hits"],fixed["hits"]) and
              cost(routed)<.95*min(cost(fixed),cost(stock)))
    affine = (fixed["hits"]>=stock["hits"] and fixed["valid"]>=48 and
              metrics["affine"]["l2"]<=.75*metrics["orth"]["l2"] and
              (fixed["hits"]>orth["hits"] or (fixed["hits"]==orth["hits"] and cost(fixed)<=cost(orth))))
    transfer_ok = (fixed["hits"]>=max(stock["hits"],1) and transfer["valid"]>=48 and
                   transfer["hits"]>=.95*fixed["hits"] and metrics["affine"]["cos"]>0 and
                   metrics["transfer"]["cos"]>=.98*metrics["affine"]["cos"])
    return dict(verdict="KEEP_FIXED" if quality else "KILL_FIXED", MB019_live_route=router,
                MB020_affine=affine,MB022_transfer=transfer_ok)


@torch.no_grad()
def run(seed,path):
    jobs = list(schedule(seed))
    torch.manual_seed(seed)
    tok = transformers.AutoTokenizer.from_pretrained(bench.MODEL)
    model = transformers.AutoModelForCausalLM.from_pretrained(bench.MODEL,dtype=torch.bfloat16).cuda().eval()
    rows = []
    record = dict(experiment="MB019_020_022_r002", seed=seed, model=bench.MODEL,
                  revision=getattr(model.config,"_commit_hash",None) or tok.init_kwargs.get("_commit_hash"),
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, transformers=transformers.__version__,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  verifier_sha256=hashlib.sha256(Path(bench.__file__).read_bytes()).hexdigest(),
                  band=BAND, rank=8, blend=BLEND, simulated_q4="P7.1 group64; BF16 storage and inference",
                  pilot_families=sorted(PILOT), interface="MB179 program", cap=bench.CAP,
                  route="affine if raw question length >=95 characters, else stock; live including tokenization",
                  primary="60 validation: >=48 valid affine, >=6 net wins vs stock and paired one-sided p<.05",
                  pilot="12 pilot: stock >=8 valid, >=1 hit, no routed output mismatch. Never choose arms.",
                  control="All arms same simulated Q4. Orth and affine calibrated Q4. Transfer calibrated BF16.",
                  verdict="INCOMPLETE", rows=rows)
    print(record,flush=True)
    bf16 = fit(*collect(model,tok,CAL),True)
    record["quantized_matrices"] = quantize_spine_asym_4bit_inplace(model,64)
    x,y = collect(model,tok,CAL)
    fits = {"affine":fit(x,y,True),"orth":fit(x,y,False),"transfer":bf16}
    a,b = collect(model,tok,HOLD)
    metrics, bridges = {}, {}
    for label,factory in fits.items():
        mapped = factory(torch.float32,blend=1.)(b.float())
        metrics[label] = dict(l2=(mapped-a.float()).norm(dim=-1).mean().item(),
                              cos=torch.nn.functional.cosine_similarity(mapped,a.float(),dim=-1).mean().item())
        bridges[label] = factory(model.dtype)
    record["heldout_geometry"] = metrics
    ids = tok("Can you compute the exact hypotenuse of this right triangle with side lengths 5 and 12?",return_tensors="pt").input_ids.cuda()
    proof = compare_cached(model,ids,BAND,bridges["affine"])
    record["proof"] = proof
    bench.save(path,record)
    print("A100 cached vs full-prefix proof",proof,metrics,flush=True)
    if not math.isfinite(proof["max_logit_error"]) or proof["top1_agreement"]<3:
        record["verdict"]="INVALID_CACHE_CHECK"
        bench.save(path,record)
        return
    eos = model.generation_config.eos_token_id
    stops = eos if isinstance(eos,(list,tuple)) else [eos]

    def predict(question, arm):
        torch.cuda.synchronize()
        start = time.perf_counter()
        chosen = route(question) if arm=="route" else arm
        chat = tok.apply_chat_template(bench.messages(question,"program"),tokenize=False,add_generation_prompt=True)
        inputs = tok(chat,return_tensors="pt",add_special_tokens=False).to("cuda")
        n = inputs.input_ids.shape[1]
        def generate():
            return model.generate(**inputs,do_sample=False,max_new_tokens=bench.CAP,use_cache=True,
                                  pad_token_id=tok.eos_token_id)
        dual = None
        if chosen=="stock":
            generated = generate()
        else:
            with Replay(model,BAND,bridges[chosen]) as dual:
                generated = generate()
        torch.cuda.synchronize()
        output = generated[0,n:].tolist()
        text = tok.decode(output,skip_special_tokens=True)
        parsed = bench.score(text,"program")
        elapsed = time.perf_counter()-start
        check = dual.proof(n+len(output)-1) if dual is not None else None
        return dict(arm=arm, chosen=chosen, seconds=elapsed,tokens=len(output),prompt_tokens=n,
                    text=text, truncated=len(output)==bench.CAP and output[-1] not in stops, cache=check,**parsed)

    for arm in ARMS:
        predict("Calculate 57 times 8.",arm)
    for stage,case,arm in jobs:
        row = predict(case["question"],arm)
        row.update(case, stage=stage, passed=row["parsed"]==case["expected"] and not row["truncated"])
        rows.append(row)
        print(len(rows),stage,case["id"],arm,row["passed"],row["tokens"],round(row["seconds"],2),flush=True)
        if len(rows)==60:
            record["pilot_summary"] = summary(rows)
            if not pilot_gate(record["pilot_summary"]):
                record["verdict"]="INVALID_PILOT"
                bench.save(path,record)
                print(record["verdict"],record["pilot_summary"],flush=True)
                return
            print("PILOT PASSED",record["pilot_summary"],flush=True)
        bench.save(path,record)
    validation = summary(rows[60:])
    record["validation_summary"] = validation
    record.update(validation_gate(validation,metrics))
    bench.save(path,record)
    print(validation,record["verdict"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=1902)
    parser.add_argument("--out",type=Path,default=Path("/tmp/mb019_r002.json"))
    parser.add_argument("--self-test",action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test(args.seed)
    else:
        run(args.seed,args.out)
