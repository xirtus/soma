"""MB-172_r002. Greedy window parity before accepting a parallel speed claim.

Fixed 32-token continuation microbenchmark. No early EOS and no semantic score.
The historical four full Jacobi updates are compared with cached AR and a sliding
window accepting only the longest jointly verified batch prefix plus one token.
Timings include model prefill, draft work, cache crops and synchronization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

import torch

MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
CAP = 32
BATCHES = (1, 4, 16, 64)
ARMS = ("ar", "four_updates", "verified8")
TEMPLATES = {
    "rust": "// Return the first index where two slices differ, if any. Test case {a}.\n"
            "pub fn first_diff_{a}(left: &[u8], right: &[u8]) -> Option<usize> {{\n",
    "arithmetic": "Question {a}: There are {a} blue, {b} green, and {c} red tiles. "
                  "How many pairs of distinct colors can we choose? Show the calculation.\nAnswer:",
    "copy": "Reproduce the entire row below without change.\n"
            "SENSOR_{a},station_{b},left,{c},north,epoch,{a},station_{b},right,{c},south,epoch\n"
            "Reproduction:\nSENSOR_",
    "python": "# Complete a generator for unique strings, preserving order. Sample {a}.\n"
              "def unique_{a}(items):\n    seen = set()\n",
}


def prompts(seed):
    rng = random.Random(seed)
    for b in BATCHES:
        for family, template in TEMPLATES.items():
            for rep in range(4 if b == 1 else 1):
                nums = rng.sample(range(101, 999), b*3)
                inputs = [template.format(a=a, b=y, c=z) for a,y,z in zip(nums[::3],nums[1::3],nums[2::3])]
                order = list(ARMS)
                rng.shuffle(order)
                yield b,family,rep,inputs,order


def ar(model, x, n):
    out = model(input_ids=x, use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    tokens = [out.logits[:, -1:].argmax(-1)]
    for _ in range(1,n):
        out = model(input_ids=tokens[-1], past_key_values=cache, use_cache=True, logits_to_keep=1)
        tokens.append(out.logits[:, -1:].argmax(-1))
    return torch.cat(tokens,1), [1]*n


def four_updates(model, x, n, steps=4):
    block = x.new_zeros((len(x),n))
    for _ in range(steps):
        out = model(input_ids=torch.cat((x,block),1), use_cache=False, logits_to_keep=n+1)
        block = out.logits[:,:-1].argmax(-1)
        del out
    return block, [n]*steps


def certified_span(guess, pred):
    # Logits j are conditioned on the known last token and guess[0:j].
    # Even a mismatch has one valid next token. Consumers never use logits
    # to the right of the first mismatch in any member of the batch.
    assert pred.size(1)==guess.size(1)+1
    matching = guess.eq(pred[:,:-1]).all(0).long()
    return int(matching.cumprod(0).sum().item()) + 1


def verified(model, x, n, width=8):
    out = model(input_ids=x,use_cache=True,logits_to_keep=1)
    cache = out.past_key_values
    parts = [out.logits[:, -1:].argmax(-1)]
    spans = [1]
    count = 1
    draft = x.new_zeros(len(x), width-1)
    while count < n:
        w = min(width,n-count)
        guess = draft[:,:w-1]
        ids = torch.cat((parts[-1][:,-1:],guess),1)
        out = model(input_ids=ids, past_key_values=cache,use_cache=True,logits_to_keep=w)
        pred = out.logits.argmax(-1)
        accepted = certified_span(guess,pred)
        parts.append(pred[:,:accepted])
        spans.append(accepted)
        if accepted < w:
            cache.crop(accepted-w)
        count += accepted
        if cache.get_seq_length()!=x.size(1)+count-1:
            raise AssertionError("KV history does not equal committed prefix")
        # The discarded tail is a proposal for the same absolute positions
        # in the next iteration. It may be wrong and gets verified again.
        draft = torch.nn.functional.pad(pred[:,accepted:], (0, width-1-(w-accepted)))
    return torch.cat(parts,1), spans


RUN = dict(ar=ar,four_updates=four_updates,verified8=verified)


def summary(rows):
    metrics = {}
    for b in BATCHES:
        cases = [r for r in rows if r["batch"]==b]
        if not cases:
            continue
        metrics[str(b)] = {}
        for arm in ARMS:
            data = [r["measure"][arm] for r in cases]
            times = [v["ms"] for v in data]
            ratios = [r["measure"]["ar"]["ms"]/r["measure"][arm]["ms"] for r in cases]
            total = sum(times)
            metrics[str(b)][arm] = dict(
                examples=b*len(cases), exact=sum(v["exact"] for v in data),
                mean_tokens_equal=sum(v["token_hits"] for v in data)/(b*len(cases)),
                median_ms=statistics.median(times), aggregate_ms=total,
                aggregate_speedup=sum(r["measure"]["ar"]["ms"] for r in cases)/total,
                median_ratio=statistics.median(ratios), peak_bytes=max(v["peak_bytes"] for v in data),
                calls=sum(len(v["steps"]) for v in data),
                exact_sequences_per_sec=sum(v["exact"] for v in data)*1000/total)
    return metrics


def decision(metrics):
    if set(metrics)!=set(map(str, BATCHES)):
        return "INCOMPLETE"
    return {arm: ("KEEP" if all(m[arm]["exact"]==m[arm]["examples"] for m in metrics.values())
                  and min(metrics["1"][arm]["aggregate_speedup"],metrics["1"][arm]["median_ratio"])>=1.15
                  else "KILL") for arm in ARMS[1:]}


@torch.inference_mode()
def run(seed, path):
    import transformers
    from experiment_p7_1_rustc_cartridge_export import quantize_spine_asym_4bit_inplace
    torch.manual_seed(seed)
    tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL)
    model = transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16).cuda().eval()
    matrices = quantize_spine_asym_4bit_inplace(model)
    rows = []
    report = dict(experiment="MB-172_r002", model=MODEL, seed=seed, gpu=torch.cuda.get_device_name(),
                  revision=getattr(model.config,"_commit_hash",None), dtype=str(model.dtype),
                  transformers=transformers.__version__, torch=torch.__version__, sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  quantization="P7 group64 asymmetric simulated Q4 reconstructed to BF16",
                  matrices=matrices, common_cap=CAP, rows=rows, verdict="INCOMPLETE",
                  gate="All windows exact on all batch sizes and >=1.15x batch-one median and aggregate speed. No semantic claim.")
    warmed = set()
    for b,family,rep,inputs,order in prompts(seed):
        ids = tokenizer(inputs,add_special_tokens=False,return_tensors="pt").input_ids.cuda()
        if b not in warmed:
            for f in RUN.values():
                f(model,ids,CAP)
            warmed.add(b)
        sample = dict(batch=b,family=family,rep=rep,prompts=inputs,order=order,measure={})
        outputs = {}
        for arm in order:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            result, steps = RUN[arm](model, ids, CAP)
            torch.cuda.synchronize()
            ms = (time.perf_counter()-t0)*1000
            sample["measure"][arm] = dict(ms=ms, peak_bytes=torch.cuda.max_memory_allocated(), steps=steps)
            outputs[arm]=result.cpu()
        for arm,output in outputs.items():
            eq = output==outputs["ar"]
            sample["measure"][arm].update(token_hits=int(eq.sum()), exact=int(eq.all(1).sum()),
                prefix=eq.long().cumprod(1).sum(1).tolist(), ids=output.tolist())
        rows.append(sample)
        report["summary"]=summary(rows)
        if len(rows)==len(list(prompts(seed))):
            report["verdict"]=decision(report["summary"])
        tmp=path.with_suffix(".partial")
        tmp.write_text(json.dumps(report,allow_nan=False))
        tmp.replace(path)
        print(len(rows),family,b,[(a,sample["measure"][a]["exact"],round(sample["measure"][a]["ms"])) for a in ARMS],flush=True)
    print(report["verdict"],flush=True)


@torch.inference_mode()
def smoke():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.set_num_threads(1)
    torch.manual_seed(172002)
    model=Qwen2ForCausalLM(Qwen2Config(vocab_size=64, hidden_size=48, intermediate_size=96,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128)).eval()
    guess=torch.tensor([[1,2,3],[1,2,9]])
    pred=torch.tensor([[1,2,3,4],[1,2,3,4]])
    assert certified_span(guess,pred)==3
    assert certified_span(guess[:1],pred[:1])==4
    for b, n in ((1,1),(1,7),(2,17),(4,32)):
        x=torch.randint(0,64,(b,9))
        expected,_=ar(model,x,n)
        legacy,_=four_updates(model,x,n)
        assert torch.equal(legacy[:,:min(n,4)],expected[:,:min(n,4)])
        jacobi,_=four_updates(model,x,n,steps=n)
        assert torch.equal(jacobi,expected)
        for width in (1,3,8):
            got,spans=verified(model,x,n,width)
            assert sum(spans)==n and torch.equal(got,expected)
    assert len(list(prompts(172002)))==28
    assert decision({})=="INCOMPLETE"
    print("CPU_PASS: 12 cached verifier cases, full-convergence and four-token prefix checks")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,default=172002)
    ap.add_argument("--out",type=Path,default=Path("/tmp/mb172_r002_results.json"))
    ap.add_argument("--self-test",action="store_true")
    args=ap.parse_args()
    smoke() if args.self_test else run(args.seed,args.out)
