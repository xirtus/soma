"""Offline r006 diagnosis. No generated code execution, benchmark selection or model use.

Run: python3 -B diagnose_mb060_r006.py [--out a-new-report.json]
The archived Rust sandbox decisions are observations, not independently recompiled here.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import experiment_mb060_r004_decimal as old

ROOT=Path(__file__).resolve().parent/"colab_20261214"
GAIN="decimal_gain8"
FEEDBACK="decimal_feedback"


def check(ok,label):
    if not ok:raise ValueError(label)


def read(folder):
    raw=(folder/"result.json").read_bytes()
    report=json.loads(raw)
    receipt=json.loads((folder/"receipt.json").read_bytes())
    job=json.loads((folder/"job.json").read_bytes())
    check(receipt["complete"] is True and receipt["code"]==0 and receipt["job"]==job["id"]==folder.name
          and sha256(raw).hexdigest()==receipt["output_hashes"]["result.json"]
          and report["suite_hash"]==old.suite_hash() and report["generation_complete"] is True,"receipt or suite")
    return report,sha256(raw).hexdigest()


def scores(folder,raw,raw_hash):
    scored=json.loads((folder/"scored.json").read_bytes())
    check(scored["verified"] is True and scored["raw_sha256"]==raw_hash,"unlinked scores")
    rows={}
    for label,arm in raw["arms"].items():
        rows[label]=scored["arms"][label]["rows"]
        for task,x,y in zip(old.tasks(),arm["rows"],rows[label],strict=True):
            check(task.task_id==x["task_id"] and task.kind==x["kind"] and type(y["passed"]) is bool and
                  all(x[key]==y[key] for key in ("task_id","kind","tier","text","tokens","at_cap","wall_s"))
                  and x["at_cap"]==(x["tokens"]==old.CAP),"score linkage")
            if task.kind=="math":
                check(y["passed"]==old.gate.verify_task(task,x["text"]).passed,"math mismatch")
    return rows


def performance(rows):
    result={}
    for label,answers in rows.items():
        hits=[x for x in answers if x["passed"]]
        complete=[x for x in hits if not x["at_cap"]]
        wall=math.fsum(x["wall_s"] for x in answers)
        result[label]=dict(n=len(answers),hits=len(hits),uncapped_passes=len(complete),
            capped_passes=[x["task_id"] for x in hits if x["at_cap"]],
            rust_hits=sum(x["kind"]=="rust" for x in hits),
            rust_failures=dict(Counter(x["reason"] for x in answers if x["kind"]=="rust" and not x["passed"])),
            seconds=wall,seconds_per_hit=wall/len(hits) if hits else None,
            seconds_per_uncapped_hit=wall/len(complete) if complete else None)
    for exclude in (False,True):
        gains,losses=[],[]
        def passed(x):return x["passed"] and not (exclude and x["at_cap"])
        for a,b in zip(rows[GAIN],rows[FEEDBACK],strict=True):
            if passed(a)!=passed(b):
                (gains if passed(b) else losses).append(a["task_id"])
        result["uncapped_pairs" if exclude else "primary_pairs"]=dict(gains=gains,losses=losses)
    return result


def losses(raw):
    all_samples=[]
    domains={}
    def aggregate(items):
        total=sum(x["tokens"] for x in items)
        def token_nll(a):
            return math.fsum(x["tokens"]*x[a] for x in items)/total
        return dict(n=len(items),tokens=total,lower_nll_count=sum(t[GAIN]>t[FEEDBACK] for t in items),
                    token_nll={a:token_nll(a) for a in ("bf16",GAIN,FEEDBACK)},
                    macro_ppl_pct=100*math.expm1(statistics.mean(t[FEEDBACK]-t[GAIN] for t in items)),
                    token_ppl_pct=100*math.expm1(token_nll(FEEDBACK)-token_nll(GAIN)))
    for name,samples in raw["held_out"].items():
        data=[]
        for key in samples:
            v={a:raw["arms"][a]["ppl"][name]["samples"][key] for a in ("bf16",GAIN,FEEDBACK)}
            n=v[GAIN]["tokens"]
            check(n>0 and all(t["tokens"]==n and 0<t["nll"]<100 for t in v.values()),"bad loss")
            data.append(dict(name=key,tokens=n,**{a:t["nll"] for a,t in v.items()}))
        domains[name]=dict(**aggregate(data),samples=data)
        all_samples.extend(data)
    return dict(all=aggregate(all_samples),domains=domains)


def crossing(fit,iso):
    # q is a share of *baseline error energy*. It is NOT a fraction of input tokens.
    check(0<=fit<1<=iso,"unexpected error direction")
    return (iso-1)/(iso-fit)


def errors(raw):
    groups={}
    items=raw["calibration_errors"]
    check(len(items)==336,"incomplete calibration")
    def aggregate(data):
        def ratio(k):
            return math.fsum(t[FEEDBACK][k] for t in data)/math.fsum(t[GAIN][k] for t in data)
        a,b=ratio("output_sse"),ratio("weight_sse")
        q=[crossing(t[FEEDBACK]["output_sse"]/t[GAIN]["output_sse"],
                    t[FEEDBACK]["weight_sse"]/t[GAIN]["weight_sse"]) for t in data]
        return dict(n=len(data),fit_ratio=a,isotropic_ratio=b,pooled_break_even_error_share=crossing(a,b),
                    median_matrix_break_even_error_share=statistics.median(q),
                    max_matrix_break_even_error_share=max(q))
    for key in sorted(set(name.split(".")[-2] for name in items)):
        groups[key]=aggregate([row for name,row in items.items() if name.split(".")[-2]==key])
    return dict(all=aggregate(list(items.values())),by_projection=groups,
                interpretation="For an independent input with identity second moment, expected output SSE is squared "
                    "Frobenius weight error. This is an unmeasured stress scenario. Under a mixture of the measured "
                    "calibration second moments and identity, the ratio is q*fit_ratio+(1-q)*isotropic_ratio, "
                    "where q denotes the share of gain8 error energy attributable to calibration. This is neither "
                    "a token fraction nor a prediction of held-out PPL. Aggregate ratios pool raw, unnormalized SSE.")


def aligned(sizes,alignment):
    check(alignment>0 and all(n>0 for n in sizes),"alignment")
    return sum(((n+alignment-1)//alignment)*alignment for n in sizes)


def budget(raw):
    a=raw["arms"][FEEDBACK]
    check(a["tensor_bytes"]==raw["arms"][GAIN]["tensor_bytes"],"unequal streams")
    sizes=[raw["header_bytes"],*a["tensor_bytes"].values()]
    actual=sum(sizes)
    dense=raw["weight_tensor_bytes"]
    check(actual==a["stream_bytes"]==raw["planned_stream_bytes"]==raw["arms"][GAIN]["stream_bytes"]<=old.GB,
          "size mismatch")
    # One bit per weight, with the existing H128 index layout and identical metadata.
    upgrades={}
    for key in ("q_proj","o_proj","gate_proj","up_proj","down_proj"):
        out_dim,in_dim=(5120,5120) if key in ("q_proj","o_proj") else (
            (5120,13824) if key=="down_proj" else (13824,5120))
        n=sum(name.endswith(key+".weight") and bits==2 for name,bits in raw["bits"].items())
        upgrades[key]=dict(remaining_q2=n,extra_bytes_per_tensor=out_dim*in_dim//8)
    periods={}
    for align in (1,16,128,4096):
        n=aligned(sizes,align)
        periods[align]=dict(stream_bytes=n,slack=old.GB-n)
    swap=3*upgrades["gate_proj"]["extra_bytes_per_tensor"]-8*upgrades["q_proj"]["extra_bytes_per_tensor"]
    unpack=raw["phases"][FEEDBACK+"_decode"]["seconds"]
    return dict(cap=old.GB,header_and_packets=len(sizes),actual_bytes=actual,decoded_bytes=dense,
                bpp=8*actual/raw["params"],hypothetical_per_packet_padding=periods,upgrades=upgrades,
                extra_one_bit_h128_groups_before_new_metadata=(old.GB-actual)//16,
                hypothetical_swap=dict(q_or_o_downgrades=8,mlp_upgrades=3,
                    net_bytes=swap,remaining_bytes=old.GB-actual-swap),
                decoder_s=unpack,observed_dense_load_s=raw["phases"]["load"]["seconds"],
                ideal_scan_bytes_ratio=dense/actual,
                serial_transfer_break_even_decimal_GB_s=(dense-actual)/unpack/1e9,
                interpretation="Padding includes the header and final packet. Single-matrix upgrades hold other "
                    "rates and metadata fixed. The swap considers Q3 to Q2 on Q/O and Q2 to Q3 on MLP, no test scores. "
                    "No packed inference kernel. Dense/packed is the idealized ratio "
                    "of single whole-stream scan bytes, not a throughput gain. The serial transfer crossover "
                    "assumes identical link bandwidth and common loading overhead, no overlap, free prepacking, "
                    "and the measured decode including hashing. Neither link nor scan was benchmarked.")


def diagnose(root=ROOT):
    folder=root/"019-mb060-r006-40g"
    r,h=read(folder)
    prior,p=read(root/"009c-mb060-r005")
    rows=scores(folder,r,h)
    repeat={}
    for arm in ("bf16",GAIN):
        a,b=r["arms"][arm],prior["arms"][arm]
        repeat[arm]=dict(identical_texts=sum(x["text"]==y["text"] for x,y in zip(a["rows"],b["rows"],strict=True)),
                         identical_ppl=a["ppl"]==b["ppl"])
    repeat[GAIN]["same_packed_hash"]=r["arms"][GAIN]["sha256"]==prior["arms"][GAIN]["sha256"]
    return dict(raw_sha256=h,prior_sha256=p,calibration_tokens=r["calibration_tokens"],r005_repeat=repeat,
                errors=errors(r),heldout=losses(r),performance=performance(rows),budget=budget(r),
                limits="Reused tasks and guard documents. Capped successes stay in the official metric. "
                       "Uncapped sensitivity keeps all tasks and all wall time, excluding cap hits only from "
                       "the success count. Rust outcomes rely on existing linked sandbox records.")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    result=diagnose()
    if args.out:
        with args.out.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({**result,"errors":result["errors"]["all"],"heldout":result["heldout"]["all"]},indent=2))
