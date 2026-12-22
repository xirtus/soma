"""Independent CPU arithmetic audit for archived MB-068 r005. No model imports."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import random


MLP = ["down_proj", "gate_proj", "up_proj"]
MODES = list(itertools.product((2, 3, 4), repeat=3))
BUCKETS = [(0, n) for n in (0, 1, 2, 3, 4, 5, 6, 12)] + [(44, 6)]
COUNTS = {"rust": {"tlv_packet_decode":136,"fnv1a_64_hash":117,"biquad_iir_filter":136,"bloom_bitset":146},
          "prose": {"marsh":56,"archive":58,"clock":55},
          "rust_fresh": {"prefix":41,"histogram":55,"interval":78},
          "prose_fresh": {"bees":48,"book":47,"telescope":45}}


def require(ok, where):
    if not ok:
        raise ValueError(where)


def close(x, y, where):
    require(math.isfinite(x) and math.isfinite(y) and math.isclose(x,y,rel_tol=2e-12,abs_tol=2e-12), where)


def packet(rows, columns, bits):
    # Two dimensions and a width tag, per-column FP16, packed weights, group
    # parameters and one dual-coset selector bit per group of eight at Q2.
    numel = rows*columns
    extra = {2:2*(numel//128)+numel//64, 3:2*(numel//64), 4:4*(numel//64)}
    return 9+columns*2+numel*bits//8+extra[bits]


def expected():
    books = [[-1.32,-.41,.41,1.32],[-2.28,-.74,.74,2.28],
             [-2.1519,-1.3439,-.7560,-.2451,.2451,.7560,1.3439,2.1519]]
    meta = dict(codec="MB068-r005",books=books,layers=36,order=["q_proj","k_proj","v_proj","o_proj"]+MLP)
    fixed = 4+len(json.dumps(meta,separators=(",",":"),sort_keys=True).encode())
    fixed += 36*sum(packet(out,2048,4) for out in (2048,256,256,2048))
    dims = [(2048,11008),(11008,2048),(11008,2048)]
    costs = {f"{name}_{b}":packet(*shape,b) for name,shape in zip(MLP,dims) for b in (2,3,4)}
    return fixed, costs, 36*2048*(2048*2+256*2+11008*3)


def metrics(d):
    require(set(d)==set(COUNTS),"four domains")
    for dom, counts in COUNTS.items():
        data = d[dom]
        slices = data["slices"]
        require({k:v["tokens"] for k,v in slices.items()}==counts,dom+" token panel")
        values = [entry["nll"] for entry in slices.values()]
        require(all(math.isfinite(v) and v>0 for v in values),dom+" nll")
        n = sum(counts.values())
        require(data["tokens"]==n,dom+" tokens")
        close(data["token_nll"],math.fsum(slices[k]["nll"]*t for k,t in counts.items())/n,dom+" token nll")
        close(data["macro_ppl"],math.exp(math.fsum(values)/len(values)),dom+" macro ppl")


def optimum(errors):
    # Collapse the local alternatives sharing the same bit counts before DP.
    state = {(0,0):0.0}
    for row in errors:
        costs, nxt = {}, {}
        for m, value in zip(MODES,row):
            k = m.count(3), m.count(4)
            costs[k] = min(costs.get(k,math.inf),value)
        for (i,j), val in state.items():
            for (a,b), loss in costs.items():
                u,v = i+a,j+b
                if (u<=44 and v<=6) or (u==0 and v<=12):
                    nxt[u,v] = min(nxt.get((u,v),math.inf),val+loss)
        state = nxt
    return state


def control(kind, n3, n4):
    order = list(range(36))
    if kind=="shuffle":
        random.Random(6805).shuffle(order)
    else:
        order.sort(key=lambda i:min(i,35-i))
    plan = [[2]*3 for _ in order]
    for i in range(n4):
        plan[order[i//3]][i%3] = 4
    for slot in range(3):
        for index in order:
            if n3 and plan[index][slot]==2:
                plan[index][slot] = 3
                n3 -= 1
    return plan


def check(d):
    require(d["experiment"]=="MB-068_r005" and d["seed"]==6805 and d["complete"] is True and
            d["model"]=="Qwen/Qwen2.5-Coder-3B-Instruct","identity")
    require(d["mlp_order"]==MLP and d["modes"]==list(map(list,MODES)),"mode list")
    fixed, costs, params = expected()
    require(d["fixed_bytes"]==fixed and d["projection_params"]==params and
            d["mlp_packet_bytes"]==[costs]*36,"metadata, attention or MLP sizes")
    errors = d["block_errors"]
    require(len(errors)==36 and all(len(row)==27 and all(math.isfinite(v) and v>=0 for v in row)
                                    for row in errors),"block errors")
    metrics(d["bf16"])
    optimums = optimum(errors)
    layouts = [("q4",0,108),("base",0,0)]
    layouts.extend((k,a,b) for a,b in BUCKETS[1:] for k in ("edge","shuffle","calibrated"))
    require(len(d["results"])==len(layouts),"policy count")
    out, sizes, passing = {},{},[]
    for kind,a,b in layouts:
        key = f"{kind}_q3x{a}_q4x{b}"
        r = d["results"][key]
        plan = r["plan"]
        require(len(plan)==36 and all(tuple(m) in MODES for m in plan),"plan shape")
        require((r["policy"],r["n3"],r["n4"])==(kind,a,b) and
                [sum(row.count(i) for row in plan) for i in (3,4)]==[a,b],key+" counts")
        loss = math.fsum(row[MODES.index(tuple(m))] for row,m in zip(errors,plan))
        close(loss,r["local_error"],key+" measured distortion")
        if kind=="calibrated":
            close(loss,optimums[a,b],key+" calibrated optimum")
        else:
            require(control(kind,a,b)==plan,key+" control")
        size = fixed+sum(costs[f"{n}_{bit}"] for row in plan for n,bit in zip(MLP,row))
        bpp = 8*size/params
        require(size==sizes.setdefault((a,b),size)==r["projection_bytes"] and
                (kind=="q4" or bpp<=3),key+" byte budget")
        close(bpp,r["projection_bpp"],key+" bpp")
        m = r["metrics"]
        metrics(m)
        if kind=="q4":
            q4 = m
        for dom in COUNTS:
            close(r["delta_token_nll_vs_q4"][dom],m[dom]["token_nll"]-q4[dom]["token_nll"],key+" Q4 delta")
        gate = m["rust"]["macro_ppl"]<=2.35 and bpp<=3.05
        require(r["passes_original_rust_gate"] is gate,key+" old Rust gate")
        if gate:
            passing.append((size,key))
        ratios = {k:v["macro_ppl"]/d["bf16"][k]["macro_ppl"] for k,v in m.items()}
        out[key] = dict(size=size,bpp=bpp,ratios=ratios,worst_ratio=max(ratios.values()),
                        rust_gate=gate,original_rust_ppl=m["rust"]["macro_ppl"])
    smallest = min(passing)[1] if passing else None
    require(d["smallest_tested_rust_pass"]==smallest,"smallest passing policy")
    return dict(experiment=d["experiment"],scope="Independent arithmetic from saved slice NLL and layer errors. "
                "No saved packet streams or HF revision in r005. Projection bytes exclude vocabulary, norms, biases and runtime.",
                original_gate=smallest,policies=out,
                exploratory_130_under3=[k for k,v in out.items() if v["worst_ratio"]<=1.30 and v["bpp"]<=3.])


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("result",type=Path)
    ap.add_argument("--out",type=Path)
    args = ap.parse_args()
    raw = args.result.read_bytes()
    out = check(json.loads(raw))
    out.update(result_sha256=hashlib.sha256(raw).hexdigest(),verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if args.out:
        require(args.out.resolve()!=args.result.resolve(),"refuse overwrite")
        args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print("PASS",len(out["policies"]),"plans",out["original_gate"],out["exploratory_130_under3"])
    for key in [out["original_gate"],*out["exploratory_130_under3"]]:
        if key:
            print(key,out["policies"][key])
