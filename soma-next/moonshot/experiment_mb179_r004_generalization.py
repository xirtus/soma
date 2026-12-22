"""Frozen MB179 r004 transfer test. CPU fixture and offline verification require only stdlib.
--size both measures a live colocated 3B-to-14B cascade on an 80GB A100.
The first pass is shared with the matched small-program control and charged fully to both.
No gold answer is passed to inference or routing. The interpreter and prompts remain r003.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime,timedelta
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import statistics
import time

import experiment_mb179_r003_bounded as calc

SEED = 179004
FROZEN = "86db720e1c5e1a818f01298cb274f9f4a062fbe593e54bed16e02f13edc56830"
PINS = {"3B":"488639f1ff808d1d3d0ba301aef8c11461451ec5",
        "14B":"aedcc2d42b622764e023cf882b6652e646b95671"}
BATCH = calc.BATCH
CAP = calc.CAP
CHECKER = "e227c0dfb22dcf2a834d44d3c67ddeef81a58ce2de7f245c11ecf2874c3fe4c3"
GATE = ("Per size: >=77/96 valid programs, >=58/96 correct with arithmetic, >=4 hits in >=9 families, "
        ">=10 net wins over compact with one-sided exact paired p<.025. "
        "Cascade: both sizes tested live, 14B quality gate passes, 1..95 retries, >=77 valid, "
        "at most 2 hits behind 14B program and <=80% of its synchronized total batch wall.")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def checked_dependencies():
    calc.frozen()
    if digest(Path(calc.__file__).read_bytes())!=CHECKER:
        raise ValueError("r003 calculator is frozen")
    return {Path(m.__file__).name:digest(Path(m.__file__).read_bytes()) for m in (calc,calc.pilot,calc.base)}


def fixture():
    """Every formula is checked via a second approach, before seeing any model outputs."""
    rng = random.Random(SEED)
    draw = rng.randint
    cases = []
    for rep in range(8):
        def add(family,prompt,a,b):
            if type(a) is not int or type(b) is not int or a!=b:
                raise ValueError(f"key disagreement {family} {a} {b}")
            cases.append(dict(id=f"{family}_{rep}",family=family,question=prompt,expected=a,check=b))

        day,hour,minute = draw(1,7),draw(16,23),draw(0,59)
        delta = draw(720,11120)
        arrival = datetime(2024,1,day,hour,minute)+timedelta(minutes=delta)
        n = (((day-1)*24+hour)*60+minute+delta)%(7*24*60)
        add("weekday",f"Days of the week are numbered Monday=1 through Sunday=7. It is day {day} at {hour:02d}:{minute:02d} on a 24-hour clock. A timer runs for {delta} minutes. Return 10000*ending_day + 100*ending_hour + ending_minute.",
            arrival.isoweekday()*10000+arrival.hour*100+arrival.minute,(n//1440+1)*10000+n//60%24*100+n%60)

        liters,extra,units,portion = draw(12,45),draw(101,999),draw(3,19),draw(105,490)
        remaining = Fraction(liters)+Fraction(extra,1000)-units*Fraction(portion,1000)
        add("volume",f"Tank T-{100+rep} contains {liters} liters plus {extra} milliliters. Fill {units} bottles with {portion} milliliters each. There are 40 empty bottles on the shelf. How many milliliters remain in the tank?",
            liters*1000+extra-units*portion,int(remaining*1000))

        vals = rng.sample(range(12,98),5)
        counts = rng.sample(range(2,13),5)
        ignore = draw(0,4)
        groups = ", ".join(f"{n} at {v}"+(" (void)" if j==ignore else "") for j,(n,v) in enumerate(zip(counts,vals)))
        valid = [(v,n) for j,(v,n) in enumerate(zip(vals,counts)) if j!=ignore]
        add("weighted",f"Each inspection group is listed as number of samples at a score: {groups}. Exclude the void group. What is the mean score across all remaining individual samples, rounded down?",
            sum(v*n for v,n in valid)//sum(n for _,n in valid),math.floor(statistics.mean([v for v,n in valid for _ in range(n)])))

        vals = rng.sample(range(-30,110),7)
        add("trimmed",f"Sensor #{800+rep} produced seven readings: {', '.join(map(str,vals))}. Discard the single highest and single lowest reading. Sum the remaining readings.",
            sum(vals)-min(vals)-max(vals),sum(sorted(vals)[1:-1]))

        loss,bonus,count = draw(100,900),draw(7,63),draw(3,22)
        if (loss-bonus)%count==0:
            bonus += 1
        add("signed_floor",f"The game started at zero, lost {loss} points, then gained {bonus}. Divide the resulting signed score by {count}, rounding down toward negative infinity. Do not round toward zero. What integer results?",
            (bonus-loss)//count,-math.ceil(Fraction(loss-bonus,count)))

        a,b,c,d = rng.sample(range(3,69),4)
        # Alternate the operand grouping. SUB always means left minus right.
        if rep%2:
            instructions = [a,b,c,"SUB","MUL",d,"SUB"]
            expected = a*(b-c)-d
        else:
            instructions = [a,b,"SUB",c,d,"ADD","MUL"]
            expected = (a-b)*(c+d)
        stack = []
        for ins in instructions:
            if isinstance(ins,int):
                stack.append(ins)
            else:
                right = stack.pop()
                left = stack.pop()
                stack.append({"SUB":left-right,"MUL":left*right,"ADD":left+right}[ins])
        text = ", ".join(f"PUSH {v}" if isinstance(v,int) else v for v in instructions)
        add("postfix",f"Empty operand stack. Each binary instruction pops the RIGHT operand first, then LEFT, and pushes the result. SUB means LEFT minus RIGHT. Run: {text}. Return top.",expected,stack[0])

        free,middle,low,high,total = draw(4,19),draw(21,52),draw(3,11),draw(15,29),draw(78,195)
        add("tiered",f"A print shop allows the first {free} pages free, the next {middle} pages cost {low} credits each, and later pages cost {high} credits each. Job #{370+rep} has {total} pages. Total credits?",
            middle*low+(total-free-middle)*high,sum(0 if j<free else low if j<free+middle else high for j in range(total)))

        a,b,c,d = draw(5,20),draw(55,87),draw(17,38),draw(61,91)
        e,f = draw(27,47),draw(46,58)
        f = max(e+1,f)
        add("interval",f"Two machines run during minute intervals [{a},{b}) and [{c},{d}). Both pause during [{e},{f}). Intervals include the starting minute but exclude the ending minute. How many whole minutes do they run simultaneously?",
            min(b,d)-max(a,c)-max(0,min(b,d,f)-max(a,c,e)),len((set(range(a,b))&set(range(c,d)))-set(range(e,f))))

        m = [rng.sample(range(-8,10),3) for _ in range(3)]
        (a,b,c),(d,e,f),(g,h,i) = m
        leibniz = 0
        for perm in itertools.permutations(range(3)):
            inv = sum(perm[j]>perm[k] for j in range(3) for k in range(j+1,3))
            leibniz += (-1)**inv*math.prod(m[j][perm[j]] for j in range(3))
        add("determinant",f"Compute the signed determinant of the 3 by 3 matrix with rows {m[0]}, {m[1]}, {m[2]}.",
            a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g),leibniz)

        a,b,c,d,e = rng.sample(range(2,59),5)
        edges = (("A","B",a),("A","C",b),("B","C",c),("B","D",d),("C","D",e))
        distances = dict(A=0,B=1000,C=1000,D=1000)
        for x,y,w in edges:
            distances[y] = min(distances[y],distances[x]+w)
        add("shortest",f"Directed network #{93+rep} has exactly five arcs with costs A->B {a}, A->C {b}, B->C {c}, B->D {d}, C->D {e}. What is the minimum total cost from A to D?",
            min(a+d,b+e,a+c+e),distances["D"])

        w,h,t,p,q = draw(13,31),draw(14,30),draw(2,9),draw(4,10),draw(3,12)
        add("cutout",f"A solid rectangular tile has face {w} by {h} cm, thickness {t} cm. Cut a rectangular hole of face {p} by {q} cm entirely through the thickness. Remaining volume in cubic centimeters?",
            (w*h-p*q)*t,sum(1 for x in range(w) for y in range(h) for _ in range(t) if not (1<=x<=p and 1<=y<=q)))

        a,b,c,n = draw(2,11),draw(-25,25),draw(-35,35),draw(8,29)
        y0,y1,y2 = [a*x*x+b*x+c for x in range(3)]
        add("quadratic",f"A quadratic polynomial f satisfies f(0)={y0}, f(1)={y1}, f(2)={y2}. Compute f({n}).",
            a*n*n+b*n+c,y0+n*(y1-y0)+math.comb(n,2)*(y2-2*y1+y0))
    rng.shuffle(cases)
    return cases


def manifest():
    data = dict(schema="mb179.transfer.1",seed=SEED,gate=GATE,cap=CAP,batch=BATCH,models=PINS,
                cases=fixture(),dependencies=checked_dependencies(),
                routing="Retry once on 14B program only for 3B parser rejection or truncation. No access to target or family.")
    raw = (json.dumps(data,indent=2,ensure_ascii=False,sort_keys=True)+"\n").encode()
    if digest(raw)!=FROZEN:
        raise ValueError("fixture or dependencies changed")
    return data,raw


def plan(size):
    models = list(PINS) if size=="both" else [size]
    return [m+"."+mode for m in models for mode in ("compact","program")]


def rejected(prediction):
    return prediction["truncated"] or prediction["parsed"] is None


def cascade(questions,first,retry):
    # Intentionally receives no test IDs, domains, references or pass flags.
    selection = [i for i,p in enumerate(first) if rejected(p)]
    replacements = retry([questions[i] for i in selection]) if selection else []
    chosen = list(first)
    for index,alternate in zip(selection,replacements,strict=True):
        chosen[index] = alternate
    return chosen,selection


def summarize(rows,batches,size):
    arms = plan(size)+(["cascade"] if size=="both" else [])
    by_id = {(r["id"],r["arm"]):r for r in rows}
    families = sorted({r["family"] for r in rows})
    result = {}
    for arm in arms:
        group = [r for r in rows if r["arm"]==arm]
        wall = math.fsum(b["wall_s"] for b in batches if b["arm"]==arm)
        hits = sum(r["passed"] for r in group)
        result[arm] = dict(n=len(group),valid=sum(not rejected(r) for r in group),hits=hits,
            arithmetic_hits=sum(r["passed"] and r.get("operations",0)>0 for r in group),
            truncated=sum(r["truncated"] for r in group),wall_s=wall,seconds_per_correct=wall/hits if hits else None,
            tokens=sum(r["charged_tokens"] for r in group),
            by_family={f:sum(r["passed"] for r in group if r["family"]==f) for f in families})
    for arm,reference in [(a,a.split(".")[0]+".compact") for a in arms if a.endswith(".program")]+(
                         [("cascade","3B.program"),("cascade","14B.program")] if size=="both" else []):
        ratings = [(r["passed"],by_id[r["id"],reference]["passed"]) for r in rows if r["arm"]==arm]
        wins,losses = ratings.count((True,False)),ratings.count((False,True))
        n = wins+losses
        cost = {b["batch"]:b["wall_s"] for b in batches if b["arm"]==reference}
        ratios = [b["wall_s"]/cost[b["batch"]] for b in batches if b["arm"]==arm]
        result[arm]["vs_"+reference] = dict(wins=wins,losses=losses,
            paired_one_sided_p=sum(math.comb(n,k) for k in range(wins,n+1))/2**n,
            wall_fraction=result[arm]["wall_s"]/result[reference]["wall_s"],
            median_batch_fraction=statistics.median(ratios))
    if size=="both":
        result["cascade"]["retries"] = sum(r["arm"]=="cascade" and r["retry"] for r in rows)
        result["cascade"]["wrong_accepted_small"] = sum(r["arm"]=="cascade" and not r["retry"] and not r["passed"] for r in rows)
    return result


def gates(summary,size):
    results = {}
    for m in PINS if size=="both" else [size]:
        p = summary[m+".program"]
        diff = p["vs_"+m+".compact"]
        results[m] = (p["valid"]>=77 and p["arithmetic_hits"]>=58 and
                      sum(n>=4 for n in p["by_family"].values())>=9 and
                      diff["wins"]-diff["losses"]>=10 and diff["paired_one_sided_p"]<.025)
    if size=="both":
        c = summary["cascade"]
        results["cascade"] = (results["14B"] and 0<c["retries"]<96 and c["valid"]>=77 and
                              c["hits"]>=summary["14B.program"]["hits"]-2 and
                              c["vs_14B.program"]["wall_fraction"]<=.80)
    return results


def append_batch(receipt,batch,arm,cases,outputs,wall,retries=(),extra_s=0.):
    retry = set(retries)
    selected = {r["id"]:r for r in receipt["rows"] if r["arm"]=="3B.program" and r["batch"]==batch}
    receipt["batches"].append(dict(batch=batch,arm=arm,wall_s=wall,retry_indices=list(retries),retry_and_routing_s=extra_s))
    for i,(case,pred) in enumerate(zip(cases,outputs,strict=True)):
        hit = pred["parsed"]==case["expected"] and not rejected(pred)
        charged = pred["tokens"]+(selected[case["id"]]["tokens"] if i in retry else 0)
        receipt["rows"].append(dict(**case,**pred,arm=arm,batch=batch,passed=hit,retry=i in retry,charged_tokens=charged))


def verify(receipt):
    frozen,_ = manifest()
    if (receipt["fixture_sha256"]!=FROZEN or receipt["script_sha256"]!=digest(Path(__file__).read_bytes())
            or receipt["seed"]!=SEED or receipt["cap"]!=CAP or receipt["pins"]!=PINS):
        raise ValueError("manifest mismatch")
    size = receipt["size"]
    arms = plan(size)
    stats = iter(receipt["batches"])
    rows = iter(receipt["rows"])
    n = len(frozen["cases"])//BATCH
    for batch in range(n):
        cases = frozen["cases"][batch*BATCH:(batch+1)*BATCH]
        cut = batch%len(arms)
        seq = arms[cut:]+arms[:cut]
        if size=="both":
            seq.insert(seq.index("3B.program")+1,"cascade")
        for arm in seq:
            cost = next(stats)
            if (cost["batch"]!=batch or cost["arm"]!=arm or not 0<cost["wall_s"]<math.inf):
                raise ValueError("bad batch")
            if arm=="3B.program":
                first,small_cost = [],cost["wall_s"]
            if arm=="cascade":
                needed = [i for i,r in enumerate(first) if rejected(r)]
                if (cost["retry_indices"]!=needed or not 0<=cost["retry_and_routing_s"]<math.inf or
                    not math.isclose(cost["wall_s"],small_cost+cost["retry_and_routing_s"])):
                    raise ValueError("route accounting")
            for i,c in enumerate(cases):
                r = next(rows)
                retry = arm=="cascade" and rejected(first[i])
                parsed = calc.score(r["text"],"compact" if arm.endswith("compact") else "program")
                charged = r["tokens"]+(first[i]["tokens"] if retry else 0)
                expected = dict(**c,**parsed,batch=batch,arm=arm,retry=retry,charged_tokens=charged,
                                passed=not rejected(r) and parsed["parsed"]==c["expected"])
                if (any(r[k]!=v for k,v in expected.items()) or not 0<r["tokens"]<=CAP
                    or (r["truncated"] and r["tokens"]!=CAP)):
                    raise ValueError(f"row mismatch {c['id']} {arm}")
                if arm=="3B.program":
                    first.append(r)
                if arm=="cascade" and not retry and any(r[k]!=first[i][k] for k in ("text","tokens","truncated","prompt_tokens")):
                    raise ValueError("changed accepted small output")
    if next(stats,None) is not None or next(rows,None) is not None:
        raise ValueError("unexpected batch or row")
    summary = summarize(receipt["rows"],receipt["batches"],size)
    if summary!=receipt["summary"] or gates(summary,size)!=receipt["gates"]:
        raise ValueError("summary mismatch")
    print("PASS frozen fixture, exact paired order, bounded rescoring and retry cost",len(receipt["rows"]),"rows")


def predict(torch,loaded,questions,mode,cap=CAP):
    tok,model = loaded
    chats = [tok.apply_chat_template(calc.messages(q,mode),tokenize=False,add_generation_prompt=True) for q in questions]
    inputs = tok(chats,padding=True,return_tensors="pt",add_special_tokens=False).to(model.device)
    generated = model.generate(**inputs,do_sample=False,use_cache=True,max_new_tokens=cap,pad_token_id=tok.pad_token_id)
    eos = model.generation_config.eos_token_id
    stops = eos if isinstance(eos,(list,tuple)) else [eos]
    width = inputs.input_ids.shape[1]
    out = []
    for ids,n in zip(generated[:,width:].tolist(),inputs.attention_mask.sum(1).tolist(),strict=True):
        end = next((j+1 for j,t in enumerate(ids) if t in stops),None)
        text = tok.decode(ids[:end],skip_special_tokens=True)
        out.append(dict(text=text,tokens=len(ids[:end]),prompt_tokens=n,truncated=end is None and len(ids)==cap,
                        **calc.score(text,mode)))
    return out


def run(size,path):
    import torch, transformers
    frozen,_ = manifest()
    torch.manual_seed(SEED)
    loaded = {}
    for m in PINS if size=="both" else [size]:
        model_id = f"Qwen/Qwen2.5-Coder-{m}-Instruct"
        opts = dict(revision=PINS[m],local_files_only=True)
        tok = transformers.AutoTokenizer.from_pretrained(model_id,padding_side="left",**opts)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = transformers.AutoModelForCausalLM.from_pretrained(model_id,dtype=torch.bfloat16,**opts).cuda().eval()
        loaded[m] = tok,model
    receipt = dict(experiment="MB179_r004",size=size,seed=SEED,fixture_sha256=FROZEN,
        script_sha256=digest(Path(__file__).read_bytes()),dependencies=checked_dependencies(),
        gpu=torch.cuda.get_device_name(),torch=torch.__version__,transformers=transformers.__version__,
        pins=PINS,cap=CAP,batch=BATCH,gate=GATE,routing=frozen["routing"],
        timing="Batch wall includes tokenization, generation, detokenization, interpreter, routing and synchronous retries. Colocated resident models. Excludes loading, warmup and receipt writing. First-pass cost charged to both 3B program and cascade. No single-request latency claim.",
        rows=[],batches=[],complete=False)
    print(receipt,flush=True)
    arms = plan(size)
    def stamp():
        torch.cuda.synchronize()
        return time.perf_counter()
    with torch.inference_mode():
        for a in arms:
            m,mode = a.split(".")
            predict(torch,loaded[m],["Calculate 17 plus 34."]*BATCH,mode,cap=6)
        torch.cuda.reset_peak_memory_stats()
        for batch,start in enumerate(range(0,len(frozen["cases"]),BATCH)):
            cases = frozen["cases"][start:start+BATCH]
            questions = [c["question"] for c in cases]
            cut = batch%len(arms)
            for a in arms[cut:]+arms[:cut]:
                m,mode = a.split(".")
                t0 = stamp()
                preds = predict(torch,loaded[m],questions,mode)
                t1 = stamp()
                if a=="3B.program" and size=="both":
                    choices,retries = cascade(questions,preds,lambda subset:predict(torch,loaded["14B"],subset,"program"))
                    t2 = stamp()
                append_batch(receipt,batch,a,cases,preds,t1-t0)
                if a=="3B.program" and size=="both":
                    append_batch(receipt,batch,"cascade",cases,choices,t2-t0,retries,t2-t1)
                    print("retry",batch,retries,round(t2-t1,3),flush=True)
                print(batch,a,round(t1-t0,3),flush=True)
            calc.base.save(path,receipt)
        receipt["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    receipt["summary"] = summarize(receipt["rows"],receipt["batches"],size)
    receipt["gates"] = gates(receipt["summary"],size)
    verify(receipt)
    receipt["complete"] = True
    calc.base.save(path,receipt)
    print(receipt["summary"],receipt["gates"],flush=True)


def self_test():
    frozen,raw = manifest()
    cases = frozen["cases"]
    assert len(cases)==len({c["question"] for c in cases})==96
    assert set(Counter(c["family"] for c in cases).values())=={8}
    assert len({c["family"] for c in cases})==12
    assert all(c["check"]==c["expected"] for c in cases)
    assert all(c["expected"]<0 for c in cases if c["family"]=="signed_floor")
    assert not {c["question"] for c in cases}&{e[0] for e in calc.EXAMPLES}
    local = Path(__file__).with_name("mb179_r004_frozen.json")
    if local.exists():
        assert local.read_bytes()==raw
    for size in ("3B","14B","both"):
        receipt = dict(rows=[],batches=[],size=size,seed=SEED,pins=PINS,cap=CAP,
                       fixture_sha256=FROZEN,script_sha256=digest(Path(__file__).read_bytes()))
        arms = plan(size)
        for batch in range(12):
            group = cases[batch*BATCH:(batch+1)*BATCH]
            questions = [c["question"] for c in group]
            cut = batch%len(arms)
            for arm in arms[cut:]+arms[:cut]:
                pred = []
                for j,c in enumerate(group):
                    n = c["expected"]
                    text = str(n+1) if arm.endswith("compact") else f"print({n}+0)"
                    if arm=="3B.program" and j==0:
                        text = "not_allowed()"
                    if arm=="3B.program" and j==2 and batch==0:
                        text = str(n+1)
                    truncated = arm=="3B.program" and j==1
                    pred.append(dict(text=text,tokens=CAP if truncated else 4,truncated=truncated,prompt_tokens=9,
                                     **calc.score(text,arm.split(".")[1])))
                append_batch(receipt,batch,arm,group,pred,1. if arm.startswith("3B") else 4.)
                if arm=="3B.program" and size=="both":
                    def retry(q):
                        assert q==questions[:2]
                        return [dict(text=str(c["expected"]),tokens=3,truncated=False,prompt_tokens=9,
                                     **calc.score(str(c["expected"]),"program")) for c in group[:2]]
                    chosen,retries = cascade(questions,pred,retry)
                    assert retries==[0,1] and chosen[2] is pred[2]
                    append_batch(receipt,batch,"cascade",group,chosen,2.,retries,1.)
        receipt["summary"] = summarize(receipt["rows"],receipt["batches"],size)
        receipt["gates"] = gates(receipt["summary"],size)
        verify(receipt)
        if size=="both":
            assert receipt["summary"]["cascade"]["wrong_accepted_small"]==1
            assert receipt["gates"]["cascade"]
            receipt["batches"][2]["wall_s"] = .01
            try:
                verify(receipt)
            except ValueError:
                pass
            else:
                raise AssertionError("tampered retry cost")
    print("PASS 12 families / 96 distinct dual keys, invalid-only fallback, wrong accepted response retained, cost tamper rejected",FROZEN)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size",choices=("3B","14B","both"),default="both")
    parser.add_argument("--seed",type=int,choices=[SEED],default=SEED)
    parser.add_argument("--out",type=Path,default=Path("/tmp/mb179_r004.json"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--self-test","--smoke",action="store_true")
    modes.add_argument("--verify",type=Path)
    modes.add_argument("--write-fixture",type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.verify:
        verify(json.loads(args.verify.read_text()))
    elif args.write_fixture:
        with args.write_fixture.open("xb") as f:
            f.write(manifest()[1])
    else:
        run(args.size,args.out)
