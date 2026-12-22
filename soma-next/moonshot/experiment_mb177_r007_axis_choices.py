"""MB177 r007. Train-free multilingual schema lookup, pinned local Qwen snapshots.

The model sees English alternatives and the station-stripped request only.
The fixture's translations are used to *generate* evaluation examples and
are never indexed, prompted as examples or consulted by the retriever.
Same six r006 language templates; new station assignments and abstention probes.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import struct
import time

import torch
import torch.nn.functional as F

PINS = {"3B":"488639f1ff808d1d3d0ba301aef8c11461451ec5",
        "14B":"aedcc2d42b622764e023cf882b6652e646b95671"}
STATION = re.compile(r"ST-[0-9]{5}(?![0-9])")
BATCH = 32
LETTERS = "ABCDEFGHI"
AXES = ("measurement","location")
NEG = ("unseen_metric","unseen_place","multiple_metrics","multiple_places")
ARMS = ("lexical","slot_dense","canonical","permuted","mean","agreement")
SYSTEM = "Classify one field in a multilingual monitoring request. Reply with exactly one option letter."
QUESTION = ("Which ONE {axis} does the request ask for? Ignore the other field. "
            "Choose NONE if this field has no matching option, is missing, or names multiple alternatives.\n"
            "{options}\nRequest: {text}\nLetter only:")
NONE = "NONE (unlisted or ambiguous)"
HEADER = struct.Struct("<4sIII")
# Same test fixture as r006. Index vocabulary is English only.
METRICS = "temperature|humidity|pressure|wind speed|rainfall|carbon dioxide|illuminance|noise".split("|")
PLACES = "roof|basement|lobby|warehouse|garden|kitchen|laboratory|parking lot".split("|")
TASKS = {
    "en": ("How much {} was recorded near the {} at {}?",
           "heat|moisture in the air|barometric reading|airflow speed|precipitation|CO2|light intensity|sound level",
           "rooftop|cellar|entrance hall|storeroom|outdoor garden|cooking area|lab|car park"),
    "es": ("Dame el valor de {} en el área de {} de {}.",
           "temperatura|humedad|presión|velocidad del viento|lluvia|dióxido de carbono|iluminación|ruido",
           "azotea|sótano|vestíbulo|almacén|jardín|cocina|laboratorio|aparcamiento"),
    "fr": ("Quelle est la mesure de {} dans la zone {} à {} ?",
           "température|humidité|pression|vitesse du vent|précipitations|dioxyde de carbone|éclairement|bruit",
           "toit|sous-sol|hall|entrepôt|jardin|cuisine|laboratoire|parking"),
    "de": ("Wie lautet der Messwert für {} im Bereich {} bei {}?",
           "Temperatur|Luftfeuchtigkeit|Luftdruck|Windgeschwindigkeit|Niederschlag|Kohlendioxid|Beleuchtungsstärke|Lärm",
           "Dach|Keller|Eingangshalle|Lager|Garten|Küche|Labor|Parkplatz"),
    "ja": ("{}の測定値を教えてください。場所は{}、観測所は{}です。",
           "気温|湿度|気圧|風速|降水量|二酸化炭素|照度|騒音",
           "屋上|地下室|玄関ホール|倉庫|庭園|厨房|実験室|駐車場"),
    "zh": ("请查询{}，位置是{}，站点为{}。",
           "温度|湿度|气压|风速|降雨量|二氧化碳|光照强度|噪声",
           "屋顶|地下室|大厅|仓库|花园|厨房|实验室|停车场"),
}
CHANNELS = [f"{m} at the {p}" for m in METRICS for p in PLACES]


def prior_fixture(seed):
    rng = random.Random(seed)
    stations = [f"ST-{i:05}" for i in rng.sample(range(99999), 256)]
    # Each language probes all 64 channels, at distinct stations per channel.
    tasks = []
    for ch in range(64):
        for s, (lang, (prompt, metrics, places)) in zip(rng.sample(range(256), 6), TASKS.items()):
            text = prompt.format(metrics.split("|")[ch // 8], places.split("|")[ch % 8], stations[s])
            tasks.append((text, s * 64 + ch, lang, "positive"))
    rng.shuffle(tasks)
    assert len(set(row for _, row, _, _ in tasks)) == 384
    for text, row, lang, _ in tasks[:48]:
        station = stations[row // 64]
        tasks.append((text.replace(station, "ST-99999"), -1, lang, "unknown"))
        tasks.append((text.replace(station, station + " / " + stations[(row // 64 + 1) % 256]),
                      -1, lang, "ambiguous"))
    rng.shuffle(tasks)
    gen = torch.Generator().manual_seed(seed ^ 0x691)
    values = torch.randint(10**8, (16384,), generator=gen, dtype=torch.int32)
    return stations, values, tasks


def station(text, lookup):
    matches = STATION.findall(text)
    return lookup.get(matches[0], -1) if len(matches) == 1 else -1


def words(text):
    return set(re.findall(r"\w+", text.lower())) - {"the", "at", "a", "in", "of"}


# New test-only terms do not occur in the supported 8x8 schema.
HELD_OUT = {
    "en": (("battery voltage","salinity"),("tunnel","classroom")," or "),
    "es": (("voltaje de la batería","salinidad"),("túnel","aula")," o "),
    "fr": (("tension de la batterie","salinité"),("tunnel","salle de classe")," ou "),
    "de": (("Batteriespannung","Salzgehalt"),("Tunnel","Klassenzimmer")," oder "),
    "ja": (("電池電圧","塩分濃度"),("トンネル","教室"),"または"),
    "zh": (("电池电压","盐度"),("隧道","教室"),"或"),
}


def fixture(seed):
    stations,table,tasks = prior_fixture(seed)
    rng = random.Random(seed^0x7117)
    for lang,(fmt,ms,ps) in TASKS.items():
        ms,ps = ms.split("|"),ps.split("|")
        bad_m,bad_p,conj = HELD_OUT[lang]
        for i in range(8):
            j = (i*3+1)%8
            probes = [(bad_m[i%2],ps[j]),(ms[i],bad_p[i%2]),
                      (ms[i]+conj+ms[(i+3)%8],ps[j]),(ms[i],ps[j]+conj+ps[(j+5)%8])]
            for kind,(metric,place) in zip(NEG,probes,strict=True):
                tasks.append((fmt.format(metric,place,rng.choice(stations)),-1,lang,kind))
    rng.shuffle(tasks)
    assert len({q[0] for q in tasks})==len(tasks)==672
    return stations,table,tasks


def normalized(text):
    return " ".join(STATION.sub("",text).split())


def option_order(text,axis,permuted):
    if not permuted:
        return list(range(9))
    # A per-text derangement, independent of gold labels and language tags.
    seed = int.from_bytes(hashlib.sha256((axis+"\0"+text).encode()).digest()[:8],"big")
    rng = random.Random(seed)
    order = list(range(9))
    while any(i==j for i,j in enumerate(order)):
        rng.shuffle(order)
    return order


def prompt(text,axis,permuted):
    vocab = (METRICS if axis==AXES[0] else PLACES)+[NONE]
    order = option_order(text,axis,permuted)
    options = "\n".join(f"{letter}. {vocab[c]}" for letter,c in zip(LETTERS,order))
    messages = [dict(role="system",content=SYSTEM),
                dict(role="user",content=QUESTION.format(axis=axis,options=options,text=text))]
    return messages,order


def canonical(logits,order):
    out = [0.]*9
    for i,label in enumerate(order):
        out[label] = logits[i]
    return out


def choices(station_id,views):
    if station_id<0:
        return {arm:-1 for arm in ARMS[2:]}
    pair = {}
    for arm,axes in zip(("canonical","permuted"),views,strict=True):
        pair[arm] = [max(range(9),key=scores.__getitem__) for scores in axes]
    pair["mean"] = [max(range(9),key=lambda j: a[j]+b[j]) for a,b in zip(*views,strict=True)]
    pair["agreement"] = pair["canonical"] if pair["canonical"]==pair["permuted"] else (8,8)
    return {arm: -1 if 8 in (metric,place) else station_id*64+metric*8+place
            for arm,(metric,place) in pair.items()}


def schema():
    return dict(metric=METRICS,place=PLACES,letters=LETTERS,system=SYSTEM,question=QUESTION,
                none=NONE,station_regex=STATION.pattern,orders="canonical and sha256-axis-text derangement")


def serialize(stations,table):
    meta = json.dumps(schema(),ensure_ascii=False,separators=(",",":"),sort_keys=True).encode()
    station_bytes = b"".join(s.encode("ascii") for s in stations)
    values = struct.pack("<16384I",*table.tolist())
    blob = HEADER.pack(b"SAX7",len(meta),len(stations),len(table))+meta+station_bytes+values
    return blob,dict(header=HEADER.size,schema=len(meta),station_ids=len(station_bytes),values=len(values),total=len(blob))


def receive(blob):
    magic,n,count,values = HEADER.unpack_from(blob)
    start = HEADER.size+n
    data = start+8*count
    if (magic!=b"SAX7" or count!=256 or values!=16384 or len(blob)!=data+4*values or
            json.loads(blob[HEADER.size:start])!=schema()):
        raise ValueError("invalid station index")
    keys = [blob[i:i+8].decode("ascii") for i in range(start,data,8)]
    if len(set(keys))!=256 or not all(STATION.fullmatch(k) for k in keys):
        raise ValueError("invalid IDs")
    return {k:i for i,k in enumerate(keys)},struct.unpack_from("<16384I",blob,data)


def lexical(texts,lookup):
    bags = [words(t) for t in CHANNELS]
    out = []
    for text in texts:
        s = station(text,lookup)
        bag = words(STATION.sub("",text))
        match = max(range(64),key=lambda c:len(bags[c]&bag))
        out.append(s*64+match if s>=0 else -1)
    return out


def fetch(ids,values):
    return [values[i] if i>=0 else None for i in ids]


def evaluate(rows):
    positive = [r for r in rows if r["expected"]>=0]
    result = {}
    for arm in ARMS:
        def correct(r):
            return r["pred"][arm]==r["expected"]
        rejects = {k:sum(r["kind"]==k and correct(r) for r in rows) for k in ("unknown","ambiguous",*NEG)}
        result[arm] = dict(correct_rows=sum(map(correct,positive)),
            exact_values=sum(r["answer"][arm]==r["value"] for r in positive),
            metric_correct=sum(r["pred"][arm]>=0 and r["pred"][arm]%64//8==r["expected"]%64//8 for r in positive),
            place_correct=sum(r["pred"][arm]>=0 and r["pred"][arm]%8==r["expected"]%8 for r in positive),
            by_language={lang:sum(r["lang"]==lang and correct(r) for r in positive) for lang in TASKS},
            false_rejects=sum(r["pred"][arm]<0 for r in positive),rejected=rejects)
    paired = {}
    for ref,alt in (("lexical","mean"),("slot_dense","mean"),("canonical","permuted"),("canonical","mean"),("mean","agreement")):
        def compare(subset):
            return dict(gains=sum(r["pred"][ref]!=r["expected"]==r["pred"][alt] for r in subset),
                        losses=sum(r["pred"][alt]!=r["expected"]==r["pred"][ref] for r in subset),
                        different=sum(r["pred"][alt]!=r["pred"][ref] for r in subset))
        paired[ref+"_to_"+alt] = dict(positive=compare(positive),semantic=compare([r for r in rows if r["kind"] in NEG]))
    return result,paired


def verdict(results,nbytes):
    x = results["mean"]
    checks = dict(positive=x["correct_rows"]>=346,
                  improves=x["correct_rows"]>max(results[a]["correct_rows"] for a in ("lexical","slot_dense")),
                  language_floor=min(x["by_language"].values())>=52,
                  station_rejection=all(x["rejected"][t]==48 for t in ("unknown","ambiguous")),
                  semantic_rejection=all(x["rejected"][t]>=44 for t in NEG),
                  payload=nbytes<=131072)
    return checks,("KEEP" if all(checks.values()) else "KILL")


def fingerprint(tasks):
    return hashlib.sha256(json.dumps(tasks,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def save(path,report):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def verify(report):
    if report["revision"]!=PINS[report["size"]] or report["script_sha256"]!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError("source or pin mismatch")
    stations,table,tasks = fixture(report["seed"])
    blob,sizes = serialize(stations,table)
    lookup,values = receive(blob)
    if (fingerprint(tasks)!=report["fixture_sha256"] or hashlib.sha256(blob).hexdigest()!=report["index_sha256"]
            or sizes!=report["bytes"] or len(report["rows"])!=len(tasks)):
        raise ValueError("fixture mismatch")
    for i,(row,(q,target,lang,kind)) in enumerate(zip(report["rows"],tasks)):
        if (row["id"],row["text"],row["expected"],row["lang"],row["kind"])!=(i,q,target,lang,kind):
            raise ValueError("row mismatch")
        s = station(q,lookup)
        expected = choices(s,row["scores"])
        expected["lexical"] = lexical([q],lookup)[0]
        expected["slot_dense"] = row["pred"]["slot_dense"]
        if expected["slot_dense"]!=-1 and expected["slot_dense"]//64!=s:
            raise ValueError("station mismatch")
        if (expected!=row["pred"] or row["value"]!=(values[target] if target>=0 else None) or
            any(row["answer"][arm]!=(values[idx] if idx>=0 else None) for arm,idx in expected.items())):
            raise ValueError("lookup mismatch")
    results,paired = evaluate(report["rows"])
    checks,label = verdict(results,len(blob))
    if (results,paired,checks,label)!=(report["results"],report["paired"],report["checks"],report["verdict"]):
        raise ValueError("gate mismatch")
    print("PASS query/index fingerprints, lexical and forced-choice replay, paired results and gates",flush=True)


def model_choices(texts,lookup,values,score_prompts):
    stations = [station(q,lookup) for q in texts]
    prompts,orders = [],[]
    for text,s in zip(texts,stations):
        if s<0:
            continue
        for permuted in (False,True):
            for axis in AXES:
                msg,order = prompt(normalized(text),axis,permuted)
                prompts.append(msg)
                orders.append(order)
    raw = score_prompts(prompts) if prompts else []
    logits = iter(canonical(scores,mapping) for scores,mapping in zip(raw,orders,strict=True))
    rows = []
    for s in stations:
        scores = [[next(logits) for axis in AXES] for _ in range(2)] if s>=0 else []
        pred = choices(s,scores)
        rows.append(dict(scores=scores,pred=pred,
                         answer={a:values[i] if i>=0 else None for a,i in pred.items()}))
    if next(logits,None) is not None:
        raise RuntimeError("spare scores")
    return rows


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result,(time.perf_counter()-start)*1000


def collect(name,fn,tasks):
    # Warm up on an unrelated station-like template with a real ID; do not tune or save the response.
    valid = [t[0] for t in tasks if t[3]=="positive"]
    warm = [re.search(r"ST-\d{5}",q)[0]+" temperature near the lobby?" for q in valid[:BATCH]]
    fn(warm)
    singles = [timed(lambda:fn([q]))[1] for q in valid[:8]]
    batches,rows = [],[]
    for start in range(0,len(tasks),BATCH):
        texts = [t[0] for t in tasks[start:start+BATCH]]
        out,wall = timed(lambda:fn(texts))
        batches.append(dict(n=len(texts),wall_ms=wall))
        rows.extend(out)
        if start%(4*BATCH)==0:
            print(name,start,len(tasks),round(wall,2),"ms",flush=True)
    total = sum(x["wall_ms"] for x in batches)
    return rows,dict(single_positive_ms=singles,median_single_ms=statistics.median(singles),batches=batches,
                     ms_per_query=total/len(tasks),queries_per_s=1000*len(tasks)/total)


def vectorize(host,tok,texts):
    tokens = tok(texts,return_tensors="pt",padding=True).to(host.device)
    h = host.model(**tokens,use_cache=False).last_hidden_state.float()
    mask = tokens.attention_mask.unsqueeze(-1)
    return F.normalize((h*mask).sum(1)/mask.sum(1))


def dense_run(host,tok,lookup,values,tasks):
    # Match r006's average of the first 16 blocks, before terminal RMSNorm.
    layers,norm = host.model.layers,host.model.norm
    previous = tok.padding_side
    tok.padding_side = "right"
    host.model.layers = layers[:16]
    host.model.norm = torch.nn.Identity()
    try:
        bank = vectorize(host,tok,CHANNELS)
        def lookup_dense(batch):
            slots = [station(q,lookup) for q in batch]
            x = vectorize(host,tok,[STATION.sub("",q) for q in batch])
            indices = (x@bank.T).argmax(1).tolist()
            ids = [s*64+c if s>=0 else -1 for s,c in zip(slots,indices)]
            return list(zip(ids,fetch(ids,values)))
        predictions,timing = collect("slot_dense",lookup_dense,tasks)
        return predictions,timing,len(bank.cpu().numpy().tobytes())
    finally:
        host.model.layers = layers
        host.model.norm = norm
        tok.padding_side = previous


def scorer(host,tok):
    ids = [tok.encode(t,add_special_tokens=False) for t in LETTERS]
    if any(len(row)!=1 for row in ids) or len({row[0] for row in ids})!=len(LETTERS):
        raise RuntimeError("choice labels must be distinct single tokens")
    labels = torch.tensor([row[0] for row in ids],device=host.device)
    def predict(messages):
        result = []
        for j in range(0,len(messages),BATCH):
            prompts = [tok.apply_chat_template(m,tokenize=False,add_generation_prompt=True)
                       for m in messages[j:j+BATCH]]
            inputs = tok(prompts,return_tensors="pt",padding=True,add_special_tokens=False).to(host.device)
            logits = host(**inputs,logits_to_keep=1,use_cache=False).logits[:,-1]
            selected = logits.index_select(1,labels).float()
            if not torch.isfinite(selected).all():
                raise RuntimeError("nonfinite logits")
            result.extend(selected.tolist())
        return result
    return predict,labels.tolist()


@torch.inference_mode()
def run(size,seed,path):
    import transformers
    model_id = f"Qwen/Qwen2.5-Coder-{size}-Instruct"
    torch.manual_seed(seed)
    stations,table,tasks = fixture(seed)
    blob,sizes = serialize(stations,table)
    lookup,values = receive(blob)
    record = dict(experiment="MB177_r007",size=size,model=model_id,revision=PINS[size],
                  torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),seed=seed,
                  fixture_sha256=fingerprint(tasks),index_sha256=hashlib.sha256(blob).hexdigest(),
                  bytes=sizes,schema=schema(),counts=dict(Counter(t[3] for t in tasks)),timings={},
                  primary="mean of de-permuted next-token logits per axis. Reject if either axis NONE.",
                  gate=">=346/384, beats lexical and slot_dense, >=52/64 per language, 96/96 station rejects, >=44/48 each semantic reject kind, <=128 KiB serialized index.",
                  timing="Warm synchronized batch wall, text through host lookup. Includes both orderings and both fields, no single-order speed claim. Excludes model and index build. Single positive probes are separate. Payload excludes shared model, tokenizer, code and runtime objects.",
                  scope="No training. Same multilingual templates as r006; new station assignments. New unknown metric/location and conflicting fields use the same templates.",
                  complete=False)
    save(path,record)
    print(model_id,PINS[size],record["counts"],flush=True)
    options = dict(revision=PINS[size],local_files_only=True)
    tok = transformers.AutoTokenizer.from_pretrained(model_id,padding_side="left",**options)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    host = transformers.AutoModelForCausalLM.from_pretrained(model_id,dtype=torch.bfloat16,**options).cuda().eval()
    torch.cuda.reset_peak_memory_stats()
    def lex(batch):
        indices = lexical(batch,lookup)
        return list(zip(indices,fetch(indices,values)))
    lexical_preds,record["timings"]["lexical"] = collect("lexical",lex,tasks)
    dense,record["timings"]["slot_dense"],record["dense_extra_vector_bytes"] = dense_run(host,tok,lookup,values,tasks)
    save(path,record)
    predict,record["letter_ids"] = scorer(host,tok)
    primary,record["timings"]["two_axis_both_orders"] = collect("two_axis",lambda batch:model_choices(batch,lookup,values,predict),tasks)
    for i,(text,target,lang,kind) in enumerate(tasks):
        row = primary[i]
        row.update(id=i,text=text,expected=target,value=values[target] if target>=0 else None,lang=lang,kind=kind)
        for arm,outputs in (("lexical",lexical_preds),("slot_dense",dense)):
            row["pred"][arm],row["answer"][arm] = outputs[i]
    record["rows"] = primary
    record["results"],record["paired"] = evaluate(primary)
    record["checks"],record["verdict"] = verdict(record["results"],len(blob))
    record["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    record["complete"] = True
    verify(record)
    save(path,record)
    print(record["verdict"],record["checks"],record["results"]["mean"],flush=True)


def smoke(seed):
    torch.set_num_threads(1)
    stations,table,tasks = fixture(seed)
    blob,sizes = serialize(stations,table)
    lookup,values = receive(blob)
    assert list(values)==table.tolist() and len(blob)==sizes["total"]
    assert Counter(t[3] for t in tasks)==dict(positive=384,unknown=48,ambiguous=48,**{k:48 for k in NEG})
    for q,row,lang,kind in tasks:
        s = station(q,lookup)
        assert (s<0)==(kind in ("unknown","ambiguous"))
        if row>=0:
            assert row//64==s
        for axis in AXES:
            _,perm = prompt(normalized(q),axis,True)
            assert sorted(perm)==list(range(9)) and all(a!=b for a,b in enumerate(perm))
            assert canonical(perm,perm)==list(range(9))
    assert station("ST-99999",lookup)==station(stations[0]+" "+stations[1],lookup)==-1
    try:
        receive(blob[:-1])
    except ValueError:
        pass
    else:
        raise AssertionError("invalid payload")
    def oracle(messages):
        result = []
        for _,user in messages:
            text = user["content"]
            expected = "temperature" if "ONE measurement" in text else "lobby"
            result.append([int(letter+". "+expected+"\n" in text) for letter in LETTERS])
        return result
    out = model_choices([stations[0]+" test","ST-99999",stations[1]+" test"],lookup,values,oracle)
    assert [r["pred"]["mean"] for r in out]==[2,-1,66]
    assert out[2]["answer"]["mean"]==values[66]
    yes = [1]+[0]*8
    no = [0]*8+[2]
    assert choices(4,[[yes,no],[yes,yes]])["mean"]==-1
    assert choices(4,[[yes,no],[yes,yes]])["agreement"]==-1
    perfect = {arm:dict(correct_rows=384 if arm=="mean" else 0,
                        by_language={l:64 for l in TASKS},rejected={k:48 for k in ("unknown","ambiguous",*NEG)}) for arm in ARMS}
    assert verdict(perfect,len(blob))[1]=="KEEP"
    perfect["mean"]["rejected"]["unseen_metric"]=43
    assert verdict(perfect,len(blob))[1]=="KILL"
    print("PASS fixture",fingerprint(tasks),"index",sizes,"station parser, derangement, evidence join, semantic rejects and gates")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=177007)
    parser.add_argument("--size",choices=("3B","14B"),default="3B")
    parser.add_argument("--out",type=Path,default=Path("/tmp/mb177_r007.json"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--smoke","--self-test",action="store_true")
    group.add_argument("--verify",type=Path)
    args = parser.parse_args()
    if args.smoke:
        smoke(args.seed)
    elif args.verify:
        verify(json.loads(args.verify.read_text()))
    else:
        run(args.size,args.seed,args.out)
