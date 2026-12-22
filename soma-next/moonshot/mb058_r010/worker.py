"""MB058 r010. Paired prefill instrument. Only blind inputs and no answer keys."""
from pathlib import Path
import argparse,hashlib,json,random,time

MODEL="Qwen/Qwen2.5-Coder-14B-Instruct"
REV="aedcc2d42b622764e023cf882b6652e646b95671"
def check(ok,why):
    if not ok:raise ValueError(why)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def wire(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def save(path,obj):
    tmp=path.with_suffix(".partial")
    tmp.write_bytes(wire(obj)+b"\n")
    tmp.replace(path)

# Full payload bytes for all files from the pinned revision. Xet object IDs are not SHA256 values.
BLOBS = {
    "config.json": {
        "bytes": 663,
        "sha256": "9051fe83840dcd3a0f7e9f5b3372fc3927419eb56983273eac2dc635a5da7eae"
    },
    "generation_config.json": {
        "bytes": 243,
        "sha256": "fdaccbcb02f3e1e7914ccb0f69ebe899071ffd27cf825166d823163e156870f2"
    },
    "merges.txt": {
        "bytes": 1671839,
        "sha256": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"
    },
    "model-00001-of-00006.safetensors": {
        "bytes": 4986211280,
        "sha256": "b14a60aa35c07e58da61cbe6c8b2819e60a043dd98001f14736045c6062e79a0"
    },
    "model-00002-of-00006.safetensors": {
        "bytes": 4954847344,
        "sha256": "03b8de22c48a523646ac0a38aa36471529e22cdd1238ce43b44bf5014d64098a"
    },
    "model-00003-of-00006.safetensors": {
        "bytes": 4954847392,
        "sha256": "97587f9d511af15bce6295a15b10c43f504b16fcddf22db9c87356df17ffff3f"
    },
    "model-00004-of-00006.safetensors": {
        "bytes": 4954847392,
        "sha256": "ed34a72606341f8774d21661ad8ec9e59deffad8c63ceebd2f6db86f163bee7d"
    },
    "model-00005-of-00006.safetensors": {
        "bytes": 4954847392,
        "sha256": "657a6388cfe547498159dfb6507b9c1ead09a6fbab154c22942bbf963aef4208"
    },
    "model-00006-of-00006.safetensors": {
        "bytes": 4734533160,
        "sha256": "3dbbc07addfc989662fd6bf88798970b278c98630f88eed5d23256fc99365dae"
    },
    "model.safetensors.index.json": {
        "bytes": 47472,
        "sha256": "425811015c8708208c9efc04c4cfae250c7927a1b04c99dda5a9121caf4bf77a"
    },
    "tokenizer.json": {
        "bytes": 7031645,
        "sha256": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
    },
    "tokenizer_config.json": {
        "bytes": 7305,
        "sha256": "959e7f1d9a1b7641a6d6ce05ca97b75c7894fcb66cbe5a040406458fb1128ee4"
    },
    "vocab.json": {
        "bytes": 2776833,
        "sha256": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
    }
}
def snapshot():
    from huggingface_hub import try_to_load_from_cache
    cfg=try_to_load_from_cache(MODEL,"config.json",revision=REV)
    check(isinstance(cfg,(str,Path)) and Path(cfg).parent.name==REV,"missing cached revision")
    check(Path(cfg).parent.parent.name=="snapshots","unexpected cache")
    measured={}
    for name,want in BLOBS.items():
        path=Path(cfg).parent/name
        check(path.is_file() and path.stat().st_size==want["bytes"],"checkpoint size "+name)
        with path.open("rb") as stream:
            measured[name]=dict(bytes=path.stat().st_size,sha256=hashlib.file_digest(stream,"sha256").hexdigest())
        check(measured[name]==want,"checkpoint bytes "+name)
    return measured

now=time.perf_counter
SEED=58010
LOCAL={'score.py': '4042548b92188867d786d8edad192022a2884cec0a591f10ddfa7c92bf155d2a', 'bank.py': '0ff3c160fe8e95a59618372040bb90cdc99588eb856921eb90b180093393210a', 'PROTOCOL.md': '8979573901c170bacc97fa4ad7a7211caf203e5eb8c3ea8b2d7ac3b3908905e7'}
PUBLIC="629f0e2b667653c0854d613c7175b9d733ea6f026c61f483e00bfd8a0e22d777"
SPARSE=(0,8,1,9,2,10,3,11)
WIDTHS=[4]*16+[4,4,4,4,2,2,1,1]
SYSTEM=("Identify the Rust function implicated by this maintenance ticket. Each candidate contains a defect. "
        "Select the routine intended to meet the requested contract. Use exactly one letter A through H.\n")
LETTERS="ABCDEFGH"
ARMS=("plain","cache","gap","guard")
REPEATS=2


def schedule():
    for rep in range(REPEATS):
        for i in (0,8,1,9,2,10,3,11,4,12,5,13,6,14,7,15,*range(16,24)):
            arms=ARMS[i%4:]+ARMS[:i%4]
            for arm in (arms if not rep else arms[::-1]):
                yield rep,i,arm


def encode(tok,item):
    prompts=[]
    for question in item["queries"]:
        dialog=[dict(role="system",content=SYSTEM+item["source"]),dict(role="user",content=question)]
        prompts.append(tok.apply_chat_template(dialog,tokenize=False,add_generation_prompt=True))
    def ids(text):return tok.encode(text,add_special_tokens=False)
    start=prompts[0].split("<|im_end|>",1)[0]+"<|im_end|>"
    prefix=ids(start)
    suffixes=[ids(x[len(start):]) for x in prompts]
    check(all(x.startswith(start) and ids(x)==prefix+y for x,y in zip(prompts,suffixes)),"prefix seam")
    check(64<=len(prefix)<=1024 and all(1<=len(x)<=256 for x in suffixes),"length")
    return dict(prefix=prefix,suffixes=suffixes,prompt_sha=sha(wire(prompts)))


def pack(doc,start,n,pad,left=False):
    prefix=doc["prefix"]
    tails=doc["suffixes"][start:start+n]
    width=max(map(len,tails))
    ids,mask,pos=[],[],[]
    for tail in tails:
        extra=width-len(tail)
        if left:
            ids.append([pad]*extra+prefix+tail)
            mask.append([0]*extra+[1]*(len(prefix)+len(tail)))
            pos.append([0]*extra+list(range(len(prefix)+len(tail))))
            continue
        ids.append(prefix+[pad]*extra+tail)
        mask.append([1]*len(prefix)+[0]*extra+[1]*len(tail))
        pos.append(list(range(len(prefix)))+[0]*extra+list(range(len(prefix),len(prefix)+len(tail))))
    return ids,mask,pos


def storage(cache):
    tensors=[t for layer in cache.layers for t in (layer.keys,layer.values)]
    return dict(logical=sum(t.nbytes for t in tensors),
                retained=sum({t.untyped_storage().data_ptr():t.untyped_storage().nbytes() for t in tensors}.values()))


def admit(width,k):
    return width==4 and k>=256


def fallback(scores):
    for row in scores:
        ranked=sorted(row)
        if ranked[-1]-ranked[-2]<=.5:return True
    return False


def service(model,doc,labels,pad,arm,sync,width):
    import torch

    dev=labels.device
    k=len(doc["prefix"])
    def tensor(x):return torch.tensor(x,device=dev,dtype=torch.long)
    sync()
    t0=now()
    cached=arm=="cache" or (arm=="guard" and admit(width,k))
    cache=None
    if cached:
        cache=model.model(input_ids=tensor([doc["prefix"]]),attention_mask=tensor([[1]*k]),
                    position_ids=tensor([list(range(k))]),use_cache=True).cache
        if width>1:cache.batch_repeat_interleave(width)
    sync()
    ready=now()
    build=ready-t0
    spans=[]
    for start in range(0,len(doc["suffixes"]),width):
        t=now()
        ids,mask,pos=pack(doc,start,width,pad,left=not cached and arm!="gap")
        off=k if cached else 0
        out=model(input_ids=tensor([r[off:] for r in ids]),attention_mask=tensor(mask),
                  position_ids=tensor([r[off:] for r in pos]),cache=cache,use_cache=cached,logits_to_keep=1)
        z=out.logits[:,-1,:].index_select(1,labels).float().tolist()
        if cached:
            cache=out.cache
            check(cache.get_seq_length()==len(ids[0]),"suffix length")
            cache.crop(k-len(ids[0]))
            check(cache.get_seq_length()==k,"crop")
        del out
        sync()
        draft=z
        retry=False
        retry_time=0.
        if arm=="guard" and cached and fallback(draft):
            retry=True
            begin=now()
            ids,mask,pos=pack(doc,start,width,pad,left=True)
            out=model(input_ids=tensor(ids),attention_mask=tensor(mask),position_ids=tensor(pos),
                      cache=None,use_cache=False,logits_to_keep=1)
            z=out.logits[:,-1,:].index_select(1,labels).float().tolist()
            del out
            sync()
            retry_time=now()-begin
        elapsed=now()-t
        spans.append(dict(start=start,padded=len(ids[0]),draft=draft,scores=z,retry=retry,
                          retry_s=retry_time,seconds=elapsed))
    sync()
    total=now()-t0
    # Inspect physical storage after the last crop, outside the service clock.
    return dict(cached=cached,width=width,build_s=build,total_s=total,batches=spans,storage=storage(cache) if cached else None)


def run(path):
    import torch,transformers
    t0=now()
    data=Path("public.json").read_bytes()
    check(sha(data)==PUBLIC,"sealed prompts")
    modules=json.loads(data)
    torch.manual_seed(SEED)
    measured=snapshot()
    check(sum(x["bytes"] for x in measured.values())<=30_000_000_000,"checkpoint cap")
    t1=now()
    cfg=dict(revision=REV,local_files_only=True)
    tok=transformers.AutoTokenizer.from_pretrained(MODEL,padding_side="left",**cfg)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    codes=[tok.encode(c,add_special_tokens=False) for c in LETTERS]
    check(all(len(x)==1 for x in codes) and len({x[0] for x in codes})==8,"letter token")
    labels=torch.tensor([v[0] for v in codes],device="cuda")
    model=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,
        device_map={"":0},low_cpu_mem_usage=True,attn_implementation="sdpa",**cfg).eval().requires_grad_(False)
    sync=torch.cuda.synchronize
    sync()
    t2=now()
    docs=[]
    for m in modules:
        t=now()
        doc=encode(tok,m)
        doc["encode_s"]=now()-t
        docs.append(doc)
    report=dict(revision=REV,seed=SEED,public=PUBLIC,measured=measured,gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__),transformers=transformers.__version__,labels=labels.tolist(),
                pad=tok.pad_token_id,checkpoint_s=t1-t0,load_s=t2-t1,docs=docs,complete=False,runs=[])
    save(path,report)
    with torch.inference_mode():
        t=now()
        # Disjoint warmup tokens, no target prompts.
        warm=dict(prefix=[codes[0][0]]*384,suffixes=[[codes[1][0]]*(30+j) for j in range(8)])
        for arm in ARMS:
            service(model,warm,labels,tok.pad_token_id,arm,sync,4)
        report["warmup_s"]=now()-t
        for rep,i,arm in schedule():
            torch.cuda.reset_peak_memory_stats()
            row=service(model,docs[i],labels,tok.pad_token_id,arm,sync,WIDTHS[i])
            row.update(rep=rep,module=i,arm=arm,peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
            check(row["peak"]<=38*1024**3 and (not row["storage"] or row["storage"]["retained"]<=1024**3),"memory bound")
            report["runs"].append(row)
            if len(report["runs"])%8==0:
                print(len(report["runs"]),row["peak"],round(now()-t0,2),flush=True)
                save(path,report)
    report.update(complete=True,worker_s=now()-t0)
    save(path,report)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    check(args.seed==SEED,"fixed seed")
    run(args.out)
