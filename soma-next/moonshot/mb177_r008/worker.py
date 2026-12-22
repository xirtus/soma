"""Blind multilingual catalog lookup. Checkpoint payload verifier inherited from 028b."""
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
LOCAL={'panel.py': 'bf73570b9ff96dc898264e2c7b7cb3a28e0f59dbd62bc8bb540972dc2b61a051', 'score.py': '6931e8fb5424d8139308ec2939808e0ac70c39117699e5973f8005393668368c'}
SEED=177008
PUBLIC="4cd7df9d2c6c525d0ca56d12d0fbc1f327fddbefad8f088433059f9bb470796c"
BATCH=16
LETTERS="ABCDEFGHIJ"
ARMS=("control","multiple")
OPTIONS=(("notebook","pencil","backpack","umbrella","scarf","wallet","watch","mug"),
         ("red","green","blue","yellow","black","white","pink","orange"))
REJECT={"control":("unlisted or multiple","missing"),
        "multiple":("unlisted or missing","multiple")}
AXES=("product","color")
SYSTEM="Classify one field of a multilingual store catalog query. Reply with one option letter."
ASK=("Which {axis} does the customer request? Ignore the other field. "
     "Use the appropriate rejection option if the field is missing, unlisted, or names multiple choices.\n"
     "{options}\nCustomer: {text}\nLetter only:")


def order(text,axis,view):
    out=list(range(10))
    if view:
        rng=random.Random(sha(wire([text,axis])))
        while any(x==i for i,x in enumerate(out)):rng.shuffle(out)
    return out


def messages(text,arm,axis,view):
    vocab=OPTIONS[axis]+REJECT[arm]
    lines="\n".join(f"{c}. {vocab[i]}" for c,i in zip(LETTERS,order(text,axis,view)))
    return [dict(role="system",content=SYSTEM),
            dict(role="user",content=ASK.format(axis=AXES[axis],options=lines,text=text))]


def schedule(rows):
    for start in range(0,len(rows),BATCH):
        for arm in (ARMS if (start//BATCH)%2==0 else ARMS[::-1]):
            yield start,arm,rows[start:start+BATCH]


def run(path):
    import torch,transformers
    start_time=now()
    raw=Path("public.json").read_bytes()
    check(sha(raw)==PUBLIC,"public")
    rows=json.loads(raw)
    torch.manual_seed(SEED)
    measured=snapshot()
    hash_s=now()-start_time
    cfg=dict(revision=REV,local_files_only=True)
    tok=transformers.AutoTokenizer.from_pretrained(MODEL,padding_side="left",**cfg)
    tok.padding_side="left"
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    encoded=[tok.encode(c,add_special_tokens=False) for c in LETTERS]
    check(all(len(x)==1 for x in encoded) and len({x[0] for x in encoded})==10,"letters")
    labels=torch.tensor([x[0] for x in encoded],device="cuda")
    model=transformers.AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,
          low_cpu_mem_usage=True,device_map={"":0},**cfg).eval().requires_grad_(False)
    torch.cuda.synchronize()
    data=dict(measured=measured,seed=SEED,revision=REV,public=PUBLIC,letter_ids=labels.tolist(),
              torch=str(torch.__version__),transformers=transformers.__version__,
              gpu=torch.cuda.get_device_name(),hash_s=hash_s,load_s=now()-start_time-hash_s,
              complete=False,batches=[])
    @torch.inference_mode()
    def process(items,arm):
        prompts=[messages(x,arm,a,v) for x in items for v in (0,1) for a in (0,1)]
        scores=[]
        lengths=[]
        padded=0
        for j in range(0,len(prompts),BATCH):
            texts=[tok.apply_chat_template(t,tokenize=False,add_generation_prompt=True)
                   for t in prompts[j:j+BATCH]]
            batch=tok(texts,padding=True,add_special_tokens=False,return_tensors="pt")
            check(batch.input_ids.shape[1]<=256,"prompt overflow")
            lengths.extend(batch.attention_mask.sum(1).tolist())
            padded+=batch.input_ids.numel()
            out=model(**batch.to("cuda"),use_cache=False,logits_to_keep=1)
            scores.extend(out.logits[:,-1].index_select(1,labels).float().tolist())
        return dict(scores=scores,lengths=lengths,padded=padded,prompt_sha=sha(wire(prompts)))
    t=now()
    for arm in ARMS:process(["Find a purple suitcase for me."]*4,arm)
    torch.cuda.synchronize()
    data["warmup_s"]=now()-t
    for start,arm,items in schedule(rows):
        torch.cuda.synchronize()
        t=now()
        batch=process(items,arm)
        torch.cuda.synchronize()
        batch.update(start=start,arm=arm,seconds=now()-t)
        data["batches"].append(batch)
        if len(data["batches"])%16==0:
            print(len(data["batches"]),round(now()-start_time,2),flush=True)
            save(path,data)
    data.update(wall_s=now()-start_time,peak=torch.cuda.max_memory_allocated(),complete=True)
    save(path,data)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    check(args.seed==SEED,"fixed seed")
    run(args.out)
