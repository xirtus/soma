"""Public-only generation. Matched framing on two fixed SOMA-GAME subsets."""
import argparse
import json
from pathlib import Path
import random
import time
import experiment_mb107_r003_transfer as r3
from experiment_mb107_r003_transfer import prev,sha,wire,require

SEED,CAP,LIMIT,BATCH=107004,192,512,12
STYLES=("prose","alternate")
FRAMES=("bare","schema","example")
ARMS=("pair","full")
PACK=Path(__file__).with_name("mb107_r004_prompts.json")
PIN="5fd549340f73bdff4ffaad145caab776542320cd553f8b9eeb6cd04ea82ffd1b"
R3="85ad22d03cb7efdf1da2b6959b5e2e1aed7522397454b5da51ebc2148e5be72e"
PROTOCOL="51f1c133dee54ad67d2995d2fbc51f99fad09c05b66b3a49d2c950c768acb705"


def public():
    raw=PACK.read_bytes()
    require(sha(raw)==PIN,"prompt pack drift")
    data=json.loads(raw)
    require(len(data["rows"])==36 and len({r["name"] for r in data["rows"]})==36 and
            all(set(r)=={"name","prompts"} and set(r["prompts"])==set(STYLES) for r in data["rows"]),"schema")
    return data


def metadata():
    pins=r3.pins()
    require(pins[Path(r3.__file__).name]==R3,"r3 drift")
    pins[Path(__file__).name]=sha(Path(__file__).read_bytes())
    return dict(schema="soma.mb107.framing.4",sources=pins,prompts=PIN,protocol=PROTOCOL,seed=SEED,model=prev.MODEL,
                revision=prev.REV,cap=CAP,input_cap=LIMIT,batch=BATCH,
                carts={a:s for a,s in r3.manifest().items() if a in ARMS})


def messages(data,row,style,frame):
    require(frame in FRAMES and style in STYLES,"condition")
    setup=data["system"]+("\n"+data["schema"] if frame=="schema" else "")
    chat=[dict(role="system",content=setup)]
    if frame=="example":
        q,a=data["demos"][style]
        chat.extend([dict(role="user",content=q),dict(role="assistant",content=a)])
    return chat+[dict(role="user",content=row["prompts"][style])]


def plan():
    conditions=[(a,f) for a in ARMS for f in FRAMES]
    random.Random(SEED).shuffle(conditions)
    for n in range(6):
        for arm,frame in conditions[n:]+conditions[:n]:
            yield n//2,STYLES[n%2],arm,frame


def selected(data,i):
    return data["rows"][i*BATCH:(i+1)*BATCH]


def run(path):
    import torch
    import transformers
    rec=metadata()
    import experiment_p7_1_rustc_cartridge_export as p7
    require(not path.exists(),"fresh path")
    def now():
        torch.cuda.synchronize()
        return time.perf_counter()
    def save():
        tmp=path.with_suffix(".partial")
        tmp.write_bytes(wire(rec)+b"\n")
        tmp.replace(path)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    torch.set_grad_enabled(False)
    rec.update(complete=False,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
               transformers=transformers.__version__,batches=[])
    start=now()
    blobs=r3.transfer()
    data=public()
    opts=dict(revision=prev.REV,local_files_only=True)
    tok=transformers.AutoTokenizer.from_pretrained(prev.MODEL,padding_side="left",**opts)
    tok.padding_side="left"
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    def encode(chats):
        rendered=[tok.apply_chat_template(m,tokenize=False,add_generation_prompt=True) for m in chats]
        return tok(rendered,padding=True,add_special_tokens=False,return_tensors="pt")
    widths={}
    for i,s,_,f in plan():
        if (i,s,f) not in widths:
            widths[i,s,f]=encode([messages(data,c,s,f) for c in selected(data,i)]).input_ids.shape[1]
    require(max(widths.values())<=LIMIT,"input cap")
    rec["max_width"]=max(widths.values())
    rec["encoded_s"]=now()-start
    model=transformers.AutoModelForCausalLM.from_pretrained(prev.MODEL,dtype=torch.bfloat16,
          attn_implementation="sdpa",**opts).cuda().eval()
    rec["load_s"]=now()-start
    rec["quantized"]=p7.quantize_spine_asym_4bit_inplace(model,64)
    cfg=model.config
    require((cfg.hidden_size,cfg.num_attention_heads,cfg.num_key_value_heads,cfg.num_hidden_layers)==(2048,16,2,36)
            and getattr(cfg,"_commit_hash",None) in (None,prev.REV),"host")
    for i,layer in enumerate(model.model.layers):
        if i not in (0,4,8,12,16,20,24,28,35):
            layer.register_forward_pre_hook(lambda m,args,kw:(args,prev.mask(torch,args[0],kw)),with_kwargs=True)
    weights={(l,i):getattr(model.model.layers[l].self_attn,n).weight for l in prev.LAYERS
             for i,n in enumerate(("q_proj","v_proj","o_proj"))}
    base={k:w.detach().clone() for k,w in weights.items()}
    zero={k:p7.quantize_asym_q4_g64(w,64).to(w.dtype) for k,w in base.items()}
    def reset():
        for k,w in weights.items():
            w.copy_(base[k])
    def install(arm):
        if arm!="stock":
            if arm=="pair":
                for k in weights:
                    if k[0] in r3.REST:
                        weights[k].copy_(zero[k])
            for k,(a,b) in prev.decode(torch,blobs[arm],model.device).items():
                weights[k].copy_(p7.quantize_asym_q4_g64(base[k].float()+a@b,64))
    eos=model.generation_config.eos_token_id
    stops=set(eos if isinstance(eos,list) else [eos])
    warm=tok("SOMA-GAME",return_tensors="pt").to(model.device)
    model(**warm,use_cache=False,logits_to_keep=1)
    rec["setup_s"]=now()-start
    for i,style,arm,frame in plan():
        cases=selected(data,i)
        t=now()
        reset()
        u=now()
        install(arm)
        v=now()
        chats=[messages(data,c,style,frame) for c in cases]
        enc=encode(chats).to(model.device)
        width=enc.input_ids.shape[1]
        require(width==widths[i,style,frame],"width")
        g=now()
        pred=model.generate(**enc,max_new_tokens=CAP,do_sample=False,num_beams=1,
                             use_cache=True,pad_token_id=tok.pad_token_id,logits_to_keep=1)
        h=now()
        rows=[]
        for c,chat,seq,n in zip(cases,chats,pred[:,width:].tolist(),enc.attention_mask.sum(1).tolist(),strict=True):
            end=next((j+1 for j,x in enumerate(seq) if x in stops),None)
            text=tok.decode(seq[:end],skip_special_tokens=True)
            rows.append(dict(name=c["name"],prompt_sha=sha(wire(chat)),text=text,tokens=len(seq[:end]),
                             input=n,truncated=end is None))
        rec["batches"].append(dict(index=i,style=style,arm=arm,frame=frame,rows=rows,width=width,
            reset_s=u-t,install_s=v-u,encode_s=g-v,generate_s=h-g,wall_s=now()-v,
            input_tokens=sum(r["input"] for r in rows),generated_tokens=sum(r["tokens"] for r in rows)))
        print(i,style,arm,frame,width,round(now()-start,2),flush=True)
        save()
    rec.update(elapsed_s=now()-start,peak_bytes=torch.cuda.max_memory_allocated(),complete=True)
    save()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=[SEED],default=SEED)
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args().out)
