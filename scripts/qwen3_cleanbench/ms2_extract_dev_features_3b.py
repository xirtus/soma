#!/usr/bin/env python3
"""M-S2 feature capture for the 160 dev answers of the Qwen2.5-Coder-3B spine.

Reuses the f247f20 M-S2 extractor: h_mid_prompt, h_mid_output_mean, jsd_token_mean.
Reconstructs prompt+reply token ids from transcripts (they contain no token ids).
Dev only; exploratory feature capture, no claim.
"""
import json, sys, time
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT=Path('/content/clean-bench-v1-15d6abd')
ANS=Path('/content/ms2_dev_answers_160.jsonl')
OUT=Path('/content/soma-cleanbench-v1-ms2dev-features-3b.jsonl')
MODEL='Qwen/Qwen2.5-Coder-3B-Instruct'; REV='488639f1ff808d1d3d0ba301aef8c11461451ec5'
sys.path.insert(0,str(ROOT/'evals')); sys.path.insert(0,str(Path(__file__).resolve().parent))
from soma_evals.task import load_suite
from soma_evals import prompt
import ms2_reference_f247f20 as ref

def main():
    tasks={t.id:t for t in load_suite(ROOT/'evals/tasks/clean-v1-dev')}
    recs=[json.loads(l) for l in ANS.read_text().splitlines() if l.strip()]
    print('answers',len(recs),'tasks',len(tasks),flush=True)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,torch_dtype=torch.float16,device_map='cuda')
    model.eval(); torch.set_grad_enabled(False)
    print('mid layer index',(len(model.model.layers)+1)//2, 'layers',len(model.model.layers),flush=True)
    done=set(); npass=0
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            if line.strip(): done.add(json.loads(line)['key'])
    f=OUT.open('a')
    for i,r in enumerate(recs,1):
        key=f"{r['id']}|{r['pass_index']}"
        if key in done: continue
        task=tasks[r['id']]; msgs=prompt.build_messages(task)
        ptxt=tok.apply_chat_template(msgs,add_generation_prompt=True,tokenize=False,enable_thinking=False)
        pids=tok(ptxt,return_tensors='pt').input_ids
        oids=tok(r['reply'],add_special_tokens=False,return_tensors='pt').input_ids
        full=torch.cat([pids,oids],dim=1).to('cuda')
        outids=oids[0].tolist()
        texts=[tok.decode([int(t)],skip_special_tokens=False) for t in outids]
        _,feats,tap=ref._features(model,full,outids,texts,8)
        tot=sum(x['token_count'] for x in feats)
        jsd=sum(x['mean_jsd']*x['token_count'] for x in feats)/tot if tot else 0.0
        rec={'key':key,'id':r['id'],'pass_index':r['pass_index'],'task_pass':bool(r['pass']),
             'prompt_tokens':int(pids.shape[1]),'output_tokens':len(outids),
             'jsd_token_mean':jsd, **tap}
        f.write(json.dumps(rec)+'\n'); f.flush()
        npass+=int(rec['task_pass'])
        print(f"[{i}/160] {r['id']} {r['pass_index']} pass={rec['task_pass']} h={tap['hidden_size']} j={jsd:.5f}",flush=True)
    f.close(); print('DONE',OUT,'passes',npass,flush=True)

if __name__=='__main__': main()
