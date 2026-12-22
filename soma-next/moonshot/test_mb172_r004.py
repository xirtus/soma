"""CPU proof of cache rollback, independent token replay and scoring."""
import ast
from collections import Counter
import copy
import random
from types import SimpleNamespace
import unittest
import experiment_mb172_r004_edits as e
import verify_mb172_r004 as v
import torch


class Cache:
    def __init__(self):
        self.crop(0)
    def crop(self,n):
        self.length=self.length+n if n<0 else n
        t=torch.empty((2,1,self.length,1))
        self.layers=[SimpleNamespace(keys=t,values=t)]
    def get_seq_length(self):return self.length


class Scripted:
    def __init__(self,width,answers):
        self.width=width
        self.answers=answers
    def __call__(self,input_ids,attention_mask,position_ids,logits_to_keep,use_cache,cache=None):
        c=cache or Cache()
        c.crop(c.length+input_ids.size(1))
        assert c.length==attention_mask.size(1)
        assert torch.equal(position_ids,(attention_mask.cumsum(-1)-1).clamp_min(0)[:,-input_ids.size(1):])
        j=c.length-self.width+1-logits_to_keep
        predicted=[(seq+[1]*40)[j:j+logits_to_keep] for seq in self.answers]
        return SimpleNamespace(cache=c,logits=torch.nn.functional.one_hot(torch.tensor(predicted),64))


class Lookup(unittest.TestCase):
    def test_schedule(self):
        rows=list(e.bank.schedule())
        self.assertEqual(Counter(x[0] for x in rows),dict(mixed4=24,edit4=6,novel4=6,edit1=12,novel1=8))
        self.assertEqual(e.contract()["fixture"],v.FIXTURE)
        self.assertEqual(sum(len(t) for _,t,_ in rows),164)
        seen=set()
        for group,items,order in rows:
            for t in items:
                if group.endswith("4"):
                    self.assertNotIn(t["user"],seen)
                    seen.add(t["user"])
                if t["kind"]=="edit":
                    self.assertNotIn(t["target"],t["user"])
                    self.assertIn(t["source"],t["user"])
                    if t["language"]=="python":
                        ast.parse(t["target"])

    def test_reference(self):
        rng=random.Random(172004)
        for _ in range(500):
            src=[rng.randrange(6) for _ in range(48)]
            end=rng.randrange(5,49)
            out=src[max(0,end-rng.randint(2,20)):end]
            limit=rng.randint(0,7)
            self.assertEqual(e.draft(src,e.index(src),out,limit,{1}),v.propose(src,out,limit,{1}))

    def test_rollback_and_eos(self):
        seq=list(range(5,25))
        answers=[seq[:5]+[1],seq[:8]+[45]+seq[9:17]+[1]]
        x=torch.tensor([seq,seq])
        mask=torch.ones_like(x)
        model=Scripted(20,answers)
        lookup=e.decode(model,x,mask,"lookup",{1},{1},25)
        ar=e.decode(model,x,mask,"ar",{1},{1},25)
        self.assertEqual(ar["ids"],answers)
        self.assertEqual(ar["ids"],lookup["ids"])
        proof=v.replay("lookup",lookup,x.tolist(),20,{1},{1},25,1)
        self.assertGreater(proof["discarded_positions"],0)
        self.assertGreater(proof["accepted_steps"],0)
        self.assertLess(proof["calls"],len(answers[-1]))
        bad=copy.deepcopy(lookup)
        next(t for t in bad["traces"] if t[1]>1)[3][0][0]+=1
        with self.assertRaisesRegex(ValueError,"draft content"):
            v.replay("lookup",bad,x.tolist(),20,{1},{1},25,1)
        bad=copy.deepcopy(lookup)
        next(t for t in bad["traces"] if t[2]>1)[2]=1
        with self.assertRaisesRegex(ValueError,"certified span"):
            v.replay("lookup",bad,x.tolist(),20,{1},{1},25,1)

    @torch.inference_mode()
    def test_qwen(self):
        from transformers import Qwen2Config,Qwen2ForCausalLM
        torch.set_num_threads(1)
        torch.manual_seed(172004)
        cfg=Qwen2Config(vocab_size=64,hidden_size=32,num_hidden_layers=2,num_attention_heads=4,
            num_key_value_heads=2,intermediate_size=64,pad_token_id=0)
        cfg._attn_implementation="sdpa"
        model=Qwen2ForCausalLM(cfg).eval()
        x=torch.randint(1,60,(4,18))
        mask=(torch.arange(18)>=torch.arange(4).view(-1,1)).long()
        x*=mask
        a=e.decode(model,x,mask,"ar",set(),set(),19)
        lookup=e.decode(model,x,mask,"lookup",set(),set(),19)
        self.assertEqual(a["ids"],lookup["ids"])
        for j in range(4):
            single=e.decode(model,x[j:j+1,j:],mask[j:j+1,j:],"ar",set(),set(),19)
            self.assertEqual(single["ids"],[a["ids"][j]])
        v.replay("lookup",lookup,[x[j,j:].tolist() for j in range(4)],18,set(),set(),19,2)

    def test_audit(self):
        # Complete synthetic trace with one-token EOS in all rows. Exact parity cannot override failed utility.
        pieces={"151645":"<|im_end|>","151643":"<|endoftext|>"}
        table={b:c for c,b in v.BYTE.items()}
        def encode(text):
            for b in text.encode():
                pieces[str(b+300)]=table[b]
            return [b+300 for b in text.encode()]
        batches=[]
        for group,tasks,order in e.bank.schedule():
            x=[encode(v.prompt(t["user"])) for t in tasks]
            w=max(map(len,x))
            mask=[[0]*(w-len(y))+[1]*len(y) for y in x]
            x=[[151643]*(w-len(y))+y for y in x]
            out=dict(ids=[[151645] for _ in tasks],initial=[[151645] for _ in tasks],traces=[],kv_lengths=[[w,w]]*36,
                     setup_s=.01,tokenize_s=.01,prefill_s=.04,decode_s=.01,inference_s=.08,wall_s=.1,
                     peak_allocated_bytes=1,texts=[""]*len(tasks))
            batches.append(dict(group=group,cases=[t["id"] for t in tasks],mask=mask,order=order,input_ids=x,
                              ar=out,lookup=copy.deepcopy(out)))
        rec=dict(complete=True,contract=e.contract(),matrices=252,batches=batches,pieces=pieces,pad=151643,
                 eos=[151643,151645],special=[151643,151645],job_s=20.,
                 startup_s=dict(tokenizer=1.,load=1.,q4=1.),warmup_s=dict(ar1=1.,ar4=1.,lookup1=1.,lookup4=1.))
        rec["evidence_sha256"]=e.digest([pieces,batches])
        report=v.audit(rec)
        self.assertFalse(report["summary"]["passes"])
        self.assertEqual(report["summary"]["exact_sequences"],164)
        out=batches[0]["lookup"]
        out["ids"][0]=out["initial"][0]=[151643]
        rec["evidence_sha256"]=e.digest([pieces,batches])
        summary=v.audit(rec)["summary"]
        self.assertEqual(summary["exact_sequences"],163)
        self.assertNotIn("speedup",summary["groups"]["mixed4"])
