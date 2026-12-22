import copy
import json
import unittest
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM
import experiment_mb107_r002_pairs as r
import experiment_p7_1_rustc_cartridge_export as p7
import eval_gate


class PairTest(unittest.TestCase):
    def test_stream(self):
        r.sources()
        s = r.streams()
        self.assertEqual(len(s[r.TARGET]),42480)
        self.assertEqual(r.sha(s[r.TARGET]),"e4fa4196465c259affb9eaaa85326e06d89be5c8210473d5b19a9d4e6c78d050")
        self.assertEqual(len(s),16)
        with self.assertRaises(ValueError):
            r.records(s[r.TARGET][:-1]+b"0")
        orig = r.decode(torch,s["full"],"cpu")
        for arm in r.PAIR:
            subset = r.decode(torch,s[arm],"cpu")
            self.assertEqual(set(k[0] for k in subset),set(r.PAIR[arm]))
            for k,ab in subset.items():
                for val,want in zip(ab,orig[k]):
                    self.assertTrue(torch.isfinite(val).all())
                    self.assertTrue(torch.equal(val,want))

    def test_vm(self):
        data = r.fixture()
        self.assertEqual(r.sha(json.dumps(data,sort_keys=True).encode()),r.FROZEN)
        for c in data["fresh"]+data["legacy"]:
            self.assertTrue(r.score(c["code"],c,False)["strict"])
            self.assertFalse(r.score(c["code"],c,True)["strict"])
            self.assertFalse(r.score(c["code"].replace("SPAWN","QUERY e0; SPAWN"),c,False)["valid"])
        self.assertEqual(len(set(r.DRIFT.values()) & set(eval_gate.HELD_OUT_DOMAINS.values())),0)
        c = data["legacy"][0]
        for val in ("nan","inf","1e999","__import__('os')"):
            self.assertFalse(r.score(c["code"].replace("3.0",val),c,False)["valid"])
        x = dict(name="test",code="soma_game test { SPAWN e0 AT (1,2) VEL (-1,1) HP 6; ACCEL e0 (4,2); TICK 0.5; DMG e0 8; HEAL e0 2; QUERY e0; }")
        self.assertEqual(r.state(r.parse(x["code"],"test")),("3/2","3","1","2","2"))
        self.assertFalse(r.score(x["code"].replace("DMG e0 8","DMG e0 10"),x,False)["strict"])

    def test_receipt(self):
        data = r.fixture()
        rec = dict(sources=r.sources(),fixture=data,seed=r.SEED,model=r.MODEL,revision=r.REV,
                   gate=r.GATE,streams=r.manifest(r.streams()),cap=r.CAP,quantized=252,
                   nll={a:{k:1. for k in r.DRIFT} for a in r.ARMS},batches=[],
                   ranking={f"{l}_{g}":0 for l in r.LAYERS for g in (0,1)})
        for split,i,a in r.plan():
            rows = []
            for c in data[split][i*12:i*12+12]:
                t = c["code"] if a==r.TARGET else "bad"
                rows.append(dict(name=c["name"],family=c["family"],prompt_sha=r.sha(c["question"].encode()),
                                 text=t,tokens=90,truncated=False,**r.score(t,c,False)))
            rec["batches"].append(dict(split=split,index=i,arm=a,rows=rows,wall_s=1.,load_s=.1))
        rec["summary"] = r.summarize(rec)
        r.verify(rec)
        self.assertEqual(rec["summary"]["verdict"],"KEEP_TWO_LAYER_SUBSET")
        rec["nll"][r.TARGET]["tick"] = 2
        self.assertEqual(r.summarize(rec)["verdict"],"NOT_CONFIRMED")
        rec["batches"][0]["rows"][0]["strict"] = None
        with self.assertRaises(ValueError):
            r.verify(rec)

    @torch.no_grad()
    def test_sdpa(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        conf = Qwen2Config(vocab_size=100,hidden_size=64,intermediate_size=128,num_hidden_layers=2,
                num_attention_heads=4,num_key_value_heads=2,head_dim=16,pad_token_id=0,eos_token_id=2)
        conf._attn_implementation="sdpa"
        m = Qwen2ForCausalLM(conf).eval()
        self.assertEqual(p7.quantize_spine_asym_4bit_inplace(m),14)
        for layer in m.model.layers:
            layer.register_forward_pre_hook(lambda mod,args,kw:(args,r.mask(torch,args[0],kw)),with_kwargs=True)
        ids = torch.randint(3,99,(2,150))
        ids[0,:10]=0
        mask = (ids!=0).long()
        out = m.generate(input_ids=ids,attention_mask=mask,min_new_tokens=4,max_new_tokens=4,do_sample=False)
        for j in (0,1):
            one = ids[j:j+1,10 if j==0 else 0:]
            result = m.generate(input_ids=one,attention_mask=torch.ones_like(one),min_new_tokens=4,max_new_tokens=4,do_sample=False)
            self.assertTrue(torch.equal(out[j,-4:],result[0,-4:]))
