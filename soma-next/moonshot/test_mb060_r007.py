"""Offline packet, accounting, synthetic summary and hook tests. No model downloads."""
import json
from pathlib import Path
import unittest
import torch
import experiment_mb060_r007_crossfit as e


class Crossfit(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(6007)
        torch.set_num_threads(1)
        self.h=e.c.hadamard("cpu")
        self.levels={k:torch.tensor(v) for k,v in e.LEVELS.items()}

    def test_packets(self):
        for name,bits in (("model.layers.0.mlp.up_proj.weight",2),("model.layers.0.mlp.down_proj.weight",3),
                          ("model.layers.0.self_attn.v_proj.weight",4),(e.EMBED,4)):
            w=(torch.randn(2053,384)*.02).bfloat16()
            w[0]=0
            x=torch.randn(24,384) if name!=e.EMBED else None
            packets=[]
            for feedback in (False,True):
                raw=e.packet(name,w,bits,x,self.h,self.levels,torch.Generator().manual_seed(1),feedback)
                out=torch.empty_like(w)
                e.restore(name,out,raw,self.h,self.levels)
                self.assertEqual(len(raw),e.size(name,w,bits))
                self.assertTrue((out[0]==0).all())
                self.assertLess((out.float()-w).norm()/w.float().norm(),{2:.42,3:.24,4:.15}[bits])
                for bad in (raw[:-1],raw+b"x"):
                    with self.assertRaises(ValueError):
                        e.restore(name,out,bad,self.h,self.levels)
                packets.append(raw)
            if bits<4:
                old=e.f.encode(name,w,bits,x,self.h,self.levels,torch.Generator().manual_seed(1))
                self.assertTrue(tuple(packets)==old)
            if x is None:self.assertTrue(packets[0]==packets[1])
            else:self.assertFalse(packets[0]==packets[1])

    def test_shapes(self):
        cfg={"vocab_size":151936,"tie_word_embeddings":True}
        archived=Path(__file__).with_name("colab_20261214")/"013a-mb068-r006"/"result.json"
        if archived.exists():
            cfg=json.loads(archived.read_text())["config"]
        head,plan=e.plan(cfg)
        self.assertTrue(plan["bytes"]<e.LIMIT)
        self.assertEqual(plan["bytes"],len(head)+sum(plan["sizes"].values()))
        self.assertEqual(plan["params"],3085938688)
        self.assertEqual(set(plan["bits"].values()),{2,3,4,16})
        self.assertNotIn(e.HEAD,plan["bits"])
        self.assertEqual(len(e.corpus.documents("C")),16)
        self.assertEqual(e.contract()["fixture"],e.FIXTURE)

    def test_gate(self):
        def arm(nll,sse):
            return dict(losses={n:dict(tokens=5,nll=nll) for n in e.corpus.documents("C")},
                        sse={"sample":dict.fromkeys(("weight","A","B","C"),sse)})
        arms={k:arm(1.,1.) for k in (*e.ARMS,"bf16")}
        arms["A_feedback"]=arm(.99,.93)
        arms["B_feedback"]=arm(.99,.93)
        self.assertTrue(e.summarize(dict(arms=arms))["passes_both"])
        arms["A_feedback"]["sse"]["sample"]["B"]=.97
        self.assertFalse(e.summarize(dict(arms=arms))["passes_both"])
        arms["A_feedback"]=arm(.999,.2)
        self.assertFalse(e.summarize(dict(arms=arms))["passes_both"])
        arms["A_feedback"]=arm(.97,.2)
        for k,row in arms["A_feedback"]["losses"].items():
            if k.startswith("sql/"):row["nll"]=1.03
        self.assertFalse(e.summarize(dict(arms=arms))["passes_both"])

    @torch.inference_mode()
    def test_qwen(self):
        from transformers import Qwen2Config,Qwen2ForCausalLM
        cfg=Qwen2Config(vocab_size=256,hidden_size=128,num_attention_heads=4,num_key_value_heads=2,
             num_hidden_layers=2,intermediate_size=256,tie_word_embeddings=True)
        m=Qwen2ForCausalLM(cfg).eval().bfloat16()
        x=torch.randint(0,256,(1,26))
        state=m.state_dict()
        self.assertEqual(state.pop(e.HEAD).data_ptr(),state[e.EMBED].data_ptr())
        features={k:e.capture(m,x.roll(i,1)) for i,k in enumerate("ABC")}
        original={n:state[n].clone() for n in features["A"]}
        self.assertEqual(len(original),14)
        bits={n:e.rate(n,w) for n,w in state.items()}
        for key in e.ARMS:
            fit={} if key=="static" else features[key[0]]
            stream,_=e.encode(state,b"header",bits,fit,key.endswith("_feedback"),self.h,self.levels)
            for n,w in state.items():
                e.restore(n,w,stream[n],self.h,self.levels)
            result=e.local_error(state,original,features)
            self.assertEqual(len(result),14)
            self.assertTrue(all(r["C"]>0 for r in result.values()))
            self.assertEqual(e.losses(m,{"test":x})["test"]["tokens"],25)
            for n,w in original.items():state[n].copy_(w)
