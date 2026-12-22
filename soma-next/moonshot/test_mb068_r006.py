"""No checkpoint download. Qwen2 configuration-only shape check and real CPU packets."""
from itertools import product
from pathlib import Path
import json
import math
import unittest
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM
import experiment_mb068_r006_practical as e
import verify_mb068_r006 as v


def config():
    return dict(vocab_size=151936,hidden_size=2048,intermediate_size=11008,num_hidden_layers=36,
                num_attention_heads=16,num_key_value_heads=2,tie_word_embeddings=True)


class Practical(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(6805)

    def test_pinned_layout(self):
        self.assertEqual(e.REV,"488639f1ff808d1d3d0ba301aef8c11461451ec5")
        with torch.device("meta"):
            model=Qwen2ForCausalLM(Qwen2Config(**config()))
        state=model.state_dict()
        state.pop(e.HEAD)
        self.assertEqual({n:tuple(w.shape) for n,w in state.items()},e.specs(151936,True))
        self.assertEqual(sum(t.numel() for t in state.values()),3085938688)
        archive=Path(__file__).with_name("colab_20261214")/"010-mb068-r005"/"result.json"
        costs={"q2":877568456,"edge":1039606216,"shuffle":1039606216,"q4":1562354120}
        for label,n in costs.items():
            raw,d=e.manifest(config(),label)
            self.assertEqual(d["projection_bytes"],n)
            self.assertEqual(len(raw)+sum(d["tensor_bytes"].values()),d["stream_bytes"])
            self.assertEqual(d["within_limit"],label!="q4")
            if archive.exists():
                r=json.loads(archive.read_text())["results"]
                key={"q4":"q4_q3x0_q4x108","q2":"base_q3x0_q4x0"}.get(label,label+"_q3x44_q4x6")
                self.assertEqual(d["plan"],r[key]["plan"])
                self.assertEqual(n,r[key]["projection_bytes"])
        for tied in (True,False):
            cfg={**config(),"tie_word_embeddings":tied,"vocab_size":152064}
            edge=e.manifest(cfg,"edge")[1]
            shuffle=e.manifest(cfg,"shuffle")[1]
            self.assertEqual(edge["stream_bytes"],shuffle["stream_bytes"])
            self.assertLess(edge["stream_bytes"],e.LIMIT)

    def test_boundaries(self):
        h=e.p.prior.w12.build_hadamard(64,"cpu")
        books=[torch.tensor(b) for b in e.p.BOOKS]
        for name,rows,bits in (("mlp",128,2),("mlp",128,3),("attn",128,4),
                               (e.EMBED,4096+8,4),(e.HEAD,32,16)):
            w=(torch.randn(rows,128)*.025).bfloat16()
            scale=torch.linspace(.75,1.25,128).half()
            out=torch.empty_like(w)
            buf=e.encode(name,w,bits,scale,h,books)
            self.assertEqual(len(buf),e.lengths(name,w.shape,bits))
            e.restore(name,out,bits,buf,h,books)
            expected=w if bits==16 else e.p.decode(e.p.encode(w,scale,bits,h,books),h,books)
            self.assertTrue(torch.equal(expected,out))
            self.assertLess((w.float()-out).norm()/w.float().norm(),.39)
            for bad in (buf[:-1],buf+b"x"):
                with self.assertRaises(ValueError):
                    e.restore(name,out,bits,bad,h,books)

    def test_math(self):
        computed=[17+29-9-6,18*80//45,13*8-11*6,14*math.ceil(187/14)-187,
                  math.lcm(18,24),84*100*100//125//80,math.factorial(4)*2,
                  sum((n%4==0)^(n%9==0) for n in range(1,91)),1+2*2**5,
                  math.comb(4,2)*5+math.comb(4,3),38*4-137,
                  sum(2!=a and a!=b and b!=2 for a,b in product(range(1,6),repeat=2))]
        self.assertEqual(v.MATH,computed)
        self.assertTrue(v.math_ok(1,r"Therefore $\boxed{32}$."))
        for bad in ("32",r"\boxed{32} or 3",r"\boxed{32}\boxed{32}",r"\boxed{33}"):
            self.assertFalse(v.math_ok(1,bad))

    def test_guard(self):
        baseline=dict(hits=18,by_kind=dict(rust=10,math=8))
        arm=dict(hits=16,by_kind=dict(rust=10,math=6),within_limit=True,ppl_ratio={k:1.3 for k in e.panel.FRESH})
        self.assertTrue(v.gate(arm,baseline))
        self.assertFalse(v.gate({**arm,"within_limit":False},baseline))
        self.assertFalse(v.gate({**arm,"by_kind":dict(rust=11,math=5)},baseline))
        arm["ppl_ratio"]["python"]=1.301
        self.assertFalse(v.gate(arm,baseline))

    def test_report(self):
        cfg=config()
        r=dict(experiment="MB068_r006",revision=e.REV,model=e.MODEL,seed=e.SEED,policy=e.POLICY,
               system=e.SYSTEM,limit=e.LIMIT,batch=e.BATCH,cap=e.CAP,complete=True,sources=e.sources(),
               data=e.inputs(),arms={},config=cfg)
        for a in e.ARMS:
            h,d=e.manifest(cfg,a)
            d["packet_sha256"]={n:e.sha(f"{n}-{b}".encode()) for n,_,b in e.c.unframe(h)[0]["entries"]}
            d["sha256"]=e.sha(h)
            d["ppl"]={k:dict(tokens=len(c),token_nll=1.,macro_ppl=math.e,token_ppl=math.e,
                        samples={n:dict(tokens=1,nll=1.) for n in c}) for k,c in e.corpora().items()}
            d["generation"]=dict(stops=[7],rows=[dict(id=t["id"],text="",input_ids=[3],generated_ids=[7])
                              for t in e.panel.cases()],batches=[dict(offset=i,seconds=.2,steps=1) for i in range(0,24,4)])
            r["arms"][a]=d
        v.validate(r)
        arm=r["arms"]["q2"]
        arm["stream_bytes"]+=1
        with self.assertRaisesRegex(ValueError,"stream_bytes"):
            v.validate(r)
        arm["stream_bytes"]-=1
        arm["packet_sha256"][e.EMBED]="0"*64
        with self.assertRaisesRegex(ValueError,"shared packet"):
            v.validate(r)
