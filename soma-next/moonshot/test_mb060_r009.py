import json
from pathlib import Path
import unittest

import torch
import experiment_mb060_r009_curve as e


class Curve(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(len(e.contract()["corpus"]["E"]),4)
        self.assertEqual(len(e.panel.documents()),64)
        self.assertEqual(len(set(e.ORDER)),12)
        for n in (16,17,132,768):
            self.assertEqual(len(set(e.positions(n))),16)
            self.assertLess(max(e.positions(n)),n)
        archive=Path(__file__).with_name("colab_20261214")/"024-mb060-r008-balance"/"result.json"
        if archive.exists():
            original=json.loads(archive.read_bytes())
            cfg=original["config"]
            self.assertEqual(e.indices(original["tokens"]),{k:original["indices"]["rows"][k+"_balanced"] for k in "AB"})
        else:
            cfg={"vocab_size":151936,"tie_word_embeddings":True}
        _,rates=e.plans(cfg)
        for k,r in rates.items():
            print(k,r["bytes"],r["bpp"])
            self.assertLess(r["bpp"],3)
            self.assertEqual(r["bytes"]-rates["low"]["bytes"],len(e.DEPTH[k])*2*2048*11008//8)
        self.assertTrue(set(e.DEPTH["mid"])<set(e.DEPTH["high"]))

    def test_promotions(self):
        torch.set_num_threads(1)
        p=e.p
        torch.manual_seed(e.SEED)
        h=p.c.hadamard("cpu")
        levels={k:torch.tensor(v) for k,v in p.LEVELS.items()}
        w=(torch.randn(103,384)*.04).bfloat16()
        x=torch.randn(204,384)
        for proj in ("gate","up"):
            n=f"model.layers.0.mlp.{proj}_proj.weight"
            for feedback in (False,True):
                for bits in (2,3):
                    raw=p.packet(n,w,bits,x,h,levels,torch.Generator().manual_seed(6007),feedback)
                    y=torch.empty_like(w)
                    e.restore(n,y,raw,bits,h,levels)
                    self.assertLess((w.float()-y.float()).norm()/w.float().norm(),.42 if bits==2 else .25)
                    with self.assertRaises(ValueError):e.restore(n,y,raw,5-bits,h,levels)

    def test_guard(self):
        arms={}
        for name in ("bf16",*e.ORDER):
            f=name.endswith("_feedback")
            arms[name]=dict(losses={k:dict(tokens=97,nll=.98 if f else 1.) for k in e.panel.documents()},
                            sse={"n":dict.fromkeys(("weight","own","opposite",*e.panel.E),.7 if f else 1.)})
        s=e.summary(dict(arms=arms))
        self.assertTrue(s["stable"])
        self.assertAlmostEqual(s["margin_nats"],0)
        rows=arms["B_high_feedback"]["losses"]
        for i in range(16):
            rows[f"prose/{i:02d}"]["nll"]+=(-.12 if i%2 else .12)
        s=e.summary(dict(arms=arms))
        self.assertTrue(s["results"]["high"]["point"])
        self.assertFalse(s["stable"])
        self.assertGreater(s["margin_nats"],.015)
        for i in range(16):
            rows[f"prose/{i:02d}"]["nll"]=1.025
        s=e.summary(dict(arms=arms))
        self.assertFalse(s["results"]["high"]["fits"]["B"]["point"]["domains"])
        self.assertFalse(s["stable"])
