import unittest
import torch
import experiment_mb113_r002_crossover as r
from experiment_mb113_r002_crossover import panel


class CrossoverTest(unittest.TestCase):
    def test_cases(self):
        cases = panel.fixture()
        self.assertEqual(panel.digest(panel.audit(cases)),r.AUDIT)
        self.assertEqual(panel.digest(cases),panel.FROZEN)
        for c in cases:
            code = c["code"]
            self.assertTrue(panel.score(c,code,False)["raw"])
            fenced = panel.score(c,"```cpp\n"+code+"\n```",False)
            self.assertTrue(fenced["normalized"] and not fenced["raw"])
            self.assertFalse(panel.score(c,code,True)["normalized"])
            self.assertFalse(panel.score(c,code+" extra",False)["normalized"])

    def test_adversarial(self):
        cases = panel.fixture()
        for c in cases[:24]:
            for bad in ("a[id] + b[id]","1/0","a[id]**9999","a[0]","load(a[id])","1; return;"):
                self.assertFalse(panel.score(c,c["prefix"]+bad+"; }",False)["normalized"])
        c = cases[-1]
        for bad in ("SELECT * FROM gauges; DELETE FROM gauges","ATTACH ':memory:' AS x",
                    "SELECT randomblob(1000000)","SELECT * FROM sqlite_master",
                    "SELECT level FROM gauges","SELECT 1 UNION SELECT 2"):
            self.assertFalse(panel.score(c,bad,False)["normalized"])

    def test_layers(self):
        torch.set_num_threads(1)
        torch.manual_seed(2)
        blobs = r.assets()
        weights = {(l,i):torch.rand(256 if i==1 else 2048,2048,dtype=torch.bfloat16)
                   for l in r.base.LAYERS for i in range(3)}
        baseline = {k:v.clone() for k,v in weights.items()}
        for b in blobs.values():
            adapted = r.base.decode(torch,b,"cpu")
            r.install(torch,weights,baseline,adapted)
            self.assertFalse(r.same(torch,weights,baseline))
            r.install(torch,weights,baseline,None)
            self.assertTrue(r.same(torch,weights,baseline))

    def test_protocol(self):
        rec = dict(seed=r.SEED,cap=r.CAP,gate=r.GATE,model=r.base.MODEL,revision=r.base.REV,sources=r.sources(),
                   simulated_q4_matrices=252,fixture=panel.FROZEN,overlays={k:r.sha(b) for k,b in r.assets().items()},
                   groups=[],anchor_before="a",anchor_after="a",decode_s={k:.1 for k in r.DOMAINS},elapsed_s=200)
        for d,a,cases in r.plan():
            g = dict(domain=d,arm=a,restore_s=.1 if a!="stock" else 0.,wall_s=6.,batches=[],restored=True)
            for j in range(5):
                b = dict(**r.design(d,a,j),generate_s=1.,score_s=.01,
                         fold_s=.1 if a=="mixed" or (a=="metal5" and j==0) else 0.,rows=[])
                for c in cases:
                    text = c["code"] if a!="stock" else "```\n"+c["code"]+"\n```"
                    b["rows"].append(dict(id=c["id"],tokens=80,prompt=r.digest([c["system"],c["question"]]),
                                          text=text,cut=False,**panel.score(c,text,False)))
                g["batches"].append(b)
            rec["groups"].append(g)
        rec["summary"]=r.summary(rec)
        r.verify(rec)
        self.assertTrue(rec["summary"]["raw_original_scale_lift"])
        self.assertEqual(rec["summary"]["verdict"],"NOT_CONFIRMED")
        rec["groups"][0]["batches"][0]["rows"][0]["raw"]=True
        with self.assertRaises(ValueError):
            r.verify(rec)


if __name__=="__main__":
    unittest.main()
