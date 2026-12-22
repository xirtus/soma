import unittest,copy
import score as s
import worker as w

class Test(unittest.TestCase):
    def test_fixture(self):
        docs,labels,rows,cpu,t=s.fixture()
        self.assertEqual(len(rows),64)
        self.assertEqual(len(set(v["family"] for v in rows)),8)
        self.assertEqual(len(set(v["signature"] for v in rows)),64)
        self.assertEqual(sum(w.admit(4,len(d["prefix"])) for d in docs),6)
        for r in rows:self.assertIn(r["outcomes"].count(r["outcomes"][r["gold"]]),(2,3,4))
        self.assertEqual([max(cpu[k].values()) for k in ("1","4","8")],[41,42,50])
        self.assertEqual(set(s.ASSETS),{"worker.py","public.json"})

    def test_threshold(self):
        self.assertFalse(w.admit(4,255))
        self.assertTrue(w.admit(4,256))
        self.assertFalse(w.admit(2,256))
        self.assertTrue(w.fallback([[0]*7+[.5]]))
        self.assertFalse(w.fallback([[0]*7+[.625]]))

    def test_correction(self):
        # Fake data stays in memory. It exercises scorer branches only.
        docs,labels,rows,cpu,t=s.fixture()
        for d in docs:d["encode_s"]=.1
        data=dict(complete=True,revision=w.REV,seed=w.SEED,measured=w.BLOBS,labels=labels,pad=151643,docs=docs,
                  public=w.PUBLIC,torch="2.14.1+cu130",transformers="5.24.1",gpu="NVIDIA A100-test",checkpoint_s=1.,
                  load_s=1.,warmup_s=1.,worker_s=500.,runs=[])
        for rep,i,a in w.schedule():
            k=len(docs[i]["prefix"])
            cache=a=="cache" or (a=="guard" and k>=256)
            n=k*196608*4
            r=dict(arm=a,rep=rep,module=i,width=4,cached=cache,peak=10,reserved=20,build_s=.001,
                   total_s=.45 if a in ("cache","guard") else .9,storage=dict(logical=n,retained=n) if cache else None,batches=[])
            for j in (0,4):
                z=[[float(c==v["gold"]) for c in range(8)] for v in rows[8*i+j:8*i+j+4]]
                r["batches"].append(dict(start=j,seconds=.12,padded=len(w.pack(docs[i],j,4,151643)[0][0]),scores=z,
                                         draft=copy.deepcopy(z),retry=False,retry_s=0.))
            data["runs"].append(r)
        report=s.verify(data)
        self.assertTrue(report["panel_pass"])
        self.assertFalse(report["correction_pass"])
        for r in data["runs"]:
            if r["module"]==1 and r["arm"] in ("cache","guard"):
                b=r["batches"][0]
                b["draft"][0][(rows[8]["gold"]+1)%8]=1.125
                if r["arm"]=="cache":b["scores"]=copy.deepcopy(b["draft"])
                else:b.update(retry=True,retry_s=.01)
        self.assertTrue(s.verify(data)["correction_pass"])
        b=next(r["batches"][0] for r in data["runs"] if r["module"]==1 and r["arm"]=="guard")
        b["scores"][3][0]+=.01
        self.assertFalse(s.verify(data)["panel_pass"])
        b["retry_s"]=0.
        with self.assertRaisesRegex(ValueError,"uncharged"):s.verify(data)
