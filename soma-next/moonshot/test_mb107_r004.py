import unittest
import verify_mb107_r004 as v
import experiment_mb107_r004_frame as w


def fake():
    d,keys=v.sealed()
    batches=[]
    for i,s,a,f in w.plan():
        rows=[]
        for r in w.selected(d,i):
            chat=w.messages(d,r,s,f)
            text=keys[r["name"]]["code"] if f=="example" else "invalid"
            rows.append(dict(name=r["name"],prompt_sha=w.sha(w.wire(chat)),input=90,tokens=110,text=text,truncated=False))
        batches.append(dict(index=i,style=s,arm=a,frame=f,rows=rows,width=90,input_tokens=1080,generated_tokens=1320,
            reset_s=.1,install_s=.1,encode_s=.1,generate_s=.2,wall_s=.4))
    return dict(**w.metadata(),batches=batches,complete=True,max_width=90,gpu="NVIDIA A100-SXM4-40GB",
        peak_bytes=1,encoded_s=.1,load_s=.2,setup_s=1.,elapsed_s=30.)


class TestFrame(unittest.TestCase):
    def test_reproduction(self):
        data,keys=v.sealed()
        self.assertEqual(v.cpu(data,keys)["strict"],72)
        self.assertEqual(v.diagnose(),dict(rows=192,raw_header_failure=192,fenced=8,complete_spawn=0,simple_header_recovery=0))
        for q in ("bad","x"*2049,"","NaN"):
            with self.assertRaises(ValueError):
                v.compile_public(q)
        for name,(q,a) in data["demos"].items():
            self.assertEqual(w.prev.parse(v.compile_public(q),"demo_cloud"),w.prev.parse(a,"demo_cloud"))

    def test_blindness(self):
        data,keys=v.sealed()
        self.assertEqual(len(list(w.plan())),36)
        for r in data["rows"]:
            for s in w.STYLES:
                variants=[w.messages(data,r,s,f) for f in w.FRAMES]
                for chat in variants:
                    self.assertEqual(chat[-1],dict(role="user",content=r["prompts"][s]))
                    self.assertNotIn(keys[r["name"]]["code"],str(chat))
                    self.assertNotIn(r["name"],str(chat[:-1]))
                self.assertEqual(len(variants[-1]),4)

    def test_audit(self):
        d=fake()
        report=v.verify(d)
        self.assertTrue(report["effects"]["pair"]["example_advantage"])
        self.assertEqual(report["metrics"]["full"]["example"]["all"]["strict"],72)
        self.assertEqual(len(report["rows"]),432)
        d["batches"][1]["rows"][2]["prompt_sha"]="changed"
        with self.assertRaises(ValueError):
            v.verify(d)
        d=fake()
        d["batches"].pop()
        with self.assertRaises(ValueError):
            v.verify(d)


if __name__=="__main__":
    unittest.main()
