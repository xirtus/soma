import json
from pathlib import Path
import unittest
import experiment_mb107_r003_transfer as t


def fake():
    data=t.fixture()
    def batch(cases,arm):
        rows=[]
        for i,c in enumerate(cases):
            cut=arm=="pair" and i==0
            bad=arm=="stock" or (arm=="pair" and i==1)
            text="bad" if bad else c["code"]
            if arm=="pair" and i==2:
                text=f'soma_game {c["name"]} {{ SPAWN e0 AT (0,0) VEL (0,0) HP 1; QUERY e0; }}'
            rows.append(dict(name=c["name"],pattern=c["pattern"],prompt_sha=t.sha(c["question"].encode()),
                text=text,input=8,tokens=t.CAP if cut else 1,truncated=cut,retry=bad or cut))
        return dict(rows=rows,wall_s=.2,input_tokens=8*len(rows),width=8,generated_tokens=sum(r["tokens"] for r in rows))
    rec=dict(**t.metadata(),gpu="NVIDIA A100-test",complete=True,load_s=1.,setup_s=2.,elapsed_s=30.,peak_bytes=10,batches=[])
    for s,i,a in t.plan():
        cases=t.batch_rows(data,s,i)
        extra=None
        if a=="pair":
            extra=dict(**batch(cases[:2],"full"),install_s=.01,proof_s=.01,restore_s=.01,exact_full=True)
        rec["batches"].append(dict(**batch(cases,a),style=s,index=i,arm=a,install_s=.01,reset_s=.01,extra=extra))
    rec["summary"]=t.summary(rec)
    return json.loads(json.dumps(rec))


class Transfer(unittest.TestCase):
    def test_fixture(self):
        self.assertEqual(t.sha(Path("MB107_R003.md").read_bytes()),t.COMMIT)
        d=t.fixture()
        self.assertEqual(t.digest(d),t.FROZEN)
        for triple in zip(*d["panels"].values(),strict=True):
            self.assertEqual(len({c["code"] for c in triple}),1)
            self.assertEqual(len({c["question"] for c in triple}),3)
            for c in triple:
                self.assertTrue(t.prev.score(c["code"],c,False)["strict"])
                self.assertFalse(t.route(c["code"],c["name"],False))
                for v in ["bad","",c["code"]+"x",c["code"].replace("e0","e2"),"x"*2049]:
                    self.assertTrue(t.route(v,c["name"],False))

    def test_progressive(self):
        blobs=t.transfer()
        pair,rest,full=[t.prev.records(blobs[k]) for k in ("pair","complement","full")]
        self.assertFalse(set(pair)&set(rest))
        self.assertEqual(pair|rest,full)
        self.assertEqual(len(blobs["pair"])+len(blobs["complement"]),len(blobs["full"])+16)
        with self.assertRaises(ValueError):
            t.prev.records(blobs["complement"][:-1]+bytes([blobs["complement"][-1]^1]))

    def test_scoring(self):
        data=fake()
        summary=t.verify(data)
        p=summary["metrics"]["primary"]
        self.assertEqual(p["pair"]["strict"],72)
        self.assertEqual(p["fallback"]["strict"],88)
        self.assertEqual(p["fallback"]["retries"],16)
        self.assertEqual(p["fallback"]["valid_wrong"],8)
        self.assertEqual(p["fallback"]["cached_transfer_bytes"],127424)
        self.assertTrue(summary["pair_gate"])
        self.assertFalse(summary["fallback_gate"])
        pair=next(b for b in data["batches"] if b["arm"]=="pair")
        pair["extra"]["rows"].reverse()
        with self.assertRaises(ValueError):
            t.verify(data)
        pair["extra"]["rows"].reverse()
        pair["rows"][2]["retry"]=True
        with self.assertRaises(ValueError):
            t.verify(data)

    def test_decoded(self):
        import torch
        torch.set_num_threads(2)
        blobs=t.transfer()
        a,b,full=[t.prev.decode(torch,blobs[k],"cpu") for k in ("pair","complement","full")]
        for k,pair in (a|b).items():
            for f,g in zip(pair,full[k],strict=True):
                self.assertTrue(torch.equal(f,g))


if __name__=="__main__":
    unittest.main()
