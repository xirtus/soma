"""CPU-only checks. No checkpoint, model, GPU, network or persistent mock evidence."""
from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
import unittest
import zipfile

import verify_mb072_r005 as v


def report(cases,miss=0):
    rows=[dict(name=c["name"],shape=c["shape"],edge=c["edge"],
               text="bad header" if i<miss else c["code"],verdict="header" if i<miss else "pass")
          for i,c in enumerate(cases)]
    return dict(rows=rows,n=len(rows),hits=len(rows)-miss,
                edge_n=sum(c["edge"] for c in cases),edge_hits=sum(c["edge"] for c in cases[miss:]))


def mock():
    c=v.constants()
    split=v.fixture(c["SHAPES"])
    rust=dict(exposed=c["HELD_OUT_DOMAINS"],fresh=c["FRESH_RUST"])
    base={k:dict.fromkeys(d,1.) for k,d in rust.items()}
    drift={k:dict(pct=0.,per_domain_pct=dict.fromkeys(d,0.)) for k,d in rust.items()}
    data=dict(experiment="MB072_r005",status="COMPLETE",seed=72050,reused_r004_seed=7203,model=c["MODEL"],
              revision=c["REV"],system=c["SPEC"],probes=v.PROBES,sources=v.FILES,protocol=v.PROTOCOL,
              q4_tensors=252,rust=rust,layers=[12,15,18,21,24,27,30,33,35],rank=4,lr=.003,
              gate=c["gate"],timing=c["timing"],confirmation_sha256=v.FIXTURE_SHA["confirmation"],
              train=split["train"],monitor=split["monitor"],confirmation=split["confirmation"],
              stock_monitor=report(split["monitor"],1),stock_confirmation=report(split["confirmation"],2),
              torch="synthetic",transformers="synthetic",gpu="synthetic",peak_cuda_bytes=1000,
              load_and_init_s=2.,shared_s=1.,warmup_s=1.,stock_audit_s=1.,base_nll=base,job_wall_s=100.,
              runs=[],verdict={})
    for seed,arm in v.SCHEDULE:
        steps,scales=v.PROTOCOL[arm]
        fit={"uniform22":3.,"short6":2.,"scaled22":4.}[arm]
        trials=[]
        for j,scale in enumerate(scales[:2]):
            m=report(split["monitor"],1-j) if arm=="scaled22" else None
            trials.append(dict(scale=scale,monitor=m,bytes=387232 if arm=="short6" else 387240,
                               sha256=v.sha(f"{arm}{seed}{j}".encode()),pack_reload_s=.1,monitor_s=.1))
        data["runs"].append(dict(seed=seed,arm=arm,steps=[dict(batch=b,loss=.1,tokens=50)
                            for b in v.batches(seed,steps)],attempts=trials,scale=trials[-1]["scale"],
                            bytes=trials[-1]["bytes"],sha256=trials[-1]["sha256"],fp32_bytes=1511424,
                            train_setup_s=fit-1.,selection_and_serialization_s=1.,fit_s=fit,ready_s=fit+1.,
                            audit_s=1.,confirmation=report(split["confirmation"]),nll=deepcopy(base),rust=deepcopy(drift)))
        data["verdict"][arm]=dict(median_fit_s=fit,median_ready_s=fit+1.,speedup=4./(fit+1.),
            quality_and_preservation=True,faster_and_preserved=fit<3.)
    return data


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample=mock()

    def test_replay(self):
        out=v.audit(self.sample)
        self.assertEqual(out["vm_generations_checked"],444)
        self.assertFalse(out["verdict"]["uniform22"]["faster_and_preserved"])
        self.assertTrue(out["verdict"]["short6"]["faster_and_preserved"])
        self.assertEqual(out["runs"][2]["scale"],.75)
        case=self.sample["confirmation"][0]
        self.assertEqual(v.vm(case["code"].replace("RET r4","RET r3"),case),"value")
        self.assertEqual(v.vm(case["code"]+" extra",case),"header")
        self.assertEqual(v.vm(case["code"].replace("LD r0","LD a"),case),"register")
        self.assertEqual(v.vm(case["code"].replace("RET r4","RET r8"),case),"operand")

    def test_corruptions(self):
        for path,value in [
            (("status",),"LOCKED"),(("seed",),72051),(("train",0,"name"),"tampered"),
            (("monitor",1,"targets",0),None),(("confirmation",2,"prompt"),"changed"),
            (("rust","fresh","windows"),"different"),(("sources",v.RUNNER),"0"*64),
            (("stock_monitor","hits"),12),(("stock_confirmation","rows",2,"text"),"bad"),
            (("runs",1,"seed"),72052),(("runs",2,"steps",0,"batch",0),500),
            (("runs",2,"confirmation","rows",3,"text"),"invalid"),
            (("runs",2,"attempts",0,"monitor","rows",0,"text"),self.sample["monitor"][0]["code"]),
            (("runs",2,"attempts",0,"scale"),.75),(("runs",2,"scale"),1.),
            (("runs",2,"attempts",0,"monitor"),report(self.sample["monitor"])),
            (("runs",2,"attempts",0,"monitor_s"),15.),(("runs",0,"bytes"),1),
            (("runs",0,"sha256"),"1"*64),(("runs",2,"ready_s"),10.),
            (("runs",3,"nll","fresh","ticket"),1.03),(("job_wall_s",),.5),
            (("verdict","short6","speedup"),4.),(("verdict","scaled22","faster_and_preserved"),True),
        ]:
            with self.subTest(field=path):
                d=deepcopy(self.sample)
                obj=d
                for k in path[:-1]:
                    obj=obj[k]
                obj[path[-1]]=value
                with self.assertRaises(ValueError):
                    v.audit(d)

    def test_fallback_and_drift(self):
        d=deepcopy(self.sample)
        row=d["runs"][2]
        row["attempts"][1]["monitor"]=report(d["monitor"],2)
        with self.assertRaisesRegex(ValueError,"fallback"):
            v.audit(d)
        row["attempts"].append(dict(row["attempts"][1],scale=1.,sha256="0"*64))
        row.update(scale=1.,sha256="0"*64)
        d["verdict"]["scaled22"]["quality_and_preservation"]=False
        self.assertFalse(v.audit(d)["runs"][2]["monitor_ok"])
        before={"rust":{"one":1.,"two":1.}}
        after={"rust":{"one":1.02,"two":.98}}
        saved={"rust":{"pct":0.,"per_domain_pct":{"one":100*math.expm1(.02),"two":100*math.expm1(-.02)}}}
        self.assertFalse(v.rust_scores(before,after,before,saved)["rust"]["preserved"])
        after={"rust":{"one":.96,"two":.96}}
        saved={"rust":{"pct":100*math.expm1(-.04),"per_domain_pct":dict.fromkeys(before["rust"],100*math.expm1(-.04))}}
        self.assertTrue(v.rust_scores(before,after,before,saved)["rust"]["preserved"])

    def test_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/v.JOB
            folder.mkdir()
            raw=v.canonical(self.sample)
            job=dict(argv=[v.RUNNER,"--seed","72050","--out","result.json"],hashes=v.FILES,
                     id=v.JOB,outputs=["result.json"])
            receipt=dict(complete=True,code=0,timeout=False,job=v.JOB,elapsed=110.,errors=[],
                         output_hashes={"result.json":v.sha(raw)})
            files={"receipt.json":v.canonical(receipt),"job.json":v.canonical(job),"result.json":raw,
                   "stdout.log":b"Synthetic archive for tests"}
            for name,blob in files.items():
                (folder/name).write_bytes(blob)
            with zipfile.ZipFile(folder/"sources.zip","w") as z:
                z.writestr("job.json",files["job.json"])
                for name in v.FILES:
                    z.writestr(name,(v.ROOT/name).read_bytes())
            archive=dict(job=v.JOB,complete=True,elapsed_s=110.,inputs=v.sha((folder/"sources.zip").read_bytes()),
                         outputs={k:v.sha(b) for k,b in files.items()})
            (folder/"archive.json").write_bytes(v.canonical(archive))
            blob,pins=v.read_archive(folder)
            self.assertTrue(v.audit(v.loads(blob),pins)["verified"])
            (folder/"result.json").write_bytes(raw+b" ")
            with self.assertRaisesRegex(ValueError,"archive output"):
                v.read_archive(folder)

    def test_real_archived_run(self):
        folder=v.ROOT/"colab_20261214"/v.JOB
        if not folder.exists():
            self.skipTest("No local immutable result archive")
        raw,meta=v.read_archive(folder)
        self.assertEqual(meta["archive_sha256"],"7ec9208d9cd39a7b0da8142faa7f62705fd81e19acb0c7a2691fae236fa1272e")
        self.assertEqual(v.sha(raw),"711a368cfea0ba91d92a2e5766ffb35323c1d730ac67d27d526272b3af6640c5")
        result=v.audit(v.loads(raw),meta)
        self.assertEqual(result["vm_generations_checked"],408)
        self.assertEqual([r["scale"] for r in result["runs"] if r["arm"]=="scaled22"],[.5]*3)
        self.assertEqual([r["confirmation"]["hits"] for r in result["runs"] if r["arm"]=="short6"],[35,36,36])
        self.assertTrue(all(not r["quality_and_preservation"] for r in result["verdict"].values()))
        self.assertTrue(all(d==0 for d in result["paired_training_loss_max_delta"].values()))

    def test_ambiguous_json(self):
        for raw in ('{"seed":1,"seed":2}','{"seed":NaN}','{"seed":1e999}'):
            with self.assertRaises(ValueError):
                v.loads(raw)


if __name__=="__main__":
    unittest.main()
