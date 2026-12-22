"""In-memory CPU checks; no model downloads."""
from collections import Counter
from pathlib import Path
import unittest
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM
import experiment_mb072_r007_typed as e
import verify_mb072_r007 as v


class Typed(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.data=e.fixtures()

    def test_control(self):
        self.assertEqual(e.sha(e.encoded(self.data)),e.FIXTURE)
        for case in self.data["monitor"]+self.data["confirmation"]:
            code=e.old.compile_prompt(case["prompt"])
            self.assertEqual(e.lower(code),(code,[]))
            self.assertEqual(e.lower(e.overload(code))[0],code)
            self.assertEqual(v.vm(code,case),"pass")
            self.assertEqual(e.p.verify(code,case),"pass")
        for seed in e.SEEDS:
            left,right=[e.schedule(self.data["train"],seed,arm) for arm in e.ARMS]
            self.assertEqual(left,right)
            self.assertEqual(len(left),6)

    def test_invalid(self):
        code="soma_ir x {\n  LD r0, in0\n  ADD r1, r0, 5.0\n  RET r1\n}"
        case=dict(name="x",shape="toy",targets=[x+5 for x,_ in v.PROBES])
        self.assertEqual(v.vm(e.lower(code)[0],case),"pass")
        valid_wrong=code.replace("ADD","ADDK").replace("5.0","6.0")
        self.assertEqual(e.lower(valid_wrong),(valid_wrong,[]))
        self.assertEqual(v.vm(valid_wrong,case),"value")
        for bad in ["SUB r1, r0, 2","MUL r3, r8, 3","MIN r2, r0, r1","ADDK r4, r1, inf",
                    "ADD r0, r1, 1e5","__import__('os').system('false')","ABS r1","RET r1","X"]:
            text=code.replace("  RET","  "+bad+"\n  RET")
            self.assertEqual(e.lower(text),(text,[]))
            self.assertNotEqual(v.vm(text,case),"pass")
        for text in (code+"; exit()",code+"\nLD r2, in1",code[:-1],code.replace("5.0","4+1")):
            self.assertEqual(e.lower(text),(text,[]))
        truncated=e.grade([dict(text=code,ids=[1]*100,stopped=False)],[case],v.vm)
        self.assertEqual(truncated["typed_hits"],0)
        with self.assertRaisesRegex(ValueError,"stop flags"):
            truncated["rows"][0]["ids"][0]=151645
            v.replay(truncated,[case],[151645])

    def test_history(self):
        f=Path(__file__).parent/"colab_20261214/010a-mb072-r006/result.json"
        old=v.loads(f.read_bytes())
        for arm,strict in (("short6",121),("cover4",60)):
            edits=Counter()
            hits=0
            for row in old["runs"]:
                if row["arm"]!=arm:
                    continue
                for raw,case in zip(row["confirmation"]["rows"],old["fixtures"]["confirmation"],strict=True):
                    text=raw["text"]
                    hits+=v.vm(text,case)=="pass"
                    typed,changes=e.lower(text)
                    edits.update(op for _,op in changes)
                    self.assertEqual(v.vm(typed,case),"pass")
            self.assertEqual(hits,strict)
            if arm=="short6":
                self.assertEqual(edits,{"MUL":13,"ADD":10})

    def test_pair(self):
        torch.manual_seed(4)
        model=Qwen2ForCausalLM(Qwen2Config(vocab_size=64,hidden_size=32,intermediate_size=64,
            num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2)).eval().requires_grad_(False)
        ids=torch.randint(0,64,(48,10))
        modules=e.p.projections(model,(0,))
        basis=e.p.basis_for(model,modules,[ids[:1]],dim=2)
        before=model(ids[:1]).logits
        rows=[]
        for arm in e.ARMS:
            tensors,row=e.fit(model,modules,basis,(ids,ids if arm=="short6" else ids.roll(1,1)),self.data["train"],e.SEED,arm)
            bank={e.tag(e.SEED,arm)+"."+k:t for k,t in tensors.items()}
            e.recover(e.unpack(e.pack(bank)),row)
            torch.testing.assert_close(model(ids[:1]).logits,before)
            rows.append(row)
            next(iter(bank.values())).zero_()
            with self.assertRaisesRegex(ValueError,"adapter tensors"):
                e.recover(bank,row)
        self.assertEqual(rows[0]["initial_sha256"],rows[1]["initial_sha256"])
        self.assertNotEqual(rows[0]["tensor_sha256"],rows[1]["tensor_sha256"])

    def test_audit(self):
        data=self.data
        def evaluate(arm):
            def result(cases):
                op=e.overload if arm=="overload6" else str
                rows=[dict(text=op(e.old.compile_prompt(c["prompt"])),ids=[7,151645],stopped=True) for c in cases]
                return dict(e.grade(rows,cases,e.p.verify),generation_s=.01)
            return {k:result(data[k]) for k in ("monitor","confirmation")}
        stock={arm:evaluate(arm) for arm in e.ARMS}
        base={k:{name:1. for name in group} for k,group in e.SUITES.items()}
        r=dict(experiment="MB072_r007",sources=e.sources(),policy=e.POLICY,seed=e.SEED,
            model=e.p.MODEL,revision=e.prior.REV,systems=e.SYSTEM,probes=e.p.PROBES,
            torch="mock",transformers="mock",gpu="mock",fixtures=data,fixture_sha256=e.FIXTURE,
            rust=e.SUITES,calibration=e.eval_gate.TRAIN_DOMAINS,runs=[],status="COMPLETE",
            stops=[151645],dtype="torch.bfloat16",q4_tensors=252,peak_cuda_bytes=1,
            training_lengths={a:[10]*48 for a in e.ARMS},base_nll=base,encode_s={a:.1 for a in e.ARMS},
            labels_sha256={a:e.sha(e.encoded([c["code"] for c in e.train_rows(data,a)])) for a in e.ARMS},
            symbolic=e.old.control(data["monitor"]+data["confirmation"]),stock=stock,
            rust_lengths={k:{n:10 for n in domains} for k,domains in base.items()},
            load_s=1.,warmup_s=1.,shared_s=1.,stock_s=1.,job_wall_s=100.)
        bank={}
        for s,arm in e.ORDER:
            params={}
            for i in e.p.LAYERS:
                for proj,n in (("q",2048),("v",256),("o",2048)):
                    key=f"L{i}.{proj}_proj."
                    params[key+"A"]=torch.randn(n,4)
                    params[key+"B"]=torch.randn(4,2048)
            blob=e.p.serialize(params,e.metadata(s,arm))
            tensors=e.unpack(blob)
            bank.update({e.tag(s,arm)+"."+k:x for k,x in tensors.items()})
            steps=[dict(batch=ids,tokens=40,loss=1.) for ids in e.schedule(data["train"],s,arm)]
            f=len(steps)
            r["runs"].append(dict(seed=s,arm=arm,steps=steps,initial_sha256=e.sha(str(s).encode()),
                bytes=len(blob),sha256=e.sha(blob),tensor_sha256=e.old.tensor_digest(tensors),train_s=f-1,
                serialize_reload_s=1,fit_s=f,ready_s=f+1.1,
                audit_s=2,nll=base,rust={k:e.p.drift(d,d) for k,d in base.items()},**stock[arm]))
            row=r["runs"][-1]
            row["cold_checked_s"]={stage:1+e.checked(row,stage) for stage in ("strict","typed")}
        raw=e.pack(bank,metadata={"schema":e.SCHEMA})
        r.update(bank_sha256=e.sha(raw),bank_bytes=len(raw),verdict=e.verdict(r["runs"]))
        record=v.loads(e.encoded(r))
        report=v.audit(record,raw)
        self.assertEqual(report["identical_instruction_counts"]["overload6"]["confirmation"],{"typed":144,"strict":0})
        verdict=report["verdict"]
        self.assertTrue(verdict["short6"]["stages"]["strict"]["full_gate"])
        self.assertFalse(verdict["overload6"]["stages"]["strict"]["full_gate"])
        self.assertTrue(verdict["overload6"]["stages"]["typed"]["full_gate"])
        with self.assertRaisesRegex(ValueError,"bank digest"):
            v.audit(record,raw[:-1])
        row=record["runs"][1]
        row["rust"]["transfer"]["per_domain_pct"]["meter"]=1.1
        self.assertFalse(e.verdict(record["runs"])["overload6"]["stages"]["typed"]["full_gate"])
        with self.assertRaisesRegex(ValueError,"domain drift"):
            v.audit(record,raw)
        row["rust"]["transfer"]["per_domain_pct"]["meter"]=0.
        row["monitor"]["rows"][0]["text"]="invalid"
        with self.assertRaisesRegex(ValueError,"VM result"):
            v.audit(record,raw)
