"""Local CPU mechanics checks. Synthetic records live only in memory."""
from collections import Counter
import unittest
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM
import experiment_mb072_r006_cover as e
import verify_mb072_r006 as v


class Cover(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.data=e.fixtures()

    def test_control(self):
        self.assertEqual(e.sha(e.encoded(self.data)),v.FIXTURE)
        self.assertEqual([len(rows) for rows in self.data.values()],[48,12,36])
        for case in self.data["monitor"]+self.data["confirmation"]:
            code=e.compile_prompt(case["prompt"])
            self.assertEqual(code,case["code"])
            self.assertEqual(v.vm(code,case),"pass")
        for expr in ("exit(in1)","in0 + in2","min(in1, 1.25)","in1 ** 2","get(0)"):
            with self.assertRaises(ValueError):
                e.compile_prompt(f"Compile soma_ir calc_100 returning {expr}.")

    def test_schedule(self):
        train=self.data["train"]
        for seed in e.SEEDS:
            ids=sum(e.schedule(train,seed,"cover4"),[])
            self.assertEqual(len(set(ids)),16)
            self.assertEqual({train[i]["shape"] for i in ids},set(e.p.SHAPES["train"]))
            ends=Counter(train[i]["shape"][-1] for i in ids)
            self.assertEqual([ends[">"],ends["<"]],[3,3])
            self.assertEqual(len(e.schedule(train,seed,"short6")),6)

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
            tensors,row=e.fit(model,modules,basis,(ids,ids),self.data["train"],e.SEED,arm)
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
        def result(cases):
            rows=e.control(cases)["rows"]
            n=len(rows)
            return dict(rows=rows,hits=n,n=n,edge_hits=n,edge_n=n)
        stock={k:result(data[k]) for k in ("monitor","confirmation")}
        base={k:{name:1. for name in group} for k,group in e.SUITES.items()}
        r=dict(experiment="MB072_r006",sources=e.sources(),policy=e.POLICY,seed=e.SEED,
            model=e.p.MODEL,revision=e.prior.REV,system=e.p.SPEC,probes=e.p.PROBES,
            torch="mock",transformers="mock",gpu="mock",fixtures=data,fixture_sha256=v.FIXTURE,
            rust=e.SUITES,calibration=e.eval_gate.TRAIN_DOMAINS,runs=[],status="COMPLETE",
            q4_tensors=252,peak_cuda_bytes=1,training_lengths=[10]*48,base_nll=base,
            symbolic=e.control(data["monitor"]+data["confirmation"]),stock=stock,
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
                bytes=len(blob),sha256=e.sha(blob),tensor_sha256=e.tensor_digest(tensors),train_s=f-1,
                serialize_reload_s=1,fit_s=f,ready_s=f+1,checked_ready_s=f+2,cold_checked_s=f+3,
                audit_s=2,monitor_s=1,nll=base,rust={k:e.p.drift(d,d) for k,d in base.items()},**stock))
        raw=e.pack(bank,metadata={"schema":e.SCHEMA})
        r.update(bank_sha256=e.sha(raw),bank_bytes=len(raw),verdict=e.verdict(r["runs"]))
        record=v.loads(e.encoded(r))
        self.assertTrue(v.audit(record,raw)["verdict"]["cover4_win"])
        with self.assertRaisesRegex(ValueError,"bank digest"):
            v.audit(record,raw[:-1])
        row=record["runs"][1]
        row["rust"]["novel"]["per_domain_pct"]["queue"]=1.1
        self.assertFalse(e.verdict(record["runs"])["cover4_win"])
        with self.assertRaisesRegex(ValueError,"domain drift"):
            v.audit(record,raw)
        row["rust"]["novel"]["per_domain_pct"]["queue"]=0.
        row["monitor"]["rows"][0]["text"]="invalid"
        with self.assertRaisesRegex(ValueError,"VM result"):
            v.audit(record,raw)
        row["monitor"]["hits"]=11
        self.assertFalse(e.verdict(record["runs"])["cover4_win"])
