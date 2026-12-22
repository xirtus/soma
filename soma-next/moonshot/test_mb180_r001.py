"""Offline CPU checks for repeated, invalidated and evicted runbooks."""
import json
from pathlib import Path
import random
import unittest
import experiment_mb180_r001_runbook as m


class Prefix(unittest.TestCase):
    def test_bank(self):
        bank = m.bank(m.SEED)
        self.assertEqual(m.sha(m.wire(bank)),"3532beeab3bd294c12aea95e2119bf611d68b803207b1b7ca9443a3360d3db35")
        self.assertEqual(len({x["issue"] for rows in bank.values() for x,_ in rows}),72)
        for label,rows in bank.items():
            self.assertEqual(len(rows),24)
            for x,y in rows:
                self.assertEqual(set(x),{"issue","book"})
                self.assertEqual(set(x["book"]),{"tenant","revision","entries"})
                self.assertEqual({e[0] for e in x["book"]["entries"]},set(m.CODES))
                self.assertIn(y,m.CODES)
        for k in ("atlas","cove","grove"):
            x,p = m.runbook(m.SEED,k,0)
            y,q = m.runbook(m.SEED,k,1)
            self.assertTrue(all(p[i]!=q[i] for i in p))
            self.assertNotEqual(m.render(x),m.render(y))

    def test_hits(self):
        result = {}
        for label,rows in m.bank(m.SEED).items():
            result[label] = []
            for mode in ("lru","second"):
                store = m.Store(mode)
                hits = 0
                for x,_ in rows:
                    key = m.sha(m.wire(x["book"]))
                    obj = store.fetch(key)
                    if obj is not None:
                        hits+=1
                        self.assertEqual(obj,x["book"])
                        obj.clear()
                        self.assertEqual(store.fetch(key),x["book"])
                    else:
                        store.insert(key,x["book"],m.LIMIT//2)
                    self.assertLessEqual(store.bytes,m.LIMIT)
                    self.assertLessEqual(len(store.kv),m.SLOTS)
                result[label].append(hits)
        # First miss after grove changes version bypasses insertion, leaving
        # hill and iris resident for exactly their next visits.
        self.assertEqual(result,{"scan":[0,10],"shift":[19,14],"rotate":[0,2]})
        store=m.Store("lru")
        self.assertFalse(store.insert("a",[1],m.LIMIT+1))
        store.insert("a",[1],m.LIMIT)
        store.insert("b",[2],1)
        self.assertEqual(store.bytes,1)

    def test_truncation(self):
        self.assertEqual(m.parsed("B",True),"B")
        for text in ["AB","B."," B","B\n","b","M",""]:
            self.assertIsNone(m.parsed(text,True))
        self.assertIsNone(m.parsed("B",False))

    def test_gate(self):
        def trial():
            def arm(ms):
                return dict(rows=[dict(ids=[8,2],stopped=True,valid=True,correct=True,ms=ms) for _ in range(24)])
            return {name:arm(1 if name=="second" else 2) for name in m.ARMS}
        records={k:[trial() for _ in range(m.REPS)] for k in ("scan","shift","rotate")}
        self.assertTrue(m.summarize(records)["general_gate"])
        records["scan"][2]["lru"]["rows"][4]["ids"]=[8,3]
        result=m.summarize(records)
        self.assertFalse(result["scan_policy_gate"])
        self.assertEqual(len(result["stream_differences"]),1)

    def test_offline_audit(self):
        tasks=m.bank(m.SEED)
        order=random.Random(m.SEED+37)
        records={k:[] for k in tasks}
        for _ in range(m.REPS):
            for label in order.sample(list(tasks),len(tasks)):
                trial=dict(order=order.sample(m.ARMS,len(m.ARMS)))
                for arm in m.ARMS:
                    store=m.Store(arm)
                    rows=[]
                    for x,y in tasks[label]:
                        key=m.sha(m.wire(x["book"]))
                        hit=store.fetch(key) is not None
                        put=arm in ("lru","second") and not hit and store.insert(key,True,100)
                        text=m.lexical(x) if arm=="lexical" else y
                        rows.append(dict(ms=1.,text=text,stopped=True,correct=text==y,valid=True,
                            ids=[ord(text),2],hit=hit,admitted=put,retained=store.bytes,
                            entry_bytes=100,cut=23,prompt_tokens=25,prefill_tokens=2 if hit else 25))
                    trial[arm]=dict(rows=rows)
                records[label].append(trial)
        report=dict(seed=m.SEED,complete=True,runner_sha256=m.sha(Path(m.__file__).read_bytes()),
            fixture_sha256=m.sha(m.wire(tasks)),gate=m.GATE,model=m.MODEL,revision=m.REVISION,
            cap=m.CAP,kv_byte_cap=m.LIMIT,slot_cap=m.SLOTS,records=records,summary=m.summarize(records),stops=[2])
        self.assertFalse(m.verify(json.loads(m.wire(report)))["general_gate"])
        report["records"]["scan"][0]["second"]["rows"][0]["stopped"]=False
        with self.assertRaises(ValueError):
            m.verify(report)

    def test_tiny_qwen(self):
        import torch
        from transformers import Qwen2Config,Qwen2ForCausalLM
        torch.manual_seed(m.SEED)
        torch.set_num_threads(1)
        cfg = Qwen2Config(vocab_size=96,hidden_size=48,intermediate_size=96,num_hidden_layers=2,
                          num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128)
        model = Qwen2ForCausalLM(cfg).eval()
        stores={arm:m.Store(arm) for arm in m.ARMS if arm!="lexical"}
        with torch.inference_mode():
            for pos in range(6):
                ids = [1]*15+[2 if pos<4 else 4]+[3,pos+2]
                outputs = [m.generate(model,ids,16,cache,set(),5) for cache in stores.values()]
                self.assertTrue(all(o["ids"]==outputs[0]["ids"] and not o["stopped"] for o in outputs))
                self.assertEqual(outputs[-1]["hit"],pos in (2,3))
                for cache in stores.values():
                    self.assertTrue(all(state.get_seq_length()==16 for state,_ in cache.kv.values()))
                stop = m.generate(model,ids,16,stores["full"],{outputs[0]["ids"][0]},5)
                self.assertTrue(stop["stopped"] and len(stop["ids"])==1)


if __name__=="__main__":
    unittest.main()
