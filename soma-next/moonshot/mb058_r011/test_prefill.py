import unittest
import score as s
import worker as w


class Prefill(unittest.TestCase):
    def test_payload(self):
        self.assertEqual(len(s.fixture()[2]),86)
        self.assertFalse(hasattr(w,"LOCAL"))
        self.assertEqual(set(s.ASSETS),{"worker.py","public.json"})

    def test_threshold(self):
        good=[[0,0,0,0,0,0,1.125,0.5]]*4
        self.assertFalse(w.fallback(good))
        self.assertTrue(w.fallback(good[:3]+[[0,0,0,0,0,0,1,0.5]]))
        self.assertTrue(w.fallback([[0,0,0,0,0,0,1,1]]+good[:3]))

    def test_qwen(self):
        import torch
        from transformers import Qwen2Config,Qwen2ForCausalLM
        torch.set_num_threads(1)
        torch.manual_seed(w.SEED)
        cfg=Qwen2Config(vocab_size=128,hidden_size=64,num_attention_heads=4,num_key_value_heads=2,
             num_hidden_layers=2,intermediate_size=96,tie_word_embeddings=True,attn_implementation="sdpa")
        model=Qwen2ForCausalLM(cfg).eval()
        doc=dict(prefix=list(range(1,65))*4,suffixes=[list(range(4,j+7)) for j in range(8)])
        labels=torch.arange(8)
        with torch.inference_mode():
            ref=None
            for a in w.ARMS:
                calls=[]
                def probe(mod,args,kwargs):
                    calls.append((tuple(kwargs["input_ids"].shape),kwargs["cache"] is None,kwargs["use_cache"]))
                handle=model.register_forward_pre_hook(probe,with_kwargs=True)
                row=w.service(model,doc,labels,0,a,lambda:None,4)
                handle.remove()
                if a=="guard":
                    self.assertEqual(calls,[((4,6),False,True),((4,262),True,False),
                                            ((4,10),False,True),((4,266),True,False)])
                out=torch.tensor([z for b in row["batches"] for z in b["scores"]])
                if ref is None:ref=out
                torch.testing.assert_close(ref,out,rtol=1e-4,atol=1e-6)
                if a=="guard":self.assertTrue(all(b["retry"] and b["retry_s"]>0 for b in row["batches"]))
                if a=="cache":
                    self.assertEqual(row["storage"]["logical"],2*2*16*2*4*256*4)
                    self.assertGreater(row["storage"]["retained"],row["storage"]["logical"])

    def test_replay(self):
        # In-memory simulation for scorer regression tests only. Never writes a run.
        import copy
        data=s.load(s.ARCHIVE/"result.json")
        data["worker_s"]+=10
        idx={(r["rep"],r["module"],r["arm"]):r for r in data["runs"]}
        for r in data["runs"]:
            if r["arm"]=="admit":r["arm"]="guard"
            for j,b in enumerate(r["batches"]):
                b.update(draft=copy.deepcopy(b["scores"]),retry=False,retry_s=0.)
                if r["arm"]=="guard" and r["cached"] and w.fallback(b["scores"]):
                    plain=idx[r["rep"],r["module"],"plain"]["batches"][j]
                    b.update(scores=copy.deepcopy(plain["scores"]),retry=True,retry_s=.01)
                    b["seconds"]+=.01
                    r["total_s"]+=.01
        report=s.verify(data)
        self.assertTrue(report["regression_pass"])
        self.assertEqual([x["retries"] for x in report["counts"]],[3,3])
        b=idx[0,3,"admit"]["batches"][0]
        b["retry_s"]=0
        with self.assertRaisesRegex(ValueError,"uncharged"):s.verify(data)
        b["retry_s"]=.01
        b["scores"][3][0]+=.125
        self.assertFalse(s.verify(data)["regression_pass"])
        b["scores"][3][0]-=.125
        b["draft"][1][6]-=1
        with self.assertRaisesRegex(ValueError,"fallback"):s.verify(data)
