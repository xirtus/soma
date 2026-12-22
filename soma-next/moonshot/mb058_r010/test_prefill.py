import inspect,sys,unittest
import score as s
import worker as w


class Prefill(unittest.TestCase):
    def test_pins(self):
        sys.path.insert(0,str(s.ROOT.parent))
        import pinned_qwen14b as p
        self.assertEqual((p.MODEL,p.REV,p.expected()),(w.MODEL,w.REV,w.BLOBS))
        self.assertEqual(w.LOCAL,s.seal())
        self.assertEqual(w.PUBLIC,w.sha((s.ROOT/"public.json").read_bytes()))
        self.assertIn(inspect.getsource(w.snapshot),(s.ROOT.parents[2]/"a100-forge/fresh_infill/fresh_worker_028b.py").read_text())

    def test_tokens(self):
        docs,labels,rows,cpu,timed=s.fixture()
        self.assertEqual(len(rows),150)
        self.assertEqual(len(set(r["candidate"] for r in rows[:128])),128)
        self.assertTrue(all(len(x["prefix"])>=256 for x in docs))
        self.assertTrue(all(r["candidate"] not in ("",None) for r in rows))
        self.assertEqual(sum(r["signature"]==r["gold"] for r in rows[:128]),77)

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
                row=w.service(model,doc,labels,0,a,lambda:None,4)
                out=torch.tensor([z for b in row["batches"] for z in b["scores"]])
                if ref is None:ref=out
                torch.testing.assert_close(ref,out,rtol=1e-4,atol=1e-6)
                if a=="guard":self.assertTrue(all(b["retry"] and b["retry_s"]>0 for b in row["batches"]))
                if a=="cache":
                    self.assertEqual(row["storage"]["logical"],2*2*16*2*4*256*4)
                    self.assertGreater(row["storage"]["retained"],row["storage"]["logical"])

    def test_replay(self):
        docs,labels,rows,cpu,timed=s.fixture()
        for d in docs:d["encode_s"]=1.
        data=dict(revision=w.REV,measured=w.BLOBS,seed=w.SEED,public=w.PUBLIC,labels=labels,
                  complete=True,docs=docs,runs=[],pad=151643,worker_s=999.0,checkpoint_s=1.,warmup_s=1.,load_s=1.)
        for rep,i,arm in w.schedule():
            doc=docs[i]
            width=w.WIDTHS[i]
            cached=arm=="cache" or (arm=="guard" and width==4)
            logical=len(doc["prefix"])*196608*width
            row=dict(width=width,cached=cached,rep=rep,module=i,arm=arm,peak=2,reserved=3,build_s=.001,total_s=(.5 if i<16 else 1.) if cached else 1.,
                     storage=dict(logical=logical,retained=logical) if cached else None,batches=[])
            offset=sum(len(d["suffixes"]) for d in docs[:i])
            for j in range(0,len(doc["suffixes"]),width):
                ids,_,_=w.pack(doc,j,width,0)
                z=[[float(k==r["gold"]) for k in range(8)] for r in rows[offset+j:offset+j+width]]
                row["batches"].append(dict(start=j,padded=len(ids[0]),seconds=(.04 if cached else .08),scores=z,draft=z,retry=False,retry_s=0.))
            data["runs"].append(row)
        self.assertTrue(s.verify(data)["panel_pass"])
        probe=next(x for x in data["runs"] if x["arm"]=="guard")["batches"][0]
        probe["retry"]=True
        with self.assertRaisesRegex(ValueError,"fallback"):s.verify(data)
        probe["retry"]=False
        z=data["runs"][0]["batches"][0]["scores"][0]
        z[(z.index(1.)+1)%8]=2.
        self.assertFalse(s.verify(data)["panel_pass"])
        data["docs"][0]["prefix"][0]=0
        with self.assertRaisesRegex(ValueError,"exact tokens"):s.verify(data)
