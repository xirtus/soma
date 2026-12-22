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
        self.assertEqual(cpu,dict(execution=31,lexical=14))
        self.assertTrue(all(2<=len(r["eligible"])<=4 and r["gold"] in r["eligible"] for r in rows))
        self.assertTrue(all(w.admit(w.WIDTHS[i],len(d["prefix"]))==(i<8) for i,d in enumerate(docs)))
        self.assertEqual(len(rows),86)

    def test_qwen(self):
        import torch
        from transformers import Qwen2Config,Qwen2ForCausalLM
        torch.set_num_threads(1)
        torch.manual_seed(w.SEED)
        cfg=Qwen2Config(vocab_size=128,hidden_size=64,num_attention_heads=4,num_key_value_heads=2,
             num_hidden_layers=2,intermediate_size=96,tie_word_embeddings=True,attn_implementation="sdpa")
        model=Qwen2ForCausalLM(cfg).eval()
        doc=dict(prefix=list(range(1,65)),suffixes=[list(range(4,j+7)) for j in range(8)])
        labels=torch.arange(8)
        with torch.inference_mode():
            ref=None
            for a in w.ARMS:
                row=w.service(model,doc,labels,0,a,lambda:None,4)
                out=torch.tensor([z for b in row["batches"] for z in b["scores"]])
                if ref is None:ref=out
                torch.testing.assert_close(ref,out,rtol=1e-4,atol=1e-6)
                if a=="cache":
                    self.assertEqual(row["storage"]["logical"],2*2*16*2*4*64*4)
                    self.assertGreater(row["storage"]["retained"],row["storage"]["logical"])

    def test_replay(self):
        docs,labels,rows,cpu,timed=s.fixture()
        for d in docs:d["encode_s"]=1.
        data=dict(revision=w.REV,measured=w.BLOBS,seed=w.SEED,public=w.PUBLIC,labels=labels,
                  complete=True,docs=docs,runs=[],pad=151643,worker_s=999.0,checkpoint_s=1.,warmup_s=1.,load_s=1.)
        for rep,i,arm in w.schedule():
            doc=docs[i]
            width=w.WIDTHS[i]
            cached=arm=="cache" or (arm=="admit" and i<8)
            logical=len(doc["prefix"])*196608*width
            row=dict(width=width,cached=cached,rep=rep,module=i,arm=arm,peak=2,reserved=3,build_s=.001,total_s=(.5 if i<8 else 2.) if cached else 1.,
                     storage=dict(logical=logical,retained=logical) if cached else None,batches=[])
            offset=sum(len(d["suffixes"]) for d in docs[:i])
            for j in range(0,len(doc["suffixes"]),width):
                ids,_,_=w.pack(doc,j,width,0)
                z=[[float(k==r["gold"]) for k in range(8)] for r in rows[offset+j:offset+j+width]]
                row["batches"].append(dict(start=j,padded=len(ids[0]),seconds=(.04 if cached else .08),scores=z))
            data["runs"].append(row)
        self.assertTrue(s.verify(data)["admission_pass"])
        z=data["runs"][0]["batches"][0]["scores"][0]
        z[(z.index(1.)+1)%8]=2.
        self.assertFalse(s.verify(data)["admission_pass"])
        data["docs"][0]["prefix"][0]=0
        with self.assertRaisesRegex(ValueError,"exact tokens"):s.verify(data)
