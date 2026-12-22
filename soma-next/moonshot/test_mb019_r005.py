import json
from pathlib import Path
import unittest
import experiment_mb019_r005_skip as e

torch=e.torch


def synthetic():
    band=list(e.BANDS[0])
    startup=dict.fromkeys(("snapshot","load","q4","skip_fit_select","replay_fit"),1.)
    def kv(w,n):
        return dict(steps=n,batch=6,lengths=[0 if i in range(*band) else w for i in range(48)],kv_bytes=6*42*w*4096)
    proofs={a:dict(**kv(12,4),comparisons=24,top1_agreement=24,max_logit_error=.01) for a in e.SKIPPED}
    proofs["transfer"]=dict(comparisons=24,top1_agreement=24,max_logit_error=.01,independent_kv_layers=10,batch=6)
    rec=dict(contract=e.contract(),quantized_matrices=336,files=e.prev.checkpoint.expected(),job_s=500,band=band,
             scores=[dict(band=list(b),forward=[.01]*8,identity=[.02]*8) for b in e.BANDS],startup_s=startup,
             pieces={"1":"<|im_end|>"},eos=[1],special=[1],proof=proofs,rows=[],batches=[])
    table={b:char for char,b in e.prev.BYTE.items()}
    def tokens(text):
        for b in text.encode():
            rec["pieces"][str(b+10)]=table[b]
        return [b+10 for b in text.encode()]
    for j,(arm,cases) in enumerate(e.plan()):
        block=[]
        for c in cases:
            text="print("+str(c["expected"])+")"
            block.append(dict(**c,arm=arm,batch=j,passed=True,input_ids=tokens(e.prompt(c["question"],arm)),
                text=text,ids=tokens(text)+[1],truncated=False,**e.calc.score(text,"program")))
        rec["rows"].extend(block)
        w=max(len(r["input_ids"]) for r in block)
        n=max(len(r["ids"]) for r in block)
        cache=None
        if arm in e.SKIPPED:cache=kv(w+n-1,n)
        if arm=="transfer":
            cache=dict(steps=n,batch=6,history_each=w+n-1,independent_kv_layers=10,extra_kv_bytes=6*10*(w+n-1)*4096)
        rec["batches"].append(dict(arm=arm,cache=cache,generate_s=.7,wall_s=.8 if arm=="forward" else 1.,
                                   input_width=w,generated_width=n))
    rec["summary"]=e.summary(rec)
    rec["evidence_sha256"]=e.evidence(rec)
    return rec


class Falsification(unittest.TestCase):
    def test_cache(self):
        torch.set_num_threads(1)
        torch.manual_seed(19005)
        cfg=e.transformers.Qwen2Config(vocab_size=96,hidden_size=32,intermediate_size=64,num_hidden_layers=6,
            num_attention_heads=4,num_key_value_heads=2,pad_token_id=0,eos_token_id=None)
        cfg._attn_implementation="eager"
        model=e.transformers.Qwen2ForCausalLM(cfg).eval()
        x=torch.randint(2,96,(6,14))
        mask=(torch.arange(14)>=torch.arange(6)[:,None]).long()
        x*=mask
        h=model.model(input_ids=x[:1],output_hidden_states=True,use_cache=False).hidden_states
        bridge=e.old.fit(h[4][0],h[1][0],True)(model.dtype)
        before=model(x).logits
        for arm,fn in (("identity",None),("forward",bridge)):
            proof=e.skip_proof(model,x,mask,(1,4),fn)
            self.assertEqual(proof["top1_agreement"],24)
            self.assertLess(proof["max_logit_error"],1e-5)
            _,proof=e.generate(model,dict(input_ids=x,attention_mask=mask),arm,(1,4),{arm:fn},4,0)
            self.assertEqual(proof["lengths"],[17,0,0,0,17,17])
            torch.testing.assert_close(before,model(x).logits,rtol=0,atol=0)

    def test_splits(self):
        bank=e.bank.fixture()
        self.assertEqual(len(bank),312)
        self.assertEqual(len(e.bank.FAMILIES),24)
        self.assertEqual(len({t["id"] for t in bank}),312)
        self.assertFalse({t["question"] for t in bank}&{t["question"] for t in e.prev.fixture()})
        self.assertFalse(set(e.bank.FAMILIES)&{t["family"] for t in e.prev.fixture()})
        self.assertFalse(set(e.old.CAL)&set(e.SELECT))
        self.assertEqual(len(list(e.plan())),260)
        self.assertEqual(e.calc.score("sum = 0\nprint(sum)","program")["error"],"Invalid: reserved")
        self.assertEqual(e.calc.score("total = 0\nprint(total)","program")["parsed"],0)
        self.assertIsNone(e.calc.score("print(open(1))","program")["parsed"])

    def test_gates(self):
        rec=synthetic()
        e.verify(rec)
        self.assertTrue(rec["summary"]["passes"])
        self.assertFalse(rec["summary"]["bridge_specific"])
        for b in rec["batches"]:
            if b["arm"]=="forward":b["wall_s"]=1.
        self.assertFalse(e.summary(rec)["gates"]["fast"])
        for r in rec["rows"]:
            if r["arm"]=="forward" and r["form"]=="plain":r["passed"]=False
        self.assertFalse(e.summary(rec)["gates"]["noninferior"])
        rec["evidence_sha256"]=e.evidence(rec)
        with self.assertRaisesRegex(ValueError,"score"):
            e.verify(rec)

    def test_skip_history(self):
        rec=synthetic()
        b=next(b for b in rec["batches"] if b["arm"]=="forward")
        b["cache"]["lengths"][8]=100
        rec["evidence_sha256"]=e.evidence(rec)
        with self.assertRaisesRegex(ValueError,"KV"):
            e.verify(rec)
