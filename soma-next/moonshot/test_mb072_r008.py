"""All local. Character-level tiny random model checks the real generation callback."""
from pathlib import Path
import unittest
from collections import Counter
import torch
from transformers import BatchEncoding,Qwen2Config,Qwen2ForCausalLM
import experiment_mb072_r008_grammar as e
from verify_mb072_r005 import vm,loads


class Chars:
    pad_token_id=0
    def __call__(self,texts,return_tensors=None,**kwargs):
        ids=[list(map(ord,s)) for s in texts]
        if return_tensors is None:
            return BatchEncoding(dict(input_ids=ids))
        size=max(map(len,ids))
        x=torch.tensor([[0]*(size-len(line))+line for line in ids])
        return BatchEncoding(dict(input_ids=x,attention_mask=x.ne(0).long()))

    def decode(self,ids,**kwargs):
        return "".join(chr(i) for i in ids if i>2)

    def apply_chat_template(self,messages,**kwargs):
        return "\n".join(m["content"] for m in messages)+"\n"


class GrammarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.data=e.fixtures()
        cls.tok=Chars()
        cls.grammar=e.Grammar(cls.tok,[1,2])

    def test_compiler(self):
        self.assertEqual(e.sha(e.encoded(self.data)),e.FIXTURE)
        self.assertEqual(Counter(x["domain"] for x in self.data),{d:12 for d in e.DOMAINS})
        for case in self.data:
            code=e.old.compile_prompt(case["prompt"])
            self.assertEqual(vm(code,case),"pass")
            self.assertEqual(e.operation_tree(code),case["tree"])
        result=e.assess(None,None,"compiler",self.data,None,None,None)
        self.assertEqual(result["strict_verified"],48)

    def test_grammar(self):
        grammar=self.grammar
        self.assertEqual(list(map(len,grammar.paths)),[3,796,796,1])
        for case in self.data:
            code=e.old.compile_prompt(case["prompt"])
            raw=code.removeprefix(e.prefix(case["prompt"]))
            ids=[]
            for token in map(ord,raw):
                self.assertIn(token,grammar.allowed(ids))
                ids.append(token)
            self.assertEqual(grammar.allowed(ids),[1,2])
            self.assertEqual(grammar.allowed(ids+[2,0,0]),[1,2])
            with self.assertRaises(ValueError):
                grammar.allowed(ids+[ord("X")])
        for s in ["  DEL","  SUB r1","  MUL r2, r0, r1\n  SUBK","  ADD r2, r0, r1\n  MULK r3, r2, 100.0","import os"]:
            with self.assertRaises(ValueError):
                grammar.allowed(list(map(ord,s)))

    def test_malformed(self):
        case=self.data[0]
        code=e.old.compile_prompt(case["prompt"])
        invalid=[code.replace("MULK","X"),code+"\n__import__('os').system('false')",
                 code.replace("MINK","MAXK"),code.replace("RET r4","RET r5"),code[:-1]]
        for text in invalid:
            result=e.grade([dict(text=text,stopped=True)],[case],e.p.verify)
            self.assertEqual(result["typed_verified"],0)
        result=e.grade([dict(text=code,stopped=False)],[case],vm)
        self.assertEqual(result["strict_verified"],0)
        # A sub-tolerance literal edit passes floating probes, but must fail exact certification.
        almost=code.replace("4.0","4.00000001")
        self.assertEqual(vm(almost,case),"pass")
        self.assertEqual(e.grade([dict(text=almost,stopped=True)],[case],vm)["typed_verified"],0)
        for expr in ("eval(in1)","in0 ** 2","exit()","__import__('os')","in0 - 2.0"):
            with self.assertRaises(ValueError):
                e.old.compile_prompt("Compile soma_ir calc_999 returning "+expr+".")

    def test_generation(self):
        model=Qwen2ForCausalLM(Qwen2Config(vocab_size=128,hidden_size=24,intermediate_size=32,
              num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,eos_token_id=[1,2],
              max_position_embeddings=4096,pad_token_id=0)).eval()
        rows=e.generate(model,self.tok,"grammar",[c["prompt"] for c in self.data[:3]],
                        e.demonstrations(),self.grammar,[1,2])
        for case,row in zip(self.data[:3],rows,strict=True):
            self.assertTrue(row["stopped"])
            self.assertIn(vm(row["text"],case),("value","pass"))
            self.assertEqual(row["prefix"],e.prefix(case["prompt"]))

    def test_bank(self):
        folder=Path(__file__).parent/"colab_20261214/014a-mb072-r007"
        raw=(folder/e.BANK).read_bytes()
        blobs=e.recover(raw)
        record=loads((folder/"result.json").read_bytes())
        self.assertEqual({s:e.sha(blobs[a]) for a,s in e.ADAPTERS.items()},
                         {r["seed"]:r["sha256"] for r in record["runs"] if r["arm"]=="short6"})
        with self.assertRaises(ValueError):
            e.recover(raw[:-1])

    def test_archive_audit(self):
        import verify_mb072_r008 as v
        import json
        folder=Path(__file__).parent/"colab_20261214/014a-mb072-r007"
        raw=(folder/e.BANK).read_bytes()
        blobs=e.recover(raw)
        nll={k:{name:1. for name in domains} for k,domains in e.SUITES.items()}
        r=dict(experiment="MB072_r008",status="COMPLETE",sources=e.sources(),policy=e.POLICY,model=e.p.MODEL,
                revision=e.prior.REV,seed=e.SEED,probes=e.p.PROBES,fixtures=self.data,fixture_sha256=e.FIXTURE,
                bank_sha256=e.BANK_SHA,adapter_sha256={k:e.sha(b) for k,b in blobs.items()},system=e.p.SPEC,
                demos=e.demonstrations(),suites=e.SUITES,dtype="torch.bfloat16",q4_tensors=252,
                torch="mock",transformers="mock",gpu="mock",peak_cuda_bytes=1,stops=[151643,151645],
                grammar_paths=self.grammar.paths,base_nll=nll,nll={a:nll for a in e.ARMS},
                rust_lengths={k:{name:20 for name in domains} for k,domains in nll.items()},
                rust={a:{k:e.p.drift(g,g) for k,g in nll.items()} for a in e.ARMS},load_s=.1,
                q4_s=.1,grammar_s=.1,warmup_s=.1,bank_s=.1,base_nll_s=.1,rounds=[],job_wall_s=100.)
        for order in e.ROUNDS:
            block={}
            for a in (*order,"compiler"):
                if a=="compiler":
                    b=e.assess(None,None,a,self.data,None,None,None)
                else:
                    outputs=[]
                    for c in self.data:
                        text=e.old.compile_prompt(c["prompt"])
                        if a in e.ADAPTERS:
                            text=e.prev.overload(text)
                        if a=="stock":
                            text="not a program"
                        pre=e.prefix(c["prompt"]) if a=="grammar" else ""
                        ids=list(map(ord,text[len(pre):])) if pre else [23]
                        outputs.append(dict(text=text,prefix=pre,ids=ids+[151645],stopped=True,input_tokens=200))
                    b=e.grade(outputs,self.data,e.p.verify)
                    b.update(generation_s=.5 if a=="grammar" else 1.,rust_s=.02)
                block[a]=dict(b,attach_s=.001)
            r["rounds"].append(block)
        r["verdict"]=e.summarize(r)
        record=loads(json.dumps(r))
        verified=v.audit(record,raw)
        self.assertTrue(verified["verdict"]["beats_adapters"])
        self.assertFalse(verified["verdict"]["practical_win"])
        record["rust"]["grammar"]["unseen"]["pct"]=.251
        self.assertFalse(e.summarize(record)["beats_adapters"])
        with self.assertRaisesRegex(ValueError,"geometric drift"):
            v.audit(record,raw)
        record["rust"]["grammar"]["unseen"]["pct"]=0.
        row=record["rounds"][0]["grammar"]["rows"][0]
        row["ids"][0]=1024
        with self.assertRaisesRegex(ValueError,"grammar path"):
            v.audit(record,raw)
        row["ids"][0]=ord(" ")
        row["typed_exact"]=False
        with self.assertRaisesRegex(ValueError,"VM replay"):
            v.audit(record,raw)
