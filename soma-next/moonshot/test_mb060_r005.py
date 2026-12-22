import unittest
import torch
import experiment_mb060_r003_budget as c
import experiment_mb060_r005_gain as r


class StreamTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(6004)
        torch.set_num_threads(1)
        self.h = c.hadamard("cpu")
        self.levels = {k:torch.tensor(v) for k,v in c.LEVELS.items()}

    def test_roundtrip(self):
        name = "model.layers.0.self_attn.q_proj.weight"
        w = (torch.randn(2051,256)*.02).bfloat16()
        w[0].zero_()
        x = torch.randn(40,256)
        for bits in (2,3):
            errors = []
            packets = r.encode(torch,c,name,w,bits,x,self.h,self.levels,torch.Generator().manual_seed(1))
            for packet in packets:
                self.assertEqual(len(packet),r.lengths(c,name,w)[bits])
                out = torch.empty_like(w)
                r.restore(torch,c,name,packet,out,self.h,self.levels)
                self.assertTrue(torch.isfinite(out).all())
                self.assertTrue((out[0]==0).all())
                self.assertLess((out.float()-w).norm()/w.float().norm(),.4)
                errors.append(((out.float()-w) @ x.T).square().mean())
                with self.assertRaises(ValueError):
                    r.restore(torch,c,name,packet[:-1],out,self.h,self.levels)
            self.assertLess(errors[1],errors[0])

    def test_build(self):
        state = {"model.embed_tokens.weight":torch.randn(10,256).bfloat16(),
                 "model.layers.0.self_attn.k_proj.bias":torch.randn(8).bfloat16()}
        plan,size = r.plan(c,state,300,1)
        streams = r.build(torch,c,state,{},plan,self.h,self.levels,1)
        for stream in streams.values():
            self.assertEqual(300+sum(map(len,stream.values())),size)
            for name,packet in stream.items():
                out = torch.empty_like(state[name])
                r.restore(torch,c,name,packet,out,self.h,self.levels)
                if out.ndim==1:
                    self.assertTrue(torch.equal(out,state[name]))

    def test_real_plan(self):
        def meta(*shape):
            return torch.empty(*shape,dtype=torch.bfloat16,device="meta")
        state = {"model.embed_tokens.weight":meta(152064,5120), "lm_head.weight":meta(152064,5120),
                 "model.norm.weight":meta(5120)}
        for i in range(48):
            key = f"model.layers.{i}."
            for head,width in zip("qkvo",[5120,1024,1024,5120]):
                n = key+"self_attn."+head+"_proj."
                state[n+"weight"] = meta(width,5120)
                if head!="o":
                    state[n+"bias"] = meta(width)
            for n in ("gate","up","down"):
                state[key+"mlp."+n+"_proj.weight"] = meta(5120,13824) if n=="down" else meta(13824,5120)
            state[key+"input_layernorm.weight"] = meta(5120)
            state[key+"post_attention_layernorm.weight"] = meta(5120)
        self.assertEqual(sum(w.numel() for w in state.values()),14770033664)
        allocation,size = r.plan(c,state,2300,48)
        self.assertLessEqual(size,r.old.GB)
        self.assertGreater(size,r.old.GB-3300000)
        self.assertEqual(sum(b==3 and ".self_attn." in n for n,b in allocation.items()),164)
        for n,b in allocation.items():
            if n.endswith(("k_proj.weight","v_proj.weight")):
                self.assertEqual(b,3)
        self.assertEqual(size,2300+sum(r.lengths(c,n,w)[allocation[n]] for n,w in state.items()))


    def test_accounting_gate(self):
        rows = [dict(task_id=t.task_id, kind=t.kind, tier=t.tier, tokens=4, wall_s=.5)
                for t in r.old.tasks()]
        stats = {k:dict(macro_ppl=1.5) for k in ("rust","python","prose")}
        arms = {n:dict(rows=rows,ppl=stats,tensor_bytes={"weight":r.old.GB-10},
                       stream_bytes=r.old.GB,decoded_weight_bytes=29540067328)
                for n in ("bf16",*r.ARMS)}
        report = dict(experiment="MB060_r005",revision=r.REV,suite_hash=r.old.suite_hash(),
                      system=r.old.SYSTEM,cap=r.old.CAP,generation_complete=True,limit=r.old.GB,
                      params=14770033664,weight_tensor_bytes=29540067328,tensor_order=["weight"],
                      header_bytes=10,planned_stream_bytes=r.old.GB,arms=arms)
        r.validate(report)
        report["header_bytes"] += 1
        with self.assertRaises(ValueError):
            r.validate(report)
