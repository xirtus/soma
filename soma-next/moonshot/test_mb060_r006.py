import json
import unittest
from pathlib import Path
import torch
import experiment_mb060_r006_feedback as f
from experiment_mb060_r006_feedback import c,gain,old

NAME="model.layers.0.self_attn.q_proj.weight"


class Feedback(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(61)
        self.h=c.hadamard("cpu")
        self.levels={k:torch.tensor(v) for k,v in c.LEVELS.items()}

    def encode(self,w,x,bits,n=NAME):
        return f.encode(n,w,bits,x,self.h,self.levels,torch.Generator().manual_seed(f.SEED))

    def test_dual_reference(self):
        z=torch.randn(4,21,128,dtype=torch.float64)
        z[:,2]=z[:,1]
        dual=f.operators(z)
        penalty=f.DAMP*z.square().sum()/21
        for j,part in enumerate(dual):
            tail=torch.cat(list(z[j:]),dim=1)
            primal=torch.linalg.solve(tail.T @ tail+penalty*torch.eye(tail.size(1),dtype=z.dtype),tail.T)
            torch.testing.assert_close(part,primal[:128].T,rtol=1e-10,atol=1e-10)

    def test_boundaries(self):
        for bits in (2,3):
            x=torch.randn(24,384)
            w=(torch.randn(c.CHUNK+1,384)*.01).bfloat16()
            w[0]=0
            w[-1,128:256]=0
            packets=self.encode(w,x,bits)
            prior=gain.encode(torch,c,NAME,w,bits,x,self.h,self.levels,torch.Generator().manual_seed(f.SEED))[0]
            self.assertEqual(packets[0],prior)
            self.assertNotEqual(packets[0],packets[1])
            errors=[]
            for buf in packets:
                self.assertEqual(len(buf),gain.lengths(c,NAME,w)[bits])
                dst=torch.empty_like(w)
                gain.restore(torch,c,NAME,buf,dst,self.h,self.levels)
                self.assertTrue(torch.isfinite(dst).all())
                self.assertTrue((dst[0]==0).all())
                self.assertLess((dst.float()-w).norm()/w.float().norm(),.41)
                errors.append(((dst.float()-w) @ x.T).square().sum())
                for bad in (buf[:-1],buf+b"x"):
                    with self.assertRaises(ValueError):
                        gain.restore(torch,c,NAME,bad,dst,self.h,self.levels)
            self.assertLess(errors[1],errors[0])

    def test_one_group_and_protected(self):
        w=torch.randn(17,128).bfloat16()
        for x in (torch.zeros(3,128),torch.randn(40,128)):
            a,b=self.encode(w,x,2)
            self.assertEqual(a,b)
        for n,t,bits in (("lm_head.weight",w,3),("model.norm.weight",w[0],16)):
            a,b=self.encode(t,None,bits,n)
            self.assertEqual(a,b)
            out=torch.empty_like(t)
            gain.restore(torch,c,n,a,out,self.h,self.levels)
            if bits==16:
                self.assertTrue(torch.equal(t,out))
        with self.assertRaises(ValueError):
            self.encode(w,None,2)
        with self.assertRaises(ValueError):
            self.encode(w[:,:127],torch.zeros(1,127),2)

    def test_budget(self):
        state=f.shape_state()
        self.assertEqual(sum(t.numel() for t in state.values()),14_770_033_664)
        bits,size=gain.plan(c,state,2188,48)
        self.assertEqual(size,4_299_036_427)
        self.assertEqual(sum(v==3 for v in bits.values()),166)
        self.assertEqual(size,2188+sum(gain.lengths(c,n,t)[bits[n]] for n,t in state.items()))
        fixture=Path(__file__).with_name("colab_20261214")/"009c-mb060-r005"/"result.json"
        if fixture.exists():
            r=json.loads(fixture.read_text())
            self.assertEqual(r["bits"],bits)
            self.assertEqual(r["tensor_order"],list(state))
            self.assertEqual(r["arms"]["decimal_gain8"]["tensor_bytes"],
                             {n:gain.lengths(c,n,t)[bits[n]] for n,t in state.items()})

    def test_gate(self):
        control,test=f.ARMS
        def arm(n,guarded):
            return dict(ttca=dict(passed=n),guarded_pass=guarded,rows=[dict(task_id=i,passed=i<n) for i in range(12)])
        for n,ok,win in ((6,False,False),(7,False,False),(7,True,True),(8,True,True)):
            self.assertEqual(f.decide({control:arm(4,False),test:arm(n,ok)})["improves_gain8"],win)
        self.assertFalse(f.decide({control:arm(8,True),test:arm(7,True)})["improves_gain8"])

    def test_report_recheck(self):
        # Feed known 14B dimensions and previous measurements through new validation
        # with synthetic metadata. In-memory mechanics only, never serialized.
        fixture=Path(__file__).with_name("colab_20261214")/"009c-mb060-r005"/"result.json"
        if not fixture.exists():
            self.skipTest("optional archived controls")
        r=json.loads(fixture.read_text())
        state=f.shape_state()
        fake={n:{k:dict(output_sse=1.,weight_sse=1.) for k in f.ARMS}
              for n,w in state.items() if w.ndim==2 and not c.protected(n)}
        r.update(experiment="MB060_r006",policy=f.POLICY,source_sha256=f.sources(),
                 config={},calibration_errors=fake,calibration_summary=f.summary(fake))
        header=gain.header(c,r["config"],len(state))
        bits,size=gain.plan(c,state,len(header),48)
        r.update(bits=bits,header_bytes=len(header),header_sha256=gain.sha(header),planned_stream_bytes=size)
        for key in ("phases","arms"):
            r[key][f.ARMS[1]]=r[key].pop("decimal_ridge8")
        for k in f.ARMS:
            r["arms"][k].update(stream_bytes=size,bpp=size*8/r["params"],decimal_gb=size/1e9,gib=size/2**30)
        f.validate(r)
        arm=r["arms"][f.ARMS[1]]
        arm["tensor_bytes"][NAME]+=1
        with self.assertRaisesRegex(ValueError,"stream"):
            f.validate(r)
        arm["tensor_bytes"][NAME]-=1
        arm["ppl"]["rust"]["macro_ppl"]+=.01
        with self.assertRaisesRegex(ValueError,"aggregation"):
            f.validate(r)
