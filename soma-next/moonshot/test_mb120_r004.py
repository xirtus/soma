"""CPU-only checks. Independent native controls run as part of local scoring."""
import base64
import json
import struct
import unittest
import zlib
from unittest.mock import patch
import experiment_mb120_r004_format as e
import verify_mb120_r004 as v


def fixture():
    # Synthetic data only. No model or checkpoint, never archived.
    buf=bytearray(b"SOMA4BC1"+struct.pack("<I",18))
    for layer in e.prior.LAYERS:
        for key in sorted(e.prior.PROJ_IDS):
            width=256 if key=="v_proj" else 2048
            buf.extend(struct.pack("<HBBIII",layer,e.prior.PROJ_IDS[key],0,width,2048,4))
            for n in (width,2048):
                buf.extend(struct.pack("<ff",0.,.1)*4+bytes(n*2))
    crc=zlib.crc32(buf)
    buf.extend(struct.pack("<I",crc))
    info=dict(contract=json.loads(json.dumps(e.contract())),complete=True,quantized_tensors=252,
              bytes=len(buf),cart_b64=base64.b64encode(buf).decode(),sha256=v.digest(buf),crc32=crc,
              basis_s=1,fit_s=2,elapsed_s=40,loss=[1]*60,stops=[7],rows=[],batches=[],drift={})
    for arm in e.ARMS:
        info["drift"][arm]={k:dict(ppl=2.718281828459045,losses={key:1. for key in t})
                            for k,t in (("rust",e.prior.HELD_OUT_DOMAINS),("fresh",e.prior.FRESH))}
    tasks=e.tasks()
    for i in range(0,112,8):
        for arm in e.ARMS if i//8%2==0 else e.ARMS[::-1]:
            info["batches"].append(dict(arm=arm,offset=i,seconds=1,steps=2))
            for task in tasks[i:i+8]:
                prompt="<|im_start|>system\n"+e.prior.STRONG+"<|im_end|>\n<|im_start|>user\n"+task["user"]+"<|im_end|>\n<|im_start|>assistant\n"
                info["rows"].append(dict(id=task["id"],arm=arm,prompt=prompt,tokens=[2,7],input_ids=[1],
                                         text="",sha256=v.digest(b""),truncated=False))
    return info


class Confirmation(unittest.TestCase):
    def test_split(self):
        rows=e.tasks()
        self.assertEqual(len(set(t["id"] for t in rows)),112)
        self.assertEqual(len(set(t["user"] for t in rows)),112)
        self.assertEqual(set((t["group"],t["variant"]) for t in rows),set(v.product(range(56),range(2))))
        training=str(e.prior.training("format"))
        self.assertTrue(all(name in training for name in ("zero_const","id_val","always_true")))
        self.assertTrue(all(t["id"] not in training for t in rows))
        self.assertEqual(e.contract()["files"],v.FILES)
        for i in range(56):
            self.assertGreater(len(set(t[-1] for t in v.examples(i))),1)
            for j in range(i):
                if (i<28)==(j<28):
                    self.assertNotEqual(v.examples(i),v.examples(j))

    def test_safety(self):
        t=e.tasks()[0]
        sig=t["signature"]
        clean=sig+"{return 2;}"
        wrapped="\x60\x60\x60cpp\n#include <vector>\n// harmless\n"+clean+"\n\x60\x60\x60"
        self.assertEqual(v.cleanup(v.old.normalized(wrapped)[0]),clean)
        self.assertFalse(v.allowed(t,wrapped))
        self.assertTrue(v.allowed(t,clean))
        bad=[sig+"{"+body+"}" for body in (
            "return system(0);","return std::exit(0);","auto f=puts; return f(0);","return (*getenv)(0);",
            "return ::fork();","return asm(0);","return [](){return 1;}();","return (new int)[0];",
            "return 1; /*","return __builtin_trap();","return (int)stdin;","return 0; // \\")]
        bad.extend(["#include <unistd.h>\n"+clean,"#define x 0\n"+clean,clean+"int main(){}",
                    clean.replace(t["id"],"evil"),"#include <vector> extra\n"+clean])
        with patch.object(v.old,"tools",side_effect=AssertionError("tool invocation")):
            for code in bad:
                self.assertEqual(v.execute(t,v.cleanup(code)),"outside_function_subset",code)

    def test_sign(self):
        self.assertEqual(v.sign_p(4,0),.0625)
        self.assertEqual(v.sign_p(5,0),.03125)
        self.assertEqual(v.sign_p(0,0),1.)
        self.assertAlmostEqual(v.sensitivity(7/24,1/24),.958784483,places=8)
        info=fixture()
        times=v.validate(info)
        rows=[dict(id=t["id"],arm=a,raw_compile=True,strict=True,fence_only=True,clean_compile=True,
                   normalized=(a=="format" and t["group"]<6),reason="mock",fenced=False,cleaned=False)
              for a in e.ARMS for t in e.tasks()]
        s=v.summarize(info,rows,times)
        self.assertEqual(s["paired"]["normalized"]["wins"],6)
        self.assertTrue(s["confirmed"])
        self.assertFalse(v.summarize(info,rows,{"stock":14,"format":17})["confirmed"])

    def test_mutations(self):
        for update in (lambda x:x["rows"][4].update(id="other"),lambda x:x["rows"][0].update(input_ids=[0]),
                       lambda x:x.update(crc32=0),lambda x:x["batches"][0].update(arm="format"),
                       lambda x:x["drift"]["stock"]["rust"].update(ppl=1.0)):
            info=fixture()
            update(info)
            with self.assertRaises(ValueError):
                v.validate(info)
