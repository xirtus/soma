import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import hashlib
import experiment_mb019_r004_confirm as r


class CacheTest(unittest.TestCase):
    def test_artifact_only_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/"snapshots"/r.REV
            root.mkdir(parents=True)
            for name in ("config.json","generation_config.json","tokenizer.json","tokenizer_config.json"):
                (root/name).write_bytes(b"{}")
            (root/"model.safetensors.index.json").write_text('{"weight_map":{"x":"weights.safetensors"}}')
            blob = Path(d)/("a"*64)
            blob.write_bytes(b"tiny")
            (root/"weights.safetensors").symlink_to(blob)
            records = {p.name:dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                       for p in root.iterdir()}
            with patch("huggingface_hub.try_to_load_from_cache",return_value=str(root/"config.json")), \
                    patch.dict(r.checkpoint.PIN,{"files":records}):
                path, files = r.snapshot()
                self.assertEqual(path,root)
                self.assertEqual(files["weights.safetensors"]["sha256"],hashlib.sha256(b"tiny").hexdigest())
                blob.write_bytes(b"fake")
                with self.assertRaisesRegex(ValueError,"payload"):
                    r.snapshot()
                blob.write_bytes(b"tiny")
                (root/"weights.safetensors").unlink()
                with self.assertRaises(FileNotFoundError):
                    r.snapshot()
            with patch("huggingface_hub.try_to_load_from_cache",return_value=None):
                with self.assertRaisesRegex(ValueError,"missing model config"):
                    r.snapshot()


def seal(rec):
    rec["evidence_sha256"] = r.digest([rec[k] for k in ("rows","batches","pieces","files","eos","special")])


def synthetic():
    startup = dict.fromkeys(["snapshot","load","q4","bf16_collect","q4_collect","orth_fit","affine_fit","transfer_fit"],1.)
    proof = dict(comparisons=24,top1_agreement=24,batch=6,independent_kv_layers=10,max_logit_error=.1)
    out = dict(files=r.checkpoint.expected(),seed=r.SEED,model=r.bench.MODEL,
        revision=r.REV,gate=r.GATE,fixture=r.FIXTURE,band=list(r.old.BAND),rank=8,blend=r.old.BLEND,
        cap=r.CAP,calibration=list(r.old.CAL),dependencies=r.dependencies(),quantized_matrices=336,
        rows=[],batches=[],pieces={"1":"<|im_end|>"},special=[1],eos=[1],startup_s=startup,
        proof={a:proof for a in r.ARMS[1:]})
    # Encode individual characters to exercise byte-level reconstruction.
    table = {b:char for char,b in r.BYTE.items()}
    def tokens(text):
        for b in text.encode():
            out["pieces"][str(b+10)] = table[b]
        return [b+10 for b in text.encode()]
    for j,(a,cases) in enumerate(r.plan()):
        block = []
        for c in cases:
            right = a=="affine" or int(c["id"].split("-")[-1])>=4
            text = "print("+str(c["expected"]+int(not right))+")"
            block.append(dict(**c,arm=a,batch=j,input_ids=tokens(r.prompt(c["question"])),text=text,
                              ids=tokens(text)+[1],passed=right,truncated=False,**r.calc.score(text,"program")))
        w,n = max(len(i["input_ids"]) for i in block),max(len(i["ids"]) for i in block)
        cache = None if a=="stock" else dict(history_each=w+n-1,steps=n,batch=6,
                            independent_kv_layers=10,extra_kv_bytes=(w+n-1)*245760)
        out["batches"].append(dict(arm=a,input_width=w,generated_width=n,generate_s=1.,wall_s=1.1,cache=cache))
        out["rows"].extend(block)
    out["summary"] = r.summary(out)
    seal(out)
    return out


class ConfirmationTest(unittest.TestCase):
    def test_content_identity(self):
        files = r.checkpoint.expected()
        self.assertEqual(len(files),13)
        shard = "model-00001-of-00006.safetensors"
        files[shard]["sha256"] = r.checkpoint.PIN["files"][shard]["xet"]
        with self.assertRaisesRegex(ValueError,"checkpoint manifest"):
            r.checkpoint.check_record(files)

    def test_integrity(self):
        rec = synthetic()
        r.verify(rec)
        self.assertEqual(rec["summary"]["verdict"],"REPLICATED_FIXED")
        row = rec["rows"][0]
        row["text"] = "print(0)"
        seal(rec)
        with self.assertRaises(ValueError):
            r.verify(rec)
        row["text"] = r.reconstruct(rec,row["ids"],True)
        row["input_ids"][0] = row["input_ids"][1]
        seal(rec)
        with self.assertRaises(ValueError):
            r.verify(rec)

    def test_cluster_failure(self):
        rec = synthetic()
        for row in rec["rows"]:
            row["passed"] = row["family"]!="checksum" or row["arm"]=="affine"
        s = r.summary(rec)
        self.assertLess(s["affine_vs_stock"]["one_sided_p"],.05)
        self.assertEqual(s["affine_vs_stock"]["family_sign_flip_p"],.5)
        self.assertEqual(s["verdict"],"NOT_REPLICATED")

    def test_balance(self):
        jobs = list(r.plan())
        for j in range(4):
            self.assertEqual(sorted(a for a,cases in jobs[j::4]),sorted(r.ARMS*10))
        for j in range(0,len(jobs),4):
            self.assertTrue(all(c==jobs[j][1] for _,c in jobs[j:j+4]))
        self.assertEqual(len({c["id"] for c in r.fixture()}),240)
        self.assertTrue(all(c["expected"]==c["check"] for c in r.fixture()))

    def test_replay(self):
        r.prev.smoke(1902)
