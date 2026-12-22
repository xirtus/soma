import inspect,json,unittest
import panel as p,score as s,worker as w


class Catalog(unittest.TestCase):
    def test_pin(self):
        source=s.ROOT.parents[2]/"a100-forge/fresh_infill/fresh_worker_028b.py"
        self.assertIn(inspect.getsource(w.snapshot),source.read_text())
        archive=json.loads((s.ROOT.parent/"colab_20261214/checkpoint-14b.json").read_bytes())
        self.assertEqual(archive["revision"],w.REV)
        import sys
        sys.path.insert(0,str(s.ROOT.parent))
        import pinned_qwen14b as trusted
        self.assertEqual(w.BLOBS,trusted.expected())
        self.assertEqual(archive["pins"],trusted.PIN["files"])
        self.assertEqual(json.loads((s.ROOT/"freeze.json").read_bytes()),s.freeze())
        self.assertTrue(all(s.freeze()[k]==v for k,v in w.LOCAL.items()))

    def test_fixture(self):
        keys,values,rows,lookup,public=s.bank()
        self.assertEqual(len({r["expected"] for r in rows if r["expected"]>=0}),384)
        for lang in p.LANG:
            for kind in (*p.NEG,"unknown","ambiguous","positive"):
                self.assertEqual(sum(r["kind"]==kind and r["lang"]==lang for r in rows),
                                 64 if kind=="positive" else 8)
        for expand in (False,True):
            groups=p.dictionary(expand)
            for r in rows:
                value=p.lexical(groups,r["query"],lookup)
                self.assertEqual(value,-1 if r["alias"] and not expand else r["expected"])
        for t in public:
            self.assertFalse(p.KEY.findall(t))
            for axis in (0,1):
                self.assertTrue(all(i!=k for i,k in enumerate(w.order(t,axis,1))))

    def test_replay(self):
        keys,values,rows,lookup,public=s.bank()
        oracle={t:r for r in rows for shop,t in [p.parse(r["query"],lookup)] if shop>=0}
        data=dict(complete=True,measured=w.BLOBS,seed=w.SEED,public=w.PUBLIC,revision=w.REV,
                  letter_ids=list(range(10)),batches=[],wall_s=123.,peak=1000)
        for start,arm,items in w.schedule(public):
            prompts=[]
            scores=[]
            for t in items:
                r=oracle[t]
                choice=divmod(r["expected"]%64,8) if r["expected"]>=0 else (9,0)
                if r["kind"].startswith("multiple") and arm=="control":choice=(0,0)
                for view in (0,1):
                    for axis in (0,1):
                        prompts.append(w.messages(t,arm,axis,view))
                        scores.append([float(i==choice[axis]) for i in w.order(t,axis,view)])
            data["batches"].append(dict(start=start,arm=arm,prompt_sha=w.sha(w.wire(prompts)),scores=scores,
                                        lengths=[10]*64,padded=640,seconds=1.))
        result=s.score(data)
        self.assertTrue(result["passes"])
        self.assertEqual(result["results"]["multiple"]["correct"],768)
        self.assertEqual(result["results"]["canonical"]["correct"],672)
        self.assertEqual(result["results"]["ceiling"]["correct"],768)
        data["batches"][0]["scores"][0].pop()
        with self.assertRaisesRegex(ValueError,"scores"):s.validate(data,public)
