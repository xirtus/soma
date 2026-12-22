import unittest
from pathlib import Path
import diagnose_mb172_r004 as d


class Diagnostic(unittest.TestCase):
    def test_controls(self):
        expected={t["id"]:t["target"] for t in d.bank.cases()[0]}
        result={name:d.apply_literals(*args) for name,args in d.supplied_jobs()}
        self.assertEqual(result,expected)
        self.assertEqual(len(result),96)
        self.assertEqual(d.apply_literals("a b",d.sha("a b"),[("a","b",1),("b","c",1)]),"b c")

    def test_fail_closed(self):
        for rules in ([],[("aa","b",1)],[("aa","b",2)],[("x","y",1)],[("a","b",3),("a","d",3)],
                      [("a","a",3)],[("","z",1)]):
            with self.assertRaises(ValueError):
                d.apply_literals("aaa",d.sha("aaa"),rules)
        with self.assertRaises(ValueError):
            d.apply_literals("foo",d.sha("bar"),[("foo","x",1)])

    def test_wrapper(self):
        fence=chr(96)*3
        src=fence+"rust\nhello\n"+fence
        self.assertEqual(d.normalize(src,"rust"),("hello",True))
        for raw in ("prose "+src,src+src,src+"extra"):
            self.assertFalse(d.normalize(raw,"rust")[1])
        self.assertFalse(d.normalize(src,"python")[1])

    def test_real(self):
        path=Path(__file__).with_name("colab_20261214")/"015d-mb172-r004"/"result.json"
        if not path.exists():self.skipTest("archive absent")
        r=d.diagnose(path)
        self.assertEqual([x["normalized_exact"] for x in r["edit_scores"].values()],[41,40])
        self.assertEqual([x["call"]["width"] for x in r["mismatch"]],[1,1,8,1])
        self.assertTrue(all(x["same_first_ids"] and x["wide_history"] for x in r["mismatch"]))
        self.assertIn(">= 118",r["mismatch"][2]["texts"]["ar"])
        self.assertIn("> 118",r["mismatch"][2]["texts"]["lookup"])
