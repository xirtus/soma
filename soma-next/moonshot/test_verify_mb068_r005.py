"""Regression checks using the sealed 26-policy archive as a positive fixture."""
import copy
import json
from pathlib import Path
import unittest

import verify_mb068_r005 as v


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=json.loads((Path(__file__).resolve().parent/
            "colab_20261214/010-mb068-r005/result.json").read_bytes())

    def test_summary(self):
        x=v.check(self.d)
        self.assertEqual(len(x["policies"]),26)
        self.assertEqual(x["original_gate"],"base_q3x0_q4x0")
        self.assertEqual(x["exploratory_130_under3"],["edge_q3x44_q4x6","shuffle_q3x44_q4x6"])
        self.assertEqual(x["policies"][x["original_gate"]]["size"],877568456)

    def test_cost_integrity(self):
        for key in ("fixed_bytes","projection_params"):
            with self.assertRaises(ValueError):
                v.check(dict(self.d,**{key:self.d[key]+1}))
        d=copy.deepcopy(self.d)
        d["mlp_packet_bytes"][31]["up_proj_3"]+=1
        with self.assertRaises(ValueError):
            v.check(d)

    def test_score_and_plan_mutations(self):
        for mode in ("slice","corpus","ppl","plan","gate","delta","dp","nonfinite"):
            d=copy.deepcopy(self.d)
            r=d["results"]["calibrated_q3x44_q4x6"]
            m=r["metrics"]["rust_fresh"]
            if mode=="slice": m["slices"]["interval"]["nll"]+=.1
            if mode=="corpus": m["slices"].pop("histogram")
            if mode=="ppl": m["macro_ppl"]*=.99
            if mode=="plan": r["plan"][0][0]=5
            if mode=="gate": r["passes_original_rust_gate"]=False
            if mode=="delta": r["delta_token_nll_vs_q4"]["prose"]=.123
            if mode=="dp":
                # Lower distortion on a competing assignment at the same exact budget.
                row=next(i for i,c in enumerate(r["plan"]) if len(set(c))>1)
                alt=tuple(r["plan"][row][1:]+r["plan"][row][:1])
                d["block_errors"][row][v.MODES.index(alt)]=0.
            if mode=="nonfinite": m["slices"]["interval"]["nll"]=float("nan")
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                v.check(d)
