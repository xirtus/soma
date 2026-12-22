"""Offline controls. test_mb060_r007 additionally covers the shared packet and capture code."""
import json
from pathlib import Path
import unittest
import torch
import experiment_mb060_r008_balance as e


class Balance(unittest.TestCase):
    def test_contract(self):
        contract=e.contract()
        self.assertEqual(set(contract["corpus"]),{"A","B","D"})
        self.assertEqual([len(t) for t in e.bank.D.values()],[6]*4)
        self.assertEqual(set(e.ORDER),{f"{s}_{m}_{a}" for s in e.SPLITS for m in e.MIX for a in e.METHOD})
        archive=Path(__file__).with_name("colab_20261214")/"021-mb060-r007-crossfit"/"result.json"
        if archive.exists():
            data=json.loads(archive.read_bytes())
            self.assertEqual(e.p.plan(data["config"])[1],data["plan"])

    def test_sampling(self):
        tokens={s+"/"+d:list(range(67+i)) for s in e.SPLITS for i,d in enumerate(e.inputs(s))}
        idx=e.indices(tokens)
        self.assertEqual(idx,e.indices(tokens))
        self.assertEqual(idx["per_fit"],192)
        for s in e.SPLITS:
            features={d:{"proj":torch.arange(len(tokens[s+"/"+d])).view(-1,1)} for d in e.inputs(s)}
            narrow,balanced=[idx["rows"][s+"_"+mix] for mix in e.MIX]
            for d in narrow:
                self.assertEqual(len(narrow[d]),0 if d=="sql" else 64)
                self.assertEqual(len(set(balanced[d])),48)
                if d!="sql":self.assertEqual(narrow[d][:48],balanced[d])
            for row in (narrow,balanced):
                self.assertEqual(e.sample(features,row)["proj"].flatten().tolist(),sum(row.values(),[]))

    def test_gate(self):
        arms={}
        for key in ["bf16",*e.ORDER]:
            feedback=key.endswith("_feedback")
            losses={}
            for d in e.bank.test_documents():
                value=1.
                if feedback:value=.98 if "balanced" in key or not d.startswith("sql/") else 1.04
                losses[d]=dict(nll=value,tokens=10)
            arms[key]=dict(losses=losses,sse={"m":dict.fromkeys(("weight","own","opposite",*e.bank.D),.75 if feedback else 1.)})
        def score():return e.summary(dict(arms=arms))
        self.assertTrue(score()["feedback_specific"])
        self.assertTrue(score()["reproduced_both"])
        for d in arms["B_narrow_gain"]["losses"]:
            if d.startswith("sql/"):arms["B_narrow_gain"]["losses"][d]["nll"]=1.1
        self.assertTrue(score()["passes_both"])
        self.assertFalse(score()["feedback_specific"])
        self.assertFalse(score()["reproduced_both"])
        for d in arms["A_balanced_feedback"]["losses"]:
            if d.startswith("sql/"):arms["A_balanced_feedback"]["losses"][d]["nll"]=1.025
        self.assertFalse(score()["passes_both"])
        self.assertFalse(score()["results"]["A"]["contrasts"]["balanced"]["gates"]["domains"])
