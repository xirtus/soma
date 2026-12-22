import json
import unittest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
import experiment_mb072_r005_monitor as exp

prev = exp.prev


class MonitorTest(unittest.TestCase):
    def test_fixture(self):
        data = prev.fixture(7203)
        cases = exp.fresh(data)
        self.assertEqual(len(cases), 36)
        self.assertEqual(exp.digest(json.dumps(cases, sort_keys=True).encode()),
                         "06f7b9a971154aa3b7c687dd17947b9baf0b7a66b818aa679fb9dbff4f5230f0")
        for field in ("name", "shape", "prompt"):
            self.assertTrue({x[field] for x in cases}.isdisjoint(
                x[field] for rows in data.values() for x in rows))
        for c in cases:
            self.assertEqual(prev.verify(c["code"], c), "pass")
            self.assertNotEqual(prev.verify(c["code"].replace("RET r4", "RET r3"), c), "pass")
        self.assertTrue(set(exp.FRESH_RUST.values()).isdisjoint(
            list(prev.eval_gate.TRAIN_DOMAINS.values())+list(prev.eval_gate.HELD_OUT_DOMAINS.values())))

    def test_scale_and_fallback(self):
        for hits, expected in [([12], .5), ([11, 12], .75), ([10, 11, 7], 1.)]:
            scores = iter(hits)
            params = {"x.A": torch.full((8, 4), 2.), "x.B": torch.full((4, 8), 3.)}
            blob, trials = exp.lock(params, "scaled22", 1, lambda: dict(hits=next(scores), n=12))
            self.assertEqual(len(trials), len(hits))
            self.assertEqual(trials[-1]["bytes"], len(blob))
            self.assertEqual(trials[-1]["sha256"], exp.digest(blob))
            torch.testing.assert_close(params["x.A"], torch.full((8, 4), 2*expected))
            torch.testing.assert_close(params["x.B"], torch.full((4, 8), 3.))

    def test_matched_tiny_training(self):
        torch.manual_seed(1)
        torch.set_num_threads(1)
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2)).eval().requires_grad_(False)
        ids = torch.randint(0, 64, (48, 10))
        modules = prev.projections(model, (0,))
        basis = prev.basis_for(model, modules, [ids[:1]], dim=2)
        rows = {}
        original = model(ids[:1]).logits
        for arm in exp.ARMS:
            _, rows[arm] = exp.fit(model, modules, basis, (ids, ids), 72050, arm,
                                   lambda: dict(hits=12, n=12) if arm == "scaled22" else self.fail())
            torch.testing.assert_close(original, model(ids[:1]).logits)
        self.assertEqual(rows["uniform22"]["steps"], rows["scaled22"]["steps"])
        self.assertEqual(rows["uniform22"]["steps"][:6], rows["short6"]["steps"])
        self.assertEqual(rows["scaled22"]["scale"], .5)

    def test_strict_gate(self):
        rows = [dict(seed=seed, arm=arm, fit_s=2., ready_s=3., confirmation=dict(hits=36, n=36),
                     rust={k:dict(pct=.25, per_domain_pct={"x":1.}) for k in ("fresh","exposed")},
                     attempts=[dict(monitor=dict(hits=12, n=12))])
                for arm in exp.ARMS for seed in range(3)]
        self.assertTrue(all(x["quality_and_preservation"] for x in exp.verdict(rows).values()))
        rows[0]["confirmation"]["hits"] = 35
        rows[3]["rust"]["fresh"]["per_domain_pct"]["x"] = 1.01
        rows[6]["attempts"][0]["monitor"]["hits"] = 11
        self.assertFalse(any(x["quality_and_preservation"] for x in exp.verdict(rows).values()))
