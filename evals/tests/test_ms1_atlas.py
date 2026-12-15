# SPDX-License-Identifier: Apache-2.0
"""CPU-only M-S1 atlas aggregation tests; no model or GPU required."""
import json
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ms1_spine_error_atlas as atlas  # noqa: E402


class AtlasMath(unittest.TestCase):
    def test_quantile(self):
        self.assertEqual(atlas._quantile([0, 10], 0.5), 5.0)
        self.assertEqual(atlas._quantile([0, 10], 0.0), 0.0)
        self.assertEqual(atlas._quantile([0, 10], 1.0), 10.0)

    def test_task_risk_weighted(self):
        rec = {"features": [
            {"token_count": 1, "mean_jsd": 0.2},
            {"token_count": 3, "mean_jsd": 0.6},
        ]}
        self.assertAlmostEqual(atlas._task_risk(rec), 0.5)

    def test_confusion_gate_ratio(self):
        # 2 flagged failures, 1 unflagged failure, 2 passes => base 0.6,
        # flagged rate 1.0, ratio 1.667 (not 3x).
        c = atlas._confusion([(True, True), (True, True), (False, True),
                              (False, False), (False, False)])
        self.assertEqual((c["tp"], c["fp"], c["fn"], c["tn"]), (2, 0, 1, 2))
        self.assertAlmostEqual(c["base_failure_rate"], 0.6)
        self.assertAlmostEqual(c["ratio"], 1.0 / 0.6)

    def test_atlas_kill_receipt(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            manifest = {"public": {"count": 1}, "heldout": {"count": 1}}
            (d / "manifest.json").write_text(json.dumps(manifest))
            gen = [
                {"id": "a", "split": "public", "model": "m", "domain": "x",
                 "family": "f", "kind": "bugfix", "model_revision": "r",
                 "model_fingerprint_sha256": "f" * 64, "output_text": "x",
                 "generated_tokens": 2, "generated_s": 0.1, "feature_s": 0.0,
                 "features": [{"layer": 1, "token_type": "identifier",
                               "token_count": 1, "mean_jsd": 0.1,
                               "max_jsd": 0.1, "p90_jsd": 0.1}]},
                {"id": "b", "split": "heldout", "model": "m", "domain": "x",
                 "family": "f", "kind": "bugfix", "model_revision": "r",
                 "model_fingerprint_sha256": "f" * 64, "output_text": "x",
                 "generated_tokens": 2, "generated_s": 0.1, "feature_s": 0.0,
                 "features": [{"layer": 1, "token_type": "identifier",
                               "token_count": 1, "mean_jsd": 0.5,
                               "max_jsd": 0.5, "p90_jsd": 0.5}]},
            ]
            (d / "g.jsonl").write_text("".join(json.dumps(x) + "\n" for x in gen))
            verdicts = [
                {"model": "m", "id": "a", "pass": True, "failure": None},
                {"model": "m", "id": "b", "pass": False, "failure": "test_failed"},
            ]
            (d / "v.jsonl").write_text("".join(json.dumps(x) + "\n" for x in verdicts))
            args = type("A", (), dict(
                generations=str(d / "g.jsonl"), verdicts=str(d / "v.jsonl"),
                manifest=str(d / "manifest.json"), out_dir=str(d / "out"),
                run_id="test", flag_quantile=0.75, private_key_file=None,
            ))()
            atlas.cmd_atlas(args)
            receipt = json.loads((d / "out" / "receipt.json").read_text())
            self.assertEqual(receipt["verdict"], "KILL")
            self.assertTrue((d / "out" / "atlas_records.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
