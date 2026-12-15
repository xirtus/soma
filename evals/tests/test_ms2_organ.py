# SPDX-License-Identifier: Apache-2.0
"""M-S2 head and organizational gate tests on synthetic rows."""
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent


class MS2Organ(unittest.TestCase):
    def test_synthetic_keep_gate(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            manifest = {"schema": "test"}
            (d / "manifest.json").write_text(json.dumps(manifest))
            gens, verdicts = [], []
            for split, prefix in (("public", "p"), ("heldout", "h")):
                for i in range(8):
                    failed = i % 2 == 0
                    v = 1.0 if failed else 0.0
                    gen = {
                        "model": "m", "id": f"{prefix}{i}", "split": split,
                        "model_revision": "r", "model_fingerprint_sha256": "f" * 64,
                        "h_mid_prompt": [v, 0.0, 0.0, 0.0],
                        "h_mid_output_mean": [0.0, v, 0.0, 0.0],
                        "jsd_token_mean": v,
                    }
                    gens.append(gen)
                    verdicts.append({"model": "m", "id": f"{prefix}{i}", "pass": not failed})
            (d / "g.jsonl").write_text("".join(json.dumps(x) + "\n" for x in gens))
            (d / "v.jsonl").write_text("".join(json.dumps(x) + "\n" for x in verdicts))
            out = d / "out"
            res = subprocess.run([
                sys.executable, str(ROOT / "ms2_disagreement_organ.py"),
                "--generations", str(d / "g.jsonl"),
                "--verdicts", str(d / "v.jsonl"),
                "--manifest", str(d / "manifest.json"),
                "--out-dir", str(out),
                "--run-id", "test-ms2",
                "--pca-dim", "2",
            ], check=True, capture_output=True, text=True,
                env={**__import__("os").environ})
            self.assertIn("KEEP", res.stdout)
            receipt = json.loads((out / "receipt.json").read_text())
            self.assertEqual(receipt["verdict"], "KEEP")
            self.assertEqual(receipt["policy"]["rule_id"], "M-S2-TAP-1")
            rows = [json.loads(x) for x in (out / "predictions.jsonl").read_text().splitlines()]
            self.assertTrue(all(x["rule_id"] == "M-S2-TAP-1" for x in rows))
            self.assertTrue(any(x["should_escalate"] for x in rows))


if __name__ == "__main__":
    unittest.main()
