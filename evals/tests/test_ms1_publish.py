# SPDX-License-Identifier: Apache-2.0
"""The local SpanArchive/soma-hub outbox is deterministic and self-describing."""
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent


class PublishOutbox(unittest.TestCase):
    def test_span_archive_and_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            rec = {"model": "qwen", "model_revision": "rev", "task_id": "t",
                   "layer": 7, "token_type": "identifier", "domain": "sexos",
                   "run_id": "r", "reality_verifier": "cargo_test",
                   "verdict": "FAIL", "failure": "test_failed"}
            (d / "records.jsonl").write_text(json.dumps(rec) + "\n")
            for name in ("receipt.json", "confusion.json", "features.json"):
                (d / name).write_text("{}\n")
            subprocess.run([
                sys.executable, str(ROOT / "ms1_publish.py"),
                "--atlas-records", str(d / "records.jsonl"),
                "--receipt", str(d / "receipt.json"),
                "--confusion", str(d / "confusion.json"),
                "--feature-summary", str(d / "features.json"),
                "--out-dir", str(d / "out"),
            ], check=True, capture_output=True, text=True)
            spans = d / "out" / "span_archive" / "spans"
            idx = [json.loads(x) for x in (spans / "index.jsonl").read_text().splitlines()]
            self.assertEqual(len(idx), 1)
            self.assertTrue(idx[0]["span_hash"].startswith("blake3:"))
            self.assertTrue((spans / idx[0]["span_file"]).is_file())
            manifest = json.loads((d / "out" / "soma-hub-outbox" / "outbox_manifest.json").read_text())
            self.assertEqual(manifest["records"], 1)
            self.assertEqual(manifest["unique_spans"], 1)


if __name__ == "__main__":
    unittest.main()
