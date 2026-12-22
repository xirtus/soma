#!/usr/bin/env python3
"""Unit tests for log_trajectory.py."""

import json
import tempfile
import unittest
from pathlib import Path

from log_trajectory import (
    append_episode,
    compute_stats,
    export_cot_proxy,
    format_cot_proxy_messages,
    load_episodes,
    main,
    make_episode,
    validate_episode,
)


class TestTrajectoryLogger(unittest.TestCase):
    def test_roundtrip_export_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "episodes.jsonl"
            notes_dir = tmp_dir / "notes"
            out_proxy = tmp_dir / "sft_proxy.jsonl"
            out_action = tmp_dir / "sft_action.jsonl"

            ep_pass = make_episode(
                provider="openai",
                model="gpt-5.6-luna",
                domain="rust-soma-runtime",
                task="Fix ring-buffer wrap-around and pass cargo test.",
                turns=[
                    {
                        "role": "assistant",
                        "reasoning_summary": "Inspect modulo index math before patching.",
                        "action": "read_file(o1_hybrid_kv.rs)",
                        "observation": "Found `(head + 1) % cap` bug.",
                    },
                    {
                        "role": "assistant",
                        "reasoning_summary": "Patch index and verify with cargo test.",
                        "action": "edit_file(o1_hybrid_kv.rs) && cargo test",
                        "observation": "212 passed; 0 failed",
                    },
                ],
                gate="cargo test -p soma-runtime",
                passed=True,
                repaired=False,
                tags=["rust", "o1-kv"],
            )
            ep_fail = make_episode(
                provider="google",
                model="gemini-4-hydrogen",
                domain="cuda-kernel",
                task="Unfinished kernel experiment.",
                turns=[
                    {
                        "role": "assistant",
                        "reasoning_summary": "Try shared memory tile.",
                        "action": "nvcc test.cu",
                        "observation": "compile error",
                    }
                ],
                gate="nvcc test.cu && ./a.out",
                passed=False,
            )

            note_path = append_episode(ep_pass, jsonl_path=db_path, write_note=True, notes_dir=notes_dir)
            self.assertIsNotNone(note_path)
            self.assertTrue(note_path.exists())
            append_episode(ep_fail, jsonl_path=db_path, write_note=False)

            loaded = load_episodes(db_path)
            self.assertEqual(len(loaded), 2)

            stats = compute_stats(db_path)
            self.assertEqual(stats["total"], 2)
            self.assertEqual(stats["passed"], 1)
            self.assertEqual(stats["failed"], 1)

            exported_n = export_cot_proxy(db_path, out_proxy, mode="proxy")
            self.assertEqual(exported_n, 1)
            row = json.loads(out_proxy.read_text(encoding="utf-8").strip())
            assistant_msgs = [m["content"] for m in row["messages"] if m["role"] == "assistant"]
            self.assertTrue(assistant_msgs[0].startswith("<think></think>\n[Reasoning Summary]: "))

            exported_action_n = export_cot_proxy(db_path, out_action, mode="action-only")
            self.assertEqual(exported_action_n, 1)
            row_a = json.loads(out_action.read_text(encoding="utf-8").strip())
            assistant_msgs_a = [m["content"] for m in row_a["messages"] if m["role"] == "assistant"]
            self.assertEqual(assistant_msgs_a[0], "<think></think>\nread_file(o1_hybrid_kv.rs)")

            # CLI validate & stats
            self.assertEqual(main(["validate", "--db", str(db_path)]), 0)
            self.assertEqual(main(["stats", "--db", str(db_path)]), 0)

    def test_validation_rejects_bad_episode(self) -> None:
        with self.assertRaises(ValueError):
            validate_episode({"schema": "wrong"})

        ep = make_episode(
            provider="openai",
            model="gpt-5.6-luna",
            domain="test",
            task="test task",
            turns=[{"role": "assistant", "action": "echo ok"}],
            gate="true",
            passed=True,
        )
        msgs = format_cot_proxy_messages(ep, mode="proxy")
        self.assertEqual(msgs[1]["content"], "<think></think>\necho ok")

    def test_cli_add_note_follows_db_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "elsewhere" / "episodes.jsonl"
            ep = make_episode(
                provider="deepseek",
                model="deepseek-flash",
                domain="test",
                task="Cross-project CLI note path.",
                turns=[{"role": "assistant", "action": "echo ok", "observation": "ok"}],
                gate="python3 -m unittest",
                passed=True,
            )
            ep_path = tmp_dir / "episode.json"
            ep_path.write_text(json.dumps(ep), encoding="utf-8")
            self.assertEqual(main(["add", str(ep_path), "--db", str(db_path), "--note"]), 0)
            note_path = db_path.parent / "notes" / f"{ep['id']}.md"
            self.assertTrue(note_path.is_file())
            self.assertIn("Cross-project CLI note path.", note_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
