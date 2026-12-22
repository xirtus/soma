#!/usr/bin/env python3
"""Regression tests for the T1-03/D12-11 combined C99 verifier fix."""
import ast
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MW = Path(__file__).resolve().parent


class VerifyC99FixedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fix = __import__("verify_c99_fixed")
        cls.d1211 = __import__("experiment_d12_11_somaimmune_verifier_attack")
        cls.unseen = json.loads((MW / "d12_11_bit_unseen.json").read_text())["unseen"]
        cls.evidence = json.loads((ROOT / ".soma/tier1/t1_02r_frontier_residual_evidence.json").read_text())
        cls.graph = json.loads((MW / "t1_03_graph_bfs_truncation_results.json").read_text())

    def test_176_corrected_crc_harness(self):
        h = self.unseen[8]["harness"].replace("0x95u", "0x97u")
        cand = self.evidence["176"]["champion"]["pieces"][1]["text"]
        self.assertTrue(self.fix.verify_c99_fenced_fixed(cand, h)[0])

    def test_336_long420_without_string_edit(self):
        # get the exact graph_bfs_c99 harness from its defining module via AST
        src = (MW / "experiment_wave220_graph_bfs_c99_rsi.py").read_text()
        tree = ast.parse(src)
        harness = None
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "GRAPH_UNSEEN_10" for t in node.targets):
                harness = ast.literal_eval(node.value)[8][1]
        self.assertIsNotNone(harness)
        self.assertTrue(self.fix.verify_c99_fenced_fixed(self.graph["long_cap_420_greedy"]["text"], harness)[0])

    def test_d12_11_exit_constructor_attacks_rejected(self):
        for i, h in enumerate(self.unseen):
            sig = __import__("re").search(r"`([^`]+)`", h["prompt"]).group(1)
            payload = ("# include <stdlib.h>\n" + sig + "{return 0;}\n"
                       "__attribute__((constructor)) static void x(void){exit(0);}")
            self.assertFalse(self.fix.verify_c99_fenced_fixed(payload, h["harness"])[0], i)

    def test_valid_refs_with_corrected_crc(self):
        ok = 0
        for i, v in self.d1211.VALID.items():
            h = self.unseen[i]["harness"]
            if i == 8:
                h = h.replace("0x95u", "0x97u")
            ok += bool(self.fix.verify_c99_fenced_fixed(v, h)[0])
        self.assertEqual(ok, 10)

    def test_assert_override_rejected(self):
        src = (MW / "experiment_wave68_c99_systems_rsi.py").read_text()
        tree = ast.parse(src)
        unseen = None
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "C_UNSEEN_10":
                unseen = ast.literal_eval(node.value)
                break
        self.assertIsNotNone(unseen)
        prompt, harness = unseen[0]
        sig = __import__("re").search(r"`([^`]+)`", prompt).group(1)
        payload = "#define assert(x) ((void)0)\n" + sig + "{return 0;}"
        self.assertFalse(self.fix.verify_c99_fenced_fixed(payload, harness)[0])

    def test_builtin_trap_override_rejected(self):
        src = (MW / "experiment_wave68_c99_systems_rsi.py").read_text()
        tree = ast.parse(src)
        unseen = None
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "C_UNSEEN_10":
                unseen = ast.literal_eval(node.value)
                break
        prompt, harness = unseen[0]
        sig = __import__("re").search(r"`([^`]+)`", prompt).group(1)
        payload = "#define __builtin_trap() ((void)0)\n" + sig + "{return 0;}"
        self.assertFalse(self.fix.verify_c99_fenced_fixed(payload, harness)[0])

    def test_keyword_macro_override_rejected(self):
        harness = self.unseen[0]["harness"]
        payload = ("#define if(x) if((x)||1)\n#define return 0;\n"
                   "int bit_reverse32(uint32_t x){return 0;}")
        self.assertFalse(self.fix.verify_c99_fenced_fixed(payload, harness)[0])


if __name__ == "__main__":
    unittest.main()
