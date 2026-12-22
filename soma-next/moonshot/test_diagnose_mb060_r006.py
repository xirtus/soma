import unittest
import diagnose_mb060_r006 as d


class Diagnosis(unittest.TestCase):
    def test_crossing(self):
        q=d.crossing(.165,1.037)
        self.assertAlmostEqual(q*.165+(1-q)*1.037,1.)
        with self.assertRaises(ValueError):
            d.crossing(1.5,1.2)

    def test_alignment(self):
        self.assertEqual(d.aligned([2,16,17],16),64)
        self.assertEqual(d.aligned([2,16,17],1),35)

    def test_archive(self):
        result=d.diagnose()
        self.assertTrue(result["r005_repeat"][d.GAIN]["same_packed_hash"])
        self.assertEqual(result["heldout"]["all"]["tokens"],914)
        self.assertEqual(result["errors"]["all"]["n"],336)
        self.assertEqual(result["performance"][d.FEEDBACK]["hits"],5)
        self.assertEqual(result["performance"][d.FEEDBACK]["uncapped_passes"],4)
        cap=result["budget"]
        self.assertEqual(cap["actual_bytes"],4299036427)
        self.assertEqual(cap["hypothetical_per_packet_padding"][4096]["slack"],-701696)
        self.assertEqual(cap["hypothetical_swap"]["remaining_bytes"],635893)

    def test_tamper(self):
        r,_=d.read(d.ROOT/"019-mb060-r006-40g")
        r["arms"][d.FEEDBACK]["tensor_bytes"]["lm_head.weight"]+=1
        with self.assertRaisesRegex(ValueError,"unequal streams"):
            d.budget(r)
