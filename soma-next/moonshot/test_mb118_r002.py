"""CPU-only G149 fixture, packet, training and replay checks. No pretrained weights."""
import ast
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import experiment_mb118_r002_wire as m

HERE=Path(__file__).resolve().parent


class PacketTests(unittest.TestCase):
    def test_history(self):
        src=(HERE/"experiment_mb118_64byte_internal_latent_language.py").read_bytes()
        artifact=(HERE/"mb118_64byte_latent_language_results.json").read_bytes()
        self.assertEqual((m.sha(src),m.sha(artifact)),(m.ORIGINAL,m.RAW))
        data=json.loads(artifact)
        self.assertEqual([round(48*data["packet_sweep"][f"{w}B"]["unseen_exact_5axis_acc"])
                          for w in (8,16,32,64,128)],[15,40,48,47,43])
        self.assertEqual(m.sha(m.wire(m.fixture())),"45ad5f8c6ec753ae03fd8807dcd6153d8b7426caa4101f9d527aab1ad57fbece")
        # Compare the pinned template only, with no legacy imports or model side effects.
        node=next(n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=="make_english_spec")
        ns={}
        exec(compile(ast.Module(body=[node],type_ignores=[]),"<pinned-template>","exec"),ns)
        for c in m.DOMAIN:
            self.assertEqual(m.render(c,"original"),ns["make_english_spec"](*m.fields(c)))
        self.assertEqual(round(m.fixture()["seed42"]["surfaces"]["original"]["mean_bytes"],1),245.6)

    def test_labels(self):
        for name in m.SPLITS:
            train,test=m.labels(name)
            self.assertEqual((len(train),len(test)),(144,48))
            self.assertEqual(set(train+test),set(m.DOMAIN))
            for i,n in enumerate(m.SIZES):
                self.assertEqual({c[i] for c in train},set(range(n)))
            unseen = {c[:2] for c in test}-{c[:2] for c in train}
            self.assertEqual(len(unseen),6 if name=="pair" else 0)
            if name=="pair":
                self.assertEqual({c[:2] for c in test},unseen)

    def test_parser_and_negatives(self):
        for fmt in m.FORMATS:
            for i,c in enumerate(m.DOMAIN):
                text=m.render(c,fmt)
                with patch.object(m,"labels",side_effect=AssertionError),patch.object(m,"render",side_effect=AssertionError):
                    payload=m.dictionary([text])
                    self.assertEqual(payload,[bytes([i])])
                    self.assertEqual(m.hard_receiver(payload),[c])
        for text in ("","gain f32 pure checked","gain clamp f32 pure checked rust_wasm",
                     "gain gain f32 pure checked rust_wasm","gain f32 pure prechecked rust_wasm"):
            with self.assertRaises(ValueError):
                m.parse(text)
        for bad in [b"",b"xx",bytearray([0])]+[bytes([i]) for i in range(192,256)]:
            with self.assertRaises(ValueError):
                m.unpack(bad)
        gold=m.labels("pair")[1]
        self.assertEqual(m.metrics(gold,m.compact(gold),
                                  m.hard_receiver)["rotated_correct"],0)

    def test_signed_wire(self):
        import torch
        torch.set_num_threads(1)
        x=torch.tensor([[-127,-1,0,1,64,93,120,127]],dtype=torch.float32)
        raw=m.int8_packets(x,8)
        self.assertEqual(raw,[bytes([129,255,0,1,64,93,120,127])])
        self.assertTrue(torch.equal(m.read_packets(raw,8),x))
        for bad in ([],[b"x"*7],[b"x"*9],[b"\x80"*8],[bytearray(8)]):
            with self.assertRaises(ValueError):
                m.read_packets(bad,8)

    def test_fit_and_replay(self):
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(31)
        h=torch.randn(192,24)
        train,gold=m.labels("pair")
        with patch.object(m,"EPOCHS",3):
            for width in (1,32,64):
                model,mu,sd,loss=m.fit(h[:144],train,42,width)
                self.assertTrue(loss>0)
                x=(h[144:]-mu)/sd
                out,latent=model(x)
                expected=m.predictions(out)
                payload=m.sender(model,width,x)
                weights=m.serialize_receiver(model,width)
                del model
                decode=m.receiver(width,json.loads(m.wire(weights)))
                self.assertEqual(decode(payload),expected)
                self.assertEqual(len(b"".join(payload)),48*width)
                if width!=1:
                    self.assertTrue(torch.equal(m.read_packets(payload,width),latent))
                    invalid=weights.copy()
                    invalid["dec.0.bias"]=""
                    with self.assertRaises(ValueError):
                        m.receiver(width,invalid)
                self.assertEqual(m.metrics(gold,payload,decode,expected)["original_logits_disagreement"],0)

    def test_offline_report(self):
        import torch
        torch.set_num_threads(1)
        report = dict(runner_sha256=m.sha(Path(m.__file__).read_bytes()),complete=True,model=m.MODEL,
                      revision=m.REVISION,fixture=m.fixture(),gate=m.GATE,controls={},runs=[])
        for split in m.SPLITS:
            gold=m.labels(split)[1]
            report["controls"][split]={}
            for fmt in m.FORMATS:
                texts=[m.render(c,fmt) for c in gold]
                score=m.metrics(gold,m.dictionary(texts),m.hard_receiver)
                timing=m.latency(texts[:12],lambda t:m.unpack(m.pack(m.parse(t))),False)
                report["controls"][split][fmt]=dict(score=score,latency=timing)
        for split,seed,width in m.specs():
            torch.manual_seed(seed+width)
            model=m.build(8,width)
            weights=m.serialize_receiver(model,width)
            gold=m.labels(split)[1]
            packets=m.sender(model,width,torch.randn(48,8))
            decoder=m.receiver(width,weights)
            pred=decoder(packets)
            result=m.metrics(gold,packets,decoder,pred)
            result["wire_sha256"]=m.sha(b"".join(packets))
            report["runs"].append(dict(split=split,seed=seed,width=width,decoder=weights,
                scores={k:result for k in m.FORMATS},float_prediction={k:pred for k in m.FORMATS}))
        report.update(decision=m.gate(report["runs"]))
        data=json.loads(m.wire(report))
        self.assertFalse(m.audit(data)["paired_transfer"])
        data["runs"][1]["scores"]["original"]["wire_sha256"]="bad"
        with self.assertRaises(ValueError):
            m.audit(data)


if __name__=="__main__":
    unittest.main()
