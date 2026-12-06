"""`.egm.safetensors`: the file that runs an EGM is the file that trains it."""
import json

import numpy as np
import pytest

from egm.format import SCHEMA, load_struct_egm, read_safetensors, save_struct_egm, write_safetensors
from egm.model import EGM
from egm.structs import make_batch


def _exact(egm, seed=3, n=200):
    b = make_batch(np.random.default_rng(seed), n, 16, 32)
    pad, tail, al = egm.predict(b)
    m = b["mask"] > 0
    return float(((((pad == b["pads"]) | ~m).all(1)) & (tail == b["tail"]) & (al == b["align"])).mean())


def _train(egm, steps, seed):
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        egm.train_step(make_batch(rng, 32, 16, 32), rule="sweep", wcap=2.5)


def test_round_trip_is_bit_exact(tmp_path):
    egm = EGM(d=16, seed=1)
    _train(egm, 5, 0)
    p = tmp_path / "s.egm.safetensors"
    graph = save_struct_egm(egm, p, train={"rule": "sweep", "steps": 5}, receipt={"x": 0.5})
    back, g2 = load_struct_egm(p)
    assert g2 == graph and g2["schema"] == SCHEMA
    for k in ("W", "b", "V", "c", "Vt", "ct", "Va", "ca"):
        assert np.array_equal(np.array(egm.p[k]), np.array(back.p[k])), k
    b = make_batch(np.random.default_rng(2), 8, 16, 64)
    for x, y in zip(egm.predict(b), back.predict(b)):
        assert np.array_equal(x, y)


def test_training_continues_from_the_file(tmp_path):
    """Train, save, load, train more, save again: no export step in between."""
    p = tmp_path / "s.egm.safetensors"
    egm = EGM(d=32, seed=0)
    _train(egm, 60, 0)
    save_struct_egm(egm, p)
    first = _exact(egm)
    loaded, _ = load_struct_egm(p)
    assert _exact(loaded) == first
    _train(loaded, 240, 1)
    save_struct_egm(loaded, p, train={"rule": "sweep", "steps": 300})
    again, g = load_struct_egm(p)
    assert g["train"]["steps"] == 300
    assert _exact(again) == _exact(loaded) > first


def test_graph_and_tensors_must_agree(tmp_path):
    p = tmp_path / "s.egm.safetensors"
    save_struct_egm(EGM(d=8, seed=0), p)
    tensors, meta = read_safetensors(p)
    graph = json.loads(meta["egm"])
    graph["factors"][0]["count"] += 1
    write_safetensors(p, tensors, {"egm": json.dumps(graph)})
    with pytest.raises(ValueError):
        load_struct_egm(p)
    write_safetensors(p, tensors, {})
    with pytest.raises(ValueError):
        load_struct_egm(p)


def test_standard_tools_open_and_train_it(tmp_path):
    """The reference safetensors library and torch see ordinary tensors: a gradient
    step taken with torch, saved with the library, loads back as an EGM."""
    st = pytest.importorskip("safetensors")
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file

    p = tmp_path / "s.egm.safetensors"
    egm = EGM(d=8, seed=0)
    save_struct_egm(egm, p)
    with st.safe_open(str(p), framework="pt") as f:
        meta = f.metadata()
    assert meta["format"] == SCHEMA
    w = {k: v.requires_grad_() for k, v in load_file(str(p)).items()}
    assert w["W"].shape == (24, 8, 8) and w["W"].dtype == torch.float32
    loss = sum((v ** 2).sum() for v in w.values())
    loss.backward()
    with torch.no_grad():
        stepped = {k: (v - 0.1 * v.grad).contiguous() for k, v in w.items()}
    save_file(stepped, str(p), metadata=meta)
    back, _ = load_struct_egm(p)
    assert np.allclose(np.array(back.p["W"]), 0.8 * np.array(egm.p["W"]), atol=1e-6)


def test_a_new_rule_is_learned_in_the_file_without_touching_old_ones(tmp_path):
    """learn_in_place: repr(packed) gets its own factor types; repr(C)'s stay bit-identical."""
    import learn_in_place

    p = tmp_path / "s.egm.safetensors"
    egm = EGM(d=32, seed=0)
    _train(egm, 300, 0)
    save_struct_egm(egm, p, receipt={"forward_exact_16_32": _exact(egm)})
    r = learn_in_place.learn(p, "packed", steps=60)
    assert r["other_rules_bit_identical"]
    assert r["before"]["packed"]["16-32B"] < 0.2 and r["after"]["packed"]["16-32B"] > 0.9
    assert r["after"]["C"] == r["before"]["C"]
    _, g = load_struct_egm(p)
    assert g["train"]["history"][-1]["data"].startswith("repr(packed)")
    assert "forward_exact_64_128/packed" in g["receipt"] and "forward_exact_16_32" in g["receipt"]


def test_graph_is_a_valid_contract_document(tmp_path):
    """The graph in the file validates as soma.egm/0.3 (a draft) with the contract package, when it is installed."""
    sc = pytest.importorskip("soma_contract")
    p = tmp_path / "s.egm.safetensors"
    graph = save_struct_egm(EGM(d=8, seed=0), p, train={"history": []}, receipt={"forward_exact_16_32": 0.5})
    assert sc.validate(graph, allow_draft=True) == "egm"
    with pytest.raises(sc.ContractError):
        sc.validate(graph)  # drafts are opt-in


def test_files_written_before_the_schema_still_load(tmp_path):
    p = tmp_path / "s.egm.safetensors"
    save_struct_egm(EGM(d=8, seed=0), p)
    tensors, meta = read_safetensors(p)
    graph = json.loads(meta["egm"])
    graph["schema"] = "soma.egm/0.3-draft"
    write_safetensors(p, tensors, {"egm": json.dumps(graph)})
    load_struct_egm(p)
