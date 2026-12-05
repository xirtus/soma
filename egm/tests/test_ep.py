"""Equilibrium Propagation must agree with backprop in the limit it is
supposed to (small beta, fully settled), and free-phase settling must agree
with the sweep."""
import numpy as np
import torch

from egm.baselines import EGMBackprop, loss_fn, to_torch
from egm.model import EGM
from egm.structs import make_batch


def _cos(a, b):
    a, b = a.ravel(), b.ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def _check(route, reprs):
    rng = np.random.default_rng(0)
    batch = make_batch(rng, 16, 16, 32, reprs=reprs)
    egm = EGM(d=16, seed=1, route=route, dtype=np.float64)
    g_ep = egm.ep_gradient(batch, beta=1e-3, steps=400, eta=0.2, mom=0.85)
    bp = EGMBackprop(egm)
    loss_fn(bp, to_torch(batch)).backward()
    for k, p in bp.named_parameters():
        g_bp = p.grad.numpy()
        if np.abs(g_bp).max() == 0:
            assert np.abs(g_ep[k]).max() == 0
            continue
        assert _cos(g_ep[k], g_bp) > 0.999, (k, _cos(g_ep[k], g_bp))
        assert np.allclose(g_ep[k], g_bp, rtol=0.05, atol=1e-3 * np.abs(g_bp).max()), k


def test_ep_matches_backprop_routed():
    _check(True, (0,))


def test_ep_matches_backprop_shared_port():
    _check(False, (0, 1, 2))


def test_free_phase_is_energy_minimum():
    """Gradient-descent settling with beta=0 stays at the sweep solution."""
    rng = np.random.default_rng(0)
    batch = make_batch(rng, 8, 16, 32)
    egm = EGM(d=16, seed=1, dtype=np.float64)
    st0 = egm.free_phase(batch)
    seg = egm._segments(batch, st0["f"])
    g = egm._errors(batch, st0, seg)
    assert np.abs(g["gH"]).max() < 1e-10 and np.abs(g["eh"]).max() < 1e-10
    st = egm._settle(batch, st0, seg, 0.0, 20, 0.3)
    assert np.abs(st["H"] - st0["H"]).max() < 1e-10


def test_unused_factor_types_get_zero_update():
    rng = np.random.default_rng(0)
    egm = EGM(d=16, seed=1)
    before = {k: np.array(v).copy() for k, v in egm.p.items()}
    for _ in range(3):
        egm.train_step(make_batch(rng, 16, 16, 32, reprs=(1,)))
    for k in ("W", "b", "V", "c"):
        a = np.array(egm.p[k])
        assert np.array_equal(a[egm.fid[0]], before[k][egm.fid[0]])
        assert not np.array_equal(a[egm.fid[1]], before[k][egm.fid[1]])


def _bp_grads(egm, batch):
    bp = EGMBackprop(egm)
    loss_fn(bp, to_torch(batch)).backward()
    return {k: p.grad.numpy() for k, p in bp.named_parameters()}


def test_port_order_sweep_is_backprop():
    rng = np.random.default_rng(0)
    for route, reprs in [(True, (0,)), (False, (0, 1, 2))]:
        batch = make_batch(rng, 16, 16, 32, reprs=reprs)
        egm = EGM(d=16, seed=1, route=route, dtype=np.float64)
        g = egm.sweep_gradient(batch)
        for k, gb in _bp_grads(egm, batch).items():
            assert np.allclose(g[k], gb, atol=1e-10), k


def test_alm_approaches_backprop():
    rng = np.random.default_rng(0)
    batch = make_batch(rng, 16, 16, 32)
    egm = EGM(d=16, seed=1, dtype=np.float64)
    g = egm.alm_gradient(batch, steps=4000, rho=3.0, alpha=3.0, eta=0.3 * egm.step_size())
    for k, gb in _bp_grads(egm, batch).items():
        if np.abs(gb).max() > 0:
            assert _cos(g[k], gb) > 0.99, (k, _cos(g[k], gb))
