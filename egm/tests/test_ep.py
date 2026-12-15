"""Equilibrium Propagation must agree with backprop in the limit it is
supposed to (small beta, fully settled), and free-phase settling must agree
with the sweep.

Runs on numpy and on MLX (EGM_BACKEND=mlx).  The reference is always PyTorch
backprop in float64.  MLX on Metal has no float64, so there the EGM runs in
float32 and the tolerances are the float32 ones below.  EGM_PARITY_TOL_SCALE
multiplies the exact-parity tolerances; CI sets it to 0 once to prove that a
broken tolerance fails the suite."""
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="EGM parity tests require PyTorch")

from egm.baselines import EGMBackprop, loss_fn, to_torch
from egm.model import EGM, float64_ok
from egm.structs import make_batch

F64 = float64_ok() and os.environ.get("EGM_TEST_DTYPE") != "float32"  # float32 can be forced anywhere
DT = np.float64 if F64 else np.float32
_SCALE = float(os.environ.get("EGM_PARITY_TOL_SCALE", "1"))
EXACT_ATOL = (1e-10 if F64 else 2e-5) * _SCALE  # sweep vs backprop, free phase vs sweep


def _np(g):
    return {k: np.asarray(v, dtype=DT) for k, v in g.items()}


def _cos(a, b):
    a, b = a.ravel(), b.ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def _check(route, reprs):
    rng = np.random.default_rng(0)
    batch = make_batch(rng, 16, 16, 32, reprs=reprs)
    egm = EGM(d=16, seed=1, route=route, dtype=DT)
    g_ep = _np(egm.ep_gradient(batch, beta=1e-3, steps=400, eta=0.2, mom=0.85))
    bp = EGMBackprop(egm).double()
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
    egm = EGM(d=16, seed=1, dtype=DT)
    st0 = egm.free_phase(batch)
    seg = egm._segments(batch, st0["f"])
    g = egm._errors(batch, st0, seg)
    assert np.abs(np.asarray(g["gH"])).max() <= EXACT_ATOL and np.abs(np.asarray(g["eh"])).max() <= EXACT_ATOL
    st = egm._settle(batch, st0, seg, 0.0, 20, 0.3)
    assert np.abs(np.asarray(st["H"]) - np.asarray(st0["H"])).max() <= EXACT_ATOL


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
    bp = EGMBackprop(egm).double()
    loss_fn(bp, to_torch(batch)).backward()
    return {k: p.grad.numpy() for k, p in bp.named_parameters()}


def test_port_order_sweep_is_backprop():
    rng = np.random.default_rng(0)
    for route, reprs in [(True, (0,)), (False, (0, 1, 2))]:
        batch = make_batch(rng, 16, 16, 32, reprs=reprs)
        egm = EGM(d=16, seed=1, route=route, dtype=DT)
        g = _np(egm.sweep_gradient(batch))
        for k, gb in _bp_grads(egm, batch).items():
            err = float(np.abs(g[k] - gb).max())
            assert err <= EXACT_ATOL, (k, err)


def test_alm_approaches_backprop():
    rng = np.random.default_rng(0)
    batch = make_batch(rng, 16, 16, 32)
    egm = EGM(d=16, seed=1, dtype=DT)
    g = _np(egm.alm_gradient(batch, steps=4000, rho=3.0, alpha=3.0, eta=0.3 * egm.step_size()))
    for k, gb in _bp_grads(egm, batch).items():
        if np.abs(gb).max() > 0:
            assert _cos(g[k], gb) > 0.99, (k, _cos(g[k], gb))
