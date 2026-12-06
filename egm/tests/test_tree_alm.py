import numpy as np
import pytest

torch = pytest.importorskip("torch")

from egm.nested import sample_nested  # noqa: E402
from egm.tree import TreeEGM, flatten, tree_loss_and_correct  # noqa: E402
from egm.tree_alm import alm_gradient, free_phase, local_terms  # noqa: E402


def _setup():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    levels, n = flatten([sample_nested(rng, 16, 48, max_depth=2) for _ in range(16)])
    model = TreeEGM(24, 8)
    model.cap()
    return model, levels, n


def test_free_phase_satisfies_every_factor():
    model, levels, n = _setup()
    H, U = free_phase(model, levels)
    C, res, _ = local_terms(model, levels, H, U)
    assert max(r.abs().max().item() for r in res) < 1e-5
    assert abs(C.item() / n - tree_loss_and_correct(model, levels, n)[0].item()) < 1e-4


def test_tree_alm_approaches_backprop():
    model, levels, n = _setup()
    loss, _ = tree_loss_and_correct(model, levels, n)
    loss.backward()
    bp = torch.cat([p.grad.flatten() for p in model.parameters()])
    cos = []
    for steps in (0, 400):
        g = alm_gradient(model, levels, n, steps=steps)
        gv = torch.cat([g[k].flatten() for k, _ in model.named_parameters()])
        cos.append(torch.cosine_similarity(gv, bp, 0).item())
    assert cos[1] > 0.999 and cos[1] > cos[0]
