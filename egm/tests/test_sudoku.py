import numpy as np
import pytest

torch = pytest.importorskip("torch")

from egm.sudoku_ebm import GROUPS, SudokuEBM, augment, is_valid, violations  # noqa: E402


def _grid():
    g = np.array([[(3 * (r % 3) + r // 3 + c) % 9 + 1 for c in range(9)] for r in range(9)], dtype=np.uint8)
    return torch.as_tensor(g.reshape(1, 81))


def test_groups_cover_each_cell_three_times():
    assert torch.bincount(GROUPS.flatten(), minlength=81).eq(3).all()
    assert GROUPS[2, 4].tolist() == [30, 31, 32, 39, 40, 41, 48, 49, 50]


def test_verifier_and_symmetries():
    ans = _grid()
    clue = ans.clone()
    clue[0, ::2] = 0
    assert is_valid(ans, clue).all() and violations(ans, clue).item() == 0
    bad = ans.clone()
    bad[0, 1] = bad[0, 0]
    assert not is_valid(bad, clue).any() and violations(bad, clue).item() > 0
    c2, a2 = augment(clue, ans, np.random.default_rng(0))
    assert is_valid(a2, c2).all() and (c2 != 0).sum() == (clue != 0).sum()


def test_descent_lowers_energy():
    torch.manual_seed(0)
    model = SudokuEBM(8, 16)
    clue = _grid()
    clue[0, 5:] = 0
    z0 = model.norm(torch.randn(1, 81, 8))
    with torch.no_grad():
        model.alpha.fill_(0.05)
    z1 = model.descend(z0, clue, 5).detach()
    assert model.energy(z1, clue).item() < model.energy(z0, clue).item()
