"""The backend the environment asked for is the one that runs.

CI sets EGM_BACKEND=mlx and, on the macOS runner, EGM_REQUIRE_METAL=1, so a
silent fallback to numpy or to the CPU device fails instead of passing."""
import os

import numpy as np

from egm import model
from egm.model import EGM
from egm.structs import make_batch


def test_backend_matches_environment():
    want = os.environ.get("EGM_BACKEND", "numpy")
    egm = EGM(d=8, seed=0)
    mod = type(egm.p["W"]).__module__
    assert mod.startswith("mlx" if want == "mlx" else "numpy"), (want, mod)
    if os.environ.get("EGM_REQUIRE_METAL") == "1":
        import mlx.core as mx

        assert want == "mlx", "EGM_REQUIRE_METAL=1 needs EGM_BACKEND=mlx"
        assert mx.metal.is_available(), "no Metal device on this machine"
        assert mx.default_device() == mx.Device(mx.gpu), mx.default_device()
        assert not model.float64_ok()
    # one training step runs end to end on this backend and moves the weights
    before = np.array(egm.p["W"]).copy()
    egm.train_step(make_batch(np.random.default_rng(0), 8, 16, 32, reprs=(0,)))
    after = np.array(egm.p["W"])
    assert np.isfinite(after).all() and not np.array_equal(before, after)
