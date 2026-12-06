"""Python twin of `mlx_dwq bench`: ms per step for forward, DWQ grad/step, LoRA grad/step.

usage: python bench_step.py <model_dir> [batch] [seq] [iters]
"""
import sys, time, os
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map, tree_flatten
from mlx_lm.utils import load
from mlx_lm.tuner.losses import kl_div_loss
from mlx_lm.tuner.utils import linear_to_lora_layers

path = sys.argv[1]
B, T, iters = (int(a) for a in (sys.argv[2:] + ["4", "256", "10"][len(sys.argv) - 2:])[:3])
mx.set_cache_limit(1 << 30)
DT = getattr(mx, os.environ.get("BENCH_DTYPE", "bfloat16"))
model, _ = load(path)
mx.random.seed(0)
vocab = model.model.embed_tokens.weight.shape[0]
x = mx.random.randint(0, vocab, (B, T))
logits = model(x)
K = min(256, logits.shape[-1])
idx = mx.argpartition(logits, kth=-K, axis=-1)[..., -K:]
tl = mx.take_along_axis(logits, idx, axis=-1).astype(mx.float16)
mask = mx.ones((B, T))
mx.eval(tl, idx, mask)

def timeit(name, f):
    for _ in range(3):
        f()
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    for _ in range(iters):
        f()
    ms = (time.perf_counter() - t0) * 1000 / iters
    print(f"{name:<10} {ms:8.1f} ms/step  {B * T / ms * 1000:8.0f} tok/s  peak {mx.get_peak_memory() / 1e9:.2f} GB")

timeit("forward", lambda: mx.eval(model(x)))

# DWQ, as mlx_lm.quant.dwq.dwq_quantize does it
def unfreeze(_, m):
    if hasattr(m, "bits") and hasattr(m, "group_size") and m.mode == "affine" and m.bits < 8:
        m.unfreeze(keys=["scales", "biases"], recurse=False)
model.train()
model.apply_to_modules(unfreeze)
params = tree_map(lambda a: a.astype(mx.float32), model.trainable_parameters())
def loss_fn(params, x, t, ids):
    model.update(tree_map(lambda a: a.astype(DT), params))
    lg = mx.take_along_axis(model(x), ids, axis=-1)
    return (kl_div_loss(0.5 * lg, 0.5 * t) * mask).sum() / mask.sum()
vg = mx.value_and_grad(loss_fn)
def dwq_grad():
    l, g = vg(params, x, tl, idx)
    mx.eval(l, g)
timeit("dwq_grad", dwq_grad)
opt = optim.Adam(learning_rate=1e-6, bias_correction=True)
state = {"p": params}
def dwq_step():
    l, g = vg(state["p"], x, tl, idx)
    state["p"] = opt.apply_gradients(g, state["p"])
    mx.eval(l, state["p"])
timeit("dwq_step", dwq_step)

# LoRA, as mlx_recover recover_lora does it (fresh model)
model, _ = load(path)
keys = sorted(k for k, m in model.named_modules() if hasattr(m, "bits") and k.startswith("model.layers."))
model.freeze()
linear_to_lora_layers(model, 0, {"rank": 8, "scale": 2.0, "dropout": 0.0, "keys": keys})
model.train()
def lloss(model, x, t, ids):
    lg = mx.take_along_axis(model(x), ids, axis=-1)
    s = 0.5
    return (kl_div_loss(s * lg.astype(mx.float32), s * t.astype(mx.float32)) * mask).sum() / mask.sum()
lvg = nn.value_and_grad(model, lloss)
def lora_grad():
    l, g = lvg(model, x, tl, idx)
    mx.eval(l, g)
timeit("lora_grad", lora_grad)
lopt = optim.Adam(learning_rate=1e-5)
def lora_step():
    l, g = lvg(model, x, tl, idx)
    lopt.update(model, g)
    mx.eval(l, model.parameters(), lopt.state)
timeit("lora_step", lora_step)
print(f"lora targets {len(keys)}, mlx {mx.__version__}")
