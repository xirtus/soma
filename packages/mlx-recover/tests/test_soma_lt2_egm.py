"""Tests for Soma-LT2-EGM structural atom vocab, Relativity EGM, and looped spine."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from mlx_recover.soma_atom_vocab import (
    ABI_TYPES,
    AST_DELIMITERS,
    HANDBOOK_CONTROL_SLOTS,
    MMIO_REGISTER_PRIMITIVES,
    RUST_C_KEYWORDS,
    SomaAtomVocab,
)
from mlx_recover.soma_spine_config import (
    LT2_PRESETS,
    GatedDeltaNet2Block,
    RelativityEgmBlock,
    SomaLt2EgmConfig,
    SomaLt2EgmModel,
    count_parameters,
)


def test_soma_atom_vocab_lossless_and_single_atoms() -> None:
    vocab = SomaAtomVocab(vocab_size=4096)

    # All required structural atoms must live in 256..4095 as single IDs.
    required_atoms = (
        list(RUST_C_KEYWORDS[:11])
        + list(ABI_TYPES[:11])
        + list(MMIO_REGISTER_PRIMITIVES[:7])
        + list(AST_DELIMITERS[:7])
        + list(HANDBOOK_CONTROL_SLOTS[:3])
    )
    for atom in required_atoms:
        ids = vocab.encode(atom)
        assert len(ids) == 1, f"Expected single atom ID for {atom!r}, got {ids}"
        assert 256 <= ids[0] < 4096
        assert vocab.decode(ids) == atom

    # Verify specific required primitives explicitly.
    for tok in ("u64", "CR3", "->", "<|handbook_lock|>", "<|think|>", "<|/think|>"):
        ids = vocab.encode(tok)
        assert len(ids) == 1
        assert ids[0] == vocab.atom_to_id[tok]

    # Word boundaries prevent splitting longer identifiers like u64_val or CR30.
    assert len(vocab.encode("u64_val")) == len("u64_val")
    assert all(i < 256 for i in vocab.encode("u64_val"))
    assert all(i < 256 for i in vocab.encode("CR30"))

    # Lossless round-trip with UTF-8, hex, registers, whitespace, and control slots.
    sample = (
        "<|handbook_lock|><|think|>\n"
        "pub unsafe fn map_bar0(cr3: u64) -> bool {\n"
        "    let ptr: volatile u32 = MMIO;\n"
        "    if cr3 != 0x1000 && BAR0 <= 0x100000 { return true; }\n"
        "    // UTF-8 check: Δx → 0 ✓\n"
        "    false\n"
        "}\n"
        "<|/think|>\n"
    )
    atom_ids, coords = vocab.encode_with_coords(sample)
    assert len(atom_ids) == len(coords)
    assert vocab.decode(atom_ids) == sample

    # Also ensure compatibility with tiny vocab_size=512.
    tiny_vocab = SomaAtomVocab(vocab_size=512)
    assert tiny_vocab.decode(tiny_vocab.encode(sample)) == sample


def test_soma_atom_vocab_layout_shift_and_swap_invariance() -> None:
    vocab = SomaAtomVocab()
    snippet = (
        "pub fn read_cr3(base: u64) -> u64 {\n"
        "    let val: u64 = CR3;\n"
        "    return val;\n"
        "}"
    )
    ids_base, coords_base = vocab.encode_with_coords(snippet)

    # Prepend 500 blank lines before the snippet.
    padded = ("\n" * 500) + snippet
    ids_pad, coords_pad = vocab.encode_with_coords(padded)
    assert vocab.decode(ids_pad) == padded

    # The 500 blank lines are raw newline bytes (id == 10); snippet follows directly.
    assert ids_pad[500:] == ids_base
    assert coords_pad[500:] == coords_base

    # Swapping two independent top-level functions preserves identical local coords.
    fn_a = (
        "fn alpha(x: u32) -> u32 {\n"
        "    let y: u32 = BAR0;\n"
        "    return y;\n"
        "}"
    )
    fn_b = (
        "unsafe fn beta(p: u64) -> bool {\n"
        "    let m: u64 = MSR;\n"
        "    return m == 0x1000;\n"
        "}"
    )
    ids_a, coords_a = vocab.encode_with_coords(fn_a)
    ids_b, coords_b = vocab.encode_with_coords(fn_b)

    ids_ab, coords_ab = vocab.encode_with_coords(fn_a + "\n\n" + fn_b)
    ids_ba, coords_ba = vocab.encode_with_coords(fn_b + "\n\n" + fn_a)

    # Locate each function's local atom slice in both orderings.
    na = len(ids_a)
    nb = len(ids_b)
    assert ids_ab[:na] == ids_a
    assert coords_ab[:na] == coords_a
    assert ids_ab[-nb:] == ids_b
    assert coords_ab[-nb:] == coords_b

    assert ids_ba[:nb] == ids_b
    assert coords_ba[:nb] == coords_b
    assert ids_ba[-na:] == ids_a
    assert coords_ba[-na:] == coords_a


def test_relativity_egm_strict_energy_descent_and_zero_init_identity() -> None:
    mx.random.seed(7)
    egm = RelativityEgmBlock(d_model=64, egm_steps=4)
    mx.eval(egm.parameters())

    x = mx.random.normal((2, 12, 64))
    coords = mx.broadcast_to(
        mx.stack(
            [
                mx.zeros((12,), dtype=mx.int32),
                mx.arange(12, dtype=mx.int32) * 4,
                mx.zeros((12,), dtype=mx.int32),
                mx.arange(12, dtype=mx.int32),
            ],
            axis=-1,
        )[None, :, :],
        (2, 12, 4),
    )

    x_settled, energies = egm.relax_with_trace(x, rel_coords=coords)
    x_call, final_energy = egm(x, rel_coords=coords)
    mx.eval(x_settled, x_call, final_energy, *energies)

    # Step-0 zero-init bridge gives exact identity.
    assert mx.array_equal(egm.bridge_scale, mx.zeros((1,), dtype=mx.float32)).item()
    assert mx.array_equal(x_settled, x).item()
    assert mx.array_equal(x_call, x).item()
    assert mx.allclose(final_energy, energies[-1], atol=1e-6).item()

    # Energy strictly decreases across all relaxation steps.
    assert len(energies) == 5
    vals = [float(e.item()) for e in energies]
    for prev, nxt in zip(vals, vals[1:]):
        assert nxt < prev, f"Energy did not strictly decrease: {vals}"

    # Gauge invariance under constant translation x + c.
    shift = mx.random.normal((2, 1, 64)) * 5.0
    _, shifted_energy = egm(x + shift, rel_coords=coords)
    mx.eval(shifted_energy)
    assert mx.allclose(shifted_energy, final_energy, atol=1e-4).item()

    # Gradient wrt bridge_scale is non-zero even at step-0 initialization.
    target = mx.random.normal((2, 12, 64))

    def loss_fn(mod: RelativityEgmBlock) -> mx.array:
        out, _ = mod(x, rel_coords=coords)
        return mx.mean((out - target) ** 2)

    grads = mx.grad(loss_fn)(egm)
    mx.eval(grads["bridge_scale"])
    assert float(mx.abs(grads["bridge_scale"]).item()) > 0.0


def test_gated_deltanet2_block_recurrent_state_and_grad() -> None:
    mx.random.seed(11)
    block = GatedDeltaNet2Block(d_model=64, n_heads=4)
    x = mx.random.normal((2, 10, 64))
    y = block(x)
    mx.eval(y)
    assert y.shape == (2, 10, 64)
    assert bool(mx.all(mx.isfinite(y)).item())

    def loss_fn(mod: GatedDeltaNet2Block) -> mx.array:
        return mx.mean(mod(x) ** 2)

    grads = mx.grad(loss_fn)(block)
    flat_grads = tree_flatten(grads)
    assert len(flat_grads) > 0
    for name, g in flat_grads:
        mx.eval(g)
        assert bool(mx.all(mx.isfinite(g)).item()), f"Non-finite grad in {name}"


def test_soma_lt2_egm_presets_looped_depths_ilsd_and_grad() -> None:
    tiny_cfg = LT2_PRESETS["soma-lt2-tiny"]
    assert tiny_cfg.d_model == 64
    assert tiny_cfg.vocab_size == 512
    assert tiny_cfg.prelude_layers == 1
    assert tiny_cfg.core_layers == 4
    assert tiny_cfg.coda_layers == 1
    assert tiny_cfg.egm_steps == 4
    assert tiny_cfg.max_loops == 8
    assert tiny_cfg.n_heads == 4

    spine_cfg = LT2_PRESETS["soma-spine-9B-eff48B"]
    assert spine_cfg.d_model == 3072
    assert spine_cfg.vocab_size == 4096
    assert spine_cfg.prelude_layers == 2
    assert spine_cfg.core_layers == 4
    assert spine_cfg.coda_layers == 2
    assert spine_cfg.egm_steps == 8
    assert spine_cfg.max_loops == 8
    assert spine_cfg.n_heads == 24
    assert spine_cfg.effective_depth(8) == 36

    mx.random.seed(42)
    model = SomaLt2EgmModel("soma-lt2-tiny")
    mx.eval(model.parameters())
    base_params = count_parameters(model)
    assert base_params > 0

    vocab = SomaAtomVocab(vocab_size=512)
    ids, coords = vocab.encode_with_coords(
        "fn tick(r: u64) -> u64 { let v: u64 = CR3; return v; }"
    )
    tokens = mx.array([ids], dtype=mx.int32)
    rel_coords = mx.array([coords], dtype=mx.int32)

    seq_len = tokens.shape[1]
    for k in (2, 4, 8):
        out = model.forward_looped(
            tokens, rel_coords=rel_coords, num_loops=k, return_all_loops=True
        )
        mx.eval(out["logits"], out["h_mid"], out["egm_energy"], *out["loop_logits"])

        assert count_parameters(model) == base_params
        assert out["effective_depth"] == 2 + 4 * k
        assert out["logits"].shape == (1, seq_len, 512)
        assert out["h_mid"].shape == (1, seq_len, 64)
        assert out["egm_energy"].ndim == 0
        assert bool(mx.isfinite(out["egm_energy"]).item())
        assert len(out["loop_logits"]) == k
        for lp in out["loop_logits"]:
            assert lp.shape == (1, seq_len, 512)
            assert bool(mx.all(mx.isfinite(lp)).item())

    out_no_ilsd = model.forward_looped(
        tokens, rel_coords=rel_coords, num_loops=4, return_all_loops=False
    )
    assert "loop_logits" not in out_no_ilsd

    # Verify finite gradients through the looped core.
    targets = mx.roll(tokens, shift=-1, axis=1)

    def loss_fn(m: SomaLt2EgmModel) -> mx.array:
        res = m.forward_looped(tokens, rel_coords=rel_coords, num_loops=4)
        ce = nn.losses.cross_entropy(res["logits"], targets, reduction="mean")
        return ce + 0.01 * res["egm_energy"]

    loss_val, grads = mx.value_and_grad(loss_fn)(model)
    mx.eval(loss_val)
    assert bool(mx.isfinite(loss_val).item())

    flat_grads = dict(tree_flatten(grads))
    for key_prefix in (
        "tok_embeddings",
        "core_l1",
        "core_l2",
        "core_l3",
        "core_l4",
    ):
        matched = [v for k, v in flat_grads.items() if k.startswith(key_prefix)]
        assert matched, f"Missing gradients for {key_prefix}"
        for g in matched:
            mx.eval(g)
            assert bool(mx.all(mx.isfinite(g)).item())


def test_soma_lt2_egm_future_tokens_do_not_leak_into_past_logits() -> None:
    mx.random.seed(17)
    model = SomaLt2EgmModel("soma-lt2-tiny")
    # Activate the EGM bridge so the block contributes to hidden states.
    model.core_l2.bridge_scale = mx.ones((1,), dtype=mx.float32) * 0.5
    mx.eval(model.parameters())

    tokens_a = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=mx.int32)
    tokens_b = mx.array([[1, 2, 3, 4, 5, 99, 98, 97]], dtype=mx.int32)
    out_a = model.forward_looped(tokens_a, num_loops=2, return_all_loops=True)
    out_b = model.forward_looped(tokens_b, num_loops=2, return_all_loops=True)
    mx.eval(
        out_a["logits"],
        out_b["logits"],
        out_a["h_mid"],
        out_b["h_mid"],
        *out_a["loop_logits"],
        *out_b["loop_logits"],
    )
    # Positions <= 4 must be bit-identical when tokens at positions > 4 change.
    assert mx.array_equal(out_a["logits"][:, :5, :], out_b["logits"][:, :5, :]).item()
    assert mx.array_equal(out_a["h_mid"][:, :5, :], out_b["h_mid"][:, :5, :]).item()
    for la, lb in zip(out_a["loop_logits"], out_b["loop_logits"]):
        assert mx.array_equal(la[:, :5, :], lb[:, :5, :]).item()
