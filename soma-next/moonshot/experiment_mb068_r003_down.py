"""Paired MB-068 ablation. All estimates are projection-only, no packed kernel."""
import json
from pathlib import Path
import sys

import torch
import experiment_wave21_14b_mb024_mb060_unified_and_sub3bit as w21
import experiment_wave22_multimodal_sidecar_crossarch_and_ncm_organs as w22


def estimate(attn, up_gate, down, down_bpp):
    return (4.5 * attn + 2.66 * up_gate + down_bpp * down) / (attn + up_gate + down)


def smoke():
    x = torch.randn((8, 128), generator=torch.Generator().manual_seed(42))
    for wave in (w21, w22):
        torch.testing.assert_close(wave.fwht_block64(wave.fwht_block64(x)), x)
    q, bpp = w22.quantize_hadamard_2bit_with_0p5pct_sidecar(x)
    assert bpp == 2.66 and q.isfinite().all() and w21.quantize_hadamard_3bit_g64(x).isfinite().all()
    assert estimate(1, 2, 1, 3.25) == (4.5 + 5.32 + 3.25) / 4
    print("MB-068_r003 CPU Hadamard roundtrip and quantizers PASS")


@torch.no_grad()
def run():
    device = torch.device("cuda")
    tok = w22.AutoTokenizer.from_pretrained(w22.HOST_3B)
    model = w22.AutoModelForCausalLM.from_pretrained(
        w22.HOST_3B, dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True).eval()

    def ppl():
        return w22.eval_ppl(model, tok, device, w22.eval_gate.HELD_OUT_DOMAINS)

    bf16 = ppl()
    layers = model.model.layers
    mlp = [(name, getattr(block.mlp, name).weight) for block in layers
           for name in ("gate_proj", "up_proj", "down_proj")]
    # Save clean projections before either Q4 or the sidecar. All variants
    # use the same Q4 attention and unchanged embeddings, head, biases, norms.
    originals = [weight.clone() for _, weight in mlp]
    attn = sum(getattr(block.self_attn, name).weight.numel() for block in layers
               for name in ("q_proj", "k_proj", "v_proj", "o_proj"))
    down = sum(w.numel() for name, w in mlp if name == "down_proj")
    up_gate = sum(w.numel() for name, w in mlp if name != "down_proj")
    w22.quantize_spine_asym_4bit_inplace(model, 64)
    q4 = ppl()
    for (_, weight), original in zip(mlp, originals):
        quantized, bpp = w22.quantize_hadamard_2bit_with_0p5pct_sidecar(original)
        assert bpp == 2.66
        weight.copy_(quantized)
    old = ppl()
    for (name, weight), original in zip(mlp, originals):
        if name == "down_proj":
            weight.copy_(w21.quantize_hadamard_3bit_g64(original))
    new = ppl()
    bpp = estimate(attn, up_gate, down, 3.25)
    return dict(experiment="MB-068_r003", model=w22.HOST_3B, gpu=torch.cuda.get_device_name(),
                dtype=str(model.dtype), bf16_ppl=bf16, q4_ppl=q4, r002_ppl=old, r003_ppl=new,
                scope="Projection weights only. Excludes embeddings, head, norms, biases, LUT and CSR headers. Assumes 0.5% sidecar, 32 bits per entry. No packed inference.",
                counts=dict(attention=attn, up_gate=up_gate, down=down),
                assumed_bpp=dict(attention=4.5, up_gate=2.66, down=3.25),
                r002_bpp=estimate(attn, up_gate, down, 2.66), r003_bpp=bpp,
                r003_two_fp16_group_fields_bpp=estimate(attn, up_gate, down, 3.5),
                ppl_pass=new <= 2.35, size_pass=bpp <= 3.05,
                verdict="KEEP" if new <= 2.35 and bpp <= 3.05 else "KILL")


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        smoke()
    else:
        output = json.dumps(run(), indent=2, allow_nan=False)
        Path("/tmp/mb068_r003_results.json").write_text(output + "\n")
        print(output)
