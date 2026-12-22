#!/usr/bin/env python3
"""MB-159_r008: measure BOX prompt repair with and without the saved r007 AOT cartridge."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import random
import subprocess
import time
from pathlib import Path

from experiment_mb159_dedicated_2384b_sdf_to_rust_aot_qr_transpiler import (
    AOT_SYS, HOST_3B, O1MaskWrapper, PROBES, SDF_UNSEEN, SDFDSL_SPEC,
    apply_sparse, eval_gate, eval_ppl, eval_sdf_program, load_soma_cart,
    quantize_spine_asym_4bit_inplace,
)
import segno
import torch
import zxingcpp
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer


BOX_GUIDANCE = (
    "\nFor BOX(hx, hy, hz), use q = abs(p) - (hx, hy, hz) componentwise. "
    "Let ox, oy, oz be max(qx, 0.0), max(qy, 0.0), max(qz, 0.0). "
    "The signed distance is (ox*ox + oy*oy + oz*oz).sqrt() + "
    "qx.max(qy.max(qz)).min(0.0). For TRANSLATE evaluate at p minus the offset. "
    "For ROUND subtract the rounding radius from the whole signed distance."
)


def native_check(source, name, probes, expected, workdir, rust_file):
    source_path = workdir / f"{rust_file}.rs"
    library_path = workdir / f"{rust_file}.so"
    source_path.write_text(source)
    result = subprocess.run(
        ["rustc", "--crate-name", rust_file, "--crate-type", "cdylib", "-O",
         str(source_path), "-o", str(library_path)],
        capture_output=True, text=True, timeout=45,
    )
    if result.returncode:
        return False, False, result.stderr[:300]
    try:
        fn = getattr(ctypes.CDLL(str(library_path)), name)
        fn.argtypes = [ctypes.c_double] * 3
        fn.restype = ctypes.c_double
        for point, want in zip(probes, expected, strict=True):
            got = fn(*point)
            if not math.isfinite(got) or abs(got - want) >= 1e-4:
                return True, False, f"{point}: native={got}, expected={want}"
    except (AttributeError, OSError) as error:
        return True, False, str(error)
    return True, True, "PASS"


def generate(host, tok, system, content, max_tokens):
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": content}],
        tokenize=False, add_generation_prompt=True,
    )
    ids = tok(prompt, return_tensors="pt").to(host.device)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        out = host.generate(**ids, max_new_tokens=max_tokens, do_sample=False,
                            pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    answer = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    return answer.strip(), round((time.perf_counter() - start) * 1000, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aot-cart", type=Path, required=True)
    parser.add_argument("--sdf-cart", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(
        HOST_3B, dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": 0},
    ).eval().requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    layers = host.model.layers
    full_layers = {0, 4, 8, 12, 16, 20, 24, 28, len(layers) - 1}
    for i in range(len(layers)):
        layers[i] = O1MaskWrapper(layers[i], sink=4, win=128, enabled=i not in full_layers)
    ppl_base = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    sdf_payload = args.sdf_cart.read_bytes()
    qr_png = args.output_dir / "sdf.png"
    segno.make(sdf_payload, version=40, error="l", mode="byte").save(qr_png, scale=4, border=4)
    with Image.open(qr_png) as qr_image:
        decoded = bytes(zxingcpp.read_barcodes(qr_image)[0].bytes)
    assert decoded == sdf_payload
    decoded_path = args.output_dir / "decoded.soma_cart"
    decoded_path.write_bytes(decoded)
    sdf_cart = load_soma_cart(str(decoded_path), device)[0]
    aot_cart = load_soma_cart(str(args.aot_cart), device)[0]

    def capture_weights(keys):
        return {
            (li, pn): getattr(layers[li].layer.self_attn, pn).weight.detach().clone()
            for li, pn in keys
        }

    sdf_base = capture_weights((li, "v_proj") for li in (14, 23))
    aot_base = capture_weights((li, pn) for li in (2, 6, 10, 14, 18, 22, 26, 30, 34)
                               for pn in ("o_proj", "v_proj"))
    apply_sparse(host, sdf_base, sdf_cart, None, alpha_neg=0.0)
    rng = random.Random(159008)
    probes = [*PROBES, *(tuple(rng.uniform(-5, 5) for _ in range(3)) for _ in range(128))]
    cases = []
    for case_id, prompt, gold, name in SDF_UNSEEN[:6]:
        sdf, sdf_ms = generate(host, tok, SDFDSL_SPEC, prompt, 120)
        _, _, expected = eval_sdf_program(gold, name, probes=probes)
        _, _, predicted = eval_sdf_program(sdf, name, probes=probes)
        assert expected is not None
        sdf_exact = predicted is not None and all(
            math.isfinite(got) and abs(got - want) < 1e-3
            for got, want in zip(predicted, expected, strict=True)
        )
        cases.append({"id": case_id, "name": name, "sdf": sdf, "sdf_ms": sdf_ms,
                      "sdf_exact": sdf_exact, "expected": expected})
        print(f"SDF {case_id}: exact={sdf_exact}", flush=True)

    apply_sparse(host, sdf_base, {}, None)
    metrics = {}
    for use_cart in (False, True):
        if use_cart:
            apply_sparse(host, aot_base, aot_cart, None, alpha_neg=0.0)
            ppl_folded = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        for use_guidance in (False, True):
            arm = f"{'cart' if use_cart else 'base'}_{'guided' if use_guidance else 'plain'}"
            rows = []
            for i, case in enumerate(cases):
                system = AOT_SYS
                if use_guidance and "BOX(" in case["sdf"]:
                    system += BOX_GUIDANCE
                rust, elapsed_ms = generate(host, tok, system, case["sdf"], 220)
                compiled, exact, reason = native_check(
                    rust, case["name"], probes, case["expected"], args.output_dir, f"{arm}_{i}",
                )
                rows.append({"id": case["id"], "compiled": compiled, "exact": exact,
                             "e2e_exact": exact and case["sdf_exact"],
                             "reason": reason, "generation_ms": elapsed_ms})
                print(f"{arm} {case['id']}: rustc={compiled} exact={exact} {reason}", flush=True)
            metrics[arm] = {"e2e_exact": sum(row["e2e_exact"] for row in rows), "cases": rows}

    drift_pct = 100 * (ppl_folded - ppl_base) / ppl_base
    sdf_exact = sum(case["sdf_exact"] for case in cases)
    cart_guided = metrics["cart_guided"]["e2e_exact"]
    cart_plain = metrics["cart_plain"]["e2e_exact"]
    base_guided = metrics["base_guided"]["e2e_exact"]
    keep = sdf_exact == 6 and cart_guided >= 5 and drift_pct <= 0.5 and cart_guided > max(cart_plain, base_guided)
    result = {
        "experiment": "MB-159_r008",
        "hardware": torch.cuda.get_device_name(0),
        "probe_count_per_case": len(probes),
        "sdf_exact": sdf_exact,
        "aot_drift_pct": drift_pct,
        "sdf_qr_payload_bytes": len(decoded),
        "aot_cartridge_bytes": args.aot_cart.stat().st_size,
        "sdf_sha256": hashlib.sha256(decoded).hexdigest(),
        "aot_sha256": hashlib.sha256(args.aot_cart.read_bytes()).hexdigest(),
        "gate": "6 SDF exact, >=5 guided native exact, <=0.5% drift, guided cartridge beats both controls",
        "verdict": "KEEP" if keep else "KILL",
        "arms": metrics,
        "inputs": cases,
    }
    (args.output_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{result['verdict']}: {[(arm, r['e2e_exact']) for arm, r in metrics.items()]} drift={drift_pct:+.4f}%",
          flush=True)


if __name__ == "__main__":
    main()
