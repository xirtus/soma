#!/usr/bin/env python3
"""experiment_wave165_soma_v2_bundle.py — Wave 165 (`MB-325`):

**SOMA v2.0 Unified 21-Skill (`43` Cartridges!) Hybrid `1.58-Bit` Ternary `.soma_cascade` Exporter & SHA-256 Verifier**:
  - Packs all 43 verified cartridges (`21 x 1.5B + 21 x 3B + cot`) into `/tmp/soma_v2_21skill.soma_cascade`:
    - `15` skills in `1.58-bit` ternary (`tau=0.9`, `.tcart`)
    - `6` skills (`repo_edit`, `bit_c99`, `ringbuf_c99`, `vec_c99`, `str_c99`, `sort_c99`) in FP16 (`.soma_cart`)
  - Verifies every cartridge's SHA-256 round-trip from the `.soma_cascade` tar.gz archive.
  - Keep Gate: `n_cartridges == 43` AND `sha256_verified == True` AND `bundle_bytes <= 2_400_000`.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import tarfile
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_wave127_ternary_batched_15skill_cascade import pack_ternary_bytes  # noqa: E402
from experiment_wave163_21skill_cascade import ARMS  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cpu")
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print("WAVE 165 `MB-325` SOMA v2.0 21-SKILL (43 CARTS) HYBRID .soma_cascade PACK & VERIFY")
    print("=" * 94, flush=True)

    p15_map = {
        "bug": "/tmp/rsi-3b-to-1p5b-r4.soma_cart",
        "rs_alg": "/tmp/rsi-rsalg-1p5b-gen1-r4.soma_cart",
        "py_alg": "/tmp/rsi-pyalg-1p5b-gen1-r4.soma_cart",
        "sql": "/tmp/rsi-sql-3b-to-1p5b-r4.soma_cart",
        "json": "/tmp/rsi-json-math-3b-to-1p5b-r4.soma_cart",
        "math": "/tmp/rsi-json-math-3b-to-1p5b-r4.soma_cart",
        "regex": "/tmp/rsi-regex-1p5b-gen1-r4.soma_cart" if Path("/tmp/rsi-regex-1p5b-gen1-r4.soma_cart").exists() else "/tmp/rsi-regex-3b-to-1p5b-r4.soma_cart",
        "bash": "/tmp/rsi-bash-3b-to-1p5b-r4.soma_cart",
        "c99": "/tmp/rsi-c99-3b-to-1p5b-r4.soma_cart",
        "awk": "/tmp/rsi-awk-1p5b-gen1-r4.soma_cart",
        "proto": "/tmp/rsi-proto-1p5b-gen1-r4.soma_cart",
        "graph_dp": "/tmp/rsi-graphdp-1p5b-gen1-r4.soma_cart",
        "num_c": "/tmp/rsi-numc-1p5b-gen1-r4.soma_cart",
        "sed": "/tmp/rsi-sed-1p5b-gen1-r4.soma_cart",
        "dsc": "/tmp/rsi-dsc-qera-1p5b-r4.soma_cart" if Path("/tmp/rsi-dsc-qera-1p5b-r4.soma_cart").exists() else "/tmp/rsi-dsc-1p5b-gen1-r4.soma_cart",
        "repo_edit": "/tmp/rsi-repoedit-1p5b-gen1-r4.soma_cart",
        "bit_c99": "/tmp/rsi-bitc99-1p5b-gen1-r4.soma_cart",
        "ringbuf_c99": "/tmp/rsi-ringbuf-1p5b-gen1-r4.soma_cart",
        "vec_c99": "/tmp/rsi-vecc99-1p5b-gen1-r4.soma_cart",
        "str_c99": "/tmp/rsi-strc99-1p5b-gen1-r4.soma_cart",
        "sort_c99": "/tmp/rsi-sortc99-1p5b-gen1-r4.soma_cart",
    }
    p3_bug = Path("/tmp/rsi-rust-gen3-r4.soma_cart") if Path("/tmp/rsi-rust-gen3-r4.soma_cart").exists() else Path("/tmp/rsi-monotone-gen1-r4.soma_cart")
    p3_map = {
        "bug": str(p3_bug),
        "cot": str(here / "cot-proxy-frontier-r4.soma_cart"),
        "rs_alg": "/tmp/rsi-polymath-gen1-r4.soma_cart",
        "py_alg": "/tmp/rsi-cross-lang-py-rs-r4.soma_cart",
        "sql": "/tmp/rsi-sql-gen1-r4.soma_cart",
        "json": "/tmp/rsi-json-gen1-r4.soma_cart",
        "math": "/tmp/rsi-math-gen1-r4.soma_cart",
        "regex": "/tmp/rsi-regex-gen1-r4.soma_cart",
        "bash": "/tmp/rsi-bash-gen1-r4.soma_cart",
        "c99": "/tmp/rsi-c99-gen1-r4.soma_cart",
        "awk": "/tmp/rsi-awk-gen1-r4.soma_cart",
        "proto": "/tmp/rsi-proto-gen1-r4.soma_cart",
        "graph_dp": "/tmp/rsi-graphdp-gen1-r4.soma_cart",
        "num_c": "/tmp/rsi-numc-gen1-r4.soma_cart",
        "sed": "/tmp/rsi-sed-gen1-r4.soma_cart",
        "dsc": "/tmp/rsi-dsc-gen1-r4.soma_cart",
        "repo_edit": "/tmp/rsi-repoedit-gen1-r4.soma_cart",
        "bit_c99": "/tmp/rsi-bitc99-gen2-r4.soma_cart",
        "ringbuf_c99": "/tmp/rsi-ringbuf-gen1-r4.soma_cart",
        "vec_c99": "/tmp/rsi-vecc99-gen1-r4.soma_cart",
        "str_c99": "/tmp/rsi-strc99-gen1-r4.soma_cart",
        "sort_c99": "/tmp/rsi-sortc99-gen1-r4.soma_cart",
    }

    fp16_arms = {"repo_edit", "bit_c99", "ringbuf_c99", "vec_c99", "str_c99", "sort_c99"}
    casc_path = Path("/tmp/soma_v2_21skill.soma_cascade")
    manifest = {"version": "soma-v2.0", "n_skills": len(ARMS), "arms": ARMS, "fp16_arms": sorted(fp16_arms), "files": {}}

    with tarfile.open(casc_path, "w:gz") as tf:
        for prefix, m in [("1p5b", p15_map), ("3b", p3_map)]:
            for name, src_p in m.items():
                p = Path(src_p)
                if name in fp16_arms:
                    raw_b = p.read_bytes()
                    fn = f"{prefix}_{name}.soma_cart"
                    fmt_k = "fp16"
                else:
                    raw_c = load_soma_cart(src_p, device)[0]
                    raw_b, _ = pack_ternary_bytes(raw_c, tau=0.9)
                    fn = f"{prefix}_{name}.tcart"
                    fmt_k = "ternary_1p58b"
                manifest["files"][fn] = {"bytes": len(raw_b), "format": fmt_k, "sha256": hashlib.sha256(raw_b).hexdigest()}
                ti = tarfile.TarInfo(fn)
                ti.size = len(raw_b)
                tf.addfile(ti, io.BytesIO(raw_b))
        mb = json.dumps(manifest, indent=2).encode()
        ti_m = tarfile.TarInfo("manifest.json")
        ti_m.size = len(mb)
        tf.addfile(ti_m, io.BytesIO(mb))

    # Round-trip SHA-256 verification
    sha_ok = True
    with tarfile.open(casc_path, "r:gz") as tf:
        m_loaded = json.loads(tf.extractfile("manifest.json").read().decode())
        for fn, meta in m_loaded["files"].items():
            got = hashlib.sha256(tf.extractfile(fn).read()).hexdigest()
            if got != meta["sha256"]:
                sha_ok = False
                break

    b_bytes = casc_path.stat().st_size
    n_carts = len(manifest["files"])
    keep = (n_carts == 43) and sha_ok and (b_bytes <= 2_400_000)
    out = {
        "wave": "wave165_soma_v2_bundle",
        "version": "soma-v2.0",
        "n_skills": len(ARMS),
        "n_cartridges": n_carts,
        "bundle_bytes": b_bytes,
        "bundle_mb": round(b_bytes / (1024 * 1024), 3),
        "sha256_verified": sha_ok,
        "bundle_sha256": hashlib.sha256(casc_path.read_bytes()).hexdigest(),
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave165_soma_v2_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 165 VERDICT: {out['verdict']} | {n_carts} carts | {out['bundle_mb']} MB ({b_bytes} B) | SHA256={sha_ok} | {out['elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
