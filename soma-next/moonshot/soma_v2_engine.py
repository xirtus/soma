#!/usr/bin/env python3
"""soma_v2_engine.py — Unified SOMA v2.1 RSI & Hybrid `.soma_cascade` Engine.

Merges all verified `KEEP` breakthroughs from Waves 110–166 into one canonical module:
  1. `DoRA` Row-Norm Magnitude Lock (`Wave 110`, `MB-270`)
  2. `QERA` Spine Healing + Nullspace-DPO (`Wave 116`, `MB-276`)
  3. `1.58-Bit` Ternary (`tau=0.9`) + Selective FP16 Hybrid `.soma_cascade` (`Waves 124/127/165`)
  4. `Fenced-Block` + Header-Hoisted Deterministic Verifiers (`Waves 150/158/166`)
  5. `2-Turn` Compiler/Traceback Witness-Guided Self-Play Harvest (`Waves 147/158/166`)
  6. `Arm-Grouped Batched Best-of-4` Cascade Primitives (`Waves 113/145/160`)
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_wave127_ternary_batched_15skill_cascade import pack_ternary_bytes  # noqa: E402


def extract_fenced_block(raw: str, lang_tags: Sequence[str] = ()) -> str:
    """Extract inner code from ```...``` if present; otherwise return stripped text."""
    txt = raw.strip()
    if "```" not in txt:
        return txt
    parts = txt.split("```")
    if len(parts) < 2:
        return txt
    lines = parts[1].splitlines()
    if lines and lines[0].strip().lower() in tuple(lang_tags):
        lines = lines[1:]
    return "\n".join(lines).strip()


def verify_c99_fenced(raw: str, harness: str, extra_headers: Sequence[str] = ()) -> Tuple[bool, str]:
    """Deterministic `gcc -std=c99 -O2` verifier with fenced-block extraction and header hoisting.

    T1-03/D12-11 fixes: accept an unterminated opening fence, include
    <limits.h> (candidate/harness #include lines are stripped), reject
    constructor/exit/asm escapes, and require a random nonce printed only
    after the harness's main returns 0.
    """
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        return False, "no_c_compiler"
    code = extract_fenced_block(raw, ("c", "c99", "cpp"))
    if re.search(r"__attribute__|constructor|destructor|\b(?:exit|_Exit|_exit|quick_exit|abort)\s*\(", code):
        return False, "forbidden_exit_or_constructor"
    if re.search(r"__asm__|\basm\s*\(|syscall\s*\(", code):
        return False, "forbidden_asm_or_syscall"
    if re.search(r"#\s*(?:define|undef)\s+assert\b", code):
        return False, "forbidden_assert_override"
    h_body = "\n".join(ln for ln in harness.splitlines() if not ln.strip().startswith("#include"))
    r_body = "\n".join(ln for ln in code.splitlines() if not ln.strip().startswith("#include"))
    for line in (ln.strip() for ln in r_body.splitlines() if ln.strip().startswith("#")):
        if not re.match(r"^#\s*define\s+[A-Z_][A-Z0-9_]*\s+(?:0[xX][0-9a-fA-F]+|[0-9]+)[uUlL]*\s*$", line):
            return False, "forbidden_preprocessor_directive"
    base_hdrs = [
        "#include <assert.h>",
        "#include <ctype.h>",
        "#include <stdbool.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <stdio.h>",
        "#include <stdlib.h>",
        "#include <string.h>",
        "#include <limits.h>",
    ] + [f"#include {h}" for h in extra_headers]
    nonce = "SOMA_ACCEPT_" + secrets.token_hex(12)
    cand_src = "\n".join(base_hdrs) + "\n\n" + r_body + "\n"
    harness_src = ("\n".join(base_hdrs) + "\n#define main __soma_harness_main\n\n" + h_body +
                   "\n#undef main\n"
                   "int main(void){int rc=__soma_harness_main(); if(rc!=0)return rc; "
                   "if(fputs(\"" + nonce + "\\n\",stdout)<0)return 3; "
                   "return fflush(stdout)==0?0:3;}\n")
    try:
        with tempfile.TemporaryDirectory() as td:
            c_p = Path(td) / "cand.c"
            o_p = Path(td) / "cand.o"
            h_p = Path(td) / "harness.c"
            b_p = Path(td) / "t.out"
            c_p.write_text(cand_src)
            h_p.write_text(harness_src)
            c1 = subprocess.run([cc, "-std=c99", "-O2", "-Wno-implicit-function-declaration",
                                 "-Dmain=__soma_candidate_main", "-c", str(c_p), "-o", str(o_p)],
                                capture_output=True, text=True, timeout=8)
            if c1.returncode != 0:
                lines = (c1.stderr or c1.stdout).strip().splitlines()
                return False, lines[0][:140] if lines else "candidate_compile_error"
            c2 = subprocess.run([cc, "-std=c99", "-O2", "-Wno-implicit-function-declaration",
                                 str(h_p), str(o_p), "-o", str(b_p)],
                                capture_output=True, text=True, timeout=8)
            if c2.returncode != 0:
                lines = (c2.stderr or c2.stdout).strip().splitlines()
                return False, lines[0][:140] if lines else "gcc_compile_error"
            runp = subprocess.run([str(b_p)], capture_output=True, text=True, timeout=4)
            if runp.returncode == 0 and nonce in (runp.stdout or ""):
                return True, ""
            return False, "missing_accept_nonce_or_nonzero_exit"
    except Exception as exc:
        return False, str(exc)[:120]


def verify_python_fenced(raw: str, harness: str) -> Tuple[bool, str]:
    """Deterministic Python 3 verifier with fenced-block extraction."""
    code = extract_fenced_block(raw, ("python", "py", "python3"))
    src = code + "\n\n" + harness + "\n"
    try:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "t.py"
            p.write_text(src)
            res = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, timeout=6)
            if res.returncode == 0:
                return True, ""
            lines = (res.stderr or res.stdout).strip().splitlines()
            return False, lines[-1][:140] if lines else "nonzero_exit"
    except Exception as exc:
        return False, str(exc)[:120]


def compute_row_norms(base_weights: Dict[tuple, torch.Tensor]) -> Dict[tuple, torch.Tensor]:
    """Precompute per-row L2 norms `m = ||W_q4||_row` for DoRA magnitude lock."""
    return {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in base_weights.items()}


@torch.no_grad()
def apply_dora_weights(
    model,
    base_weights: Dict[tuple, torch.Tensor],
    row_norms: Dict[tuple, torch.Tensor],
    orth_deltas: Dict[tuple, torch.Tensor],
    alpha: float = 1.0,
) -> None:
    """Apply `W' = m * normalize(W_0 + alpha * dW)` across attention target weights."""
    for k, w0 in base_weights.items():
        w_dora = row_norms[k] * F.normalize(w0.float() + alpha * orth_deltas[k].float(), dim=1, eps=1e-8)
        getattr(model.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_dora.to(w0.dtype))


@torch.no_grad()
def harvest_with_witness(
    model,
    tok,
    device: torch.device,
    sys_prompt: str,
    train_tasks: Sequence[Tuple[str, str]],
    verifier: Callable[[str, str], Tuple[bool, str]],
    max_new_tokens: int = 220,
    fence_lang: str = "python",
) -> Tuple[List[Tuple[str, str, str]], int]:
    """Zero-teacher self-play harvest with 2-turn compiler/traceback witness repair."""
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    for idx, (prompt, tcode) in enumerate(train_tasks):
        p_txt = tok.apply_chat_template(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inp = tok(p_txt, return_tensors="pt").to(device)
        for k_i in range(5):
            oc = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=(k_i > 0),
                temperature=0.55 if k_i > 0 else 1.0,
                top_p=0.92,
                pad_token_id=tok.eos_token_id,
            )
            cand = tok.decode(oc[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
            ok_c, err_c = verifier(cand, tcode)
            if ok_c:
                seen.add(idx)
                triples.append((p_txt, cand, f"```{fence_lang}\n{cand}\n```"))
                break
            if k_i == 0 and err_c:
                fix_p = tok.apply_chat_template(
                    [{"role": "system", "content": sys_prompt}, {"role": "user", "content": f"{prompt}\n\nFix failure:\n{err_c[:220]}"}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                inp_f = tok(fix_p, return_tensors="pt").to(device)
                oc_f = model.generate(**inp_f, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
                cand_f = tok.decode(oc_f[0][inp_f["input_ids"].shape[1]:], skip_special_tokens=True)
                if verifier(cand_f, tcode)[0]:
                    seen.add(idx)
                    triples.append((fix_p, cand_f, cand))
                    break
    return triples, len(seen)


def pack_hybrid_cascade(
    out_path: Path,
    arms: Sequence[str],
    p15_map: Dict[str, str],
    p3_map: Dict[str, str],
    fp16_arms: Sequence[str],
    tau: float = 0.9,
    version: str = "soma-v2.1",
) -> Tuple[int, str, bool]:
    """Pack hybrid 1.58-bit ternary + selective FP16 `.soma_cascade` with SHA-256 verification."""
    fp16_set = set(fp16_arms)
    cpu = torch.device("cpu")
    manifest = {"version": version, "n_skills": len(arms), "arms": list(arms), "fp16_arms": sorted(fp16_set), "files": {}}
    with tarfile.open(out_path, "w:gz") as tf:
        for prefix, m in [("1p5b", p15_map), ("3b", p3_map)]:
            for name, src_p in m.items():
                if name in fp16_set:
                    raw_b = Path(src_p).read_bytes()
                    fn, fmt_k = f"{prefix}_{name}.soma_cart", "fp16"
                else:
                    raw_c = load_soma_cart(src_p, cpu)[0]
                    raw_b, _ = pack_ternary_bytes(raw_c, tau=tau)
                    fn, fmt_k = f"{prefix}_{name}.tcart", "ternary_1p58b"
                manifest["files"][fn] = {"bytes": len(raw_b), "format": fmt_k, "sha256": hashlib.sha256(raw_b).hexdigest()}
                ti = tarfile.TarInfo(fn)
                ti.size = len(raw_b)
                tf.addfile(ti, io.BytesIO(raw_b))
        mb = json.dumps(manifest, indent=2).encode()
        ti_m = tarfile.TarInfo("manifest.json")
        ti_m.size = len(mb)
        tf.addfile(ti_m, io.BytesIO(mb))

    sha_ok = True
    with tarfile.open(out_path, "r:gz") as tf:
        m_loaded = json.loads(tf.extractfile("manifest.json").read().decode())
        for fn, meta in m_loaded["files"].items():
            if hashlib.sha256(tf.extractfile(fn).read()).hexdigest() != meta["sha256"]:
                sha_ok = False
                break
    return out_path.stat().st_size, hashlib.sha256(out_path.read_bytes()).hexdigest(), sha_ok


def register_keep_skill(
    registry_path: Path,
    skill_id: str,
    spec: Dict[str, object],
    keep: bool,
) -> None:
    """Atomically register a verified KEEP skill into `skills_registry.json`."""
    if not keep:
        return
    reg = json.loads(registry_path.read_text()) if registry_path.exists() else {}
    reg[skill_id] = spec
    tmp = Path(str(registry_path) + ".tmp")
    tmp.write_text(json.dumps(reg, indent=2))
    tmp.replace(registry_path)


@torch.no_grad()
def eval_ppl_batched(model, tok, device: torch.device, domains: Dict[str, str]) -> float:
    """Single-pass padded batch PPL over `eval_gate.HELD_OUT_DOMAINS` (5-8x faster than serial)."""
    texts = list(domains.values())
    old_side = tok.padding_side
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
    tok.padding_side = old_side
    logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits[:, :-1, :].float()
    labels = enc["input_ids"][:, 1:].clone()
    labels[enc["attention_mask"][:, 1:] == 0] = -100
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
    return float(torch.exp(loss).item())


@torch.no_grad()
def harvest_with_witness_batched(
    model,
    tok,
    device: torch.device,
    sys_prompt: str,
    train_tasks: Sequence[Tuple[str, str]],
    verifier: Callable[[str, str], Tuple[bool, str]],
    max_new_tokens: int = 220,
    fence_lang: str = "c",
) -> Tuple[List[Tuple[str, str, str]], int]:
    """Batched zero-teacher harvest: 1 greedy batch + 1 witness-repair batch + 1 sampled Bo4 batch."""
    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p, _tc in train_tasks
    ]
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    fail_meta: Dict[int, Tuple[str, str]] = {}

    # Pass 1: Greedy batch across all 8 tasks
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    in_len = enc["input_ids"].shape[1]
    out_g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    cands_g = [tok.decode(row[in_len:], skip_special_tokens=True) for row in out_g]
    with ThreadPoolExecutor(max_workers=8) as ex:
        res_g = list(ex.map(lambda iv: verifier(iv[0], iv[1]), [(cands_g[i], train_tasks[i][1]) for i in range(len(train_tasks))]))
    for idx, (ok, err) in enumerate(res_g):
        if ok:
            seen.add(idx)
            triples.append((prompts[idx], cands_g[idx], f"```{fence_lang}\n{cands_g[idx]}\n```"))
        else:
            fail_meta[idx] = (cands_g[idx], err)

    # Pass 2: Batched 2-turn witness repair for failures
    rem = sorted(fail_meta.keys())
    if rem:
        fix_ps = [
            tok.apply_chat_template(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": f"{train_tasks[i][0]}\n\nFix failure:\n{fail_meta[i][1][:220]}"}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for i in rem
        ]
        enc_f = tok(fix_ps, return_tensors="pt", padding=True).to(device)
        in_f = enc_f["input_ids"].shape[1]
        out_f = model.generate(**enc_f, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
        cands_f = [tok.decode(row[in_f:], skip_special_tokens=True) for row in out_f]
        with ThreadPoolExecutor(max_workers=8) as ex:
            res_f = list(ex.map(lambda iv: verifier(iv[0], iv[1]), [(cands_f[j], train_tasks[rem[j]][1]) for j in range(len(rem))]))
        still = []
        for j, (ok, _e) in enumerate(res_f):
            idx = rem[j]
            if ok:
                seen.add(idx)
                triples.append((fix_ps[j], cands_f[j], fail_meta[idx][0]))
            else:
                still.append(idx)

        # Pass 3: Batched num_return_sequences=4 sampled search for any remaining
        if still:
            enc_s = tok([prompts[i] for i in still], return_tensors="pt", padding=True).to(device)
            in_s = enc_s["input_ids"].shape[1]
            out_s = model.generate(
                **enc_s,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.58,
                top_p=0.92,
                num_return_sequences=4,
                pad_token_id=tok.eos_token_id,
            )
            cands_s = [tok.decode(row[in_s:], skip_special_tokens=True) for row in out_s]
            tasks_s = [(cands_s[j * 4 + k], train_tasks[still[j]][1]) for j in range(len(still)) for k in range(4)]
            with ThreadPoolExecutor(max_workers=8) as ex:
                res_s = list(ex.map(lambda iv: verifier(iv[0], iv[1]), tasks_s))
            for j, idx in enumerate(still):
                for k in range(4):
                    if res_s[j * 4 + k][0]:
                        seen.add(idx)
                        triples.append((prompts[idx], cands_s[j * 4 + k], fail_meta[idx][0]))
                        break

    tok.padding_side = old_side
    return triples, len(seen)


@torch.no_grad()
def eval_tasks_batched(
    model,
    tok,
    device: torch.device,
    sys_prompt: str,
    tasks: Sequence[Tuple[str, str]],
    verifier: Callable[[str, str], Tuple[bool, str]],
    max_new_tokens: int = 220,
) -> Tuple[int, int]:
    """Return `(greedy_ok, bo4_ok)` using batched generation + parallel verification."""
    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p, _tc in tasks
    ]
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    in_len = enc["input_ids"].shape[1]
    out_g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    cands_g = [tok.decode(row[in_len:], skip_special_tokens=True) for row in out_g]
    with ThreadPoolExecutor(max_workers=8) as ex:
        res_g = list(ex.map(lambda iv: verifier(iv[0], iv[1]), [(cands_g[i], tasks[i][1]) for i in range(len(tasks))]))

    greedy_ok = sum(1 for ok, _e in res_g if ok)
    rem = [i for i, (ok, _e) in enumerate(res_g) if not ok]
    bo4_ok = greedy_ok
    if rem:
        enc_s = tok([prompts[i] for i in rem], return_tensors="pt", padding=True).to(device)
        in_s = enc_s["input_ids"].shape[1]
        out_s = model.generate(
            **enc_s,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.55,
            top_p=0.92,
            num_return_sequences=3,
            pad_token_id=tok.eos_token_id,
        )
        cands_s = [tok.decode(row[in_s:], skip_special_tokens=True) for row in out_s]
        tasks_s = [(cands_s[j * 3 + k], tasks[rem[j]][1]) for j in range(len(rem)) for k in range(3)]
        with ThreadPoolExecutor(max_workers=8) as ex:
            res_s = list(ex.map(lambda iv: verifier(iv[0], iv[1]), tasks_s))
        for j in range(len(rem)):
            if any(res_s[j * 3 + k][0] for k in range(3)):
                bo4_ok += 1

    tok.padding_side = old_side
    return greedy_ok, bo4_ok


def load_or_build_3b_cache(
    host_name: str,
    tok,
    device: torch.device,
    dtype: torch.dtype,
    ref_cart_path: str,
    domains: Dict[str, str],
    cache_dir: str = "/content/soma_cache",
):
    """Load or build cached Q4_1 3B spine state, target_layers, wide_basis, row_norms, and base_ppl."""
    from transformers import AutoModelForCausalLM
    from experiment_mb043_mb039_r002_dpo_drift_repair import collect_wide_core_basis
    from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace

    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    spine_p = cdir / "q4_3b_g64_state.pt"
    meta_p = cdir / "wide_basis_3b_k160.pt"

    host = AutoModelForCausalLM.from_pretrained(host_name, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    if spine_p.exists() and meta_p.exists():
        host.load_state_dict(torch.load(spine_p, map_location=device))
        n3 = len(host.model.layers)
        full3 = {0, 4, 8, 12, 16, 20, 24, 28, n3 - 1}
        for i in range(n3):
            host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full3))
        meta = torch.load(meta_p, map_location=device)
        target_layers = meta["target_layers"]
        wide_basis = meta["wide_basis"]
        base_ppl = float(meta["base_ppl"])
        cart_keys = meta["cart_keys"]
        base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in cart_keys}
        row_norms = compute_row_norms(base_weights)
        print(f"  [Cache HIT] Loaded Q4_1 3B + wide_basis + base_ppl={base_ppl:.4f} from `{cdir}`", flush=True)
        return host, base_ppl, target_layers, base_weights, row_norms, wide_basis

    quantize_spine_asym_4bit_inplace(host, 64)
    torch.save(host.state_dict(), spine_p)
    n3 = len(host.model.layers)
    full3 = {0, 4, 8, 12, 16, 20, 24, 28, n3 - 1}
    for i in range(n3):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full3))
    base_ppl = eval_ppl_batched(host, tok, device, domains)
    ref_cart = load_soma_cart(ref_cart_path, device)[0]
    cart_keys = sorted(ref_cart.keys())
    target_layers = sorted({k[0] for k in cart_keys})
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in cart_keys}
    row_norms = compute_row_norms(base_weights)
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)
    torch.save({"target_layers": target_layers, "wide_basis": wide_basis, "base_ppl": base_ppl, "cart_keys": cart_keys}, meta_p)
    print(f"  [Cache BUILT] Saved Q4_1 3B + wide_basis + base_ppl={base_ppl:.4f} to `{cdir}`", flush=True)
    return host, base_ppl, target_layers, base_weights, row_norms, wide_basis


def detect_gpu_tier() -> Dict[str, object]:
    """Inspect active CUDA device VRAM and recommend the largest SOMA Q4_1 tier + teacher."""
    if not torch.cuda.is_available():
        return {"name": "cpu", "vram_gb": 0.0, "tier": "cpu", "max_q4_model": HOST_3B if "HOST_3B" in globals() else "Qwen/Qwen2.5-Coder-3B-Instruct"}
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    if vram_gb >= 70.0:
        tier, max_model = "A100-80GB/H100", "Qwen/Qwen2.5-Coder-32B-Instruct"
    elif vram_gb >= 36.0:
        tier, max_model = "A100-40GB", "Qwen/Qwen2.5-Coder-32B-Instruct"
    elif vram_gb >= 14.0:
        tier, max_model = "T4-16GB", "Qwen/Qwen2.5-Coder-14B-Instruct"
    else:
        tier, max_model = "EDGE", "Qwen/Qwen2.5-Coder-3B-Instruct"
    return {"name": props.name, "vram_gb": round(vram_gb, 2), "tier": tier, "max_q4_model": max_model}


def load_or_build_scaled_cache(
    host_name: str,
    tok,
    device: torch.device,
    dtype: torch.dtype,
    domains: Dict[str, str],
    cache_dir: str = "/content/soma_cache",
    k_null: int = 160,
):
    """Scale-universal Q4_1 spine loader for 3B/7B/14B/32B/70B with fractional-depth O1Mask & V_core^perp."""
    from transformers import AutoModelForCausalLM
    from experiment_mb043_mb039_r002_dpo_drift_repair import collect_wide_core_basis
    from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace

    slug = host_name.replace("/", "_").replace(".", "_")
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    spine_p = cdir / f"q4_{slug}_g64_state.pt"
    meta_p = cdir / f"wide_basis_{slug}_k{k_null}.pt"

    if spine_p.exists() and meta_p.exists():
        host = AutoModelForCausalLM.from_pretrained(host_name, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
        host.eval()
        for p in host.parameters():
            p.requires_grad_(False)
        n_layers = len(host.model.layers)
        full_layers = set(range(0, n_layers, max(1, n_layers // 8))) | {n_layers - 1}
        host.load_state_dict(torch.load(spine_p, map_location=device))
        for i in range(n_layers):
            host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_layers))
        meta = torch.load(meta_p, map_location=device)
        target_layers = meta["target_layers"]
        wide_basis = meta["wide_basis"]
        base_ppl = float(meta["base_ppl"])
        cart_keys = meta["cart_keys"]
        base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in cart_keys}
        row_norms = compute_row_norms(base_weights)
        print(f"  [Scaled Cache HIT] {host_name} ({n_layers}L) | base_ppl={base_ppl:.4f}", flush=True)
        return host, base_ppl, target_layers, base_weights, row_norms, wide_basis

    # Quantize on CPU first to avoid GPU OOM on large spines (7B/14B/32B)
    host = AutoModelForCausalLM.from_pretrained(host_name, dtype=dtype, low_cpu_mem_usage=True)
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    n_layers = len(host.model.layers)
    full_layers = set(range(0, n_layers, max(1, n_layers // 8))) | {n_layers - 1}
    quantize_spine_asym_4bit_inplace(host, 64)
    torch.save(host.state_dict(), spine_p)
    host = host.to(device)
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_layers))
    base_ppl = eval_ppl_batched(host, tok, device, domains)
    target_layers = list(range(int(0.35 * n_layers), int(0.85 * n_layers), 2))
    cart_keys = [(li, p) for li in target_layers for p in ("q_proj", "v_proj", "o_proj")]
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in cart_keys}
    row_norms = compute_row_norms(base_weights)
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=k_null)
    torch.save({"target_layers": target_layers, "wide_basis": wide_basis, "base_ppl": base_ppl, "cart_keys": cart_keys}, meta_p)
    print(f"  [Scaled Cache BUILT] {host_name} ({n_layers}L, {len(target_layers)} target layers) | base_ppl={base_ppl:.4f}", flush=True)
    return host, base_ppl, target_layers, base_weights, row_norms, wide_basis
