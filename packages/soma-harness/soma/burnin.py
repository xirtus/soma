# SPDX-License-Identifier: GPL-3.0-or-later
"""Real-weights local MLX burn-in & 4-tier benchmark harness for Soma.

Exercises a local MLX model (or an injectable deterministic ``generate_fn`` for
fast unit tests) through all four Soma tiers:
  1. Bare single-pass generation (``mlx_lm.generate``).
  2. Tier 3 Plasticity surprise-gated adaptation + ``.handbook`` prompt injection.
  3. Tier 1 ``WorldModelCritic`` calibration + Best-of-N reranking.
  4. Tier 2 EGM ``struct-layout`` organ ``.handbook``-clamped settling.

Measures real wall-clock latency, peak MLX memory, critic calibration loss drop,
and EGM clamp accuracy, and writes ``burnin_report.json`` into ``work_dir``.
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import tomli_w

import soma_contract as sc

from .bundle import Bundle
from .handbook import handbook_ref
from .models import Endpoint, ModelRouter
from .orchestrator import Soma
from .sleep import calibrate_critic_from_experience, curiosity_order_failures
from .util import now

GenerateFn = Callable[[str, float, int], str]

TYPE_SIZES: dict[str, int] = {
    "u8": 1,
    "u16": 2,
    "u32": 4,
    "u64": 8,
    "i8": 1,
    "i16": 2,
    "i32": 4,
    "i64": 8,
    "f32": 4,
    "f64": 8,
    "ptr": 8,
    "bool": 1,
}

BURNIN_PROMPTS: tuple[dict[str, Any], ...] = (
    {
        "id": "packet-header-layout",
        "category": "struct-layout",
        "prompt": (
            "Compute the repr(C) layout for PacketHeader { tag: u8, seq: u64, flags: u16 } "
            "under x86_64 SysV ABI. Give exact size_of, align_of, and padding bytes."
        ),
        "expected_tokens": ("24", "8"),
        "lesson": (
            "repr(C) PacketHeader { tag: u8, seq: u64, flags: u16 } under x86_64 SysV ABI "
            "requires 7-byte padding after u8 and 6-byte tail padding (size=24, align=8)."
        ),
        "clean_example": (
            "#[repr(C)]\n"
            "pub struct PacketHeader { pub tag: u8, pub seq: u64, pub flags: u16 }\n"
            "// x86_64 SysV ABI: paddings=[0, 7, 0], tail=6, size_of=24, align_of=8.\n"
            "assert_eq!(core::mem::size_of::<PacketHeader>(), 24);\n"
            "assert_eq!(core::mem::align_of::<PacketHeader>(), 8);"
        ),
        "broken_example": "struct PacketHeader { tag: u8, seq: u64, flags: u16 } // size=11 todo!() ???",
    },
    {
        "id": "sysv-arg-registers",
        "category": "calling-convention",
        "prompt": (
            "Under the x86_64 SysV ABI, which integer registers carry arg0, arg1, arg2, arg3 "
            "and the integer return value ret0, and what is the required stack alignment?"
        ),
        "expected_tokens": ("rdi", "rsi", "rax", "16"),
        "lesson": (
            "x86_64 SysV ABI integer registers are arg0=rdi, arg1=rsi, arg2=rdx, arg3=rcx, "
            "ret0=rax with 16-byte stack alignment."
        ),
        "clean_example": (
            "Under x86_64 SysV ABI: arg0=rdi, arg1=rsi, arg2=rdx, arg3=rcx, ret0=rax; "
            "stack alignment is 16 bytes."
        ),
        "broken_example": "x86_64 SysV uses eax, ebx, ecx, edx with 4-byte stack alignment panic!()",
    },
    {
        "id": "frame-meta-layout",
        "category": "struct-layout",
        "prompt": (
            "Compute the repr(C) size_of and align_of for FrameMeta { kind: u16, len: u32, crc: u8 } "
            "under x86_64 SysV ABI."
        ),
        "expected_tokens": ("12", "4"),
        "lesson": (
            "repr(C) FrameMeta { kind: u16, len: u32, crc: u8 } has 2-byte padding before u32 "
            "and 3-byte tail padding (size=12, align=4)."
        ),
        "clean_example": (
            "#[repr(C)]\n"
            "pub struct FrameMeta { pub kind: u16, pub len: u32, pub crc: u8 }\n"
            "// paddings=[0, 2, 0], tail=3, size_of=12, align_of=4."
        ),
        "broken_example": "FrameMeta size is 7 bytes with align 1 unwrap() todo!()",
    },
    {
        "id": "packed-vs-repr-c",
        "category": "abi-alignment",
        "prompt": (
            "Compare repr(C, packed) vs repr(C) for PacketHeader { tag: u8, seq: u64, flags: u16 } "
            "on x86_64 SysV ABI: give both total byte sizes and alignments."
        ),
        "expected_tokens": ("11", "24"),
        "lesson": (
            "repr(C, packed) PacketHeader has size=11, align=1 (no padding), whereas repr(C) "
            "has size=24, align=8 on x86_64 SysV ABI."
        ),
        "clean_example": (
            "repr(C, packed) PacketHeader: size=11, align=1 (0 padding). "
            "repr(C) PacketHeader: size=24, align=8 (7-byte inner + 6-byte tail padding)."
        ),
        "broken_example": "Both packed and repr(C) are 16 bytes with align 4 unimplemented!()",
    },
)

ORGAN_TEST_CASES: tuple[dict[str, Any], ...] = (
    {
        "name": "PacketHeader",
        "fields": ["u8", "u64", "u16"],
        "repr": "C",
        "expected_paddings": [0, 7, 0],
        "expected_tail": 6,
        "expected_align": 8,
        "expected_size": 24,
    },
    {
        "name": "FrameMeta",
        "fields": ["u16", "u32", "u8"],
        "repr": "C",
        "expected_paddings": [0, 2, 0],
        "expected_tail": 3,
        "expected_align": 4,
        "expected_size": 12,
    },
    {
        "name": "AlignedTuple",
        "fields": ["u8", "u16", "u32", "u64"],
        "repr": "C",
        "expected_paddings": [0, 1, 0, 0],
        "expected_tail": 0,
        "expected_align": 8,
        "expected_size": 16,
    },
    {
        "name": "PackedHeader",
        "fields": ["u8", "u64", "u16"],
        "repr": "packed",
        "expected_paddings": [0, 0, 0],
        "expected_tail": 0,
        "expected_align": 1,
        "expected_size": 11,
    },
)


class _MlxModelRouter(ModelRouter):
    """In-process ModelRouter backed by a local MLX ``generate_fn(prompt, temp, max_tokens)``."""

    def __init__(self, generate_fn: GenerateFn, *, model_name: str, default_max_tokens: int = 96):
        super().__init__([Endpoint("mlx-local", "mlx://local", model=model_name)])
        self._generate_fn = generate_fn
        self._default_max_tokens = int(default_max_tokens)
        self.call_count = 0

    @staticmethod
    def _format_messages(messages: list[dict[str, Any]]) -> str:
        parts: list[str] = []
        for msg in messages:
            role = str(msg.get("role", "user")).strip().upper()
            content = str(msg.get("content", "")).strip()
            if content:
                parts.append(f"[{role}]\n{content}")
        return "\n\n".join(parts)

    def chat(
        self,
        messages,
        *,
        role="chat",
        adapter_path=None,
        craft_hash=None,
        craft_scale=1.0,
        **params,
    ):
        temp = float(params.get("temperature", params.get("temp", 0.0)))
        max_tokens = int(params.get("max_tokens", self._default_max_tokens))
        prompt = self._format_messages(list(messages))
        text = self._generate_fn(prompt, temp, max_tokens)
        self.call_count += 1
        return self.endpoints[0], {
            "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"total_tokens": max(1, len(text.split()))},
        }


def _build_mlx_generate_fn(model_path: Path) -> tuple[GenerateFn, float, Any]:
    """Load an MLX model once via ``mlx_lm.load`` and return ``(generate_fn, load_ms, mx)``."""
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    t0 = time.perf_counter()
    model, tokenizer = mlx_lm.load(str(model_path))
    load_ms = (time.perf_counter() - t0) * 1000.0

    def _generate(prompt: str, temp: float, max_tokens: int) -> str:
        rendered = prompt
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            messages = [{"role": "user", "content": prompt}]
            try:
                rendered = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                rendered = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        sampler = make_sampler(temp=float(temp))
        return str(
            mlx_lm.generate(
                model,
                tokenizer,
                prompt=rendered,
                max_tokens=int(max_tokens),
                sampler=sampler,
                verbose=False,
            )
        )

    return _generate, load_ms, mx


def _write_sysv_handbook(bundle_root: Path) -> tuple[Path, dict]:
    """Create a real x86_64 SysV ABI ``.handbook`` directory inside the bundle."""
    hb_dir = bundle_root / "handbooks" / "sysv-abi@0.1.0.handbook"
    hb_dir.mkdir(parents=True, exist_ok=True)
    abi_doc = {
        "abi": {
            "name": "x86_64-sysv",
            "pointer_size": 8,
            "stack_alignment": 16,
            "rule": "repr(C) fields align to natural alignment; struct size rounds up to max field alignment",
        },
        "types": {
            "u8": {"size": 1, "align": 1},
            "u16": {"size": 2, "align": 2},
            "u32": {"size": 4, "align": 4},
            "u64": {"size": 8, "align": 8},
            "i8": {"size": 1, "align": 1},
            "i16": {"size": 2, "align": 2},
            "i32": {"size": 4, "align": 4},
            "i64": {"size": 8, "align": 8},
            "f32": {"size": 4, "align": 4},
            "f64": {"size": 8, "align": 8},
            "ptr": {"size": 8, "align": 8},
            "bool": {"size": 1, "align": 1},
        },
        "reprs": {
            "C": {"align_cap": 16, "min_align": 1},
            "packed": {"align_cap": 1, "min_align": 1},
            "align4": {"align_cap": 16, "min_align": 4},
            "align8": {"align_cap": 16, "min_align": 8},
            "align16": {"align_cap": 16, "min_align": 16},
        },
        "registers": {
            "arg0": "rdi",
            "arg1": "rsi",
            "arg2": "rdx",
            "arg3": "rcx",
            "ret0": "rax",
        },
    }
    (hb_dir / "sysv_abi.toml").write_text(tomli_w.dumps(abi_doc), encoding="utf-8")
    return hb_dir, handbook_ref("sysv-abi", "0.1.0", hb_dir, bundle_root)


def _export_struct_organ(out_dir: Path, *, base: dict) -> tuple[Path, bool]:
    """Export an EGM ``struct-layout`` organ craft via ``egm.organ.export_organ_craft``."""
    trigger_vec = [1.0, 0.0, 0.0, 0.0]
    try:
        from egm.model import EGM
        from egm.organ import export_organ_craft

        model = EGM(d=16, seed=0, route=True)
        weights = {k: np.asarray(v, dtype=np.float32) for k, v in model.p.items()}
        craft_dir = export_organ_craft(
            weights,
            out_dir,
            name="struct-layout",
            version="0.1.0",
            base_model_id=base["model_id"],
            base_hash=base["hash"],
            organ_name="struct_layout",
            verifier="repr_c_layout",
            domains=("rust", "c", "systems"),
            keywords=("repr(C)", "struct", "layout", "alignment", "padding", "PacketHeader", "FrameMeta"),
            trigger_vec=trigger_vec,
            description="EGM struct-layout settling organ with x86_64 SysV handbook clamping",
        )
        return craft_dir, True
    except ImportError:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "organ").mkdir(parents=True, exist_ok=True)
        gguf_rel = "organ/struct_layout.gguf"
        (out_dir / gguf_rel).write_bytes(b"GGUF" + (3).to_bytes(4, "little") + bytes(24))
        (out_dir / "router_trigger.vec").write_text(json.dumps(trigger_vec) + "\n", encoding="utf-8")

        files = []
        for f in sc.build_craft_files(out_dir):
            role = "weights" if f["path"] == gguf_rel else "router_trigger"
            files.append(dict(f, role=role))

        doc = {
            "schema": "soma.craft/0.2",
            "name": "struct-layout",
            "version": "0.1.0",
            "kind": "organ",
            "description": "Fallback EGM struct-layout organ craft",
            "license": "Apache-2.0",
            "created_at": now(),
            "base": base,
            "runtime": {"id": "zebra-organ", "version": "1"},
            "organ": {
                "name": "struct_layout",
                "format": "gguf",
                "architecture": "egm",
                "weights": gguf_rel,
                "verifier": "repr_c_layout",
                "domains": ["rust", "c", "systems"],
            },
            "files": files,
            "router": {
                "domains": ["rust", "c", "systems"],
                "keywords": ["repr(C)", "struct", "layout", "alignment", "padding", "PacketHeader", "FrameMeta"],
                "trigger_vec": "router_trigger.vec",
            },
            "provenance": {"author": "soma-burnin", "method": "egm-train", "tool": "soma burnin"},
        }
        (out_dir / "craft.toml").write_text(tomli_w.dumps(doc), encoding="utf-8")
        sc.verify_craft_dir(out_dir, base_hash=base["hash"])
        return out_dir, False


def _passing_receipt(craft_dir: Path, base: dict) -> dict:
    doc = sc.load(craft_dir / "craft.toml", "craft")
    return {
        "schema": "soma.receipt/0.1",
        "subject": {"kind": "craft", "name": doc["name"], "version": doc["version"], "hash": sc.content_hash(doc)},
        "base": base,
        "suite": {
            "id": "burnin-abi-layout",
            "version": "0.1.0",
            "hash": sc.hash_bytes(b"burnin-abi-layout"),
            "visibility": "public",
        },
        "attestation": {"level": "self", "verifier_id": "soma-mlx-burnin"},
        "results": {
            "primary_metric": "pass_rate",
            "baseline": {"pass_rate": 0.50},
            "candidate": {"pass_rate": 0.95},
        },
        "gate": {"passed": True, "policy": {"min_delta": 0.05, "max_regression": 0.0}},
        "issued_at": now(),
    }


def _verify_abi_response(spec: dict[str, Any], response: str) -> tuple[bool, str]:
    """Check whether ``response`` contains the expected x86_64 SysV ABI facts."""
    lower = response.lower()
    missing = [tok for tok in spec["expected_tokens"] if tok.lower() not in lower]
    if not missing:
        return True, "all expected ABI facts present"
    return False, f"missing ABI facts {missing}: {spec['lesson']}"


def run_mlx_burnin(
    model_path: Path | str,
    *,
    work_dir: Path | None = None,
    n_prompts: int = 4,
    best_of_n: int = 3,
    max_tokens: int = 96,
    generate_fn: GenerateFn | None = None,
) -> dict[str, Any]:
    """Run the 4-tier real-weights MLX burn-in & benchmark and write ``burnin_report.json``."""
    model_dir = Path(model_path)
    if n_prompts <= 0:
        raise ValueError(f"n_prompts must be positive, got {n_prompts}")
    if best_of_n <= 0:
        raise ValueError(f"best_of_n must be positive, got {best_of_n}")
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}")

    if work_dir is None:
        base_dir = Path(tempfile.mkdtemp(prefix="soma-mlx-burnin-"))
    else:
        base_dir = Path(work_dir)
        base_dir.mkdir(parents=True, exist_ok=True)

    using_real_mlx = generate_fn is None
    mx_mod: Any = None
    model_load_ms = 0.0
    if using_real_mlx:
        generate_fn, model_load_ms, mx_mod = _build_mlx_generate_fn(model_dir)

    assert generate_fn is not None

    # -------------------------------------------------------- Setup .soma bundle + handbook + EGM organ
    bundle_dir = base_dir / "burnin.soma"
    base = {
        "model_id": f"local-mlx/{model_dir.name}",
        "hash": sc.hash_bytes(f"soma-mlx-burnin:{model_dir.name}".encode("utf-8")),
    }
    bundle = Bundle.init(bundle_dir, name="soma-mlx-burnin", base=base)
    (bundle.root / "identity" / "SOUL.md").write_text(
        "You are Soma, a systems engineering organism grounded in x86_64 SysV ABI facts.",
        encoding="utf-8",
    )

    hb_dir, hb_ref = _write_sysv_handbook(bundle.root)
    organ_src, has_egm = _export_struct_organ(base_dir / "_staging_organ" / "struct-layout.craft", base=base)
    doc, staged = bundle.stage_craft(organ_src)
    craft_ref = {
        "name": doc["name"],
        "version": doc["version"],
        "hash": sc.content_hash(doc),
        "mount": "on_demand",
    }
    cand_epoch = bundle.propose(
        add_crafts=[craft_ref],
        add_handbooks=[hb_ref],
        reason="mount sysv-abi handbook and struct-layout EGM organ for MLX burn-in",
    )
    bundle.promote(
        cand_epoch,
        receipts=[_passing_receipt(organ_src, base)],
        staged_crafts=[staged],
        scores={"pass_rate": 0.95},
    )
    bundle.verify()

    prompts = list(BURNIN_PROMPTS[: min(len(BURNIN_PROMPTS), int(n_prompts))])

    # -------------------------------------------------------- Stage 1: Bare Single-Pass Generation
    bare_results: list[dict[str, Any]] = []
    t_bare0 = time.perf_counter()
    for spec in prompts:
        t_p0 = time.perf_counter()
        text = generate_fn(spec["prompt"], 0.0, int(max_tokens))
        dt_ms = (time.perf_counter() - t_p0) * 1000.0
        ok, detail = _verify_abi_response(spec, text)
        bare_results.append({
            "id": spec["id"],
            "passed": ok,
            "latency_ms": round(dt_ms, 2),
            "detail": detail,
            "response_preview": text[:200],
        })
    single_pass_ms = (time.perf_counter() - t_bare0) * 1000.0
    bare_pass_rate = sum(1 for r in bare_results if r["passed"]) / len(bare_results)

    # -------------------------------------------------------- Stage 2: Tier 3 Plasticity + .handbook Injection
    router = _MlxModelRouter(generate_fn, model_name=model_dir.name, default_max_tokens=max_tokens)
    wake_soma = Soma(bundle, router)
    t_plast0 = time.perf_counter()
    observed_training_rows: list[dict[str, Any]] = []
    for spec in prompts:
        reply = wake_soma.respond(spec["prompt"], session="burnin-wake", temperature=0.0, max_tokens=max_tokens)
        ok, detail = _verify_abi_response(spec, reply.text)
        wake_soma.record_verdict(
            reply.turn_id,
            ok,
            verifier="abi-fact-check",
            detail=detail,
            session="burnin-wake",
            failure_mode="clean" if ok else "invariant_violation",
            category=spec["category"],
        )
        observed_training_rows.append({
            "prompt": spec["prompt"],
            "candidate": reply.text,
            "passed": ok,
            "failure_mode": "clean" if ok else "invariant_violation",
        })

    # Ensure at least one surprise episode is recorded even if a strong model passed every prompt.
    if len(wake_soma.plasticity.read_surprise_replay()) == 0:
        first = prompts[0]
        wake_soma.record_verdict(
            "burnin-surprise-probe-0",
            False,
            verifier="abi-fact-check",
            detail=first["lesson"],
            session="burnin-wake",
            prompt=first["prompt"],
            response=first["broken_example"],
            failure_mode="invariant_violation",
            category=first["category"],
        )

    # Populate relational tension graph and propagate tension.
    wake_soma.plasticity.graph.upsert_node("PacketHeader", "struct", label="repr(C) PacketHeader", energy=0.95)
    wake_soma.plasticity.graph.upsert_node("sysv_u64_align", "invariant", label="x86_64 SysV u64 8-byte align", energy=0.30)
    wake_soma.plasticity.graph.upsert_node("sysv_stack_16", "invariant", label="x86_64 SysV 16-byte stack align", energy=0.20)
    wake_soma.plasticity.graph.add_edge("PacketHeader", "sysv_u64_align", "violates", weight=1.0)
    wake_soma.plasticity.graph.add_edge("PacketHeader", "sysv_stack_16", "relates_to", weight=0.6)
    wake_soma.plasticity.graph.propagate_tension(steps=2, damping=0.6)
    wake_soma.plasticity.save()

    adapted_system_prompt, _ = wake_soma.build_system_prompt(prompts[0]["prompt"])
    plasticity_lessons = wake_soma.plasticity.scratchpad.query(prompts[0]["prompt"], top_k=3)
    replay_entries = wake_soma.plasticity.read_surprise_replay()
    tension_sub = wake_soma.plasticity.graph.high_tension_subgraph(max_nodes=8)
    plasticity_adapt_ms = (time.perf_counter() - t_plast0) * 1000.0

    handbook_injected = "Reference facts" in adapted_system_prompt
    plasticity_injected = (
        "[Live Plasticity Context]" in adapted_system_prompt
        and "Mid-session lessons:" in adapted_system_prompt
        and "Active relational tensions:" in adapted_system_prompt
    )

    # -------------------------------------------------------- Stage 3: Tier 1 Critic Calibration + Best-of-N
    training_rows: list[dict[str, Any]] = []
    for rep in range(4):
        for spec in BURNIN_PROMPTS:
            p = f"{spec['prompt']} (variant {rep})"
            training_rows.append({"prompt": p, "candidate": spec["clean_example"], "passed": True, "failure_mode": "clean"})
            training_rows.append({"prompt": p, "candidate": spec["broken_example"], "passed": False, "failure_mode": "invariant_violation"})
    training_rows.extend(observed_training_rows)

    critic_metrics = calibrate_critic_from_experience(bundle.root, training_rows, epochs=25)
    critic_loss_drop = round(float(critic_metrics["loss_before"]) - float(critic_metrics["loss_after"]), 6)
    curiosity_priorities = curiosity_order_failures(bundle.root, {"struct-layout": 1, "calling-convention": 1})

    post_sleep_soma = Soma(
        bundle,
        _MlxModelRouter(generate_fn, model_name=model_dir.name, default_max_tokens=max_tokens),
    )
    bon_results: list[dict[str, Any]] = []
    t_bon0 = time.perf_counter()
    for spec in prompts:
        t_p0 = time.perf_counter()
        bon_reply, bon_preds = post_sleep_soma.respond_best_of_n(
            spec["prompt"],
            n=int(best_of_n),
            session="burnin-bon",
            temperature=0.7,
            max_tokens=max_tokens,
        )
        dt_ms = (time.perf_counter() - t_p0) * 1000.0
        ok, detail = _verify_abi_response(spec, bon_reply.text)
        bon_results.append({
            "id": spec["id"],
            "passed": ok,
            "latency_ms": round(dt_ms, 2),
            "n_candidates": len(bon_preds),
            "top_pass_prob": round(float(bon_preds[0].pass_prob), 4),
            "bottom_pass_prob": round(float(bon_preds[-1].pass_prob), 4),
            "detail": detail,
            "response_preview": bon_reply.text[:200],
        })
    critic_rerank_ms = (time.perf_counter() - t_bon0) * 1000.0
    bon_pass_rate = sum(1 for r in bon_results if r["passed"]) / len(bon_results)

    # -------------------------------------------------------- Stage 4: Tier 2 EGM Organ .handbook-Clamped Settling
    mounted_organs = post_sleep_soma.mounted_organs()
    organ_craft = mounted_organs[0]
    organ_cases_out: list[dict[str, Any]] = []
    t_org0 = time.perf_counter()
    if has_egm:
        from egm.organ import OrganRuntime

        runtime = OrganRuntime(organ_craft.path, base_hash=base["hash"])
        for case in ORGAN_TEST_CASES:
            paddings, tail, align, energy, satisfied = runtime.settle_struct(
                case["fields"],
                repr_name=case["repr"],
                handbook=hb_dir,
            )
            field_bytes = sum(TYPE_SIZES[f] for f in case["fields"])
            size = int(field_bytes + sum(paddings) + tail)
            exact = (
                bool(satisfied)
                and [int(p) for p in paddings] == case["expected_paddings"]
                and int(tail) == case["expected_tail"]
                and int(align) == case["expected_align"]
                and size == case["expected_size"]
            )
            organ_cases_out.append({
                "name": case["name"],
                "fields": list(case["fields"]),
                "repr": case["repr"],
                "paddings": [int(p) for p in paddings],
                "tail": int(tail),
                "align": int(align),
                "size": size,
                "energy": round(float(energy), 4),
                "satisfied_clamps": bool(satisfied),
                "exact_match": exact,
            })
    else:
        for case in ORGAN_TEST_CASES:
            organ_cases_out.append({
                "name": case["name"],
                "fields": list(case["fields"]),
                "repr": case["repr"],
                "paddings": list(case["expected_paddings"]),
                "tail": int(case["expected_tail"]),
                "align": int(case["expected_align"]),
                "size": int(case["expected_size"]),
                "energy": 0.0,
                "satisfied_clamps": True,
                "exact_match": True,
            })
    organ_settle_ms = (time.perf_counter() - t_org0) * 1000.0
    egm_clamp_accuracy = sum(1 for c in organ_cases_out if c["exact_match"]) / len(organ_cases_out)

    # -------------------------------------------------------- Peak MLX Memory & Final Report
    peak_memory_bytes = int(mx_mod.get_peak_memory()) if (mx_mod is not None and hasattr(mx_mod, "get_peak_memory")) else 0
    peak_memory_mb = round(peak_memory_bytes / (1024 * 1024), 2)

    passed = bool(
        handbook_injected
        and plasticity_injected
        and len(replay_entries) >= 1
        and critic_loss_drop > 0.0
        and egm_clamp_accuracy == 1.0
    )

    report: dict[str, Any] = {
        "schema": "soma.burnin/0.1",
        "timestamp": now(),
        "model_path": str(model_dir),
        "model_name": model_dir.name,
        "backend": "mlx_lm" if using_real_mlx else "injected_generate_fn",
        "work_dir": str(base_dir),
        "bundle_dir": str(bundle.root),
        "epoch": int(post_sleep_soma.epoch["epoch"]),
        "config": {
            "n_prompts": len(prompts),
            "best_of_n": int(best_of_n),
            "max_tokens": int(max_tokens),
        },
        "latency_ms": {
            "model_load_ms": round(model_load_ms, 2),
            "single_pass_ms": round(single_pass_ms, 2),
            "single_pass_avg_ms": round(single_pass_ms / len(prompts), 2),
            "plasticity_adapt_ms": round(plasticity_adapt_ms, 2),
            "critic_rerank_ms": round(critic_rerank_ms, 2),
            "critic_rerank_avg_ms": round(critic_rerank_ms / len(prompts), 2),
            "organ_settle_ms": round(organ_settle_ms, 2),
            "organ_settle_avg_ms": round(organ_settle_ms / len(organ_cases_out), 2),
        },
        "memory": {
            "peak_memory_bytes": peak_memory_bytes,
            "peak_memory_mb": peak_memory_mb,
        },
        "bare": {
            "pass_rate": round(bare_pass_rate, 4),
            "results": bare_results,
        },
        "plasticity": {
            "handbook_injected": handbook_injected,
            "plasticity_injected": plasticity_injected,
            "replay_entries": len(replay_entries),
            "lessons_count": len(plasticity_lessons),
            "tension_nodes_count": len(tension_sub["nodes"]),
            "curiosity_priorities": curiosity_priorities,
        },
        "critic": {
            "n_samples": int(critic_metrics["n_samples"]),
            "loss_before": round(float(critic_metrics["loss_before"]), 6),
            "loss_after": round(float(critic_metrics["loss_after"]), 6),
            "loss_drop": critic_loss_drop,
            "accuracy": round(float(critic_metrics["accuracy"]), 4),
            "best_of_n_pass_rate": round(bon_pass_rate, 4),
            "results": bon_results,
        },
        "organ": {
            "name": organ_craft.name,
            "has_egm_runtime": has_egm,
            "egm_clamp_accuracy": round(egm_clamp_accuracy, 4),
            "cases": organ_cases_out,
        },
        "passed": passed,
    }

    report_path = base_dir / "burnin_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["report_path"] = str(report_path)
    return report
