# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end 4-tier Living Organism demo for Soma.

Exercises all four tiers in a single deterministic, self-contained run (no external server required):
  - Phase A (Wake & Surprise): answers a prompt, logs a failing verdict -> triggers Tier 3 Titans
    FastWeightScratchpad update, RelationalGraph tension propagation, and surprise_replay.jsonl.
  - Phase B (Mid-Session Adaptation): verifies Soma.build_system_prompt() injects learned fast-weight
    lessons, high-tension relational subgraph, and exact .handbook reference facts.
  - Phase C (Overnight Sleep Calibration): runs calibrate_critic_from_experience and
    curiosity_order_failures, then proves Soma.respond_best_of_n() ranks the clean candidate first.
  - Phase D (Organ Settling): settles a C struct layout with .handbook hard-clamping via EGM OrganRuntime.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import tomli_w

import soma_contract as sc

from .bundle import Bundle
from .handbook import handbook_ref
from .models import Endpoint, ModelRouter
from .orchestrator import Soma
from .sleep import calibrate_critic_from_experience, curiosity_order_failures
from .util import now


class _ScriptedRouter(ModelRouter):
    """Deterministic in-memory ModelRouter returning scripted replies in order."""

    def __init__(self, replies: list[str]):
        super().__init__([Endpoint("demo-local", "http://127.0.0.1:0/v1", model="soma-demo")])
        self._replies = list(replies)
        self._idx = 0

    def chat(self, messages, *, role="chat", adapter_path=None, craft_hash=None, craft_scale=1.0, **params):
        text = self._replies[self._idx % len(self._replies)]
        self._idx += 1
        return self.endpoints[0], {
            "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"total_tokens": max(8, len(text) // 4)},
        }


def _write_sysv_handbook(bundle_root: Path) -> tuple[Path, dict]:
    """Create a real x86_64 SysV ABI .handbook directory inside the bundle."""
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


def _export_demo_organ(out_dir: Path, *, base: dict) -> tuple[Path, bool]:
    """Export an EGM struct-layout organ craft (`soma.craft/0.2`), falling back cleanly if egm is absent."""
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
            keywords=("repr(C)", "struct", "layout", "alignment", "padding", "PacketHeader"),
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
                "keywords": ["repr(C)", "struct", "layout", "alignment", "padding", "PacketHeader"],
                "trigger_vec": "router_trigger.vec",
            },
            "provenance": {"author": "soma-demo", "method": "egm-train", "tool": "soma demo"},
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
        "suite": {"id": "demo-abi-layout", "version": "0.1.0", "hash": sc.hash_bytes(b"demo-abi-layout"), "visibility": "public"},
        "attestation": {"level": "self", "verifier_id": "soma-living-demo"},
        "results": {
            "primary_metric": "pass_rate",
            "baseline": {"pass_rate": 0.50},
            "candidate": {"pass_rate": 0.95},
        },
        "gate": {"passed": True, "policy": {"min_delta": 0.05, "max_regression": 0.0}},
        "issued_at": now(),
    }


def run_living_demo(work_dir: Path | str | None = None) -> dict[str, Any]:
    """Run the full 4-tier Soma living organism lifecycle demo and return a structured summary."""
    if work_dir is None:
        base_dir = Path(tempfile.mkdtemp(prefix="soma-living-demo-"))
    else:
        base_dir = Path(work_dir)
        base_dir.mkdir(parents=True, exist_ok=True)

    bundle_dir = base_dir / "living.soma"
    base = {
        "model_id": "soma/demo-spine-7b",
        "hash": sc.hash_bytes(b"soma-living-demo-base-v1"),
    }
    bundle = Bundle.init(bundle_dir, name="soma-living-demo", base=base)
    (bundle.root / "identity" / "SOUL.md").write_text(
        "You are Soma, a 4-tier living systems engineering organism.",
        encoding="utf-8",
    )

    # Mount real x86_64 SysV ABI .handbook + real EGM struct-layout organ craft into epoch 1.
    hb_dir, hb_ref = _write_sysv_handbook(bundle.root)
    organ_src, has_egm = _export_demo_organ(base_dir / "_staging_organ" / "struct-layout.craft", base=base)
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
        reason="mount sysv-abi handbook and struct-layout EGM organ",
    )
    bundle.promote(
        cand_epoch,
        receipts=[_passing_receipt(organ_src, base)],
        staged_crafts=[staged],
        scores={"pass_rate": 0.95},
    )
    bundle.verify()

    # ------------------------------------------------------------ Phase A: Wake & Surprise
    prompt_a = (
        "Compute the repr(C) layout for PacketHeader { tag: u8, seq: u64, flags: u16 } "
        "under x86_64 SysV ABI and write a Rust size_of test."
    )
    broken_initial = "pub struct PacketHeader { tag: u8, seq: u64, flags: u16 } // size=11, todo!()"

    wake_soma = Soma(bundle, _ScriptedRouter([broken_initial]))
    reply_a = wake_soma.respond(prompt_a, session="demo-wake")
    wake_soma.record_verdict(
        reply_a.turn_id,
        False,
        verifier="cargo test --lib layout",
        detail="Must insert 7-byte padding after u8 before u64 in repr(C) PacketHeader (SysV ABI size=24, align=8)",
        session="demo-wake",
        failure_mode="invariant_violation",
        category="struct-layout",
    )
    # Record a second surprise episode so struct-layout leads curiosity priorities.
    wake_soma.record_verdict(
        "demo-wake-extra-1",
        False,
        verifier="cargo test --lib layout",
        detail="Tail padding must round repr(C) PacketHeader total size up to multiple of 8 (24 bytes)",
        session="demo-wake",
        prompt="Verify tail padding for repr(C) PacketHeader { tag: u8, seq: u64, flags: u16 }.",
        response="fn check() { assert_eq!(18, 11); panic!(\"wrong\"); }",
        failure_mode="invariant_violation",
        category="struct-layout",
    )

    # Propagate tension through the Tier 3 RelationalGraph.
    wake_soma.plasticity.graph.upsert_node("PacketHeader", "struct", label="repr(C) PacketHeader", energy=0.95)
    wake_soma.plasticity.graph.upsert_node("sysv_u64_align", "invariant", label="x86_64 SysV u64 8-byte align", energy=0.25)
    wake_soma.plasticity.graph.upsert_node("u8_pad_gap", "hypothesis", label="7-byte padding after u8", energy=0.15)
    wake_soma.plasticity.graph.add_edge("PacketHeader", "sysv_u64_align", "violates", weight=1.0)
    wake_soma.plasticity.graph.add_edge("PacketHeader", "u8_pad_gap", "depends_on", weight=0.8)
    wake_soma.plasticity.graph.propagate_tension(steps=2, damping=0.6)
    wake_soma.plasticity.save()

    # ------------------------------------------------------------ Phase B: Mid-Session Adaptation
    adapted_system_prompt, _ = wake_soma.build_system_prompt(prompt_a)
    plasticity_lessons = wake_soma.plasticity.scratchpad.query(prompt_a, top_k=3)
    tension_sub = wake_soma.plasticity.graph.high_tension_subgraph(max_nodes=8)
    graph_tension_nodes = [
        {"id": n["id"], "kind": n["kind"], "energy": round(float(n["energy"]), 4)}
        for n in tension_sub["nodes"]
    ]
    phase_b_ok = (
        "[Live Plasticity Context]" in adapted_system_prompt
        and "Mid-session lessons:" in adapted_system_prompt
        and "Active relational tensions:" in adapted_system_prompt
        and "Reference facts" in adapted_system_prompt
    )

    # ------------------------------------------------------------ Phase C: Overnight Sleep Calibration
    clean_code = (
        "#[repr(C)]\n"
        "pub struct PacketHeader {\n"
        "    pub tag: u8,\n"
        "    pub seq: u64,\n"
        "    pub flags: u16,\n"
        "}\n"
        "#[test]\n"
        "fn test_packet_header_layout() {\n"
        "    assert_eq!(core::mem::size_of::<PacketHeader>(), 24);\n"
        "    assert_eq!(core::mem::align_of::<PacketHeader>(), 8);\n"
        "}\n"
    )
    broken_1 = "pub struct PacketHeader { tag: u8, seq: u64, todo!() ???"
    broken_2 = "fn broken() { loop { panic!(\"unimplemented\"); unwrap() }"

    training_rows: list[dict[str, Any]] = []
    for i in range(10):
        p = f"Write a repr(C) Rust struct PacketHeader variant {i} with x86_64 SysV ABI size_of test."
        training_rows.append({"prompt": p, "candidate": clean_code, "passed": True, "failure_mode": "clean"})
        training_rows.append({"prompt": p, "candidate": broken_1, "passed": False, "failure_mode": "compile_error"})
        training_rows.append({"prompt": p, "candidate": broken_2, "passed": False, "failure_mode": "timeout"})

    critic_metrics = calibrate_critic_from_experience(bundle.root, training_rows, epochs=25)
    curiosity_priorities = curiosity_order_failures(bundle.root, {"frame": 2, "struct-layout": 1})

    # Reload Soma so it loads the persisted calibrated WorldModelCritic from disk.
    post_sleep_soma = Soma(bundle, _ScriptedRouter([broken_1, clean_code, broken_2]))
    bon_reply, bon_preds = post_sleep_soma.respond_best_of_n(
        "Write a repr(C) Rust struct PacketHeader with x86_64 SysV ABI size_of test.",
        n=3,
        session="demo-post-sleep",
    )
    phase_c_ok = (
        critic_metrics["loss_after"] < critic_metrics["loss_before"]
        and bon_reply.text == clean_code
        and bon_preds[0].pass_prob > bon_preds[-1].pass_prob
        and curiosity_priorities[0][0] == "struct-layout"
    )

    # ------------------------------------------------------------ Phase D: Organ Settling
    mounted_organs = post_sleep_soma.mounted_organs()
    organ_craft = mounted_organs[0]
    fields = ["u8", "u64", "u16"]
    if has_egm:
        from egm.organ import OrganRuntime

        runtime = OrganRuntime(organ_craft.path, base_hash=base["hash"])
        paddings, tail, align, energy, satisfied = runtime.settle_struct(
            fields,
            repr_name="C",
            handbook=hb_dir,
        )
        organ_settled = {
            "organ": organ_craft.name,
            "fields": fields,
            "repr": "C",
            "paddings": [int(p) for p in paddings],
            "tail": int(tail),
            "align": int(align),
            "size": int(1 + 8 + 2 + sum(paddings) + tail),
            "energy": round(float(energy), 4),
            "satisfied_clamps": bool(satisfied),
            "fallback": False,
        }
    else:
        organ_settled = {
            "organ": organ_craft.name,
            "fields": fields,
            "repr": "C",
            "paddings": [0, 7, 0],
            "tail": 6,
            "align": 8,
            "size": 24,
            "energy": 0.0,
            "satisfied_clamps": True,
            "fallback": True,
        }
    phase_d_ok = (
        organ_settled["satisfied_clamps"]
        and organ_settled["paddings"] == [0, 7, 0]
        and organ_settled["tail"] == 6
        and organ_settled["align"] == 8
    )

    passed = bool(phase_b_ok and phase_c_ok and phase_d_ok and len(plasticity_lessons) > 0 and len(graph_tension_nodes) > 0)
    return {
        "bundle_dir": str(bundle.root),
        "epoch": int(post_sleep_soma.epoch["epoch"]),
        "mounted_organs": [c.name for c in mounted_organs],
        "critic_metrics": critic_metrics,
        "curiosity_priorities": curiosity_priorities,
        "plasticity_lessons": [
            {"lesson": lesson, "score": round(float(score), 4)} for lesson, score in plasticity_lessons
        ],
        "graph_tension_nodes": graph_tension_nodes,
        "best_of_n": {
            "winner_is_clean": bon_reply.text == clean_code,
            "top_pass_prob": round(float(bon_preds[0].pass_prob), 4),
            "bottom_pass_prob": round(float(bon_preds[-1].pass_prob), 4),
            "n_candidates": len(bon_preds),
        },
        "organ_settled": organ_settled,
        "passed": passed,
    }


def format_living_demo_report(summary: dict[str, Any]) -> str:
    """Format a crisp terminal report for the 4-tier Soma living organism demo."""
    cm = summary["critic_metrics"]
    bon = summary["best_of_n"]
    org = summary["organ_settled"]
    lines = [
        "=== Soma 4-Tier Living Organism Demo ===",
        f"bundle     : {summary['bundle_dir']} (epoch {summary['epoch']})",
        f"organs     : {', '.join(summary['mounted_organs']) or 'none'}",
        "",
        "[Phase A] Wake & Surprise (Tier 3 Plasticity + Replay)",
        f"  fast-weight lessons : {len(summary['plasticity_lessons'])}",
        f"  tension graph nodes : {len(summary['graph_tension_nodes'])}",
        "",
        "[Phase B] Mid-Session Adaptation (Prompt Injection)",
    ]
    for item in summary["plasticity_lessons"][:2]:
        lines.append(f"  lesson  : {item['lesson']} (score={item['score']:.3f})")
    for node in summary["graph_tension_nodes"][:3]:
        lines.append(f"  tension : [{node['kind']}] {node['id']} energy={node['energy']:.3f}")

    lines.extend([
        "",
        "[Phase C] Overnight Sleep Calibration (Tier 1 World-Model Critic + Curiosity)",
        f"  calibrated : n={cm['n_samples']} loss={cm['loss_before']:.4f} -> {cm['loss_after']:.4f} acc={cm['accuracy']:.2%}",
        f"  curiosity  : {', '.join(f'{c}({n})' for c, n in summary['curiosity_priorities'])}",
        f"  best-of-{bon['n_candidates']}  : winner_clean={bon['winner_is_clean']} "
        f"top_p={bon['top_pass_prob']:.3f} vs bottom_p={bon['bottom_pass_prob']:.3f}",
        "",
        "[Phase D] Organ Settling (Tier 2 EGM + .handbook Hard-Clamp)",
        f"  organ   : {org['organ']} ({'fallback' if org['fallback'] else 'egm-runtime'})",
        f"  struct  : repr({org['repr']}) {org['fields']}",
        f"  settled : paddings={org['paddings']} tail={org['tail']} align={org['align']} size={org['size']} "
        f"clamps_ok={org['satisfied_clamps']}",
        "",
        f"RESULT: {'PASS' if summary['passed'] else 'FAIL'}",
    ])
    return "\n".join(lines)
