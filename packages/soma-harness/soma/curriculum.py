# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 33: Zone-of-Proximal-Development (ZPD) Adaptive Curriculum Generator.

Tracks rolling pass rates per ``(domain, difficulty)`` and automatically adapts
target difficulty toward the Zone of Proximal Development (``target_pass_rate = 0.60``,
stability band ``[0.45, 0.75]``):

- ``recent_pass_rate > 0.75`` -> escalate difficulty ``+1`` (up to 10)
- ``recent_pass_rate < 0.45`` -> ease difficulty ``-1`` (down to 1)
- ``0.45 <= recent_pass_rate <= 0.75`` -> hold difficulty

Generates deterministic, exactly verifiable tasks with ground truth across three
built-in systems domains:

1. ``struct-layout``: scales field count (``2 + difficulty``) and repr complexity
   (``C``, ``packed(2)``, ``packed``, ``align(4)``, ``align(8)``, mixed alignments),
   verified via :func:`egm.handbook_clamp.clamp_struct_constraints`.
2. ``protocol-frame``: scales header fields, endianness, payload size, TLV
   extensions, alignment padding, and checksum algorithm with difficulty.
3. ``mmio-invariants``: scales register access / volatile / PKRU / DMA rule
   chain depth (``2 + difficulty``) with difficulty.
"""
from __future__ import annotations

import hashlib
import random
import struct
import zlib
from collections import deque
from dataclasses import dataclass
from typing import Any

from egm.handbook_clamp import clamp_struct_constraints

MIN_DIFFICULTY = 1
MAX_DIFFICULTY = 10
DEFAULT_TARGET_PASS_RATE = 0.60
DEFAULT_LOWER_BOUND = 0.45
DEFAULT_UPPER_BOUND = 0.75
DEFAULT_WINDOW = 20

BUILT_IN_DOMAINS: tuple[str, ...] = (
    "struct-layout",
    "protocol-frame",
    "mmio-invariants",
)

_SCALAR_TYPES: tuple[str, ...] = ("u8", "u16", "u32", "u64")
_ARRAY_TYPES: tuple[str, ...] = ("[u8;3]", "[u8;5]", "[u16;3]", "[u32;3]")
_ALL_STRUCT_TYPES: tuple[str, ...] = _SCALAR_TYPES + _ARRAY_TYPES

_STRUCT_FIELD_FMT: dict[str, tuple[str, int]] = {
    "u8": ("B", 1),
    "u16": ("H", 2),
    "u32": ("I", 4),
}


@dataclass(frozen=True)
class CurriculumTask:
    """A single deterministic, verifiable curriculum task with exact ground truth."""

    task_id: str
    domain: str
    difficulty: int
    prompt: str
    spec: dict[str, Any]
    ground_truth: dict[str, Any]
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "domain": self.domain,
            "difficulty": int(self.difficulty),
            "prompt": self.prompt,
            "spec": dict(self.spec),
            "ground_truth": dict(self.ground_truth),
            "seed": int(self.seed),
        }


def _derive_item_seed(domain: str, difficulty: int, seed: int, index: int) -> int:
    """Derive a deterministic 64-bit integer seed for a task item."""
    raw = f"{domain}|d={difficulty}|s={seed}|i={index}".encode("utf-8")
    digest = hashlib.blake2b(raw, digest_size=8).digest()
    return int.from_bytes(digest, "big")


def _make_task_id(domain: str, difficulty: int, seed: int, index: int, item_seed: int) -> str:
    short_hash = hashlib.blake2b(str(item_seed).encode("utf-8"), digest_size=4).hexdigest()
    return f"{domain}-d{difficulty}-s{seed}-{index:02d}-{short_hash}"


# ---------------------------------------------------------------------------
# Domain 1: struct-layout (verified via egm.handbook_clamp.clamp_struct_constraints)
# ---------------------------------------------------------------------------


def compute_struct_layout(spec: dict[str, Any]) -> dict[str, Any]:
    """Compute exact ground truth for a ``struct-layout`` task via EGM HandbookClamp."""
    field_types = list(spec["field_types"])
    repr_name = str(spec["repr"])
    clamps = clamp_struct_constraints(field_types, repr_name=repr_name)

    offsets: list[int] = []
    off = 0
    for pad, sz in zip(clamps.exact_pads, clamps.sizes):
        off += int(pad)
        offsets.append(off)
        off += int(sz)

    candidate = {
        "pads": list(clamps.exact_pads),
        "tail": int(clamps.exact_tail),
        "align": int(clamps.exact_align),
    }
    energy = float(clamps.violation_energy(candidate))
    if energy != 0.0:
        raise AssertionError(
            f"clamp_struct_constraints reported non-zero energy {energy} for exact layout"
        )

    return {
        "pads": [int(p) for p in clamps.exact_pads],
        "offsets": offsets,
        "tail": int(clamps.exact_tail),
        "align": int(clamps.exact_align),
        "size": int(clamps.exact_size),
        "effective_aligns": [int(a) for a in clamps.effective_aligns],
        "violation_energy": energy,
    }


def _generate_struct_layout_task(
    difficulty: int, seed: int, index: int, item_seed: int
) -> CurriculumTask:
    rng = random.Random(item_seed)
    field_count = 2 + difficulty

    if difficulty <= 2:
        repr_name = "C"
        pool = ("u8", "u16", "u32")
    elif difficulty == 3:
        repr_name = "C"
        pool = _SCALAR_TYPES
    elif difficulty <= 5:
        repr_name = rng.choice(("C", "packed(2)", "packed"))
        pool = _SCALAR_TYPES + ("[u8;3]", "[u8;5]")
    elif difficulty == 6:
        repr_name = rng.choice(("C", "packed(2)", "packed"))
        pool = _SCALAR_TYPES + ("[u8;3]", "[u8;5]", "[u16;3]")
    else:
        repr_name = rng.choice(("C", "packed(2)", "packed", "align(4)", "align(8)"))
        pool = _ALL_STRUCT_TYPES

    if difficulty >= 4:
        # Interleave small/odd-sized types with higher-alignment types to force
        # non-trivial alignment and padding reasoning.
        small_pool = [t for t in pool if t in ("u8", "[u8;3]", "[u8;5]", "u16", "[u16;3]")]
        large_pool = [t for t in pool if t in ("u32", "u64", "[u32;3]")]
        field_types: list[str] = []
        for i in range(field_count):
            if i % 2 == 0 and small_pool:
                field_types.append(rng.choice(small_pool))
            elif large_pool:
                field_types.append(rng.choice(large_pool))
            else:
                field_types.append(rng.choice(pool))
    else:
        field_types = [rng.choice(pool) for _ in range(field_count)]

    struct_name = f"RecordD{difficulty}I{index}"
    fields_meta = [{"name": f"f{i}", "type": t} for i, t in enumerate(field_types)]
    spec: dict[str, Any] = {
        "struct_name": struct_name,
        "repr": repr_name,
        "fields": fields_meta,
        "field_types": field_types,
        "field_count": field_count,
    }
    ground_truth = compute_struct_layout(spec)

    body = "\n".join(f"    {f['name']}: {f['type']}," for f in fields_meta)
    prompt = (
        f"Compute the exact ABI layout for the following Rust struct "
        f"(difficulty {difficulty}/10):\n\n"
        f"```rust\n"
        f"#[repr({repr_name})]\n"
        f"struct {struct_name} {{\n"
        f"{body}\n"
        f"}}\n"
        f"```\n\n"
        f"Return exact per-field padding (`pads`), byte offsets (`offsets`), "
        f"tail padding (`tail`), struct alignment (`align`), and total byte size (`size`)."
    )
    return CurriculumTask(
        task_id=_make_task_id("struct-layout", difficulty, seed, index, item_seed),
        domain="struct-layout",
        difficulty=difficulty,
        prompt=prompt,
        spec=spec,
        ground_truth=ground_truth,
        seed=item_seed,
    )


# ---------------------------------------------------------------------------
# Domain 2: protocol-frame (exact binary framing + checksums)
# ---------------------------------------------------------------------------


def _crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def _fletcher16(data: bytes) -> int:
    s1 = 0
    s2 = 0
    for byte in data:
        s1 = (s1 + byte) % 255
        s2 = (s2 + s1) % 255
    return (s2 << 8) | s1


def _compute_checksum(algo: str, data: bytes) -> tuple[int, int]:
    """Return ``(checksum_int, byte_width)`` for ``algo`` over ``data``."""
    if algo == "sum8":
        return sum(data) & 0xFF, 1
    if algo == "xor8":
        acc = 0
        for b in data:
            acc ^= b
        return acc & 0xFF, 1
    if algo == "fletcher16":
        return _fletcher16(data), 2
    if algo == "crc16_ccitt":
        return _crc16_ccitt(data), 2
    if algo == "crc32":
        return zlib.crc32(data) & 0xFFFFFFFF, 4
    raise ValueError(f"unsupported checksum algorithm: {algo!r}")


def compute_protocol_frame(spec: dict[str, Any]) -> dict[str, Any]:
    """Deterministically serialize and checksum a ``protocol-frame`` spec."""
    endian = str(spec["endian"])
    prefix = ">" if endian == "big" else "<"

    header_buf = bytearray()
    for field_spec in spec["header_fields"]:
        fmt_char, _ = _STRUCT_FIELD_FMT[str(field_spec["type"])]
        header_buf.extend(struct.pack(f"{prefix}{fmt_char}", int(field_spec["value"])))

    payload = bytes.fromhex(str(spec["payload_hex"]))
    tlv_buf = bytearray()
    for tlv in spec.get("tlvs", ()):
        val = bytes.fromhex(str(tlv["value_hex"]))
        tlv_buf.extend(struct.pack(f"{prefix}BB", int(tlv["tag"]), len(val)))
        tlv_buf.extend(val)

    body = bytes(payload) + bytes(tlv_buf)
    pad_to = max(1, int(spec.get("pad_to", 1)))
    unpadded_len = len(header_buf) + len(body)
    padding_len = (-unpadded_len) % pad_to
    padding = bytes(padding_len)

    scope = str(spec["checksum_scope"])
    if scope == "payload":
        covered = body + padding
    elif scope == "header+payload":
        covered = bytes(header_buf) + body + padding
    else:
        raise ValueError(f"unsupported checksum scope: {scope!r}")

    algo = str(spec["checksum_algo"])
    csum_val, csum_len = _compute_checksum(algo, covered)
    csum_fmt = {1: "B", 2: "H", 4: "I"}[csum_len]
    csum_bytes = struct.pack(f"{prefix}{csum_fmt}", csum_val)

    frame = bytes(header_buf) + body + padding + csum_bytes
    return {
        "header_len": len(header_buf),
        "payload_offset": len(header_buf),
        "body_len": len(body),
        "padding_len": padding_len,
        "checksum_len": csum_len,
        "checksum": csum_val,
        "checksum_hex": csum_bytes.hex(),
        "total_frame_len": len(frame),
        "frame_hex": frame.hex(),
    }


def _generate_protocol_frame_task(
    difficulty: int, seed: int, index: int, item_seed: int
) -> CurriculumTask:
    rng = random.Random(item_seed)

    endian = "big" if difficulty <= 3 else rng.choice(("big", "little"))
    payload_len = 4 + 2 * difficulty
    payload = bytes(rng.randrange(256) for _ in range(payload_len))

    tlvs: list[dict[str, Any]] = []
    if difficulty >= 7:
        n_tlvs = difficulty - 6
        for t_idx in range(n_tlvs):
            t_len = rng.randint(1, 4)
            t_val = bytes(rng.randrange(256) for _ in range(t_len))
            tlvs.append({"tag": 0x10 + t_idx, "length": t_len, "value_hex": t_val.hex()})

    tlv_byte_len = sum(2 + t["length"] for t in tlvs)
    body_len = payload_len + tlv_byte_len

    magic = rng.choice((0x534D, 0xA55A, 0xCAFE, 0xBEEF))
    version = rng.randint(1, 3)
    flags = rng.randrange(0, 256) & (0x0F if difficulty <= 4 else 0xFF)

    header_fields: list[dict[str, Any]] = [
        {"name": "magic", "type": "u16", "value": magic},
        {"name": "version", "type": "u8", "value": version},
        {"name": "flags", "type": "u8", "value": flags},
    ]
    if difficulty >= 4:
        header_fields.append({"name": "msg_type", "type": "u16", "value": rng.randint(1, 0x0FFF)})
    if difficulty >= 6:
        header_fields.append({"name": "seq", "type": "u32", "value": rng.randrange(0, 1 << 24)})
    header_fields.append({"name": "length", "type": "u16", "value": body_len})

    if difficulty <= 2:
        pad_to = 1
        checksum_algo = rng.choice(("sum8", "xor8"))
        checksum_scope = "payload"
    elif difficulty == 3:
        pad_to = 1
        checksum_algo = rng.choice(("sum8", "xor8"))
        checksum_scope = "header+payload"
    elif difficulty <= 6:
        pad_to = 4
        checksum_algo = rng.choice(("fletcher16", "crc16_ccitt"))
        checksum_scope = "header+payload"
    else:
        pad_to = 4 if difficulty <= 8 else 8
        checksum_algo = "crc32"
        checksum_scope = "header+payload"

    spec: dict[str, Any] = {
        "endian": endian,
        "header_fields": header_fields,
        "payload_hex": payload.hex(),
        "payload_len": payload_len,
        "tlvs": tlvs,
        "pad_to": pad_to,
        "checksum_algo": checksum_algo,
        "checksum_scope": checksum_scope,
    }
    ground_truth = compute_protocol_frame(spec)

    hdr_desc = ", ".join(f"{f['name']}:{f['type']}=0x{f['value']:x}" for f in header_fields)
    tlv_desc = (
        f"; TLVs={len(tlvs)}" if tlvs else ""
    )
    prompt = (
        f"Serialize and verify the binary protocol frame (difficulty {difficulty}/10):\n"
        f"- Endianness: {endian}\n"
        f"- Header: [{hdr_desc}]\n"
        f"- Payload ({payload_len} bytes): 0x{payload.hex()}{tlv_desc}\n"
        f"- Zero-pad before checksum to {pad_to}-byte boundary\n"
        f"- Checksum: {checksum_algo} over {checksum_scope}\n\n"
        f"Return exact `header_len`, `padding_len`, `checksum`, `checksum_hex`, "
        f"`total_frame_len`, and `frame_hex`."
    )
    return CurriculumTask(
        task_id=_make_task_id("protocol-frame", difficulty, seed, index, item_seed),
        domain="protocol-frame",
        difficulty=difficulty,
        prompt=prompt,
        spec=spec,
        ground_truth=ground_truth,
        seed=item_seed,
    )


# ---------------------------------------------------------------------------
# Domain 3: mmio-invariants (register access / volatile / PKRU / DMA chains)
# ---------------------------------------------------------------------------


def evaluate_mmio_chain(spec: dict[str, Any]) -> dict[str, Any]:
    """Deterministically evaluate an MMIO / PKRU / DMA rule chain."""
    regs_by_name = {r["name"]: r for r in spec["registers"]}
    pkru = int(spec.get("pkru", 0))
    dma_cfg = spec.get("dma")

    dma_mapped = bool(dma_cfg.get("initially_mapped", False)) if dma_cfg else False
    dma_fenced = bool(dma_cfg.get("initially_fenced", True)) if dma_cfg else True

    violations: list[dict[str, Any]] = []
    operations = spec["operations"]

    for step, op in enumerate(operations):
        kind = str(op["op"])

        if kind in ("read", "write"):
            reg_name = str(op["reg"])
            reg = regs_by_name[reg_name]
            width = int(op["width"])
            offset = int(op["offset"])
            volatile = bool(op["volatile"])
            access = str(reg["access"])

            if not volatile:
                violations.append({"step": step, "code": "NON_VOLATILE_MMIO", "target": reg_name})
            if offset != int(reg["offset"]) or (offset % width) != 0:
                violations.append({"step": step, "code": "MISALIGNED_ACCESS", "target": reg_name})
            if width != int(reg["width"]):
                violations.append({"step": step, "code": "WIDTH_MISMATCH", "target": reg_name})
            if kind == "write" and access == "RO":
                violations.append({"step": step, "code": "WRITE_TO_RO", "target": reg_name})
            if kind == "read" and access == "WO":
                violations.append({"step": step, "code": "READ_FROM_WO", "target": reg_name})

            pkey = reg.get("pkey")
            if pkey is not None:
                k = int(pkey)
                ad_bit = (pkru >> (2 * k)) & 1
                wd_bit = (pkru >> (2 * k + 1)) & 1
                if ad_bit:
                    violations.append({"step": step, "code": "PKRU_AD_FAULT", "target": reg_name})
                elif kind == "write" and wd_bit:
                    violations.append({"step": step, "code": "PKRU_WD_FAULT", "target": reg_name})

            if kind == "write" and reg.get("dirty_dma", False):
                dma_fenced = False

        elif kind == "pkru_set":
            pkru = int(op["value"]) & 0xFFFFFFFF

        elif kind == "fence":
            dma_fenced = True

        elif kind == "dma_map":
            dma_mapped = True
            dma_fenced = False

        elif kind == "dma_doorbell":
            target = str(op.get("reg", "DMA_DB"))
            if dma_cfg is None:
                violations.append({"step": step, "code": "DMA_UNCONFIGURED", "target": target})
                continue
            addr = int(op["dma_addr"])
            length = int(op["dma_len"])
            base = int(dma_cfg["dma_base"])
            size = int(dma_cfg["dma_size"])
            if not dma_mapped:
                violations.append({"step": step, "code": "DMA_UNMAPPED", "target": target})
            if addr < base or length <= 0 or (addr + length) > (base + size):
                violations.append({"step": step, "code": "DMA_OUT_OF_BOUNDS", "target": target})
            if bool(dma_cfg.get("requires_fence_before_doorbell", True)) and not dma_fenced:
                violations.append({"step": step, "code": "MISSING_DMA_FENCE", "target": target})
        else:
            raise ValueError(f"unsupported MMIO chain op: {kind!r}")

    return {
        "safe": len(violations) == 0,
        "violation_count": len(violations),
        "violations": violations,
        "first_violation_step": violations[0]["step"] if violations else None,
        "final_pkru": pkru,
        "chain_depth": len(operations),
    }


def _generate_mmio_invariants_task(
    difficulty: int, seed: int, index: int, item_seed: int
) -> CurriculumTask:
    rng = random.Random(item_seed)
    chain_depth = 2 + difficulty
    base_addr = 0xFED0_0000 + (rng.randrange(0, 64) * 0x1000)

    use_pkru = difficulty >= 4
    use_dma = difficulty >= 6

    registers: list[dict[str, Any]] = [
        {
            "name": "STATUS",
            "offset": 0x00,
            "width": 4,
            "access": "RO",
            "pkey": 1 if use_pkru else None,
            "dirty_dma": False,
        },
        {
            "name": "CTRL",
            "offset": 0x04,
            "width": 4,
            "access": "RW",
            "pkey": 2 if use_pkru else None,
            "dirty_dma": False,
        },
        {
            "name": "CMD",
            "offset": 0x08,
            "width": 4,
            "access": "WO",
            "pkey": 2 if use_pkru else None,
            "dirty_dma": False,
        },
        {
            "name": "DESC_ADDR",
            "offset": 0x10,
            "width": 8,
            "access": "RW",
            "pkey": 3 if use_pkru else None,
            "dirty_dma": use_dma,
        },
    ]

    dma_cfg: dict[str, Any] | None = None
    if use_dma:
        dma_base = 0x8000_0000 + rng.randrange(0, 16) * 0x10000
        dma_cfg = {
            "dma_base": dma_base,
            "dma_size": 0x4000,
            "requires_fence_before_doorbell": True,
            "initially_mapped": False,
            "initially_fenced": True,
        }

    # Start with clean PKRU (all keys allowed) unless we explicitly toggle via pkru_set.
    initial_pkru = 0
    inject_faults = (index % 2 == 1) or (rng.random() < 0.55)
    fault_budget = 0 if not inject_faults else min(3, 1 + (difficulty // 4))
    fault_steps = set(rng.sample(range(chain_depth), k=min(fault_budget, chain_depth)))

    operations: list[dict[str, Any]] = []
    cur_pkru = initial_pkru
    dma_mapped = False
    dma_fenced = True

    for step in range(chain_depth):
        want_fault = step in fault_steps

        if use_dma and step == 0 and not want_fault:
            operations.append({"op": "dma_map"})
            dma_mapped = True
            dma_fenced = False
            continue

        if use_dma and step == chain_depth - 1:
            assert dma_cfg is not None
            if want_fault:
                fault_kind = rng.choice(("oob", "unfenced", "unmapped"))
                if fault_kind == "oob":
                    operations.append(
                        {
                            "op": "dma_doorbell",
                            "reg": "DMA_DB",
                            "dma_addr": dma_cfg["dma_base"] + dma_cfg["dma_size"],
                            "dma_len": 64,
                        }
                    )
                elif fault_kind == "unfenced":
                    operations.append(
                        {
                            "op": "dma_doorbell",
                            "reg": "DMA_DB",
                            "dma_addr": dma_cfg["dma_base"] + 0x100,
                            "dma_len": 64,
                        }
                    )
                else:
                    # Unmapped or unfenced depending on current state.
                    operations.append(
                        {
                            "op": "dma_doorbell",
                            "reg": "DMA_DB",
                            "dma_addr": dma_cfg["dma_base"] + 0x200,
                            "dma_len": 128,
                        }
                    )
                continue
            else:
                if dma_mapped and dma_fenced:
                    operations.append(
                        {
                            "op": "dma_doorbell",
                            "reg": "DMA_DB",
                            "dma_addr": dma_cfg["dma_base"] + 0x100,
                            "dma_len": 64,
                        }
                    )
                    continue

        if use_dma and not dma_fenced and step == chain_depth - 2 and not want_fault:
            operations.append({"op": "fence"})
            dma_fenced = True
            continue

        if use_pkru and step == 1 and not want_fault:
            # Set WD on key 1 (STATUS is RO anyway, so legal reads remain safe)
            cur_pkru = 1 << (2 * 1 + 1)
            operations.append({"op": "pkru_set", "value": cur_pkru})
            continue

        if want_fault:
            choices = ["non_volatile", "write_ro", "read_wo", "width_mismatch", "misaligned"]
            if use_pkru:
                choices.append("pkru_wd")
            fault = rng.choice(choices)
            if fault == "non_volatile":
                reg = registers[1]
                operations.append(
                    {
                        "op": "read",
                        "reg": reg["name"],
                        "offset": reg["offset"],
                        "width": reg["width"],
                        "volatile": False,
                    }
                )
            elif fault == "write_ro":
                reg = registers[0]
                operations.append(
                    {
                        "op": "write",
                        "reg": reg["name"],
                        "offset": reg["offset"],
                        "width": reg["width"],
                        "volatile": True,
                        "value": 1,
                    }
                )
            elif fault == "read_wo":
                reg = registers[2]
                operations.append(
                    {
                        "op": "read",
                        "reg": reg["name"],
                        "offset": reg["offset"],
                        "width": reg["width"],
                        "volatile": True,
                    }
                )
            elif fault == "width_mismatch":
                reg = registers[3]
                operations.append(
                    {
                        "op": "read",
                        "reg": reg["name"],
                        "offset": reg["offset"],
                        "width": 4,
                        "volatile": True,
                    }
                )
            elif fault == "misaligned":
                reg = registers[1]
                operations.append(
                    {
                        "op": "read",
                        "reg": reg["name"],
                        "offset": reg["offset"] + 1,
                        "width": reg["width"],
                        "volatile": True,
                    }
                )
            else:  # pkru_wd: enable WD on key 2 if needed or fault on CTRL write
                if ((cur_pkru >> (2 * 2 + 1)) & 1) == 0:
                    # Trigger a non-volatile write or AD/WD if already set; if not set,
                    # flip WD on key 2 via write_ro fallback to guarantee a real fault.
                    reg = registers[0]
                    operations.append(
                        {
                            "op": "write",
                            "reg": reg["name"],
                            "offset": reg["offset"],
                            "width": reg["width"],
                            "volatile": True,
                            "value": 0xFF,
                        }
                    )
                else:
                    reg = registers[1]
                    operations.append(
                        {
                            "op": "write",
                            "reg": reg["name"],
                            "offset": reg["offset"],
                            "width": reg["width"],
                            "volatile": True,
                            "value": 0x1,
                        }
                    )
        else:
            # Emit a guaranteed-safe operation consistent with current PKRU/DMA state.
            safe_op = rng.choice(("read_status", "rw_ctrl", "write_cmd", "write_desc"))
            if safe_op == "read_status":
                reg = registers[0]
                operations.append(
                    {
                        "op": "read",
                        "reg": reg["name"],
                        "offset": reg["offset"],
                        "width": reg["width"],
                        "volatile": True,
                    }
                )
            elif safe_op == "rw_ctrl":
                reg = registers[1]
                op_kind = rng.choice(("read", "write"))
                entry: dict[str, Any] = {
                    "op": op_kind,
                    "reg": reg["name"],
                    "offset": reg["offset"],
                    "width": reg["width"],
                    "volatile": True,
                }
                if op_kind == "write":
                    entry["value"] = rng.randrange(1, 0x1000)
                operations.append(entry)
            elif safe_op == "write_cmd":
                reg = registers[2]
                operations.append(
                    {
                        "op": "write",
                        "reg": reg["name"],
                        "offset": reg["offset"],
                        "width": reg["width"],
                        "volatile": True,
                        "value": rng.randrange(1, 0x100),
                    }
                )
            else:
                reg = registers[3]
                operations.append(
                    {
                        "op": "write",
                        "reg": reg["name"],
                        "offset": reg["offset"],
                        "width": reg["width"],
                        "volatile": True,
                        "value": (dma_cfg["dma_base"] if dma_cfg else 0x1000_0000),
                    }
                )
                if use_dma:
                    dma_fenced = False

    spec: dict[str, Any] = {
        "base_addr": base_addr,
        "registers": registers,
        "pkru": initial_pkru,
        "dma": dma_cfg,
        "operations": operations,
        "chain_depth": chain_depth,
    }
    ground_truth = evaluate_mmio_chain(spec)

    ops_lines = "\n".join(f"  {i}: {op}" for i, op in enumerate(operations))
    prompt = (
        f"Audit the MMIO / PKRU / DMA operation chain (difficulty {difficulty}/10, "
        f"depth {chain_depth}):\n"
        f"- Base address: 0x{base_addr:08x}\n"
        f"- Initial PKRU: 0x{initial_pkru:08x}\n"
        f"- DMA enabled: {use_dma}\n"
        f"- Operations:\n{ops_lines}\n\n"
        f"Return exact `safe`, `violation_count`, `violations`, "
        f"`first_violation_step`, and `final_pkru`."
    )
    return CurriculumTask(
        task_id=_make_task_id("mmio-invariants", difficulty, seed, index, item_seed),
        domain="mmio-invariants",
        difficulty=difficulty,
        prompt=prompt,
        spec=spec,
        ground_truth=ground_truth,
        seed=item_seed,
    )


def verify_curriculum_task(
    task: CurriculumTask, candidate: dict[str, Any] | None = None
) -> bool:
    """Recompute exact ground truth from ``task.spec`` and verify ``task`` or ``candidate``."""
    if task.domain == "struct-layout":
        expected = compute_struct_layout(task.spec)
    elif task.domain == "protocol-frame":
        expected = compute_protocol_frame(task.spec)
    elif task.domain == "mmio-invariants":
        expected = evaluate_mmio_chain(task.spec)
    else:
        raise ValueError(f"unsupported curriculum domain: {task.domain!r}")

    if candidate is None:
        return task.ground_truth == expected
    return all(candidate.get(k) == v for k, v in expected.items())


# ---------------------------------------------------------------------------
# ZPD Adaptive Curriculum Generator
# ---------------------------------------------------------------------------


class ZpdCurriculumGenerator:
    """Adaptive curriculum generator targeting the Zone of Proximal Development.

    Tracks a rolling pass-rate window per ``(domain, difficulty)`` and shifts
    difficulty toward ``target_pass_rate`` (default ``0.60``, band ``[0.45, 0.75]``):

    - ``recent_pass_rate > upper_bound`` -> escalate difficulty ``+1`` (max 10)
    - ``recent_pass_rate < lower_bound`` -> ease difficulty ``-1`` (min 1)
    - otherwise -> hold difficulty
    """

    def __init__(
        self,
        *,
        initial_difficulty: int = 3,
        target_pass_rate: float = DEFAULT_TARGET_PASS_RATE,
        lower_bound: float = DEFAULT_LOWER_BOUND,
        upper_bound: float = DEFAULT_UPPER_BOUND,
        window: int = DEFAULT_WINDOW,
        min_difficulty: int = MIN_DIFFICULTY,
        max_difficulty: int = MAX_DIFFICULTY,
    ) -> None:
        if min_difficulty < MIN_DIFFICULTY or max_difficulty > MAX_DIFFICULTY:
            raise ValueError(
                f"difficulty bounds must lie within [{MIN_DIFFICULTY}, {MAX_DIFFICULTY}]"
            )
        if not (min_difficulty <= initial_difficulty <= max_difficulty):
            raise ValueError(
                f"initial_difficulty ({initial_difficulty}) must lie within "
                f"[{min_difficulty}, {max_difficulty}]"
            )
        if not (0.0 <= lower_bound <= target_pass_rate <= upper_bound <= 1.0):
            raise ValueError(
                "must satisfy 0.0 <= lower_bound <= target_pass_rate <= upper_bound <= 1.0"
            )
        if window < 1:
            raise ValueError("window must be >= 1")

        self.initial_difficulty = int(initial_difficulty)
        self.target_pass_rate = float(target_pass_rate)
        self.lower_bound = float(lower_bound)
        self.upper_bound = float(upper_bound)
        self.window = int(window)
        self.min_difficulty = int(min_difficulty)
        self.max_difficulty = int(max_difficulty)

        self._difficulty: dict[str, int] = {}
        self._history: dict[tuple[str, int], deque[bool]] = {}

    @property
    def supported_domains(self) -> tuple[str, ...]:
        return BUILT_IN_DOMAINS

    def _clamp_difficulty(self, difficulty: int) -> int:
        return max(self.min_difficulty, min(self.max_difficulty, int(difficulty)))

    def current_difficulty(self, domain: str) -> int:
        """Return the current ZPD target difficulty for ``domain``."""
        return self._difficulty.get(domain, self.initial_difficulty)

    def rolling_pass_rate(self, domain: str, difficulty: int | None = None) -> float | None:
        """Return the rolling pass rate for ``(domain, difficulty)`` or ``None``."""
        d = self.current_difficulty(domain) if difficulty is None else self._clamp_difficulty(difficulty)
        hist = self._history.get((domain, d))
        if not hist:
            return None
        return sum(1 for x in hist if x) / len(hist)

    def next_batch(
        self,
        domain: str,
        *,
        n: int = 6,
        seed: int = 0,
        difficulty: int | None = None,
    ) -> list[CurriculumTask]:
        """Generate a deterministic batch of ``n`` verifiable tasks for ``domain``."""
        if domain not in BUILT_IN_DOMAINS:
            raise ValueError(
                f"unknown curriculum domain {domain!r}; expected one of {BUILT_IN_DOMAINS}"
            )
        if n < 0:
            raise ValueError(f"batch size n must be >= 0, got {n}")

        d = self.current_difficulty(domain) if difficulty is None else self._clamp_difficulty(difficulty)
        self._difficulty.setdefault(domain, d)

        tasks: list[CurriculumTask] = []
        for idx in range(n):
            item_seed = _derive_item_seed(domain, d, seed, idx)
            if domain == "struct-layout":
                tasks.append(_generate_struct_layout_task(d, seed, idx, item_seed))
            elif domain == "protocol-frame":
                tasks.append(_generate_protocol_frame_task(d, seed, idx, item_seed))
            elif domain == "mmio-invariants":
                tasks.append(_generate_mmio_invariants_task(d, seed, idx, item_seed))
        return tasks

    def record_outcomes(
        self,
        domain: str,
        difficulty: int,
        outcomes: list[bool],
    ) -> dict[str, Any]:
        """Record pass/fail outcomes for ``(domain, difficulty)`` and adapt ZPD difficulty.

        Returns ``{domain, prev_difficulty, new_difficulty, recent_pass_rate, action}``.
        """
        prev_difficulty = self._clamp_difficulty(difficulty)
        key = (domain, prev_difficulty)
        hist = self._history.get(key)
        if hist is None:
            hist = deque(maxlen=self.window)
            self._history[key] = hist

        for outcome in outcomes:
            hist.append(bool(outcome))

        if not hist:
            recent_pass_rate: float | None = None
            new_difficulty = prev_difficulty
            action = "hold"
        else:
            recent_pass_rate = sum(1 for x in hist if x) / len(hist)
            if recent_pass_rate > self.upper_bound:
                new_difficulty = min(self.max_difficulty, prev_difficulty + 1)
                action = "escalate" if new_difficulty > prev_difficulty else "hold"
            elif recent_pass_rate < self.lower_bound:
                new_difficulty = max(self.min_difficulty, prev_difficulty - 1)
                action = "ease" if new_difficulty < prev_difficulty else "hold"
            else:
                new_difficulty = prev_difficulty
                action = "hold"

        self._difficulty[domain] = new_difficulty
        return {
            "domain": domain,
            "prev_difficulty": prev_difficulty,
            "new_difficulty": new_difficulty,
            "recent_pass_rate": recent_pass_rate,
            "action": action,
        }

    @staticmethod
    def verify_task(task: CurriculumTask, candidate: dict[str, Any] | None = None) -> bool:
        """Verify ``task``'s ground truth or a candidate answer against the exact oracle."""
        return verify_curriculum_task(task, candidate)
