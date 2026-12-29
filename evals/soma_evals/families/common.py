# SPDX-License-Identifier: Apache-2.0
"""Helpers shared by the generators."""


def cargo_toml(name):
    return f'[package]\nname = "{name}"\nversion = "0.1.0"\nedition = "2021"\n\n[dependencies]\n\n[workspace]\n'


def hexdump(b: bytes) -> str:
    rows = []
    for i in range(0, len(b), 16):
        rows.append(f"{i:04x}  " + " ".join(f"{x:02x}" for x in b[i:i + 16]))
    return "\n".join(rows)


def task_id(prefix, seed: int) -> str:
    """Stable task id: old 32-bit width for small seeds, full 64-bit width otherwise."""
    if 0 <= seed <= 0xFFFFFFFF:
        return f"{prefix}-{seed:08x}"
    return f"{prefix}-{seed & 0xFFFFFFFFFFFFFFFF:016x}"
