# SPDX-License-Identifier: Apache-2.0
"""Helpers shared by the generators."""


def cargo_toml(name):
    return f'[package]\nname = "{name}"\nversion = "0.1.0"\nedition = "2021"\n\n[dependencies]\n\n[workspace]\n'


def hexdump(b: bytes) -> str:
    rows = []
    for i in range(0, len(b), 16):
        rows.append(f"{i:04x}  " + " ".join(f"{x:02x}" for x in b[i:i + 16]))
    return "\n".join(rows)
