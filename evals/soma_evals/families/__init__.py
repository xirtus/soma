# SPDX-License-Identifier: Apache-2.0
"""Seeded task generators. Same seed, same task, byte for byte.

Public tasks use the seeds committed in the repo. A hub derives hidden seeds from a secret and
the epoch, so the hidden tasks are new instances nobody has seen, yet anyone can audit them once
the epoch's secret is revealed.
"""
import hashlib
import hmac

from . import frame, struct_layout  # noqa: E402

FAMILIES = {"struct-layout": struct_layout.generate, "frame": frame.generate}


def derive_seed(secret: bytes, epoch: str, family: str, index: int) -> int:
    mac = hmac.new(secret, f"soma-eval:{epoch}:{family}:{index}".encode(), hashlib.sha256).digest()
    return int.from_bytes(mac[:8], "big")
