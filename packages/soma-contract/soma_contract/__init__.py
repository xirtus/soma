# SPDX-License-Identifier: Apache-2.0
"""Reference implementation of the Soma shared contract v0.1 and v0.2 (see CONTRACT.md)."""
from .core import (
    CONTRACT_VERSION,
    VERSIONS,
    DRAFT_VERSIONS,
    check,
    version_of,
    ContractError,
    canonical_json,
    content_hash,
    hash_bytes,
    hash_file,
    tree_hash,
    base_hash,
    list_files,
    load,
    validate,
    kind_of,
    build_craft_files,
    verify_craft_dir,
    craft_hash,
    sign,
    verify_signature,
    check_receipt_matches,
    evaluate_gate,
    build_receipt,
)
from .rules import sign_test_p, speed_metric

__all__ = [n for n in dir() if not n.startswith("_")]
