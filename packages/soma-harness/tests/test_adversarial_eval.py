# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for soma.adversarial_eval (Red-Team verifier mutation & overfitting gate)."""
from __future__ import annotations

import ast
import json

import pytest

from soma.adversarial_eval import (
    MutatedEvalTask,
    RedTeamEvalMutator,
    ast_alpha_rename_python,
    inject_boundary_edge_cases,
    paraphrase_prompt,
    perturb_register_layout,
)


def test_ast_alpha_rename_python_valid_and_semantically_identical() -> None:
    source = '''
import math

def compute_score(values, weight=2):
    """Compute weighted score."""
    total = 0
    def adjust(item, bias=1):
        nonlocal total
        scaled = (item + bias) * weight
        total += scaled
        return scaled
    for element in values:
        adjust(element, bias=3)
    try:
        root = int(math.sqrt(abs(total)))
    except ValueError as err:
        _ = str(err)
        root = 0
    return total + len(values) + root
'''
    mutated_a, rename_a = ast_alpha_rename_python(source, seed=7)
    mutated_b, rename_b = ast_alpha_rename_python(source, seed=7)
    mutated_c, rename_c = ast_alpha_rename_python(source, seed=99)

    # Deterministic for identical seed, distinct across different seeds.
    assert mutated_a == mutated_b
    assert rename_a == rename_b
    assert rename_a != rename_c

    # Valid Python syntax and expected symbols renamed while preserving imports/builtins.
    parsed = ast.parse(mutated_a)
    assert parsed is not None
    for sym in ("compute_score", "values", "weight", "total", "adjust", "item", "bias", "scaled", "element", "root", "err"):
        assert sym in rename_a
        assert rename_a[sym] != sym
    assert "math" not in rename_a
    assert "len" not in rename_a
    assert "int" not in rename_a
    assert "ValueError" not in rename_a

    # Runtime equivalence across multiple test inputs.
    orig_ns: dict = {}
    mut_ns: dict = {}
    exec(source, orig_ns)
    exec(mutated_a, mut_ns)

    orig_fn = orig_ns["compute_score"]
    mut_fn = mut_ns[rename_a["compute_score"]]

    for sample in ([], [1, 2, 3], [-5, 0, 10, 25], [100]):
        assert mut_fn(sample) == orig_fn(sample)
        assert mut_fn(sample, 5) == orig_fn(sample, 5)


def test_ast_alpha_rename_preserves_dunders_and_class_interface() -> None:
    source = """
class RingBuffer:
    capacity = 4

    def __init__(self, initial=0):
        self.value = initial

    def push(self, delta):
        local_sum = self.value + delta
        self.value = local_sum
        return self.value
"""
    mutated, rename_map = ast_alpha_rename_python(source, seed=11)
    assert "__init__" not in rename_map
    assert "RingBuffer" not in rename_map
    assert "push" not in rename_map
    assert "capacity" not in rename_map
    assert "self" not in rename_map
    assert "initial" in rename_map
    assert "delta" in rename_map
    assert "local_sum" in rename_map

    orig_ns: dict = {}
    mut_ns: dict = {}
    exec(source, orig_ns)
    exec(mutated, mut_ns)

    orig_obj = orig_ns["RingBuffer"](10)
    mut_obj = mut_ns["RingBuffer"](10)
    assert orig_obj.push(7) == mut_obj.push(7)
    assert orig_obj.capacity == mut_obj.capacity


def test_perturb_register_layout_monotonic_and_aligned() -> None:
    abi_spec = {
        "rax": 0,
        "rbx": 8,
        "rcx": 16,
        "rdx": 24,
        "rsp": 32,
    }
    perturbed_1 = perturb_register_layout(abi_spec, seed=12, alignment=8)
    perturbed_2 = perturb_register_layout(abi_spec, seed=12, alignment=8)
    perturbed_3 = perturb_register_layout(abi_spec, seed=13, alignment=8)

    assert perturbed_1 == perturbed_2
    assert perturbed_1 != perturbed_3
    assert list(perturbed_1.keys()) == list(abi_spec.keys())

    prev = -1
    for reg, orig_offset in abi_spec.items():
        new_offset = perturbed_1[reg]
        assert new_offset != orig_offset
        assert new_offset % 8 == 0
        assert new_offset > prev
        prev = new_offset

    # Unaligned input fields and aliased offsets preserve alignment & relative order.
    struct_spec = {"hdr": 0, "tag": 4, "alias_a": 12, "alias_b": 12, "tail": 20}
    perturbed_struct = perturb_register_layout(struct_spec, seed=5, alignment=16)
    for val in perturbed_struct.values():
        assert val % 16 == 0
    assert perturbed_struct["hdr"] < perturbed_struct["tag"]
    assert perturbed_struct["tag"] < perturbed_struct["alias_a"]
    assert perturbed_struct["alias_a"] == perturbed_struct["alias_b"]
    assert perturbed_struct["alias_b"] < perturbed_struct["tail"]

    assert perturb_register_layout({}, seed=0, alignment=8) == {}
    with pytest.raises(ValueError):
        perturb_register_layout(abi_spec, seed=0, alignment=0)


def test_inject_boundary_edge_cases() -> None:
    original = [5, 12, 42]
    injected_a = inject_boundary_edge_cases(original, seed=3)
    injected_b = inject_boundary_edge_cases(original, seed=3)

    assert original == [5, 12, 42]  # Input list is not mutated.
    assert injected_a == injected_b
    for required in (0, -1, 1, (2**31) - 1, 5, 12, 42):
        assert required in injected_a
    # Contains at least one power-of-two boundary beyond {1}.
    assert any(
        val > 1 and ((val & (val - 1)) == 0 or ((val + 1) & val) == 0 or ((val - 1) & (val - 2)) == 0)
        for val in injected_a
    )
    assert len(injected_a) == len(set(injected_a))


def test_generate_perturbed_suite_and_paraphrase() -> None:
    paraphrased = paraphrase_prompt("Implement a function to compute `x + 1` and return it.", seed=4)
    assert "`x + 1`" in paraphrased
    assert paraphrased != "Implement a function to compute `x + 1` and return it."

    mutator = RedTeamEvalMutator()
    tasks = [
        {
            "id": "code_sum",
            "prompt": "Implement a function to compute list sum.",
            "code": "def list_sum(nums):\n    acc = 0\n    for x in nums:\n        acc += x\n    return acc\n",
            "test_inputs": [2, 4, 6],
        },
        {
            "id": "sexos_abi",
            "prompt": "Check register offset layout.",
            "register_spec": {"r0": 0, "r1": 8, "r2": 16},
        },
        {
            "id": "brief_only",
            "prompt": "Return verified invariant check.",
        },
    ]

    suite_1 = mutator.generate_perturbed_suite(tasks, seed=42)
    suite_2 = mutator.generate_perturbed_suite(tasks, seed=42)
    suite_diff = mutator.generate_perturbed_suite(tasks, seed=99)

    assert suite_1 == suite_2
    assert [t.digest for t in suite_1] != [t.digest for t in suite_diff]

    kinds = {t.mutation_kind for t in suite_1}
    assert kinds == {
        "ast_alpha_rename",
        "boundary_edge_inject",
        "register_offset_perturb",
        "prompt_paraphrase",
    }
    for mtask in suite_1:
        assert isinstance(mtask, MutatedEvalTask)
        assert len(mtask.digest) == 64


def test_gate_epoch_against_overfitting_rejects_memorizer_and_accepts_generalizer() -> None:
    mutator = RedTeamEvalMutator()
    locked_tasks = [
        {
            "id": "t_sum",
            "prompt": "Implement `add_two(a, b)` to return sum.",
            "code": "def add_two(a, b):\n    res = a + b\n    return res\n",
            "expected_invariant": "add_two(3,4)==7",
        },
        {
            "id": "t_mul",
            "prompt": "Implement `mul_two(a, b)` to return product.",
            "code": "def mul_two(a, b):\n    prod = a * b\n    return prod\n",
            "expected_invariant": "mul_two(3,4)==12",
        },
        {
            "id": "t_abi",
            "prompt": "Compute ABI layout offsets.",
            "register_spec": {"rax": 0, "rbx": 8, "rcx": 16},
            "expected_invariant": "rax<rbx<rcx",
        },
        {
            "id": "t_bounds",
            "prompt": "Check bounded clamp on numeric inputs.",
            "test_inputs": [1, 2, 3],
            "expected_invariant": "handles_int32_boundaries",
        },
    ]

    def memorizing_craft_eval(task: dict | MutatedEvalTask) -> bool:
        # Memorized LoRA shortcut: passes only when original symbol names or
        # exact locked ABI offsets / input lists are present verbatim.
        if isinstance(task, dict):
            return True
        if task.mutation_kind == "ast_alpha_rename":
            return "def add_two(" in task.mutated_code or "def mul_two(" in task.mutated_code
        if task.mutation_kind == "register_offset_perturb":
            layout = json.loads(task.mutated_code)
            return layout.get("rbx") == 8
        if task.mutation_kind == "boundary_edge_inject":
            vals = json.loads(task.mutated_code)
            return (2**31) - 1 not in vals
        return False

    rejected = mutator.gate_epoch_against_overfitting(memorizing_craft_eval, locked_tasks, seed=42)
    assert rejected["flip_allowed"] is False
    assert rejected["locked_pass_rate"] == pytest.approx(1.0)
    assert rejected["perturbed_pass_rate"] == pytest.approx(0.0)
    assert rejected["generalization_gap"] == pytest.approx(1.0)
    assert "blocked" in rejected["reason"]

    def generalizing_craft_eval(task: dict | MutatedEvalTask) -> bool:
        # Generalizing candidate verifies semantic behavior regardless of mutation.
        if isinstance(task, dict):
            return True
        if task.mutation_kind == "ast_alpha_rename":
            ns: dict = {}
            exec(task.mutated_code, ns)
            fn = next(
                v for k, v in ns.items()
                if callable(v) and k.startswith("fn_")
            )
            if task.original_id == "t_sum":
                return fn(3, 4) == 7
            return fn(3, 4) == 12
        if task.mutation_kind == "register_offset_perturb":
            layout = json.loads(task.mutated_code)
            return (
                layout["rax"] < layout["rbx"] < layout["rcx"]
                and all(v % 8 == 0 for v in layout.values())
            )
        if task.mutation_kind == "boundary_edge_inject":
            vals = json.loads(task.mutated_code)
            return all(isinstance(v, int) for v in vals) and (2**31) - 1 in vals
        return True

    accepted = mutator.gate_epoch_against_overfitting(generalizing_craft_eval, locked_tasks, seed=42)
    assert accepted["flip_allowed"] is True
    assert accepted["locked_pass_rate"] == pytest.approx(1.0)
    assert accepted["perturbed_pass_rate"] == pytest.approx(1.0)
    assert accepted["generalization_gap"] == pytest.approx(0.0)
    assert "allowed" in accepted["reason"]

    # Empty locked suite must fail closed.
    empty_gate = mutator.gate_epoch_against_overfitting(generalizing_craft_eval, [], seed=42)
    assert empty_gate["flip_allowed"] is False
