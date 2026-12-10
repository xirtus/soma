# SPDX-License-Identifier: GPL-3.0-or-later
"""Adversarial verifier mutation engine for hardening ``soma sleep`` against eval overfitting.

Procedurally perturbs held-out evaluation tasks before ``manifest.toml`` is
allowed to flip, blocking candidates that memorize locked eval identifiers,
ABI/register offset tables, or fixed happy-path inputs without generalizing.

Pure Python stdlib implementation (``ast``, ``re``, ``hashlib``, ``random``):
- :class:`MutatedEvalTask`: deterministic mutated task record with SHA-256 digest.
- :func:`ast_alpha_rename_python`: AST-based alpha-renaming of local Python
  function and variable identifiers while preserving semantics.
- :func:`perturb_register_layout`: aligned deterministic perturbation of
  register/struct offsets preserving strict monotonic ordering and alignment.
- :func:`inject_boundary_edge_cases`: adversarial numeric boundary injection.
- :func:`paraphrase_prompt`: deterministic regex-driven prompt paraphrasing.
- :class:`RedTeamEvalMutator`: suite generator and overfitting epoch gate.
"""
from __future__ import annotations

import ast
import builtins
import hashlib
import json
import keyword
import random
import re
from dataclasses import dataclass
from typing import Any, Callable, Literal

MutationKind = Literal[
    "ast_alpha_rename",
    "register_offset_perturb",
    "boundary_edge_inject",
    "prompt_paraphrase",
]

_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))
_KEYWORDS: frozenset[str] = frozenset(keyword.kwlist) | frozenset(
    getattr(keyword, "softkwlist", ())
)
_PRESERVED_DEFAULT: frozenset[str] = _BUILTIN_NAMES | _KEYWORDS | frozenset({"self", "cls"})

_PARAPHRASE_RULES: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\bimplement\b", re.IGNORECASE), ("write", "construct", "author")),
    (re.compile(r"\bcompute\b", re.IGNORECASE), ("calculate", "evaluate", "derive")),
    (re.compile(r"\breturn\b", re.IGNORECASE), ("yield", "produce", "output")),
    (re.compile(r"\bgiven\b", re.IGNORECASE), ("provided", "supplied with", "taking")),
    (re.compile(r"\bfunction\b", re.IGNORECASE), ("routine", "procedure", "callable")),
    (re.compile(r"\bcheck\b", re.IGNORECASE), ("verify", "validate", "assert")),
    (re.compile(r"\barray\b", re.IGNORECASE), ("sequence", "list", "vector")),
    (re.compile(r"\boffset\b", re.IGNORECASE), ("displacement", "byte offset", "slot index")),
)

_FRAMING_PREFIXES: tuple[str, ...] = (
    "Perturbed specification:",
    "Adversarial check variant:",
    "Rewritten task brief:",
    "Generalization probe:",
)


@dataclass
class MutatedEvalTask:
    """Single procedurally mutated evaluation task produced by :class:`RedTeamEvalMutator`."""

    original_id: str
    mutated_id: str
    mutation_kind: MutationKind
    mutated_prompt: str
    mutated_code: str
    expected_invariant: str
    seed: int
    digest: str


def _is_dunder(name: str) -> bool:
    return len(name) >= 4 and name.startswith("__") and name.endswith("__")


def _stable_seed(seed: int, *parts: str) -> int:
    h = hashlib.sha256(f"{seed}:{'|'.join(parts)}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


def _compute_digest(*parts: str) -> str:
    payload = "\x1f".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class _ScopeCollector(ast.NodeVisitor):
    """Collects locally bound identifiers, imported names, and all existing names."""

    def __init__(self) -> None:
        self.all_names: set[str] = set()
        self.imported_names: set[str] = set()
        self.class_and_method_names: set[str] = set()
        self.local_fn_names: set[str] = set()
        self.local_var_names: set[str] = set()
        self.fn_params: dict[str, set[str]] = {}
        self._in_class_body = False

    def _record_target(self, target: ast.AST) -> None:
        if isinstance(target, ast.Name):
            self.local_var_names.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._record_target(elt)
        elif isinstance(target, ast.Starred):
            self._record_target(target.value)

    def _collect_args(self, args: ast.arguments) -> set[str]:
        param_names: set[str] = set()
        for arg in (
            *args.posonlyargs,
            *args.args,
            *args.kwonlyargs,
            *(a for a in (args.vararg, args.kwarg) if a is not None),
        ):
            self.all_names.add(arg.arg)
            param_names.add(arg.arg)
            self.local_var_names.add(arg.arg)
        return param_names

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            bound = alias.asname if alias.asname else alias.name.split(".", 1)[0]
            self.imported_names.add(bound)
            self.all_names.add(bound)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name == "*":
                continue
            bound = alias.asname if alias.asname else alias.name
            self.imported_names.add(bound)
            self.all_names.add(bound)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.all_names.add(node.name)
        self.class_and_method_names.add(node.name)
        for base in node.bases:
            self.visit(base)
        for kw in node.keywords:
            self.visit(kw)
        for dec in node.decorator_list:
            self.visit(dec)
        prev = self._in_class_body
        self._in_class_body = True
        for stmt in node.body:
            if isinstance(stmt, ast.Assign):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        self.class_and_method_names.add(tgt.id)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                self.class_and_method_names.add(stmt.target.id)
            self.visit(stmt)
        self._in_class_body = prev

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.all_names.add(node.name)
        is_method = self._in_class_body
        if is_method:
            self.class_and_method_names.add(node.name)
        else:
            self.local_fn_names.add(node.name)

        params = self._collect_args(node.args)
        if not is_method:
            self.fn_params.setdefault(node.name, set()).update(params)

        for dec in node.decorator_list:
            self.visit(dec)
        for default in (*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)):
            self.visit(default)
        if node.returns is not None:
            self.visit(node.returns)

        prev = self._in_class_body
        self._in_class_body = False
        for stmt in node.body:
            self.visit(stmt)
        self._in_class_body = prev

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._collect_args(node.args)
        for default in (*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)):
            self.visit(default)
        self.visit(node.body)

    def visit_Name(self, node: ast.Name) -> None:
        self.all_names.add(node.id)
        if isinstance(node.ctx, (ast.Store, ast.Del)) and not self._in_class_body:
            self.local_var_names.add(node.id)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if not self._in_class_body:
            self._record_target(node.target)
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        self._record_target(node.target)
        self.generic_visit(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._record_target(node.target)
        self.generic_visit(node)

    def visit_comprehension(self, node: ast.comprehension) -> None:
        self._record_target(node.target)
        self.generic_visit(node)

    def visit_withitem(self, node: ast.withitem) -> None:
        if node.optional_vars is not None:
            self._record_target(node.optional_vars)
        self.generic_visit(node)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self._record_target(node.target)
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name is not None:
            self.all_names.add(node.name)
            self.local_var_names.add(node.name)
        self.generic_visit(node)

    def visit_Global(self, node: ast.Global) -> None:
        self.all_names.update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.all_names.update(node.names)

    def visit_MatchAs(self, node: ast.MatchAs) -> None:
        if node.name is not None:
            self.all_names.add(node.name)
            self.local_var_names.add(node.name)
        self.generic_visit(node)

    def visit_MatchStar(self, node: ast.MatchStar) -> None:
        if node.name is not None:
            self.all_names.add(node.name)
            self.local_var_names.add(node.name)

    def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
        if node.rest is not None:
            self.all_names.add(node.rest)
            self.local_var_names.add(node.rest)
        self.generic_visit(node)


class _AlphaRenamer(ast.NodeTransformer):
    """Applies deterministic alpha-renaming to AST nodes using a precomputed map."""

    def __init__(
        self,
        rename_map: dict[str, str],
        fn_params: dict[str, set[str]],
    ) -> None:
        self.rename_map = rename_map
        self.fn_params = fn_params

    def visit_Name(self, node: ast.Name) -> ast.Name:
        if node.id in self.rename_map:
            node.id = self.rename_map[node.id]
        return node

    def visit_arg(self, node: ast.arg) -> ast.arg:
        if node.arg in self.rename_map:
            node.arg = self.rename_map[node.arg]
        return self.generic_visit(node)  # type: ignore[return-value]

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        orig_name = node.name
        self.generic_visit(node)
        if orig_name in self.rename_map:
            node.name = self.rename_map[orig_name]
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        orig_name = node.name
        self.generic_visit(node)
        if orig_name in self.rename_map:
            node.name = self.rename_map[orig_name]
        return node

    def visit_Call(self, node: ast.Call) -> ast.Call:
        orig_fn = node.func.id if isinstance(node.func, ast.Name) else None
        self.generic_visit(node)
        if orig_fn is not None and orig_fn in self.fn_params:
            params = self.fn_params[orig_fn]
            for kw in node.keywords:
                if kw.arg is not None and kw.arg in params and kw.arg in self.rename_map:
                    kw.arg = self.rename_map[kw.arg]
        return node

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.ExceptHandler:
        if node.name is not None and node.name in self.rename_map:
            node.name = self.rename_map[node.name]
        return self.generic_visit(node)  # type: ignore[return-value]

    def visit_Global(self, node: ast.Global) -> ast.Global:
        node.names = [self.rename_map.get(n, n) for n in node.names]
        return node

    def visit_Nonlocal(self, node: ast.Nonlocal) -> ast.Nonlocal:
        node.names = [self.rename_map.get(n, n) for n in node.names]
        return node

    def visit_MatchAs(self, node: ast.MatchAs) -> ast.MatchAs:
        if node.name is not None and node.name in self.rename_map:
            node.name = self.rename_map[node.name]
        return self.generic_visit(node)  # type: ignore[return-value]

    def visit_MatchStar(self, node: ast.MatchStar) -> ast.MatchStar:
        if node.name is not None and node.name in self.rename_map:
            node.name = self.rename_map[node.name]
        return node

    def visit_MatchMapping(self, node: ast.MatchMapping) -> ast.MatchMapping:
        if node.rest is not None and node.rest in self.rename_map:
            node.rest = self.rename_map[node.rest]
        return self.generic_visit(node)  # type: ignore[return-value]


def ast_alpha_rename_python(source: str, seed: int = 0) -> tuple[str, dict[str, str]]:
    """Deterministically alpha-rename local Python function and variable identifiers.

    Builtins, keywords, dunders (``__...__``), imported names, and class/method
    interface names are preserved so the transformed code remains valid and
    semantically identical while defeating memorized identifier shortcuts.
    """
    tree = ast.parse(source)
    collector = _ScopeCollector()
    collector.visit(tree)

    preserved = (
        _PRESERVED_DEFAULT
        | collector.imported_names
        | collector.class_and_method_names
    )

    candidates = (collector.local_fn_names | collector.local_var_names) - preserved
    candidates = {name for name in candidates if not _is_dunder(name)}

    rename_map: dict[str, str] = {}
    used_new_names: set[str] = set()
    occupied = set(collector.all_names) | preserved

    for orig in sorted(candidates):
        prefix = "fn_" if orig in collector.local_fn_names else "v_"
        digest = hashlib.sha256(f"{seed}:{orig}".encode("utf-8")).hexdigest()[:6]
        candidate = f"{prefix}{digest}"
        counter = 0
        while (
            candidate == orig
            or candidate in occupied
            or candidate in used_new_names
            or keyword.iskeyword(candidate)
        ):
            candidate = f"{prefix}{digest}_{counter}"
            counter += 1
        used_new_names.add(candidate)
        rename_map[orig] = candidate

    if not rename_map:
        return ast.unparse(tree), {}

    transformed = _AlphaRenamer(rename_map, collector.fn_params).visit(tree)
    ast.fix_missing_locations(transformed)
    return ast.unparse(transformed), rename_map


def perturb_register_layout(
    spec: dict[str, int],
    seed: int = 0,
    alignment: int = 8,
) -> dict[str, int]:
    """Shift hardware/ABI register offsets by aligned deterministic deltas.

    Preserves strict monotonic ordering (and ties for aliased offsets) as well
    as ``alignment`` divisibility invariants, defeating memorized offset tables.
    """
    if alignment <= 0:
        raise ValueError(f"alignment must be positive, got {alignment}")
    if not spec:
        return {}

    rng = random.Random(seed)
    ordered_items = sorted(
        enumerate(spec.items()),
        key=lambda item: (item[1][1], item[0]),
    )

    assigned: dict[str, int] = {}
    prev_orig: int | None = None
    prev_out: int | None = None

    for _, (key, orig_val) in ordered_items:
        aligned_orig = ((orig_val + alignment - 1) // alignment) * alignment
        if prev_orig is None or prev_out is None:
            delta = rng.randint(1, 4) * alignment
            out_val = aligned_orig + delta
        elif orig_val == prev_orig:
            out_val = prev_out
        else:
            orig_gap = orig_val - prev_orig
            aligned_gap = max(
                alignment,
                ((orig_gap + alignment - 1) // alignment) * alignment,
            )
            extra = rng.randint(0, 3) * alignment
            out_val = max(prev_out + aligned_gap + extra, aligned_orig + alignment)
        assigned[key] = out_val
        prev_orig = orig_val
        prev_out = out_val

    return {key: assigned[key] for key in spec}


def inject_boundary_edge_cases(test_inputs: list[int], seed: int = 0) -> list[int]:
    """Inject adversarial numeric boundary values into ``test_inputs``.

    Always includes ``0``, ``-1``, ``1``, ``2**31 - 1``, and seeded power-of-two
    boundaries, returning a deduplicated deterministic list without mutating the input.
    """
    rng = random.Random(seed)
    core_boundaries = [0, -1, 1, (2**31) - 1]

    pow2_pool: list[int] = []
    for exp in (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 30, 31):
        val = 1 << exp
        pow2_pool.extend((val - 1, val, val + 1))
    pow2_pool.append(-(1 << 31))

    sample_count = min(6, len(pow2_pool))
    sampled_pow2 = rng.sample(pow2_pool, k=sample_count)

    injected = list(core_boundaries) + sampled_pow2
    rng.shuffle(injected)

    result: list[int] = []
    seen: set[int] = set()
    for val in [*test_inputs, *injected]:
        if val not in seen:
            seen.add(val)
            result.append(val)
    return result


def paraphrase_prompt(prompt: str, seed: int = 0) -> str:
    """Deterministically paraphrase a task prompt while preserving technical literals."""
    rng = random.Random(seed)
    text = prompt.strip()
    if not text:
        return ""

    # Protect inline backticked identifiers/expressions from lexical substitution.
    protected: list[str] = []

    def _mask(match: re.Match[str]) -> str:
        idx = len(protected)
        protected.append(match.group(0))
        return f"__CODE_SPAN_{idx}__"

    masked = re.sub(r"`[^`]+`", _mask, text)

    for pattern, replacements in _PARAPHRASE_RULES:
        def _sub(match: re.Match[str], choices: tuple[str, ...] = replacements) -> str:
            choice = rng.choice(choices)
            src = match.group(0)
            if src[:1].isupper():
                return choice[:1].upper() + choice[1:]
            return choice

        masked = pattern.sub(_sub, masked)

    for idx, literal in enumerate(protected):
        masked = masked.replace(f"__CODE_SPAN_{idx}__", literal)

    prefix = rng.choice(_FRAMING_PREFIXES)
    return f"{prefix} {masked}"


class RedTeamEvalMutator:
    """Generates procedurally mutated eval suites and gates epoch manifest flips."""

    def generate_perturbed_suite(
        self,
        tasks: list[dict[str, Any]],
        seed: int = 42,
    ) -> list[MutatedEvalTask]:
        """Apply AST renaming, register perturbation, boundary injection, and paraphrasing."""
        suite: list[MutatedEvalTask] = []

        for idx, task in enumerate(tasks):
            orig_id = str(task.get("id") or task.get("task_id") or f"task-{idx}")
            prompt = str(task.get("prompt") or "")
            code = task.get("code") or task.get("source") or task.get("reference_code") or ""
            reg_spec = (
                task.get("register_spec")
                or task.get("register_layout")
                or task.get("layout")
                or task.get("offsets")
            )
            test_inputs = (
                task.get("test_inputs")
                or task.get("inputs")
                or task.get("numeric_inputs")
            )
            base_invariant = str(
                task.get("expected_invariant")
                or task.get("invariant")
                or task.get("expected")
                or "semantic_equivalence"
            )

            emitted = False

            if isinstance(code, str) and code.strip():
                t_seed = _stable_seed(seed, str(idx), orig_id, "ast_alpha_rename")
                try:
                    mutated_code, rename_map = ast_alpha_rename_python(code, seed=t_seed)
                    paraphrased = paraphrase_prompt(prompt, seed=t_seed)
                    mutated_prompt = (
                        f"{paraphrased} [alpha_renamed_symbols={len(rename_map)}]"
                        if paraphrased
                        else f"alpha_renamed_symbols={len(rename_map)}"
                    )
                    invariant = f"{base_invariant};symbols={json.dumps(rename_map, sort_keys=True)}"
                    mutated_id = f"{orig_id}__ast_{t_seed & 0xFFFF:04x}"
                    suite.append(
                        MutatedEvalTask(
                            original_id=orig_id,
                            mutated_id=mutated_id,
                            mutation_kind="ast_alpha_rename",
                            mutated_prompt=mutated_prompt,
                            mutated_code=mutated_code,
                            expected_invariant=invariant,
                            seed=t_seed,
                            digest=_compute_digest(
                                orig_id,
                                mutated_id,
                                "ast_alpha_rename",
                                mutated_prompt,
                                mutated_code,
                                invariant,
                                str(t_seed),
                            ),
                        )
                    )
                    emitted = True
                except SyntaxError:
                    pass

            if isinstance(reg_spec, dict) and reg_spec:
                t_seed = _stable_seed(seed, str(idx), orig_id, "register_offset_perturb")
                alignment = int(task.get("alignment", 8))
                clean_spec = {str(k): int(v) for k, v in reg_spec.items()}
                perturbed = perturb_register_layout(clean_spec, seed=t_seed, alignment=alignment)
                layout_json = json.dumps(perturbed, sort_keys=True)
                paraphrased = paraphrase_prompt(prompt, seed=t_seed)
                mutated_prompt = (
                    f"{paraphrased} [perturbed_layout={layout_json}]"
                    if paraphrased
                    else f"perturbed_layout={layout_json}"
                )
                invariant = (
                    f"{base_invariant};monotonic_aligned_layout:alignment={alignment}"
                )
                mutated_id = f"{orig_id}__reg_{t_seed & 0xFFFF:04x}"
                suite.append(
                    MutatedEvalTask(
                        original_id=orig_id,
                        mutated_id=mutated_id,
                        mutation_kind="register_offset_perturb",
                        mutated_prompt=mutated_prompt,
                        mutated_code=layout_json,
                        expected_invariant=invariant,
                        seed=t_seed,
                        digest=_compute_digest(
                            orig_id,
                            mutated_id,
                            "register_offset_perturb",
                            mutated_prompt,
                            layout_json,
                            invariant,
                            str(t_seed),
                        ),
                    )
                )
                emitted = True

            if isinstance(test_inputs, (list, tuple)):
                t_seed = _stable_seed(seed, str(idx), orig_id, "boundary_edge_inject")
                numeric_inputs = [int(x) for x in test_inputs]
                injected = inject_boundary_edge_cases(numeric_inputs, seed=t_seed)
                inputs_json = json.dumps(injected)
                paraphrased = paraphrase_prompt(prompt, seed=t_seed)
                mutated_prompt = (
                    f"{paraphrased} [boundary_inputs={inputs_json}]"
                    if paraphrased
                    else f"boundary_inputs={inputs_json}"
                )
                mutated_code = code if isinstance(code, str) and code.strip() else inputs_json
                invariant = f"{base_invariant};boundary_coverage={inputs_json}"
                mutated_id = f"{orig_id}__bnd_{t_seed & 0xFFFF:04x}"
                suite.append(
                    MutatedEvalTask(
                        original_id=orig_id,
                        mutated_id=mutated_id,
                        mutation_kind="boundary_edge_inject",
                        mutated_prompt=mutated_prompt,
                        mutated_code=mutated_code,
                        expected_invariant=invariant,
                        seed=t_seed,
                        digest=_compute_digest(
                            orig_id,
                            mutated_id,
                            "boundary_edge_inject",
                            mutated_prompt,
                            mutated_code,
                            invariant,
                            str(t_seed),
                        ),
                    )
                )
                emitted = True

            if not emitted:
                t_seed = _stable_seed(seed, str(idx), orig_id, "prompt_paraphrase")
                mutated_prompt = paraphrase_prompt(prompt, seed=t_seed)
                mutated_code = str(code) if code else ""
                mutated_id = f"{orig_id}__para_{t_seed & 0xFFFF:04x}"
                suite.append(
                    MutatedEvalTask(
                        original_id=orig_id,
                        mutated_id=mutated_id,
                        mutation_kind="prompt_paraphrase",
                        mutated_prompt=mutated_prompt,
                        mutated_code=mutated_code,
                        expected_invariant=base_invariant,
                        seed=t_seed,
                        digest=_compute_digest(
                            orig_id,
                            mutated_id,
                            "prompt_paraphrase",
                            mutated_prompt,
                            mutated_code,
                            base_invariant,
                            str(t_seed),
                        ),
                    )
                )

        return suite

    @staticmethod
    def _coerce_passed(outcome: Any) -> bool:
        if isinstance(outcome, dict):
            return bool(outcome.get("passed", outcome.get("pass", outcome.get("ok", False))))
        return bool(outcome)

    def gate_epoch_against_overfitting(
        self,
        candidate_eval_fn: Callable[[dict[str, Any] | MutatedEvalTask], Any],
        locked_tasks: list[dict[str, Any]],
        *,
        min_locked_pass: float = 0.80,
        min_perturbed_pass: float = 0.70,
        max_generalization_gap: float = 0.20,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Evaluate candidate on both locked and perturbed suites to block eval memorization."""
        if not locked_tasks:
            return {
                "flip_allowed": False,
                "locked_pass_rate": 0.0,
                "perturbed_pass_rate": 0.0,
                "generalization_gap": 0.0,
                "locked_count": 0,
                "perturbed_count": 0,
                "reason": "empty locked_tasks suite: manifest.toml flip blocked",
            }

        perturbed_suite = self.generate_perturbed_suite(locked_tasks, seed=seed)

        locked_passed = sum(
            1 for task in locked_tasks if self._coerce_passed(candidate_eval_fn(task))
        )
        perturbed_passed = sum(
            1 for task in perturbed_suite if self._coerce_passed(candidate_eval_fn(task))
        )

        locked_pass_rate = locked_passed / len(locked_tasks)
        perturbed_pass_rate = (
            perturbed_passed / len(perturbed_suite) if perturbed_suite else 0.0
        )
        generalization_gap = max(0.0, locked_pass_rate - perturbed_pass_rate)

        reasons: list[str] = []
        if locked_pass_rate < min_locked_pass:
            reasons.append(
                f"locked_pass_rate={locked_pass_rate:.3f} < min_locked_pass={min_locked_pass:.3f}"
            )
        if perturbed_pass_rate < min_perturbed_pass:
            reasons.append(
                f"perturbed_pass_rate={perturbed_pass_rate:.3f} < min_perturbed_pass={min_perturbed_pass:.3f}"
            )
        if generalization_gap > max_generalization_gap:
            reasons.append(
                f"generalization_gap={generalization_gap:.3f} > max_generalization_gap={max_generalization_gap:.3f} (eval overfitting detected)"
            )

        flip_allowed = len(reasons) == 0
        reason = (
            "bounded generalization verified: manifest.toml flip allowed"
            if flip_allowed
            else "manifest.toml flip blocked: " + "; ".join(reasons)
        )

        return {
            "flip_allowed": flip_allowed,
            "locked_pass_rate": locked_pass_rate,
            "perturbed_pass_rate": perturbed_pass_rate,
            "generalization_gap": generalization_gap,
            "locked_count": len(locked_tasks),
            "perturbed_count": len(perturbed_suite),
            "reason": reason,
        }
