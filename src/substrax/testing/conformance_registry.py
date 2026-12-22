"""Registry validation, pytest parametrization, and monotonic ratchets for NNX conformance.

Provides the shared harness layer for repositories adopting :mod:`substrax.testing.nnx_conformance`:

* :func:`build_conformance_params` constructs ``pytest.param`` entries with
  ``pytest.mark.xfail(strict=True, raises=pytest.RaisesExc(ConformanceError, match=...), ...)``
  and ``pytest.mark.skip`` for explicitly inapplicable checks.
* :func:`assert_conformance_registry_valid` verifies bidirectional ``module_classes(package)``
  completeness, disjointness from ``exempt``, AST discovery of nested ``<locals>`` modules and
  directories missing ``__init__.py``, and optional live-graph capability claims.
* :func:`conformance_inventory` and :func:`check_conformance_ratchet` provide a conflict-free
  two-way monotonic ratchet suitable for CI PR-diff checks against ``origin/main``.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from flax import nnx

from substrax.testing.nnx_conformance import (
    build_case,
    Case,
    CHECKS,
    ConformanceError,
    module_classes,
    validate_case_annotations,
)


def _imports_flax_nnx_module(tree: ast.Module) -> bool:
    """Return whether ``tree`` directly imports ``Module`` from ``flax.nnx``."""
    for node in tree.body:
        if (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.startswith("flax.nnx")
            and any(alias.name == "Module" and alias.asname is None for alias in node.names)
        ):
            return True
    return False


def _dotted_name(expr: ast.expr) -> str | None:
    """Return dotted attribute path for a simple name/attribute AST expression."""
    parts: list[str] = []
    cur: ast.expr = expr
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def _base_looks_like_nnx_module(base: ast.expr, *, bare_module_imported: bool) -> bool:
    """Return whether a class base AST node refers to ``flax.nnx.Module``."""
    target = base.value if isinstance(base, ast.Subscript) else base
    dotted = _dotted_name(target)
    if dotted in {"nnx.Module", "flax.nnx.Module"}:
        return True
    return bare_module_imported and dotted == "Module"


def _scan_file_for_nested_modules(py_file: Path, rel_module: str) -> list[str]:
    """Return qualified names of non-top-level ``nnx.Module`` subclasses in ``py_file``."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    bare_imported = _imports_flax_nnx_module(tree)
    found: list[str] = []

    def _visit(node: ast.AST, scope: list[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                _visit(child, [*scope, child.name, "<locals>"])
            elif isinstance(child, ast.ClassDef):
                next_scope = [*scope, child.name]
                if scope and any(
                    _base_looks_like_nnx_module(b, bare_module_imported=bare_imported)
                    for b in child.bases
                ):
                    found.append(f"{rel_module}.{'.'.join(next_scope)}")
                _visit(child, next_scope)
            else:
                _visit(child, scope)

    _visit(tree, [])
    return found


def discover_ast_coverage_gaps(package: ModuleType) -> tuple[list[str], list[str]]:
    """Inspect ``package`` source files for AST-visible blind spots of ``pkgutil.walk_packages``.

    Args:
        package: Imported top-level package whose ``__path__`` directories are scanned.

    Returns:
        Tuple ``(nested_modules, missing_init_dirs)`` listing qualified names of function-local
        ``nnx.Module`` subclasses invisible to ``module_classes`` and subdirectories containing
        ``.py`` files without an ``__init__.py``.
    """
    if not hasattr(package, "__path__"):
        return [], []
    nested: list[str] = []
    missing_init: set[str] = set()
    for root_str in package.__path__:
        root = Path(root_str)
        if not root.is_dir():
            continue
        for py_file in sorted(root.rglob("*.py")):
            rel_parts = py_file.relative_to(root).parts
            if any(part == "__pycache__" for part in rel_parts):
                continue
            _record_missing_inits(root, py_file.parent, package.__name__, missing_init)
            mod_parts = [package.__name__, *rel_parts[:-1]]
            if py_file.stem != "__init__":
                mod_parts.append(py_file.stem)
            nested.extend(_scan_file_for_nested_modules(py_file, ".".join(mod_parts)))
    return sorted(set(nested)), sorted(missing_init)


def _record_missing_inits(
    root: Path, directory: Path, package_name: str, missing_init: set[str]
) -> None:
    """Record any intermediate directory under ``root`` that lacks ``__init__.py``."""
    cur = directory
    while cur != root:
        if not (cur / "__init__.py").exists():
            rel = ".".join((package_name, *cur.relative_to(root).parts))
            missing_init.add(rel)
        cur = cur.parent


def _class_key(case_name: str) -> str:
    """Strip an optional ``#variant`` suffix from a case name to recover the class key."""
    return case_name.split("#", 1)[0]


def _check_live_batch_norm_claim(
    case_name: str,
    case: Case,
    errors: list[str],
) -> None:
    """Verify a built module containing ``nnx.BatchNorm`` claims ``has_batch_stats``."""
    if case.has_batch_stats:
        return
    module, _ = build_case(case)
    has_bn = any(isinstance(node, nnx.BatchNorm) for _, node in nnx.iter_graph(module))
    if has_bn:
        errors.append(
            f"{case_name}: module contains nnx.BatchNorm but Case.has_batch_stats is False"
        )


def assert_conformance_registry_valid(
    package: ModuleType,
    cases: Mapping[str, Case],
    *,
    exempt: Iterable[str] = (),
    allowed_nested: Iterable[str] = (),
    allowed_missing_init: Iterable[str] = (),
    check_live_claims: bool = False,
) -> None:
    """Validate completeness, disjointness, and hygiene of a repository's conformance registry.

    Args:
        package: Package whose concrete ``nnx.Module`` subclasses define the denominator.
        cases: Mapping from case names (``"<module>.<qualname>"`` or ``"...#variant"``) to
            :class:`Case` definitions.
        exempt: Qualified class names explicitly exempted from conformance cases.
        allowed_nested: Qualified function-local ``nnx.Module`` names explicitly acknowledged.
        allowed_missing_init: Package-relative directories without ``__init__.py`` explicitly
            acknowledged (for example non-module utility folders).
        check_live_claims: When ``True``, builds each case and verifies ``nnx.BatchNorm``
            submodules are paired with ``Case.has_batch_stats=True``.

    Raises:
        ConformanceError: If any class is uncovered, unknown, duplicated across ``cases`` and
            ``exempt``, fails AST discovery checks, or violates a case/live-claim invariant.
    """
    errors: list[str] = []
    classes = set(module_classes(package))
    covered = {_class_key(name) for name in cases}
    exempt_set = set(exempt)
    _collect_class_set_errors(classes, covered, exempt_set, errors)
    _collect_case_validation_errors(cases, check_live_claims, errors)
    _collect_ast_gap_errors(package, set(allowed_nested), set(allowed_missing_init), errors)
    if errors:
        raise ConformanceError("Conformance registry validation failed:\n- " + "\n- ".join(errors))


def _collect_class_set_errors(
    classes: set[str],
    covered: set[str],
    exempt_set: set[str],
    errors: list[str],
) -> None:
    """Check bidirectional completeness and disjointness across classes, cases, and exempt."""
    uncovered = sorted(classes - covered - exempt_set)
    if uncovered:
        errors.append(f"uncovered concrete nnx.Module classes: {uncovered}")
    overlap = sorted(covered & exempt_set)
    if overlap:
        errors.append(f"classes listed in both cases and exempt: {overlap}")
    stale = sorted((covered | exempt_set) - classes)
    if stale:
        errors.append(f"cases or exemptions naming no concrete class in package: {stale}")


def _collect_case_validation_errors(
    cases: Mapping[str, Case],
    check_live_claims: bool,
    errors: list[str],
) -> None:
    """Validate annotations and optional live-graph claims for every registered case."""
    for name, case in cases.items():
        try:
            validate_case_annotations(case)
        except (TypeError, ValueError) as exc:
            errors.append(f"{name}: {exc}")
        if check_live_claims:
            _check_live_batch_norm_claim(name, case, errors)


def _collect_ast_gap_errors(
    package: ModuleType,
    allowed_nested: set[str],
    allowed_missing_init: set[str],
    errors: list[str],
) -> None:
    """Check AST-discovered nested ``nnx.Module`` classes and missing ``__init__.py`` dirs."""
    nested, missing_init = discover_ast_coverage_gaps(package)
    unexpected_nested = sorted(set(nested) - allowed_nested)
    if unexpected_nested:
        errors.append(
            f"nested <locals> nnx.Module classes invisible to module_classes: {unexpected_nested}"
        )
    stale_nested = sorted(allowed_nested - set(nested))
    if stale_nested:
        errors.append(f"stale allowed_nested entries: {stale_nested}")
    unexpected_dirs = sorted(set(missing_init) - allowed_missing_init)
    if unexpected_dirs:
        errors.append(
            f"directories with .py files lacking __init__.py (skipped by walk_packages): "
            f"{unexpected_dirs}"
        )
    stale_dirs = sorted(allowed_missing_init - set(missing_init))
    if stale_dirs:
        errors.append(f"stale allowed_missing_init entries: {stale_dirs}")


def build_conformance_params(cases: Mapping[str, Case]) -> list[Any]:
    """Build ``pytest.param`` entries for every applicable ``(case, check)`` pair.

    Entries listed in :attr:`Case.expectations.not_applicable` are marked with ``pytest.mark.skip``;
    entries listed in :attr:`Case.expectations.expected_failures` are marked with
    ``pytest.mark.xfail(strict=True, raises=pytest.RaisesExc(ConformanceError, match=...), ...)``.

    Args:
        cases: Mapping from case name to :class:`Case`.

    Returns:
        Sorted list of ``pytest.param(name, case, check, id=..., marks=...)`` objects.
    """
    params: list[Any] = []
    for name in sorted(cases):
        case = cases[name]
        validate_case_annotations(case)
        for check_name in sorted(CHECKS):
            _, applies = CHECKS[check_name]
            if not applies(case):
                continue
            marks = _marks_for_check(case, check_name)
            params.append(
                pytest.param(name, case, check_name, id=f"{name}[{check_name}]", marks=marks)
            )
    return params


def _marks_for_check(case: Case, check_name: str) -> tuple[Any, ...]:
    """Return pytest marks for a single ``(case, check_name)`` pair."""
    exp = case.expectations
    if check_name in exp.not_applicable:
        return (pytest.mark.skip(reason=exp.not_applicable[check_name]),)
    failure = exp.expected_failures.get(check_name)
    if failure is not None:
        raises_spec = (
            pytest.RaisesExc(ConformanceError, match=failure.match)
            if failure.match is not None
            else ConformanceError
        )
        return (
            pytest.mark.xfail(
                strict=True,
                raises=raises_spec,
                reason=f"[{failure.issue}] {failure.reason}",
            ),
        )
    return ()


def conformance_inventory(
    cases: Mapping[str, Case],
    *,
    exempt: Iterable[str] = (),
) -> dict[str, list[str]]:
    """Build a deterministic inventory of expected failures, skips, and exemptions.

    Args:
        cases: Mapping from case name to :class:`Case`.
        exempt: Qualified class names exempted from conformance.

    Returns:
        Dictionary with sorted ``"expected_failures"``, ``"not_applicable"``, and ``"exempt"``
        string lists suitable for JSON serialization in CI PR-diff ratchets.
    """
    xfails = sorted(
        f"{name}::{check}"
        for name, case in cases.items()
        for check in case.expectations.expected_failures
    )
    skips = sorted(
        f"{name}::{check}"
        for name, case in cases.items()
        for check in case.expectations.not_applicable
    )
    return {
        "expected_failures": xfails,
        "not_applicable": skips,
        "exempt": sorted(set(exempt)),
    }


def check_conformance_ratchet(
    base_inventory: Mapping[str, Iterable[str]],
    head_inventory: Mapping[str, Iterable[str]],
) -> None:
    """Enforce a monotonic no-growth ratchet between a base and head conformance inventory.

    Args:
        base_inventory: Inventory extracted from the merge-base commit.
        head_inventory: Inventory extracted from the PR head commit.

    Raises:
        ConformanceError: If ``head_inventory`` adds any entry to ``"expected_failures"``,
            ``"not_applicable"``, or ``"exempt"`` that was absent in ``base_inventory``.
    """
    additions: list[str] = []
    for bucket in ("expected_failures", "not_applicable", "exempt"):
        added = sorted(set(head_inventory.get(bucket, ())) - set(base_inventory.get(bucket, ())))
        if added:
            additions.append(f"new {bucket} ({len(added)}): {added}")
    if additions:
        raise ConformanceError(
            "Conformance ratchet violation (baseline may only shrink):\n- " + "\n- ".join(additions)
        )


__all__ = [
    "assert_conformance_registry_valid",
    "build_conformance_params",
    "check_conformance_ratchet",
    "conformance_inventory",
    "discover_ast_coverage_gaps",
]
