"""Jaxpr structural checks that run on CPU without needing a GPU to reproduce XLA fusion bugs.

Under ``jax.jit``, JAX's default JVP rule for ``reduce_min`` and ``reduce_max`` selects entries
equal to the reduced extremum (``eq(operand, reshape(ans, ...))``) and divides by their count.
When XLA computes ``operand`` twice in separate fusions with different rounding, no entry equals
``ans`` and the rule evaluates ``0 / 0``, producing ``NaN`` gradients (``jax-ml/jax#41706``,
``jax-ml/jax#43431``). Because whether the failure manifests depends on backend fusion decisions,
a CPU test can pass even while a GPU build returns ``NaN``.

:func:`find_minmax_equality_gradients` walks a traced jaxpr (recursing into nested ``jit``,
``pjit``, ``remat2``/``checkpoint``, ``scan``, ``cond``, ``while``, and custom-AD sub-jaxprs
with inter-procedural backward liveness) and reports every live ``eq`` equation that compares a
``reduce_min`` or ``reduce_max`` result against its reduced operand and that the jaxpr's output
depends on. Dead comparisons emitted for ``stop_gradient`` scaling maxima (such as
:func:`substrax.math.pow2_divisor`) are excluded. :func:`assert_no_minmax_equality_gradients`
traces ``jax.grad`` (and optionally ``jax.grad(jax.jit(...))``) for a callable and fails with
every finding.

This module imports ``jax``, so :mod:`substrax.testing` does not import it.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeGuard

import jax
from jax.extend.core import DropVar, Jaxpr, JaxprEqn, jaxprs_in_params, Var


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")
_WHILE_SUB_JAXPR_COUNT = 2
_DIRECT_CALL_PRIMS = frozenset({"pjit", "jit", "call", "closed_call", "remat2", "checkpoint"})
_VIEW_PRIMS = frozenset(
    {
        "reshape",
        "broadcast_in_dim",
        "squeeze",
        "transpose",
        "slice",
        "dynamic_slice",
        "convert_element_type",
        "copy",
        "device_put",
        "sharding_constraint",
    }
)

_LivenessMemo = dict[tuple[int, frozenset[int]], tuple[frozenset[int], list[frozenset[int]]]]
_OriginSet = frozenset[tuple[Literal["reduce_min", "reduce_max"], Var | None]]
_SubEntry = tuple[Jaxpr, str, str]


@dataclass(frozen=True, slots=True)
class MinMaxEqualityGradient:
    """One live ``eq`` equation comparing a ``reduce_min``/``reduce_max`` result to its operand.

    Attributes:
        primitive: Either ``"reduce_min"`` or ``"reduce_max"``.
        equation: Plain-text representation of the live ``eq`` equation.
        context: Tuple of enclosing sub-jaxpr labels from outer to inner.
    """

    primitive: Literal["reduce_min", "reduce_max"]
    equation: str
    context: tuple[str, ...] = ()


class _HasJaxpr(Protocol):
    """Structural protocol matching ``ClosedJaxpr`` without importing ``jax._src``."""

    @property
    def jaxpr(self) -> Jaxpr:
        """Return the wrapped :class:`jax.extend.core.Jaxpr`."""
        ...


def _is_live_var(atom: object) -> TypeGuard[Var]:
    """Return ``True`` for a non-dropped :class:`jax.extend.core.Var`."""
    return isinstance(atom, Var) and not isinstance(atom, DropVar)


def _strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences from JAX's pretty-printed equation text."""
    return _ANSI_ESCAPE_RE.sub("", text)


def _unwrap_jaxpr(obj: Jaxpr | _HasJaxpr) -> Jaxpr:
    """Return the underlying :class:`jax.extend.core.Jaxpr`."""
    return obj if isinstance(obj, Jaxpr) else obj.jaxpr


def _as_jaxpr(obj: object) -> Jaxpr | None:
    """Extract a :class:`jax.extend.core.Jaxpr` from ``Jaxpr`` or ``ClosedJaxpr`` objects."""
    if isinstance(obj, Jaxpr):
        return obj
    inner = getattr(obj, "jaxpr", None)
    return inner if isinstance(inner, Jaxpr) else None


def _var_shape(atom: object) -> tuple[int, ...] | None:
    """Return the shape of an atom's abstract value when defined."""
    aval = getattr(atom, "aval", None)
    shape = getattr(aval, "shape", None)
    return shape if isinstance(shape, tuple) else None


def _eqn_label(eqn: JaxprEqn) -> str:
    """Format a concise human-readable label for a nested sub-jaxpr equation."""
    name = eqn.params.get("name")
    if isinstance(name, str) and name:
        return f"{eqn.primitive.name}({name})"
    return str(eqn.primitive.name)


def _extract_direct_subs(eqn: JaxprEqn, label: str) -> list[_SubEntry]:
    """Extract direct-call sub-jaxpr for ``jit``/``pjit``/``remat2`` equations."""
    sub = _as_jaxpr(eqn.params.get("jaxpr") or eqn.params.get("call_jaxpr"))
    return [(sub, "direct", label)] if sub is not None else []


def _extract_cond_subs(eqn: JaxprEqn, _label: str) -> list[_SubEntry]:
    """Extract branch sub-jaxprs for ``cond`` equations."""
    branches = eqn.params.get("branches", ())
    return [
        (sub, "cond", f"cond[{i}]")
        for i, branch in enumerate(branches)
        if (sub := _as_jaxpr(branch)) is not None
    ]


def _extract_scan_subs(eqn: JaxprEqn, label: str) -> list[_SubEntry]:
    """Extract body sub-jaxpr for ``scan`` equations."""
    sub = _as_jaxpr(eqn.params.get("jaxpr"))
    return [(sub, "scan", label)] if sub is not None else []


def _extract_while_subs(eqn: JaxprEqn, _label: str) -> list[_SubEntry]:
    """Extract condition and body sub-jaxprs for ``while`` equations."""
    cond_sub = _as_jaxpr(eqn.params.get("cond_jaxpr"))
    body_sub = _as_jaxpr(eqn.params.get("body_jaxpr"))
    if cond_sub is not None and body_sub is not None:
        return [(cond_sub, "while_cond", "while.cond"), (body_sub, "while_body", "while.body")]
    return []


_SUB_EXTRACTORS: dict[str, Callable[[JaxprEqn, str], list[_SubEntry]]] = {
    **dict.fromkeys(_DIRECT_CALL_PRIMS, _extract_direct_subs),
    "cond": _extract_cond_subs,
    "scan": _extract_scan_subs,
    "while": _extract_while_subs,
}


def _sub_jaxprs(eqn: JaxprEqn) -> list[_SubEntry]:
    """Extract ``(sub_jaxpr, kind, label)`` tuples for nested jaxprs inside ``eqn``."""
    label = _eqn_label(eqn)
    extractor = _SUB_EXTRACTORS.get(eqn.primitive.name)
    if extractor is not None:
        extracted = extractor(eqn, label)
        if extracted:
            return extracted
    return [(sub, "generic", label) for sub in jaxprs_in_params(eqn.params)]


def _matching_shape_prefix(outer: Sequence[object], inner: Sequence[object]) -> int:
    """Count leading entries whose abstract shapes match between ``outer`` and ``inner``."""
    count = 0
    for outer_atom, inner_atom in zip(outer, inner, strict=True):
        if _var_shape(outer_atom) != _var_shape(inner_atom):
            break
        count += 1
    return count


def _scan_counts(eqn: JaxprEqn, sub: Jaxpr) -> tuple[int, int]:
    """Return ``(num_consts, num_carry)`` for a ``scan`` equation across JAX versions."""
    params = eqn.params
    if "num_consts" in params and "num_carry" in params:
        return int(params["num_consts"]), int(params["num_carry"])
    num_carry = _matching_shape_prefix(eqn.outvars, sub.outvars)
    num_non_xs = _matching_shape_prefix(eqn.invars, sub.invars)
    return max(0, num_non_xs - num_carry), num_carry


def _scan_live_io(
    eqn: JaxprEqn,
    sub: Jaxpr,
    live_outs: frozenset[int],
    memo: _LivenessMemo,
) -> tuple[frozenset[int], frozenset[int]]:
    """Compute fixed-point live outputs and live invar indices for a ``scan`` body."""
    num_consts, num_carry = _scan_counts(eqn, sub)
    sub_outs = set(live_outs)
    while True:
        sub_live_in, _ = _analyze_liveness(sub, frozenset(sub_outs), memo)
        carry_needed = {
            c for c in range(num_carry) if (num_consts + c) in sub_live_in and c not in sub_outs
        }
        if not carry_needed:
            return frozenset(sub_outs), sub_live_in
        sub_outs.update(carry_needed)


def _while_body_fixpoint(
    body_sub: Jaxpr,
    body_nconsts: int,
    seed_outs: set[int],
    memo: _LivenessMemo,
) -> tuple[frozenset[int], frozenset[int]]:
    """Compute fixed-point live carry outputs and live invars of a ``while`` body."""
    body_outs = set(seed_outs)
    while True:
        body_live_in, _ = _analyze_liveness(body_sub, frozenset(body_outs), memo)
        newly_live = {
            k - body_nconsts
            for k in body_live_in
            if k >= body_nconsts and (k - body_nconsts) not in body_outs
        }
        if not newly_live:
            return frozenset(body_outs), body_live_in
        body_outs.update(newly_live)


def _while_live_io(
    eqn: JaxprEqn,
    cond_sub: Jaxpr,
    body_sub: Jaxpr,
    live_outs: frozenset[int],
    memo: _LivenessMemo,
) -> tuple[frozenset[int], frozenset[int]]:
    """Compute live body outputs and live outer invar indices for a ``while`` loop."""
    cond_nconsts = int(eqn.params.get("cond_nconsts", 0))
    body_nconsts = int(eqn.params.get("body_nconsts", 0))
    cond_live_in, _ = _analyze_liveness(cond_sub, frozenset({0}), memo)
    seed_outs = set(live_outs) | {k - cond_nconsts for k in cond_live_in if k >= cond_nconsts}
    body_outs, body_live_in = _while_body_fixpoint(body_sub, body_nconsts, seed_outs, memo)
    carry_offset = cond_nconsts + body_nconsts
    outer_live = {k for k in cond_live_in if k < cond_nconsts}
    outer_live.update(cond_nconsts + k for k in body_live_in if k < body_nconsts)
    outer_live.update(carry_offset + c for c in body_outs)
    return body_outs, frozenset(outer_live)


def _cond_live_invars(
    eqn: JaxprEqn,
    subs: list[_SubEntry],
    live_outs: frozenset[int],
    memo: _LivenessMemo,
) -> frozenset[int]:
    """Compute live outer invar indices for a ``cond`` equation across all branches."""
    live_in: set[int] = {0} if eqn.invars else set()
    for sub, _, _ in subs:
        if len(sub.outvars) == len(eqn.outvars) and len(sub.invars) == len(eqn.invars) - 1:
            branch_live, _ = _analyze_liveness(sub, live_outs, memo)
            live_in.update(k + 1 for k in branch_live)
        else:
            return frozenset(range(len(eqn.invars)))
    return frozenset(live_in)


def _same_arity(eqn: JaxprEqn, sub: Jaxpr) -> bool:
    """Return ``True`` when ``sub`` and ``eqn`` have identical invar and outvar arity."""
    return len(sub.outvars) == len(eqn.outvars) and len(sub.invars) == len(eqn.invars)


def _equation_live_invars(
    eqn: JaxprEqn,
    live_outs: frozenset[int],
    memo: _LivenessMemo,
) -> frozenset[int]:
    """Return the indices of ``eqn.invars`` needed to compute ``live_outs``."""
    subs = _sub_jaxprs(eqn)
    if not subs:
        return frozenset(range(len(eqn.invars)))
    first_sub, kind, _ = subs[0]
    if kind == "direct" and _same_arity(eqn, first_sub):
        return _analyze_liveness(first_sub, live_outs, memo)[0]
    if kind == "cond":
        return _cond_live_invars(eqn, subs, live_outs, memo)
    if kind == "scan" and _same_arity(eqn, first_sub):
        return _scan_live_io(eqn, first_sub, live_outs, memo)[1]
    if kind == "while_cond" and len(subs) == _WHILE_SUB_JAXPR_COUNT:
        return _while_live_io(eqn, subs[0][0], subs[1][0], live_outs, memo)[1]
    return frozenset(range(len(eqn.invars)))


def _seed_live_vars(jaxpr: Jaxpr, live_out_indices: frozenset[int]) -> set[Var]:
    """Collect the non-dropped ``Var`` outputs selected by ``live_out_indices``."""
    live: set[Var] = set()
    for i in live_out_indices:
        if i < len(jaxpr.outvars):
            outvar = jaxpr.outvars[i]
            if _is_live_var(outvar):
                live.add(outvar)
    return live


def _mark_eqn_invars_live(
    eqn: JaxprEqn,
    outs: frozenset[int],
    live_vars: set[Var],
    memo: _LivenessMemo,
) -> None:
    """Add all live input variables of ``eqn`` into ``live_vars``."""
    for invar_idx in _equation_live_invars(eqn, outs, memo):
        if invar_idx < len(eqn.invars):
            invar = eqn.invars[invar_idx]
            if _is_live_var(invar):
                live_vars.add(invar)


def _analyze_liveness(
    jaxpr: Jaxpr,
    live_out_indices: frozenset[int],
    memo: _LivenessMemo,
) -> tuple[frozenset[int], list[frozenset[int]]]:
    """Inter-procedural backward liveness analysis over ``jaxpr``."""
    key = (id(jaxpr), live_out_indices)
    cached = memo.get(key)
    if cached is not None:
        return cached
    live_vars = _seed_live_vars(jaxpr, live_out_indices)
    eqn_live_outs: list[frozenset[int]] = [frozenset() for _ in jaxpr.eqns]
    for idx in range(len(jaxpr.eqns) - 1, -1, -1):
        eqn = jaxpr.eqns[idx]
        outs = frozenset(j for j, v in enumerate(eqn.outvars) if _is_live_var(v) and v in live_vars)
        if outs:
            eqn_live_outs[idx] = outs
            _mark_eqn_invars_live(eqn, outs, live_vars, memo)
    live_in = frozenset(k for k, v in enumerate(jaxpr.invars) if v in live_vars)
    result = (live_in, eqn_live_outs)
    memo[key] = result
    return result


def _match_eq_finding(
    eqn: JaxprEqn,
    origins: dict[Var, _OriginSet],
    root_alias: dict[Var, Var],
    context: tuple[str, ...],
) -> MinMaxEqualityGradient | None:
    """Return a finding if ``eqn`` compares ``reduce_min``/``reduce_max`` to its operand."""
    lhs, rhs = eqn.invars[0], eqn.invars[1]
    for candidate, other in ((lhs, rhs), (rhs, lhs)):
        if _is_live_var(candidate) and candidate in origins and _is_live_var(other):
            other_root = root_alias.get(other, other)
            for prim_name, op_root in origins[candidate]:
                if op_root is None or other_root == op_root:
                    return MinMaxEqualityGradient(
                        primitive=prim_name,
                        equation=_strip_ansi(str(eqn)),
                        context=context,
                    )
    return None


def _propagate_sub_taint(
    eqn_invars: Sequence[Any],
    sub_invars: Sequence[Var],
    origins: dict[Var, _OriginSet],
) -> dict[Var, _OriginSet]:
    """Map tainted caller invars into a sub-jaxpr's invars when arity matches."""
    if len(eqn_invars) != len(sub_invars):
        return {}
    sub_tainted: dict[Var, _OriginSet] = {}
    for outer_in, inner_in in zip(eqn_invars, sub_invars, strict=True):
        if _is_live_var(outer_in) and outer_in in origins:
            sub_tainted[inner_in] = frozenset((prim, None) for prim, _ in origins[outer_in])
    return sub_tainted


def _export_direct_origins(
    eqn: JaxprEqn,
    sub_out_origins: dict[int, _OriginSet],
    origins: dict[Var, _OriginSet],
) -> None:
    """Propagate extremum origins returned by a direct sub-jaxpr back to caller outvars."""
    for out_idx, origin_set in sub_out_origins.items():
        outer_var = eqn.outvars[out_idx]
        if _is_live_var(outer_var):
            origins[outer_var] = frozenset((p, None) for p, _ in origin_set)


def _recurse_one_sub(
    eqn: JaxprEqn,
    entry: _SubEntry,
    live_outs: frozenset[int],
    origins: dict[Var, _OriginSet],
    context: tuple[str, ...],
    memo: _LivenessMemo,
) -> list[MinMaxEqualityGradient]:
    """Recurse into one non-``while`` nested sub-jaxpr of ``eqn``."""
    sub, kind, label = entry
    sub_ctx = (*context, label)
    if kind == "direct" and len(sub.outvars) == len(eqn.outvars):
        tainted = _propagate_sub_taint(eqn.invars, sub.invars, origins)
        found, out_origins = _collect_findings(sub, live_outs, tainted, sub_ctx, memo)
        _export_direct_origins(eqn, out_origins, origins)
        return found
    if kind == "cond" and len(sub.outvars) == len(eqn.outvars):
        tainted = _propagate_sub_taint(eqn.invars[1:], sub.invars, origins)
        return _collect_findings(sub, live_outs, tainted, sub_ctx, memo)[0]
    if kind == "scan" and len(sub.outvars) == len(eqn.outvars):
        sub_outs, _ = _scan_live_io(eqn, sub, live_outs, memo)
        tainted = _propagate_sub_taint(eqn.invars, sub.invars, origins)
        return _collect_findings(sub, sub_outs, tainted, sub_ctx, memo)[0]
    all_outs = frozenset(i for i, v in enumerate(sub.outvars) if _is_live_var(v))
    return _collect_findings(sub, all_outs, {}, sub_ctx, memo)[0]


def _recurse_sub_jaxprs(
    eqn: JaxprEqn,
    live_outs: frozenset[int],
    origins: dict[Var, _OriginSet],
    context: tuple[str, ...],
    memo: _LivenessMemo,
) -> list[MinMaxEqualityGradient]:
    """Walk all live nested sub-jaxprs of ``eqn`` and update ``origins`` for direct calls."""
    subs = _sub_jaxprs(eqn)
    if not subs:
        return []
    if subs[0][1] == "while_cond" and len(subs) == _WHILE_SUB_JAXPR_COUNT:
        cond_sub, _, cond_label = subs[0]
        body_sub, _, body_label = subs[1]
        body_outs, _ = _while_live_io(eqn, cond_sub, body_sub, live_outs, memo)
        cond_f, _ = _collect_findings(cond_sub, frozenset({0}), {}, (*context, cond_label), memo)
        body_f, _ = _collect_findings(body_sub, body_outs, {}, (*context, body_label), memo)
        return cond_f + body_f
    findings: list[MinMaxEqualityGradient] = []
    for entry in subs:
        findings.extend(_recurse_one_sub(eqn, entry, live_outs, origins, context, memo))
    return findings


def _record_reduce_origin(
    eqn: JaxprEqn,
    origins: dict[Var, _OriginSet],
    root_alias: dict[Var, Var],
) -> None:
    """Record ``reduce_min``/``reduce_max`` provenance on the equation's output vars."""
    prim_lit: Literal["reduce_min", "reduce_max"] = (
        "reduce_min" if eqn.primitive.name == "reduce_min" else "reduce_max"
    )
    operand = eqn.invars[0]
    op_root = root_alias.get(operand, operand) if _is_live_var(operand) else None
    origin: _OriginSet = frozenset({(prim_lit, op_root)})
    for out in eqn.outvars:
        if _is_live_var(out):
            origins[out] = origin


def _propagate_view_origin(
    eqn: JaxprEqn,
    origins: dict[Var, _OriginSet],
    root_alias: dict[Var, Var],
) -> None:
    """Propagate root aliases and extremum provenance across view/cast primitives."""
    if not eqn.invars or not _is_live_var(src := eqn.invars[0]):
        return
    src_root = root_alias.get(src, src)
    src_origin = origins.get(src)
    for out in eqn.outvars:
        if _is_live_var(out):
            root_alias[out] = src_root
            if src_origin is not None:
                origins[out] = src_origin


def _update_forward_origins(
    eqn: JaxprEqn,
    origins: dict[Var, _OriginSet],
    root_alias: dict[Var, Var],
) -> None:
    """Update forward provenance tables for ``reduce_min``/``reduce_max`` and view primitives."""
    prim = eqn.primitive.name
    if prim in {"reduce_min", "reduce_max"}:
        _record_reduce_origin(eqn, origins, root_alias)
    elif prim in _VIEW_PRIMS:
        _propagate_view_origin(eqn, origins, root_alias)


def _live_out_origins(
    jaxpr: Jaxpr,
    live_out_indices: frozenset[int],
    origins: dict[Var, _OriginSet],
) -> dict[int, _OriginSet]:
    """Collect extremum provenance on live outputs of ``jaxpr``."""
    exported: dict[int, _OriginSet] = {}
    for i in live_out_indices:
        if i < len(jaxpr.outvars):
            outvar = jaxpr.outvars[i]
            if _is_live_var(outvar) and outvar in origins:
                exported[i] = origins[outvar]
    return exported


def _collect_findings(
    jaxpr: Jaxpr,
    live_out_indices: frozenset[int],
    tainted_in: dict[Var, _OriginSet],
    context: tuple[str, ...],
    memo: _LivenessMemo,
) -> tuple[list[MinMaxEqualityGradient], dict[int, _OriginSet]]:
    """Run backward liveness and forward extremum tracking over ``jaxpr``."""
    _, eqn_live_outs = _analyze_liveness(jaxpr, live_out_indices, memo)
    root_alias: dict[Var, Var] = {v: v for v in jaxpr.invars}
    origins: dict[Var, _OriginSet] = dict(tainted_in)
    findings: list[MinMaxEqualityGradient] = []

    for idx, eqn in enumerate(jaxpr.eqns):
        live_outs = eqn_live_outs[idx]
        if not live_outs:
            continue
        _update_forward_origins(eqn, origins, root_alias)
        if eqn.primitive.name == "eq":
            finding = _match_eq_finding(eqn, origins, root_alias, context)
            if finding is not None:
                findings.append(finding)
        findings.extend(_recurse_sub_jaxprs(eqn, live_outs, origins, context, memo))

    return findings, _live_out_origins(jaxpr, live_out_indices, origins)


def find_minmax_equality_gradients(
    jaxpr: Jaxpr | _HasJaxpr,
) -> list[MinMaxEqualityGradient]:
    """Find live ``eq`` equations comparing ``reduce_min``/``reduce_max`` results to their operands.

    Walks ``jaxpr`` and every live nested sub-jaxpr (``jit``/``pjit``, ``remat2``/``checkpoint``,
    ``scan``, ``cond``, ``while``, and custom-AD calls) using inter-procedural backward liveness
    from ``jaxpr.outvars`` so dead comparisons from ``stop_gradient`` scaling maxima are ignored.

    Args:
        jaxpr: A traced ``ClosedJaxpr`` (such as the return value of :func:`jax.make_jaxpr`) or
            :class:`jax.extend.core.Jaxpr`.

    Returns:
        List of :class:`MinMaxEqualityGradient` findings in traversal order; empty when no live
        equality-based extremum gradient is present.
    """
    inner = _unwrap_jaxpr(jaxpr)
    live_outs = frozenset(i for i, v in enumerate(inner.outvars) if _is_live_var(v))
    findings, _ = _collect_findings(inner, live_outs, {}, (), {})
    return findings


def assert_no_minmax_equality_gradients(
    fn: Callable[..., Any],
    *args: object,
    argnums: int | Sequence[int] = 0,
    check_jit: bool = True,
    what: str = "",
) -> None:
    """Assert that ``jax.grad(fn)`` (and ``jax.grad(jax.jit(fn))``) emits no live min/max ``eq``.

    Args:
        fn: Scalar-valued differentiable callable to inspect.
        *args: Example positional arguments passed to :func:`jax.make_jaxpr`.
        argnums: Positional argument index or indices differentiated by :func:`jax.grad`.
        check_jit: If ``True``, also inspect ``jax.grad(jax.jit(fn))`` in addition to
            ``jax.grad(fn)``.
        what: Optional human-readable label included in the failure message (defaults to
            ``getattr(fn, "__name__", repr(fn))``).

    Raises:
        AssertionError: If any traced gradient jaxpr contains a live ``eq`` against a
            ``reduce_min`` or ``reduce_max`` result.
    """
    label = what or getattr(fn, "__name__", repr(fn))
    traces: list[tuple[str, Callable[..., Any]]] = [("grad", jax.grad(fn, argnums=argnums))]
    if check_jit:
        traces.append(("grad(jit)", jax.grad(jax.jit(fn), argnums=argnums)))
    for trace_name, grad_fn in traces:
        findings = find_minmax_equality_gradients(jax.make_jaxpr(grad_fn)(*args))
        if findings:
            details = "; ".join(
                f"{item.primitive} ({'/'.join(item.context) or 'root'}): {item.equation}"
                for item in findings
            )
            msg = (
                f"{label} ({trace_name}) has {len(findings)} live equality-based min/max "
                f"gradient(s): {details}"
            )
            raise AssertionError(msg)


__all__ = [
    "MinMaxEqualityGradient",
    "assert_no_minmax_equality_gradients",
    "find_minmax_equality_gradients",
]
