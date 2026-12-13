# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Family-agnostic structural helpers for Triton kernel ASTs.

This module is the structural-analysis companion of :mod:`facts` (design doc
section 4.2/4.3): every runtime-policy family (MM today, VV/CV/Reduce later)
proves its kernel contract from the parsed DSL.  The helpers here own the
vocabulary every such proof shares — ``tl``-call recognition, single-function
extraction, SSA-like assignment maps, call-argument access, pointer-base
tracing and expression dependency — and contain no family vocabulary at all.

Family-specific matchers live in their own modules and must fail closed
(return ``None``) on any ambiguity instead of raising.
"""

from __future__ import annotations

import ast
from typing import Mapping, Optional


def is_tl_call(node: ast.AST, name: str) -> bool:
    """Return whether *node* is a ``tl.<name>(...)`` call."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "tl"
        and node.func.attr == name
    )


def single_function_ast(parsed_ast: ast.AST) -> Optional[ast.AST]:
    """Return the kernel function behind a parsed module or function AST."""
    if isinstance(parsed_ast, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return parsed_ast
    if not isinstance(parsed_ast, ast.Module):
        return None
    functions = [
        node for node in parsed_ast.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    return functions[0] if len(functions) == 1 else None


def assignment_map(func_ast: ast.AST) -> dict[str, Optional[ast.AST]]:
    """Map local names to their single assigned expression.

    A name that is assigned more than once maps to ``None`` (ambiguous), and
    consumers treat ``None`` as "cannot prove anything about this name".  This
    is the same fail-closed convention every structural matcher uses.
    """
    assignments = {}
    for node in ast.walk(func_ast):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                assignments[target.id] = (
                    node.value if target.id not in assignments else None
                )
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.value is not None:
                assignments[node.target.id] = (
                    node.value if node.target.id not in assignments else None
                )
    return assignments


def call_argument(call: ast.Call, position: int, keyword: str) -> Optional[ast.AST]:
    """Return the *position*-th positional or *keyword* argument of *call*."""
    if len(call.args) > position:
        return call.args[position]
    for item in call.keywords:
        if item.arg == keyword:
            return item.value
    return None


def pointer_bases(
    expr: ast.AST,
    assignments: Mapping[str, Optional[ast.AST]],
    runtime_names: frozenset[str],
    active: frozenset[str] = frozenset(),
) -> frozenset[str]:
    """Find the kernel pointer used as the additive base of a load address.

    Offset/stride expressions are intentionally not searched through multiply,
    divide or subscript nodes. If an address has more than one possible runtime
    base, callers must reject the kernel: the family cannot prove which tensor
    the address belongs to.
    """
    if isinstance(expr, ast.Name):
        if expr.id in active:
            return frozenset()
        if expr.id in assignments:
            assigned = assignments[expr.id]
            if assigned is None:
                return frozenset()
            return pointer_bases(
                assigned,
                assignments,
                runtime_names,
                active | {expr.id},
            )
        return frozenset((expr.id,)) if expr.id in runtime_names else frozenset()

    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return pointer_bases(expr.left, assignments, runtime_names, active) | pointer_bases(
            expr.right, assignments, runtime_names, active
        )

    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Sub):
        right_bases = pointer_bases(expr.right, assignments, runtime_names, active)
        if right_bases:
            return frozenset()
        return pointer_bases(expr.left, assignments, runtime_names, active)

    if is_tl_call(expr, "make_block_ptr"):
        base = call_argument(expr, 0, "base")
        if base is not None:
            return pointer_bases(base, assignments, runtime_names, active)

    return frozenset()


def expression_depends_on(
    expr: ast.AST,
    target: ast.AST,
    assignments: Mapping[str, Optional[ast.AST]],
    active: frozenset[str] = frozenset(),
    dependent_names: frozenset[str] = frozenset(),
) -> bool:
    """Return whether *expr* transitively depends on the *target* AST node.

    Local names are resolved through the single-assignment map; ambiguous or
    missing assignments simply stop that path, which keeps every consumer
    fail-closed by construction.
    """
    if expr is target:
        return True
    if isinstance(expr, ast.Name) and expr.id in dependent_names:
        return True
    if isinstance(expr, ast.Name) and expr.id not in active:
        assigned = assignments.get(expr.id)
        if assigned is not None and expression_depends_on(
            assigned,
            target,
            assignments,
            active | {expr.id},
            dependent_names,
        ):
            return True
    return any(
        expression_depends_on(
            child,
            target,
            assignments,
            active,
            dependent_names,
        )
        for child in ast.iter_child_nodes(expr)
    )


#: tl.* operators that fold the whole iteration space into a scalar per
#: program (tensor -> scalar reductions).  Flat pointwise kernels must not
#: contain any of them; the flat reduce family allows exactly one.
REDUCTION_OPERATOR_ATTRS = frozenset({
    "sum",
    "max",
    "min",
    "prod",
    "argmax",
    "argmin",
    "xor_sum",
    "any",
    "all",
})

#: tl.* scan/reduce operators that map tensor -> tensor across the iteration
#: space.  Their presence means the iteration space is not a flat pointwise
#: or scalar-reduce form; both families reject them.
SCAN_OPERATOR_ATTRS = frozenset({
    "reduce",
    "cumsum",
    "cumprod",
    "associative_scan",
})


def dot_operand_pointer(
    expr: ast.AST,
    assignments: Mapping[str, Optional[ast.AST]],
    runtime_names: frozenset[str],
    active: frozenset[str] = frozenset(),
) -> Optional[str]:
    """Find the kernel tensor feeding a ``tl.dot`` operand expression.

    Traces through strict single assignments, ``tl.load`` addresses,
    dtype-conversion ``.to(...)`` calls and ``tl.trans``/``tl.transpose``.
    Anything else (arithmetic on two tensors, ambiguous assignments) returns
    ``None`` so callers reject the kernel fail-closed.
    """
    if isinstance(expr, ast.Name):
        if expr.id in active:
            return None
        if expr.id not in assignments:
            return None
        assigned = assignments[expr.id]
        if assigned is None:
            return None
        return dot_operand_pointer(
            assigned,
            assignments,
            runtime_names,
            active | {expr.id},
        )

    if is_tl_call(expr, "load"):
        pointer = call_argument(expr, 0, "pointer")
        if pointer is None:
            return None
        bases = pointer_bases(pointer, assignments, runtime_names, active)
        return next(iter(bases)) if len(bases) == 1 else None

    if isinstance(expr, ast.Call):
        is_method_to = (
            isinstance(expr.func, ast.Attribute)
            and expr.func.attr == "to"
            and not (
                isinstance(expr.func.value, ast.Name)
                and expr.func.value.id == "tl"
            )
        )
        if is_method_to:
            return dot_operand_pointer(
                expr.func.value,
                assignments,
                runtime_names,
                active,
            )
        if is_tl_call(expr, "trans") or is_tl_call(expr, "transpose"):
            wrapped = call_argument(expr, 0, "input")
            if wrapped is not None:
                return dot_operand_pointer(
                    wrapped,
                    assignments,
                    runtime_names,
                    active,
                )

    return None


def depends_on_arange(
    expr: ast.AST,
    assignments: Mapping[str, Optional[ast.AST]],
    active: frozenset[str] = frozenset(),
) -> bool:
    """Return whether *expr* is derived from a ``tl.arange`` result.

    The caller guarantees the kernel contains exactly one ``tl.arange``, so
    "derived from an arange" identifies the offset space without comparing
    node identity.  Ambiguous assignments stop the trace, keeping every
    caller fail-closed by construction.
    """
    if is_tl_call(expr, "arange"):
        return True
    if isinstance(expr, ast.Name):
        if expr.id in active:
            return False
        assigned = assignments.get(expr.id)
        if assigned is None:
            return False
        return depends_on_arange(assigned, assignments, active | {expr.id})
    return any(
        depends_on_arange(child, assignments, active)
        for child in ast.iter_child_nodes(expr)
    )


def extent_bound_names(
    func_ast: ast.AST,
    assignments: Mapping[str, Optional[ast.AST]],
) -> frozenset[str]:
    """Collect runtime names that bound the arange-derived offset space.

    Only single ``<``/``>`` comparisons between an arange-derived offset
    expression and a plain name count, mirroring the canonical
    ``mask = offs < n`` spelling.  Chained comparisons are ignored; if that
    is the only mask, zero candidates are found and the match fails closed.
    """
    names = set()
    for node in ast.walk(func_ast):
        if not isinstance(node, ast.Compare):
            continue
        if len(node.ops) != 1 or len(node.comparators) != 1:
            continue
        left, right = node.left, node.comparators[0]
        if isinstance(node.ops[0], ast.Lt):
            offset_expr, bound_expr = left, right
        elif isinstance(node.ops[0], ast.Gt):
            offset_expr, bound_expr = right, left
        else:
            continue
        if not isinstance(bound_expr, ast.Name):
            continue
        if depends_on_arange(offset_expr, assignments):
            names.add(bound_expr.id)
    return frozenset(names)


def is_reduction_call(node: ast.AST) -> bool:
    """Return whether *node* folds the whole iteration space to a scalar."""
    return any(is_tl_call(node, name) for name in REDUCTION_OPERATOR_ATTRS)


def is_scan_call(node: ast.AST) -> bool:
    """Return whether *node* folds the iteration space tensor -> tensor."""
    return any(is_tl_call(node, name) for name in SCAN_OPERATOR_ATTRS)


def is_atomic_call(node: ast.AST) -> bool:
    """Return whether *node* is a ``tl.atomic_*`` call."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "tl"
        and node.func.attr.startswith("atomic_")
    )


__all__ = [
    "REDUCTION_OPERATOR_ATTRS",
    "SCAN_OPERATOR_ATTRS",
    "assignment_map",
    "call_argument",
    "depends_on_arange",
    "dot_operand_pointer",
    "expression_depends_on",
    "extent_bound_names",
    "is_atomic_call",
    "is_reduction_call",
    "is_scan_call",
    "is_tl_call",
    "pointer_bases",
    "single_function_ast",
]
