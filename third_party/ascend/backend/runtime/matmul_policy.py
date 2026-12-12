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
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Tuple

from .runtime_policy import (
    ArgumentRoleSpec,
    CompileVariant,
    RuntimePolicyBinding,
    RuntimePolicyResult,
    RuntimeTilingPlan,
    StructuredCompileHints,
)


_DEFAULT_STATIC_K_LOOP_CLASSES = (1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64)
_STATIC_GRID_EXTENT_CLASSES = tuple(range(1, 10)) + (16, 32)
_LARGE_TAIL_DOT_MACS = 1_000_000_000
_DEGENERATE_DOT_MACS = 32_000_000
_A5_CUBE_CORES = 28
_AUTO_MM_POLICY_VERSION = "a5-auto-mm-v1"
_AUTO_MM_META_PARAMETERS = frozenset({
    "BLOCK_M",
    "BLOCK_N",
    "BLOCK_K",
    "GROUP_M",
    "DOT_PAD_ONLY_K",
    "DIRECT_PID",
    "VECTOR_N1",
    "STATIC_K_TILES",
    "M_FAST_PID",
})
_AUTO_MM_GRID_HINT_PARAMETERS = frozenset({"GRID_M_HINT", "GRID_N_HINT"})
_A5_MEDIUM_BALANCED_TAIL_BUCKET = (
    "float16",
    "tail-000",
    "balanced",
    "medium",
    "k-medium",
    "le1024",
    "le1024",
    "le1024",
    "row-major-nt",
)
_A5_MEDIUM_BALANCED_ALIGNED_BUCKET = (
    "float16",
    "mnk16",
    "balanced",
    "medium",
    "k-small",
    "le512",
    "le1024",
    "le512",
    "row-major-nt",
)
_A5_SMALL_BALANCED_TAIL_BUCKET = (
    "float16",
    "tail-000",
    "balanced",
    "small",
    "k-medium",
    "le256",
    "le512",
    "le1024",
    "row-major-nt",
)
_A5_MEDIUM_SMALL_TAIL_BUCKET = (
    "float16",
    "tail-000",
    "balanced",
    "medium",
    "k-medium",
    "le512",
    "le1024",
    "le2048",
    "row-major-nt",
)
_A5_MEDIUM_K_SMALL_TAIL_BUCKET = (
    "float16",
    "tail-000",
    "balanced",
    "medium",
    "k-small",
    "le512",
    "le1024",
    "le512",
    "row-major-nt",
)
_A5_MEDIUM_K_MEDIUM_WIDE_TAIL_BUCKET = (
    "float16",
    "tail-000",
    "balanced",
    "medium",
    "k-medium",
    "le1024",
    "le2048",
    "le1024",
    "row-major-nt",
)
_A5_LARGE_K_MEDIUM_RECT_TAIL_BUCKET = (
    "float16",
    "tail-000",
    "balanced",
    "large",
    "k-medium",
    "le2048",
    "le4096",
    "le2048",
    "row-major-nt",
)
_A5_LARGE_K_LARGE_RECT_TAIL_BUCKET = (
    "float16",
    "tail-000",
    "balanced",
    "large",
    "k-large",
    "le4096",
    "le4096",
    "le4096",
    "row-major-nt",
)
_A5_LARGE_K_MEDIUM_WIDE_BUCKET = (
    "float16",
    "tail-000",
    "balanced",
    "large",
    "k-medium",
    "le8192",
    "le4096",
    "le2048",
    "row-major-nt",
)
_A5_LARGE_K_MEDIUM_WIDE_K1024_BUCKET = (
    "float16",
    "tail-000",
    "balanced",
    "large",
    "k-medium",
    "le8192",
    "le4096",
    "le1024",
    "row-major-nt",
)


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _finite_grid_hint(value: int) -> int:
    """Return a finite compile-time grid class, or zero for runtime grid."""
    return value if value in _STATIC_GRID_EXTENT_CLASSES else 0


def _normalize_dtype(dtype: Any) -> str:
    value = str(dtype).lower()
    for prefix in ("torch.", "tl."):
        if value.startswith(prefix):
            value = value[len(prefix):]
    aliases = {"half": "float16", "fp16": "float16", "bf16": "bfloat16", "fp32": "float32"}
    return aliases.get(value, value)


def _axis_bucket(value: int) -> str:
    if value == 1:
        return "1"
    for upper in (128, 256, 512, 1024, 2048, 4096, 8192):
        if value <= upper:
            return f"le{upper}"
    return "gt8192"


def _axis_upper_bound(value: int) -> int | None:
    for upper in (128, 256, 512, 1024, 2048, 4096, 8192):
        if value <= upper:
            return upper
    return None


def _axis_class_bounds(axis_class: str) -> tuple[int, int]:
    if axis_class == "1":
        return 1, 1
    if axis_class == "gt8192":
        return 8193, 16384
    if not axis_class.startswith("le"):
        raise ValueError(f"unknown matmul axis class: {axis_class}")
    upper = int(axis_class[2:])
    previous = {
        128: 1,
        256: 128,
        512: 256,
        1024: 512,
        2048: 1024,
        4096: 2048,
        8192: 4096,
    }[upper]
    return previous + 1, upper


def _class_representatives(
    axis_class: str,
    aligned: bool,
    exact_value: int,
    *,
    prefer_low: bool = False,
) -> tuple[int, ...]:
    lower, upper = _axis_class_bounds(axis_class)

    def conform(value: int) -> int | None:
        value = max(lower, min(upper, value))
        if aligned:
            value -= value % 16
            if value < lower:
                value += 16
        elif value % 16 == 0:
            value = value - 1 if value - 1 >= lower else value + 1
        return value if lower <= value <= upper else None

    middle = lower + (upper - lower) // 2
    ordered = (lower, middle, upper) if prefer_low else (upper, middle, lower)
    values = []
    for raw in (*ordered, exact_value):
        value = conform(raw)
        if value is not None and value not in values:
            values.append(value)
    return tuple(values)


def _is_tl_call(node: ast.AST, name: str) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "tl"
        and node.func.attr == name
    )


def _single_function_ast(parsed_ast: ast.AST) -> Optional[ast.AST]:
    if isinstance(parsed_ast, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return parsed_ast
    if not isinstance(parsed_ast, ast.Module):
        return None
    functions = [
        node for node in parsed_ast.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    return functions[0] if len(functions) == 1 else None


def _assignment_map(func_ast: ast.AST) -> dict[str, Optional[ast.AST]]:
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


def _call_argument(call: ast.Call, position: int, keyword: str) -> Optional[ast.AST]:
    if len(call.args) > position:
        return call.args[position]
    for item in call.keywords:
        if item.arg == keyword:
            return item.value
    return None


def _pointer_bases(
    expr: ast.AST,
    assignments: Mapping[str, Optional[ast.AST]],
    runtime_names: frozenset[str],
    active: frozenset[str] = frozenset(),
) -> frozenset[str]:
    """Find the kernel pointer used as the additive base of a load address.

    Offset/stride expressions are intentionally not searched through multiply,
    divide or subscript nodes. If an address has more than one possible runtime
    base, automatic MM policy detection rejects the kernel.
    """
    if isinstance(expr, ast.Name):
        if expr.id in active:
            return frozenset()
        if expr.id in assignments:
            assigned = assignments[expr.id]
            if assigned is None:
                return frozenset()
            return _pointer_bases(
                assigned,
                assignments,
                runtime_names,
                active | {expr.id},
            )
        return frozenset((expr.id,)) if expr.id in runtime_names else frozenset()

    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return _pointer_bases(expr.left, assignments, runtime_names, active) | _pointer_bases(
            expr.right, assignments, runtime_names, active
        )

    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Sub):
        right_bases = _pointer_bases(expr.right, assignments, runtime_names, active)
        if right_bases:
            return frozenset()
        return _pointer_bases(expr.left, assignments, runtime_names, active)

    if _is_tl_call(expr, "make_block_ptr"):
        base = _call_argument(expr, 0, "base")
        if base is not None:
            return _pointer_bases(base, assignments, runtime_names, active)

    return frozenset()


def _dot_operand_pointer(
    expr: ast.AST,
    assignments: Mapping[str, Optional[ast.AST]],
    runtime_names: frozenset[str],
    active: frozenset[str] = frozenset(),
) -> Optional[str]:
    if isinstance(expr, ast.Name):
        if expr.id in active:
            return None
        if expr.id not in assignments:
            return None
        assigned = assignments[expr.id]
        if assigned is None:
            return None
        return _dot_operand_pointer(
            assigned,
            assignments,
            runtime_names,
            active | {expr.id},
        )

    if _is_tl_call(expr, "load"):
        pointer = _call_argument(expr, 0, "pointer")
        if pointer is None:
            return None
        bases = _pointer_bases(pointer, assignments, runtime_names, active)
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
            return _dot_operand_pointer(
                expr.func.value,
                assignments,
                runtime_names,
                active,
            )
        if _is_tl_call(expr, "trans") or _is_tl_call(expr, "transpose"):
            wrapped = _call_argument(expr, 0, "input")
            if wrapped is not None:
                return _dot_operand_pointer(
                    wrapped,
                    assignments,
                    runtime_names,
                    active,
                )

    return None


def _expression_depends_on(
    expr: ast.AST,
    target: ast.AST,
    assignments: Mapping[str, Optional[ast.AST]],
    active: frozenset[str] = frozenset(),
    dependent_names: frozenset[str] = frozenset(),
) -> bool:
    if expr is target:
        return True
    if isinstance(expr, ast.Name) and expr.id in dependent_names:
        return True
    if isinstance(expr, ast.Name) and expr.id not in active:
        assigned = assignments.get(expr.id)
        if assigned is not None and _expression_depends_on(
            assigned,
            target,
            assignments,
            active | {expr.id},
            dependent_names,
        ):
            return True
    return any(
        _expression_depends_on(
            child,
            target,
            assignments,
            active,
            dependent_names,
        )
        for child in ast.iter_child_nodes(expr)
    )


def _dot_dependent_names(
    func_ast: ast.AST,
    dot_call: ast.AST,
    assignments: Mapping[str, Optional[ast.AST]],
) -> frozenset[str]:
    """Trace a dot result through strict SSA-like assignments and one accumulator.

    Canonical MM kernels initialize ``acc`` once and update it with a single
    syntactic ``acc += tl.dot(...)`` inside the K loop.  The loop executes the
    update repeatedly at runtime, but there is only one AugAssign in the AST.
    Reassigned temporaries remain ambiguous and are deliberately rejected.
    """
    nodes = tuple(ast.walk(func_ast))
    augassign_counts = {}
    for node in nodes:
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
            augassign_counts[name] = augassign_counts.get(name, 0) + 1

    dependent = set()
    changed = True
    while changed:
        changed = False
        known = frozenset(dependent)
        for node in nodes:
            name = None
            value = None
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                name = node.targets[0].id
                value = node.value
                if assignments.get(name) is not value:
                    continue
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                name = node.target.id
                value = node.value
                if value is None or assignments.get(name) is not value:
                    continue
            elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                name = node.target.id
                value = node.value
                if (
                    augassign_counts.get(name) != 1
                    or assignments.get(name) is None
                ):
                    continue
            if (
                name is not None
                and name not in dependent
                and _expression_depends_on(
                    value,
                    dot_call,
                    assignments,
                    dependent_names=known,
                )
            ):
                dependent.add(name)
                changed = True
    return frozenset(dependent)


def _dot_output_pointer(
    func_ast: ast.AST,
    dot_call: ast.AST,
    assignments: Mapping[str, Optional[ast.AST]],
    runtime_names: frozenset[str],
) -> Optional[str]:
    dependent_names = _dot_dependent_names(func_ast, dot_call, assignments)
    matching_stores = []
    for node in ast.walk(func_ast):
        if not _is_tl_call(node, "store"):
            continue
        value = _call_argument(node, 1, "value")
        if value is not None and _expression_depends_on(
            value,
            dot_call,
            assignments,
            dependent_names=dependent_names,
        ):
            matching_stores.append(node)
    if len(matching_stores) != 1:
        return None
    pointer = _call_argument(matching_stores[0], 0, "pointer")
    if pointer is None:
        return None
    bases = _pointer_bases(pointer, assignments, runtime_names)
    return next(iter(bases)) if len(bases) == 1 else None


def _runtime_int(value: Any) -> int:
    constexpr_value = getattr(value, "value", None)
    if type(value).__name__ == "constexpr" and constexpr_value is not None:
        value = constexpr_value
    return int(value)


def _runtime_matrix_strides(value: Any) -> tuple[int, int]:
    stride = getattr(value, "stride", None)
    if callable(stride):
        stride = stride()
    if stride is None:
        return ()
    try:
        values = tuple(int(item) for item in stride)
    except TypeError:
        return ()
    return values if len(values) == 2 else ()


def try_create_automatic_matmul_policy(
    parsed_ast: ast.AST,
    arg_names: Sequence[str],
    constexpr_names: Sequence[str],
    *,
    planner: Optional["MatmulPolicyPlanner"] = None,
):
    """Build the existing A5 MM selector when the DSL proves a canonical MM.

    The match is deliberately strict. Any ambiguity returns ``None`` and leaves
    the ordinary autotune path unchanged.
    """
    func_ast = _single_function_ast(parsed_ast)
    if func_ast is None:
        return None

    dot_calls = [node for node in ast.walk(func_ast) if _is_tl_call(node, "dot")]
    if len(dot_calls) != 1:
        return None

    from .dsl_analysis.entry import analyze_dot_site_mnk

    dot_result = analyze_dot_site_mnk(func_ast, parser_mode="mix")
    if len(dot_result.dot_sites) != 1:
        return None
    dot_site = dot_result.dot_sites[0]

    argument_names = frozenset(arg_names)
    constexpr = frozenset(constexpr_names)
    shape_names = (dot_site.m_total, dot_site.n_total, dot_site.k_total)
    if any(
        not isinstance(name, str)
        or not name.isidentifier()
        or name not in argument_names
        or name in constexpr
        for name in shape_names
    ):
        return None

    if not _AUTO_MM_META_PARAMETERS.issubset(constexpr):
        return None

    runtime_names = argument_names - constexpr - frozenset(shape_names)
    assignments = _assignment_map(func_ast)
    dot_call = dot_calls[0]
    if len(dot_call.args) < 2:
        return None
    lhs_pointer = _dot_operand_pointer(dot_call.args[0], assignments, runtime_names)
    rhs_pointer = _dot_operand_pointer(dot_call.args[1], assignments, runtime_names)
    if lhs_pointer is None or rhs_pointer is None or lhs_pointer == rhs_pointer:
        return None
    output_pointer = _dot_output_pointer(
        func_ast,
        dot_call,
        assignments,
        runtime_names,
    )
    if output_pointer is None or output_pointer in (lhs_pointer, rhs_pointer):
        return None

    roles = ArgumentRoleSpec(
        tensor=(lhs_pointer, rhs_pointer, output_pointer),
        shape=tuple(shape_names),
    )
    roles.validate(arg_names)
    resolved_planner = planner or MatmulPolicyPlanner(
        DEFAULT_A5_MATMUL_TEMPLATES,
        top_k=3,
    )
    m_name, n_name, k_name = shape_names

    def select_runtime_policy(nargs, **kwargs):
        all_args = {**nargs, **kwargs}
        lhs = all_args[lhs_pointer]
        rhs = all_args[rhs_pointer]
        lhs_dtype = getattr(lhs, "dtype", None)
        rhs_dtype = getattr(rhs, "dtype", None)
        if lhs_dtype is None or rhs_dtype is None:
            raise TypeError(
                "automatic MM policy expected both input tensor arguments to have a dtype"
            )
        if _normalize_dtype(lhs_dtype) != _normalize_dtype(rhs_dtype):
            raise TypeError("automatic MM policy requires matching input tensor dtypes")
        problem = MatmulProblem.create(
            _runtime_int(all_args[m_name]),
            _runtime_int(all_args[n_name]),
            _runtime_int(all_args[k_name]),
            lhs_dtype,
            a_strides=_runtime_matrix_strides(lhs),
            b_strides=_runtime_matrix_strides(rhs),
        )
        plan = resolved_planner.plan(problem)
        # Grid hints are optional kernel controls.  They are emitted only for
        # kernels which explicitly declare both constexpr parameters, and are
        # finite classes rather than exact dimensions.  Ordinary MM kernels
        # therefore retain the existing binary/cache contract.
        if _AUTO_MM_GRID_HINT_PARAMETERS.issubset(constexpr):
            hinted_candidates = []
            for candidate in plan.candidates:
                options = dict(candidate.options)
                block_m = int(options["BLOCK_M"])
                block_n = int(options["BLOCK_N"])
                options.update({
                    "GRID_M_HINT": _finite_grid_hint(_ceil_div(problem.m, block_m)),
                    "GRID_N_HINT": _finite_grid_hint(_ceil_div(problem.n, block_n)),
                })
                hinted_candidates.append(CompileVariant.create(
                    candidate.template_id,
                    options,
                    materialize_config=candidate.materialize_config,
                ))
            return RuntimePolicyResult(
                plan.variant,
                plan.hints,
                plan.tiling_plan,
                tuple(hinted_candidates),
            )
        return plan

    return RuntimePolicyBinding(
        "cc-mm",
        roles,
        select_runtime_policy,
        _AUTO_MM_POLICY_VERSION,
    )


@dataclass(frozen=True)
class MatmulProblem:
    """Exact runtime MM facts. Values here never directly identify a binary."""

    m: int
    n: int
    k: int
    dtype: str
    a_strides: Tuple[int, int] = ()
    b_strides: Tuple[int, int] = ()

    @classmethod
    def create(
        cls,
        m: Any,
        n: Any,
        k: Any,
        dtype: Any,
        a_strides: Sequence[int] | None = None,
        b_strides: Sequence[int] | None = None,
    ) -> "MatmulProblem":
        dimensions = tuple(int(value) for value in (m, n, k))
        if any(value <= 0 for value in dimensions):
            raise ValueError("matmul dimensions must be positive")

        def normalize_strides(name, strides):
            if strides is None:
                return ()
            values = tuple(int(value) for value in strides)
            if len(values) != 2 or any(value < 0 for value in values):
                raise ValueError(f"{name} must contain two non-negative strides")
            return values

        return cls(
            *dimensions,
            _normalize_dtype(dtype),
            normalize_strides("a_strides", a_strides),
            normalize_strides("b_strides", b_strides),
        )

    @property
    def alignment_class(self) -> str:
        bits = tuple(value % 16 == 0 for value in (self.m, self.n, self.k))
        if all(bits):
            return "mnk16"
        return "tail-{}{}{}".format(*(int(value) for value in bits))

    @property
    def aspect_class(self) -> str:
        if self.m == 1:
            return "m1"
        if self.n == 1:
            return "n1"
        if self.n >= self.m * 4:
            return "m-short"
        if self.m >= self.n * 4:
            return "n-short"
        return "balanced"

    @property
    def scale_class(self) -> str:
        extent = max(self.m, self.n)
        if extent <= 512:
            return "small"
        if extent <= 2048:
            return "medium"
        if extent <= 8192:
            return "large"
        return "xlarge"

    @property
    def m_class(self) -> str:
        return _axis_bucket(self.m)

    @property
    def n_class(self) -> str:
        return _axis_bucket(self.n)

    @property
    def k_class(self) -> str:
        return _axis_bucket(self.k)

    @property
    def reduction_class(self) -> str:
        if self.k <= 512:
            return "k-small"
        if self.k <= 2048:
            return "k-medium"
        if self.k <= 8192:
            return "k-large"
        return "k-xlarge"

    @property
    def layout_class(self) -> str:
        if not self.a_strides and not self.b_strides:
            return "row-major-nt"
        a_inner = bool(self.a_strides) and self.a_strides[1] == 1
        b_inner = bool(self.b_strides) and self.b_strides[1] == 1
        if a_inner and b_inner:
            return "row-major-nt"
        if a_inner or b_inner:
            return "one-inner-contiguous"
        return "general-strided"

    @property
    def bucket(self) -> tuple:
        return (
            self.dtype,
            self.alignment_class,
            self.aspect_class,
            self.scale_class,
            self.reduction_class,
            self.m_class,
            self.n_class,
            self.k_class,
            self.layout_class,
        )

    def ranking_representative(self) -> "MatmulProblem":
        """Return one deterministic problem for every finite feature bucket.

        Candidate ranking must not depend on the first exact shape observed in
        a process.  Otherwise two calls in the same bucket can shortlist
        different top-k templates and manufacture distinct compile fragments
        even when they ultimately choose the same Config.
        """
        if self.alignment_class == "mnk16":
            aligned = (True, True, True)
        else:
            aligned = tuple(bit == "1" for bit in self.alignment_class[-3:])

        m_values = _class_representatives(
            self.m_class,
            aligned[0],
            self.m,
            prefer_low=self.aspect_class == "m-short",
        )
        n_values = _class_representatives(
            self.n_class,
            aligned[1],
            self.n,
            prefer_low=self.aspect_class == "n-short",
        )
        k_values = _class_representatives(
            self.k_class,
            aligned[2],
            self.k,
        )

        for m_value in m_values:
            for n_value in n_values:
                for k_value in k_values:
                    if self.layout_class == "row-major-nt":
                        a_strides = (k_value, 1)
                        b_strides = (k_value, 1)
                    elif self.layout_class == "one-inner-contiguous":
                        a_strides = (k_value, 1)
                        b_strides = (1, max(2, k_value))
                    else:
                        a_strides = (1, max(2, k_value))
                        b_strides = (1, max(2, k_value))
                    candidate = MatmulProblem.create(
                        m_value,
                        n_value,
                        k_value,
                        self.dtype,
                        a_strides=a_strides,
                        b_strides=b_strides,
                    )
                    if candidate.bucket == self.bucket:
                        return candidate
        # The exact dimensions are included as the last candidate on every
        # axis, so a valid MatmulProblem must always make the search succeed.
        raise AssertionError(f"failed to construct representative for bucket {self.bucket!r}")


@dataclass(frozen=True)
class MatmulTemplate:
    """One finite kernel template in a compute-family catalog."""

    name: str
    block_m: int
    block_n: int
    block_k: int
    num_stages: int
    group_m: int
    algorithm: str = "basic"
    direct_pid: bool = False
    dot_pad_only_k: bool = False
    num_warps: int = 4
    dtypes: Tuple[str, ...] = ("float16", "bfloat16", "float32")
    scale_classes: Tuple[str, ...] = ("small", "medium", "large", "xlarge")
    reduction_classes: Tuple[str, ...] = ("k-small", "k-medium", "k-large", "k-xlarge")
    min_m: int = 1
    extra_options: tuple = ()
    compile_profiles: Tuple[tuple, ...] = ()
    preferred_buckets: Tuple[tuple, ...] = ()

    @classmethod
    def create(
        cls,
        name: str,
        block_m: int,
        block_n: int,
        block_k: int,
        num_stages: int,
        group_m: int,
        *,
        algorithm: str = "basic",
        direct_pid: bool = False,
        dot_pad_only_k: bool = False,
        num_warps: int = 4,
        dtypes: Sequence[str] = ("float16", "bfloat16", "float32"),
        scale_classes: Sequence[str] = ("small", "medium", "large", "xlarge"),
        reduction_classes: Sequence[str] = ("k-small", "k-medium", "k-large", "k-xlarge"),
        min_m: int = 1,
        extra_options: Mapping[str, Any] | None = None,
        compile_profiles: Sequence[Mapping[str, Any]] = (),
        preferred_buckets: Sequence[Sequence[Any]] = (),
    ) -> "MatmulTemplate":
        dimensions = (block_m, block_n, block_k, num_stages, group_m, num_warps)
        if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in dimensions):
            raise ValueError("matmul template dimensions/stages/groups/warps must be positive integers")
        if algorithm not in ("basic", "vector-m1", "vector-n1"):
            raise ValueError(f"unknown matmul algorithm: {algorithm}")
        normalized_dtypes = tuple(_normalize_dtype(dtype) for dtype in dtypes)
        normalized_scale_classes = tuple(str(value) for value in scale_classes)
        valid_scale_classes = {"small", "medium", "large", "xlarge"}
        if not normalized_scale_classes or not set(normalized_scale_classes) <= valid_scale_classes:
            raise ValueError("matmul template scale classes must be non-empty and valid")
        normalized_reduction_classes = tuple(str(value) for value in reduction_classes)
        valid_reduction_classes = {"k-small", "k-medium", "k-large", "k-xlarge"}
        if not normalized_reduction_classes or not set(normalized_reduction_classes) <= valid_reduction_classes:
            raise ValueError("matmul template reduction classes must be non-empty and valid")
        if not isinstance(min_m, int) or isinstance(min_m, bool) or min_m <= 0:
            raise ValueError("matmul template min_m must be a positive integer")
        options = tuple(sorted((extra_options or {}).items()))
        profiles = tuple(
            tuple(sorted(profile.items()))
            for profile in compile_profiles
        )
        if len(profiles) != len(set(profiles)):
            raise ValueError("matmul compile profiles must be unique")
        return cls(
            name=name,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            num_stages=num_stages,
            group_m=group_m,
            algorithm=algorithm,
            direct_pid=direct_pid,
            dot_pad_only_k=dot_pad_only_k,
            num_warps=num_warps,
            dtypes=normalized_dtypes,
            scale_classes=normalized_scale_classes,
            reduction_classes=normalized_reduction_classes,
            min_m=min_m,
            extra_options=options,
            compile_profiles=profiles,
            preferred_buckets=tuple(tuple(bucket) for bucket in preferred_buckets),
        )

    def is_capable(self, problem: MatmulProblem) -> bool:
        if (
            problem.dtype not in self.dtypes
            or problem.scale_class not in self.scale_classes
            or problem.reduction_class not in self.reduction_classes
            or problem.m < self.min_m
        ):
            return False
        if self.algorithm == "vector-m1":
            return problem.m == 1 and problem.n != 1
        if self.algorithm == "vector-n1":
            return problem.n == 1 and problem.m != 1
        return problem.m != 1 and problem.n != 1

    def k_tiles(self, problem: MatmulProblem) -> int:
        return _ceil_div(problem.k, self.block_k)

    def uses_dot_pad_only_k(self, problem: MatmulProblem) -> bool:
        """Mirror the static TA graph rule with exact facts known at runtime.

        Dynamic M/N/K prevent TritonToLinalg from recovering the problem shape,
        so the runtime planner must materialize the same decision as a finite
        compile hint.  This decision is a feature class, not an exact-shape key.
        """
        explicitly_enabled = (
            self.dot_pad_only_k and problem.alignment_class != "mnk16"
        )
        if explicitly_enabled or problem.dtype not in ("float16", "bfloat16"):
            return explicitly_enabled
        has_tile_tail = (
            problem.m % self.block_m != 0
            or problem.n % self.block_n != 0
            or problem.k % self.block_k != 0
        )
        if not has_tile_tail:
            return False
        macs = problem.m * problem.n * problem.k
        threshold = (
            _DEGENERATE_DOT_MACS
            if problem.m == 1 or problem.n == 1
            else _LARGE_TAIL_DOT_MACS
        )
        return macs >= threshold

    def uses_contiguous_mfast(self, problem: MatmulProblem) -> bool:
        """Materialize the static A5 M-fast rule from dynamic shape facts.

        The graph pass cannot recover concrete M/N/K from a genuinely dynamic
        kernel.  Runtime planning has those values, so it emits the same finite
        compile-path hint when a large FP16 tail MM forms complete 28-core
        waves.  Very large, near-square grids also use contiguous M-fast: their
        long main waves amortize the small incomplete final wave better than
        materializing many fine-grained tail tasks.  Other incomplete waves are
        handled by the separate tail scheduler.
        """
        if (
            problem.dtype != "float16"
            or problem.alignment_class != "tail-000"
            or problem.m < 4095
            or problem.n < 4095
            or problem.k < 1023
            or problem.k >= 2048
            or self.block_m < 256
            or self.block_n < 192
            or problem.m % self.block_m == 0
            or problem.n % self.block_n == 0
            or problem.k % self.block_k == 0
        ):
            return False
        tasks = (
            _ceil_div(problem.m, self.block_m)
            * _ceil_div(problem.n, self.block_n)
        )
        complete_waves = tasks % _A5_CUBE_CORES == 0
        very_large_square = (
            min(problem.m, problem.n) >= 8191
            and max(problem.m, problem.n) <= 2 * min(problem.m, problem.n)
        )
        return tasks >= _A5_CUBE_CORES * 8 and (
            complete_waves or very_large_square
        )

    @staticmethod
    def uses_safe_i32_offsets(problem: MatmulProblem) -> bool:
        """Prove the standard row-major NT MM index domain fits int32.

        Dynamic shape arguments otherwise keep the frontend's overflow guards
        alive even when every legal A/B/C element offset is small.  This is a
        binary compile-path class (safe or checked), while the exact offsets
        remain runtime data.  General-strided inputs stay checked unless their
        explicit non-negative strides also prove the same bound.
        """

        def max_offset(rows, columns, strides):
            if strides:
                return (rows - 1) * strides[0] + (columns - 1) * strides[1]
            return rows * columns - 1

        max_a = max_offset(problem.m, problem.k, problem.a_strides)
        max_b = max_offset(problem.n, problem.k, problem.b_strides)
        max_c = problem.m * problem.n - 1
        return max(max_a, max_b, max_c) < (1 << 31)

    @classmethod
    def uses_unchecked_i32_offsets(cls, problem: MatmulProblem) -> bool:
        """Select the finite unchecked-offset compile path when it is useful.

        ``uses_safe_i32_offsets`` is only the correctness proof.  Measurements
        on A5 show that removing the guards is useful for small and medium MM,
        while large MM can regress because it changes the backend lowering.
        Keep safety and profitability as separate decisions so a proven-safe
        large problem retains the normal checked compile path.
        """
        return (
            problem.scale_class in ("small", "medium")
            and cls.uses_safe_i32_offsets(problem)
        )

    def config_options(
        self,
        problem: MatmulProblem,
        static_k_loop_classes: Sequence[int],
        compile_profile: Mapping[str, Any] | None = None,
    ) -> dict:
        k_tiles = self.k_tiles(problem)
        static_k_tiles = k_tiles if k_tiles in static_k_loop_classes else 0
        contiguous_mfast = self.uses_contiguous_mfast(problem)
        options = {
            "BLOCK_M": self.block_m,
            "BLOCK_N": self.block_n,
            "BLOCK_K": self.block_k,
            "GROUP_M": self.group_m,
            "DOT_PAD_ONLY_K": self.uses_dot_pad_only_k(problem),
            "DIRECT_PID": self.direct_pid,
            "M_FAST_PID": contiguous_mfast,
            "VECTOR_N1": self.algorithm == "vector-n1",
            "STATIC_K_TILES": static_k_tiles,
            "runtime_contiguous_mfast": contiguous_mfast,
            "num_warps": self.num_warps,
        }
        shape_bounds = tuple(
            (name, bound)
            for name, value in (("M", problem.m), ("N", problem.n), ("K", problem.k))
            if (bound := _axis_upper_bound(value)) is not None
        )
        # Fully aligned MM already follows the compiler's preferred path and
        # regresses when range assumptions perturb that lowering.  Tail-heavy
        # dynamic MM benefits because the finite upper bounds recover range
        # facts otherwise lost with ordinary runtime M/N/K arguments.
        if (
            shape_bounds
            and problem.alignment_class != "mnk16"
            and problem.scale_class != "small"
        ):
            options["runtime_shape_bounds"] = shape_bounds
            if static_k_tiles > 1:
                options["runtime_shape_lower_bounds"] = (
                    ("K", (static_k_tiles - 1) * self.block_k),
                )
        if self.uses_unchecked_i32_offsets(problem):
            options["sanitize_overflow"] = False
        extra_options = dict(
            self.extra_options if compile_profile is None else compile_profile
        )
        if "multibuffer_mode" not in extra_options:
            options["num_stages"] = self.num_stages
        options.update(extra_options)
        return options


class MatmulPolicyPlanner:
    """Shared shape/stride planner with a finite template catalog.

    The catalog is kernel capability data. The scoring and feature buckets are
    shared across MM kernels and never compare against an exact M/N/K tuple.
    """

    def __init__(
        self,
        catalog: Sequence[MatmulTemplate],
        *,
        top_k: int = 3,
        core_count: int = _A5_CUBE_CORES,
        l0c_capacity_bytes: int = 256 * 1024,
        static_k_loop_classes: Sequence[int] = _DEFAULT_STATIC_K_LOOP_CLASSES,
        schema_version: str = "a5-mm-policy-v1",
    ):
        if not catalog:
            raise ValueError("matmul template catalog must not be empty")
        if top_k <= 0 or core_count <= 0 or l0c_capacity_bytes <= 0:
            raise ValueError("top_k, core_count and l0c_capacity_bytes must be positive")
        names = [template.name for template in catalog]
        if len(names) != len(set(names)):
            raise ValueError("matmul template names must be unique")
        loop_classes = tuple(sorted(set(int(value) for value in static_k_loop_classes)))
        if any(value <= 0 for value in loop_classes):
            raise ValueError("static K-loop classes must be positive")
        self.catalog = tuple(catalog)
        self.top_k = top_k
        self.core_count = core_count
        self.l0c_capacity_bytes = l0c_capacity_bytes
        self.static_k_loop_classes = loop_classes
        self.schema_version = schema_version

    def _score(self, problem: MatmulProblem, template: MatmulTemplate) -> tuple:
        grid_m = _ceil_div(problem.m, template.block_m)
        grid_n = _ceil_div(problem.n, template.block_n)
        k_tiles = template.k_tiles(problem)
        padded = (
            grid_m * template.block_m
            * grid_n * template.block_n
            * k_tiles * template.block_k
        ) / (problem.m * problem.n * problem.k)

        tasks = grid_m * grid_n
        waves = _ceil_div(tasks, self.core_count)
        wave_fill = tasks / (waves * self.core_count)
        wave_penalty = (1.0 - wave_fill) * (0.30 if tasks < self.core_count * 2 else 0.08)

        l0c_double_buffer_bytes = template.block_m * template.block_n * 4 * 2
        if l0c_double_buffer_bytes <= self.l0c_capacity_bytes:
            l0c_penalty = 0.0
        else:
            # Aligned paths benefit more from retaining L0C double buffering.
            # Tail-heavy paths can trade it for the much lower padding cost of
            # a larger tile and let the backend keep useful L1 buffering.
            l0c_penalty = 0.15 if problem.alignment_class == "mnk16" else 0.03

        aspect_penalty = 0.0
        if problem.aspect_class == "m-short" and template.block_n < template.block_m:
            aspect_penalty += 0.08
        elif problem.aspect_class == "n-short" and template.block_m < template.block_n:
            aspect_penalty += 0.08

        # A small feature bucket is deliberately not a license to use a
        # large cube tile.  For M/N <= 512, a 256-wide tile can collapse the
        # launch to one or two under-filled programs; its reuse reward then
        # masks the poor wave occupancy in the analytical score.  Keep the
        # small 64/128 families ahead of oversized tiles so unseen boundary
        # shapes do not inherit the large-MM route merely because they share a
        # finite axis bucket with a larger representative.
        small_oversized_tile_penalty = 0.0
        if (
            problem.scale_class == "small"
            and max(template.block_m, template.block_n) > 128
        ):
            small_oversized_tile_penalty = 0.12

        reuse = (template.block_m * template.block_n) / (template.block_m + template.block_n)
        # Larger cube tiles amortize GM/L1 traffic.  Do not saturate at 64x64:
        # doing so made 128x128 and 128x256 indistinguishable on large MM.
        reuse_reward = min(reuse / 512.0, 0.25)
        stage_target = 2 if k_tiles <= 5 else 4 if k_tiles <= 8 else 6
        stage_penalty = abs(template.num_stages - stage_target) * 0.012
        dynamic_loop_penalty = 0.04 if k_tiles not in self.static_k_loop_classes else 0.0
        direct_penalty = 0.03 if template.direct_pid and tasks >= self.core_count * 4 else 0.0
        k_block_penalty = 0.0
        if (
            problem.dtype == "float16"
            and template.block_k > 128
            and problem.k <= 2048
            and min(problem.m, problem.n) >= 1024
            and max(problem.m, problem.n) <= 4096
        ):
            k_block_penalty = 0.05

        group_penalty = 0.0
        if problem.scale_class in ("medium", "large", "xlarge"):
            if problem.alignment_class == "mnk16":
                target_group = 8
            else:
                ratio = max(problem.m, problem.n) / min(problem.m, problem.n)
                target_group = 1 if ratio < 1.5 else 8
            if template.group_m != target_group:
                group_penalty = 0.02

        total = (
            padded
            + wave_penalty
            + l0c_penalty
            + aspect_penalty
            + stage_penalty
            + dynamic_loop_penalty
            + direct_penalty
            + k_block_penalty
            + group_penalty
            + small_oversized_tile_penalty
            - reuse_reward
        )
        return total, padded, -wave_fill, template.name

    def rank(self, problem: MatmulProblem) -> Tuple[MatmulTemplate, ...]:
        candidates = [template for template in self.catalog if template.is_capable(problem)]
        if not candidates:
            raise ValueError(
                f"no capable MM template for aspect={problem.aspect_class}, dtype={problem.dtype}"
            )
        # Product tiling data can provide a finite, family-level routing table
        # learned from ACLNN/offline measurements.  Match only feature buckets;
        # exact M/N/K values never appear in the table or binary key.  Unknown
        # buckets retain the analytical fallback below.
        preferred = [
            template for template in candidates
            if problem.bucket in template.preferred_buckets
        ]
        if preferred:
            # A learned family is a priority, not an exclusive whitelist.
            # Keep the ordinary finite fallback candidates in the shortlist so
            # the runtime tuner can still reject a family-level winner on a
            # noisy or previously unseen member of the same bucket.  This also
            # preserves the bounded candidate/cache contract.
            candidates = preferred + [
                template for template in candidates if template not in preferred
            ]
        ranking_problem = problem.ranking_representative()
        preferred_names = {template.name for template in preferred}
        return tuple(sorted(
            candidates,
            key=lambda template: (
                0 if template.name in preferred_names else 1,
                self._score(ranking_problem, template),
            ),
        ))

    def plan(self, problem: MatmulProblem) -> RuntimePolicyResult:
        ranked = self.rank(problem)[:self.top_k]
        # Candidate order is not semantically relevant to autotuning.  Keep it
        # canonical so small exact-shape score changes cannot manufacture a new
        # compile fragment when the shortlisted template set is unchanged.
        candidate_variants = []
        for template in ranked:
            profiles = template.compile_profiles or (template.extra_options,)
            multiple_profiles = len(profiles) > 1
            for profile_index, profile in enumerate(profiles):
                template_id = (
                    "mm-template",
                    template.name,
                    template.algorithm,
                    template.k_tiles(problem)
                    if template.k_tiles(problem) in self.static_k_loop_classes
                    else "runtime-k",
                )
                if multiple_profiles:
                    template_id += ("compile-profile", profile_index)
                candidate_variants.append(CompileVariant.create(
                    template_id,
                    template.config_options(
                        problem,
                        self.static_k_loop_classes,
                        dict(profile),
                    ),
                    materialize_config=True,
                ))
        candidate_variants = tuple(sorted(
            candidate_variants,
            key=lambda candidate: repr(candidate.fingerprint),
        ))
        # Keep only facts that can change generated code in the binary key.
        # Shape classes drive host-side ranking, but the selected candidate
        # already records every code-changing tile/flag.  Keying those classes
        # again would turn a finite template cache into one binary per feature
        # bucket without changing the compiled program.
        facts = {
            "compute_pattern": "cc-mm",
            "layout_class": problem.layout_class,
        }
        actions = {
            "dot_padding_mode": "candidate-controlled",
            "k_loop_mode": "candidate-controlled",
        }
        guards = {
            "positive_dimensions": True,
            "layout_class": problem.layout_class,
        }
        return RuntimePolicyResult(
            CompileVariant.create(("mm-policy-family", "cc-mm")),
            StructuredCompileHints.create(self.schema_version, facts, actions, guards),
            RuntimeTilingPlan.create({
                "M": problem.m,
                "N": problem.n,
                "K": problem.k,
                "a_strides": problem.a_strides,
                "b_strides": problem.b_strides,
                "feature_bucket": problem.bucket,
            }),
            candidate_variants,
        )


DEFAULT_A5_MATMUL_TEMPLATES = (
    MatmulTemplate.create(
        "medium-small-tail-64x128-bk256",
        64,
        128,
        256,
        2,
        1,
        direct_pid=True,
        dot_pad_only_k=True,
        dtypes=("float16",),
        scale_classes=("medium",),
        reduction_classes=("k-medium",),
        preferred_buckets=(_A5_MEDIUM_SMALL_TAIL_BUCKET,),
    ),
    MatmulTemplate.create(
        "medium-small-tail-96x64-bk256",
        96,
        64,
        256,
        2,
        1,
        direct_pid=True,
        dot_pad_only_k=True,
        dtypes=("float16",),
        scale_classes=("medium",),
        reduction_classes=("k-medium",),
        preferred_buckets=(_A5_MEDIUM_SMALL_TAIL_BUCKET,),
    ),
    MatmulTemplate.create(
        "medium-small-tail-80x128-bk384-grid-w16",
        80,
        128,
        384,
        2,
        1,
        direct_pid=True,
        dot_pad_only_k=True,
        num_warps=16,
        dtypes=("float16",),
        scale_classes=("medium",),
        reduction_classes=("k-medium",),
        extra_options={"runtime_grid_num_tiles": True},
        preferred_buckets=(_A5_MEDIUM_SMALL_TAIL_BUCKET,),
    ),
    MatmulTemplate.create(
        "medium-k-small-tail-112x128",
        112,
        128,
        128,
        2,
        1,
        direct_pid=True,
        dot_pad_only_k=True,
        dtypes=("float16",),
        scale_classes=("medium",),
        reduction_classes=("k-small",),
        min_m=512,
        preferred_buckets=(_A5_MEDIUM_K_SMALL_TAIL_BUCKET,),
    ),
    MatmulTemplate.create(
        "medium-k-small-tail-112x128-w8",
        112,
        128,
        128,
        2,
        1,
        direct_pid=True,
        dot_pad_only_k=True,
        num_warps=8,
        dtypes=("float16",),
        scale_classes=("medium",),
        reduction_classes=("k-small",),
        min_m=512,
        preferred_buckets=(_A5_MEDIUM_K_SMALL_TAIL_BUCKET,),
    ),
    MatmulTemplate.create(
        "medium-k-small-wide-tail-144x160",
        144,
        160,
        192,
        2,
        1,
        direct_pid=True,
        dot_pad_only_k=True,
        num_warps=8,
        dtypes=("float16",),
        scale_classes=("medium",),
        reduction_classes=("k-small",),
        preferred_buckets=(_A5_MEDIUM_K_SMALL_TAIL_BUCKET,),
    ),
    MatmulTemplate.create(
        "medium-k-small-wide-tail-144x160-s4",
        144,
        160,
        192,
        4,
        1,
        direct_pid=True,
        dot_pad_only_k=True,
        dtypes=("float16",),
        scale_classes=("medium",),
        reduction_classes=("k-small",),
        preferred_buckets=(_A5_MEDIUM_K_SMALL_TAIL_BUCKET,),
    ),
    MatmulTemplate.create(
        "medium-k-medium-wide-tail-144x160",
        144,
        160,
        192,
        2,
        1,
        direct_pid=True,
        dot_pad_only_k=True,
        dtypes=("float16",),
        scale_classes=("medium",),
        reduction_classes=("k-medium",),
        preferred_buckets=(_A5_MEDIUM_K_MEDIUM_WIDE_TAIL_BUCKET,),
    ),
    MatmulTemplate.create(
        "medium-k-medium-wide-tail-144x160-w8",
        144,
        160,
        192,
        2,
        1,
        direct_pid=True,
        dot_pad_only_k=True,
        num_warps=8,
        dtypes=("float16",),
        scale_classes=("medium",),
        reduction_classes=("k-medium",),
        preferred_buckets=(_A5_MEDIUM_K_MEDIUM_WIDE_TAIL_BUCKET,),
    ),
    MatmulTemplate.create(
        "medium-k-medium-wide-tail-144x160-s4",
        144,
        160,
        192,
        4,
        1,
        direct_pid=True,
        dot_pad_only_k=True,
        dtypes=("float16",),
        scale_classes=("medium",),
        reduction_classes=("k-medium",),
        preferred_buckets=(_A5_MEDIUM_K_MEDIUM_WIDE_TAIL_BUCKET,),
    ),
    MatmulTemplate.create(
        "large-k-medium-rect-tail-192x256",
        192,
        256,
        192,
        2,
        1,
        direct_pid=True,
        dot_pad_only_k=True,
        dtypes=("float16",),
        scale_classes=("large",),
        reduction_classes=("k-medium",),
        preferred_buckets=(_A5_LARGE_K_MEDIUM_RECT_TAIL_BUCKET,),
    ),
    MatmulTemplate.create(
        "large-k-large-rect-tail-192x256-g8",
        192,
        256,
        192,
        2,
        8,
        direct_pid=False,
        dot_pad_only_k=True,
        dtypes=("float16",),
        scale_classes=("large",),
        reduction_classes=("k-large",),
        preferred_buckets=(_A5_LARGE_K_LARGE_RECT_TAIL_BUCKET,),
    ),
    MatmulTemplate.create(
        "large-k-medium-wide-192x256-g8",
        192,
        256,
        192,
        2,
        8,
        direct_pid=False,
        dot_pad_only_k=True,
        dtypes=("float16",),
        scale_classes=("large",),
        reduction_classes=("k-medium",),
        preferred_buckets=(
            _A5_LARGE_K_MEDIUM_WIDE_BUCKET,
            _A5_LARGE_K_MEDIUM_WIDE_K1024_BUCKET,
        ),
    ),
    MatmulTemplate.create(
        "small-balanced-tail-112x64",
        112,
        64,
        128,
        2,
        1,
        direct_pid=True,
        dot_pad_only_k=True,
        dtypes=("float16",),
        preferred_buckets=(_A5_SMALL_BALANCED_TAIL_BUCKET,),
    ),
    MatmulTemplate.create(
        "small-balanced-tail-112x64-w8",
        112,
        64,
        128,
        2,
        1,
        direct_pid=True,
        dot_pad_only_k=True,
        num_warps=8,
        dtypes=("float16",),
        preferred_buckets=(_A5_SMALL_BALANCED_TAIL_BUCKET,),
    ),
    MatmulTemplate.create(
        "small-balanced-tail-80x128-bk384-w16",
        80,
        128,
        384,
        2,
        1,
        direct_pid=True,
        dot_pad_only_k=True,
        num_warps=16,
        dtypes=("float16",),
        min_m=192,
        extra_options={"runtime_grid_num_tiles": True},
        preferred_buckets=(_A5_SMALL_BALANCED_TAIL_BUCKET,),
    ),
    MatmulTemplate.create(
        "small-tail-64", 64, 64, 128, 2, 1,
        direct_pid=True, dot_pad_only_k=True,
        extra_options={"runtime_grid_num_tiles": True},
    ),
    MatmulTemplate.create("small-balanced-64", 64, 64, 128, 4, 2),
    MatmulTemplate.create("balanced-128", 128, 128, 128, 3, 4),
    MatmulTemplate.create(
        "medium-balanced-aligned-112x128",
        112,
        128,
        128,
        2,
        1,
        direct_pid=True,
        dtypes=("float16",),
        preferred_buckets=(_A5_MEDIUM_BALANCED_ALIGNED_BUCKET,),
    ),
    MatmulTemplate.create(
        "medium-balanced-tail-112x128",
        112,
        128,
        192,
        2,
        1,
        direct_pid=True,
        dot_pad_only_k=True,
        dtypes=("float16",),
        extra_options={
            # Bounds changed the backend path for this family without adding
            # useful information; retain ordinary runtime M/N/K values.
            "runtime_shape_bounds": None,
            "runtime_shape_lower_bounds": None,
        },
        preferred_buckets=(_A5_MEDIUM_BALANCED_TAIL_BUCKET,),
    ),
    MatmulTemplate.create("wide-n-128x256", 128, 256, 128, 4, 8),
    MatmulTemplate.create("wide-m-256x128", 256, 128, 128, 2, 8),
    MatmulTemplate.create("large-256", 256, 256, 256, 2, 1),
    MatmulTemplate.create("medium-256x160", 256, 160, 256, 2, 1),
    MatmulTemplate.create("vector-n1", 32, 16, 512, 2, 1, algorithm="vector-n1", direct_pid=True),
    MatmulTemplate.create("vector-m1", 16, 160, 256, 2, 1, algorithm="vector-m1"),
)


__all__ = [
    "DEFAULT_A5_MATMUL_TEMPLATES",
    "MatmulPolicyPlanner",
    "MatmulProblem",
    "MatmulTemplate",
    "try_create_automatic_matmul_policy",
]
