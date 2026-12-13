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

"""CV pipeline family: automatic runtime policy for dot + epilogue kernels.

Third family of the runtime-policy design (doc section 4.3, G6, design
section 12 phase C.2).  ``cc-mm`` owns the canonical matmul with a strict
single-assignment dataflow: any kernel that *rebinds* the dot accumulator
(``acc = tl.maximum(acc, 0.0)``) is ambiguous under that contract and falls
out of the family.  Those kernels are cube+vector fusion pipelines, and this
module proves their contract instead of failing them:

* the tile/operand contract is identical to ``cc-mm`` — one ``tl.dot``,
  one provable dot site with runtime M/N/K names, single-provable operand
  pointers, one dot-dependent output store — because the cube tiling
  problem of a fused kernel is the same GEMM;
* the dot -> store dataflow may traverse a straight-line chain of
  elementwise transforms through reused temporaries (the epilogue), plus
  extra vector loads (bias, scales).  Scans, whole-tile reductions and
  atomics stay rejected: they change the output geometry, not just values;
* the tiling planner is the MM planner relabeled: a value-only epilogue
  does not change the search space, candidates, or scores, so both
  families shortlist from the same finite template catalog and keep the
  same bounded-cache contract.

Any ambiguity fails closed: the matcher returns ``None`` and the ordinary
autotune path stays in charge.  The registry priority (``cc-mm`` above
``cv-pipeline``) keeps the strictly-provable MM forms in ``cc-mm``.
"""

from __future__ import annotations

import ast
from typing import Mapping, Optional, Sequence

from .facts import RuntimeFacts, TensorFacts, runtime_int
from .kernel_ast import (
    assignment_map,
    call_argument,
    dot_operand_pointer,
    expression_depends_on,
    is_atomic_call,
    is_reduction_call,
    is_scan_call,
    is_tl_call,
    pointer_bases,
    single_function_ast,
)
from .matmul_policy import (
    _AUTO_MM_GRID_HINT_PARAMETERS,
    _AUTO_MM_META_PARAMETERS,
    _ceil_div,
    _finite_grid_hint,
    DEFAULT_A5_MATMUL_TEMPLATES,
    MatmulPolicyPlanner,
    MatmulProblem,
)
from .runtime_policy import (
    ArgumentRoleSpec,
    CompileVariant,
    RuntimePolicyBinding,
    RuntimePolicyResult,
)


_AUTO_CV_POLICY_VERSION = "a5-auto-cv-v1"


def _epilogue_dependent_names(
    func_ast: ast.AST,
    dot_call: ast.AST,
    assignments: Mapping[str, Optional[ast.AST]],
) -> frozenset[str]:
    """Trace the dot result through a straight-line elementwise epilogue.

    Unlike the ``cc-mm`` tracer this accepts reused temporaries: a name is
    dot-derived when *any* of its assignments depends on the dot result
    (directly, through other names, or through a single ``acc += tl.dot``
    augment).  The fixed point is a deliberate over-approximation of the
    live dataflow — sound for proving "the stored value came from the
    dot", which is all the family contract needs — and stays fail-closed
    for everything it cannot resolve.
    """
    nodes = tuple(ast.walk(func_ast))
    assigned: dict[str, list[ast.AST]] = {}
    augassigns: list[tuple[str, ast.AST]] = []
    for node in nodes:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            assigned.setdefault(node.targets[0].id, []).append(node.value)
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.value is not None
        ):
            assigned.setdefault(node.target.id, []).append(node.value)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            augassigns.append((node.target.id, node.value))

    dependent: set[str] = set()
    changed = True
    while changed:
        changed = False
        known = frozenset(dependent)
        for name, values in assigned.items():
            if name in dependent:
                continue
            if any(
                expression_depends_on(value, dot_call, assignments, dependent_names=known)
                for value in values
            ):
                dependent.add(name)
                changed = True
        for name, value in augassigns:
            if name in dependent:
                continue
            if expression_depends_on(value, dot_call, assignments, dependent_names=known):
                dependent.add(name)
                changed = True
    return frozenset(dependent)


def _cv_output_pointer(
    func_ast: ast.AST,
    dot_call: ast.AST,
    assignments: Mapping[str, Optional[ast.AST]],
    runtime_names: frozenset[str],
) -> Optional[str]:
    """Return the single tensor the dot-dependent store writes through."""
    dependent_names = _epilogue_dependent_names(func_ast, dot_call, assignments)
    matching_stores = []
    for node in ast.walk(func_ast):
        if not is_tl_call(node, "store"):
            continue
        value = call_argument(node, 1, "value")
        if value is not None and expression_depends_on(
            value,
            dot_call,
            assignments,
            dependent_names=dependent_names,
        ):
            matching_stores.append(node)
    if len(matching_stores) != 1:
        return None
    pointer = call_argument(matching_stores[0], 0, "pointer")
    if pointer is None:
        return None
    bases = pointer_bases(pointer, assignments, runtime_names)
    return next(iter(bases)) if len(bases) == 1 else None


def try_create_automatic_cv_pipeline_policy(
    parsed_ast: ast.AST,
    arg_names: Sequence[str],
    constexpr_names: Sequence[str],
    *,
    planner: Optional[MatmulPolicyPlanner] = None,
):
    """Build the CV pipeline selector when the DSL proves the fused contract.

    The match is deliberately strict and purely structural: no kernel name,
    file, or user hint participates.  Any ambiguity returns ``None`` and
    leaves the ordinary autotune path unchanged.
    """
    func_ast = single_function_ast(parsed_ast)
    if func_ast is None:
        return None

    nodes = list(ast.walk(func_ast))
    dot_calls = [node for node in nodes if is_tl_call(node, "dot")]
    if len(dot_calls) != 1:
        return None
    # The epilogue must stay elementwise: scans, whole-tile reductions and
    # atomics change the output geometry, which the family cannot plan.
    if any(is_reduction_call(node) or is_scan_call(node) or is_atomic_call(node) for node in nodes):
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
    assignments = assignment_map(func_ast)
    dot_call = dot_calls[0]
    if len(dot_call.args) < 2:
        return None
    lhs_pointer = dot_operand_pointer(dot_call.args[0], assignments, runtime_names)
    rhs_pointer = dot_operand_pointer(dot_call.args[1], assignments, runtime_names)
    if lhs_pointer is None or rhs_pointer is None or lhs_pointer == rhs_pointer:
        return None
    output_pointer = _cv_output_pointer(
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
    resolved_planner = planner or CvPipelinePolicyPlanner(
        DEFAULT_A5_MATMUL_TEMPLATES,
        top_k=3,
    )
    m_name, n_name, k_name = shape_names

    def select_runtime_policy(nargs, **kwargs):
        all_args = {**nargs, **kwargs}
        facts = RuntimeFacts(
            tensors=(
                TensorFacts.from_arg(all_args[lhs_pointer]),
                TensorFacts.from_arg(all_args[rhs_pointer]),
            ),
            scalars={
                m_name: runtime_int(all_args[m_name]),
                n_name: runtime_int(all_args[n_name]),
                k_name: runtime_int(all_args[k_name]),
            },
        )
        lhs_dtype = facts.tensors[0].dtype
        rhs_dtype = facts.tensors[1].dtype
        if lhs_dtype is None or rhs_dtype is None:
            raise TypeError(
                "automatic CV policy expected both input tensor arguments to have a dtype"
            )
        if facts.tensors[0].normalized_dtype != facts.tensors[1].normalized_dtype:
            raise TypeError("automatic CV policy requires matching input tensor dtypes")
        problem = MatmulProblem.from_runtime_facts(facts, m_name, n_name, k_name)
        plan = resolved_planner.plan(problem)
        # Grid hints are optional kernel controls, identical to the MM
        # family's contract: emitted only for kernels which explicitly
        # declare both constexpr parameters, and finite classes rather
        # than exact dimensions.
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
        "cv-pipeline",
        roles,
        select_runtime_policy,
        _AUTO_CV_POLICY_VERSION,
    )


class CvPipelinePolicyPlanner(MatmulPolicyPlanner):
    """The MM planner relabeled for cube+vector epilogue pipelines.

    A value-only epilogue does not change the cube tiling problem, so the
    scores, template catalog and candidates are inherited unchanged; only
    the family identity labels differ, keeping telemetry and compile-key
    facts honest about which family planned the launch.
    """

    family_pattern: str = "cv-pipeline"
    family_variant: tuple = ("cv-policy-family", "cv-pipeline")
    template_prefix: str = "cv-template"
