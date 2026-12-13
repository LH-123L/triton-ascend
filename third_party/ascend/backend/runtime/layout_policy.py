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

"""VV layout family: automatic runtime policy for 2-D tile transpose kernels.

Fourth family of the runtime-policy design (doc section 4.3, G6, design
section 12 phase C.1 "layout").  The family contract proven at match time
is the canonical square-tile 2-D transpose::

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK + tl.arange(0, BLOCK)
    rn = pid_n * BLOCK + tl.arange(0, BLOCK)
    mask = (rm[:, None] < n_rows) & (rn[None, :] < n_cols)
    x = tl.load(x_ptr + rm[:, None] * n_cols + rn[None, :], mask=mask)
    t = tl.trans(x)
    tl.store(out_ptr + rn[:, None] * n_rows + rm[None, :], t,
             mask=(rn[:, None] < n_cols) & (rm[None, :] < n_rows))

* exactly two ``tl.arange(0, BLOCK)`` calls (the square-tile row/column
  spaces; ``BLOCK`` is the family meta-parameter vocabulary);
* exactly two runtime scalars bound through ``<``/``>`` comparisons (the
  row/column masks) — the two extents name the transposed geometry;
* exactly one ``tl.load`` and one ``tl.store``, each addressing through
  the arange-derived 2-D tile with a single provable pointer base;
* exactly one layout conversion (``tl.trans``/``tl.permute``) whose input
  is the loaded tile, and the stored value derives from it — the policy
  plans the tiling, it does not prove the transpose semantics itself;
* no ``tl.dot``, no reductions/scans, no atomics, no extra load or store.

Any ambiguity fails closed: the matcher returns ``None`` and the ordinary
autotune path stays in charge.  At launch time the selector requires both
tensors to expose the same dtype and, when shape/stride facts are
available, be C-contiguous with exactly ``n_rows * n_cols`` elements.

The problem is deliberately symmetric under swapping the two extents: the
frozenset of bound names has no structural row/column order, so the
bucket, the planner ranking and the compile fragment must not depend on
it either.  Exact extents stay in the tiling plan only — all shapes in
one bucket share the shortlisted ``BLOCK``/``num_warps`` candidates and
therefore one compiled program.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

from .facts import (
    RuntimeFacts,
    TensorFacts,
    axis_bucket,
    class_representatives,
    extent_scale_class,
    normalize_dtype,
    runtime_int,
)
from .kernel_ast import (
    assignment_map,
    call_argument,
    depends_on_arange,
    expression_depends_on,
    extent_bound_names,
    is_atomic_call,
    is_reduction_call,
    is_scan_call,
    is_tl_call,
    pointer_bases,
    single_function_ast,
)
from .runtime_policy import (
    ArgumentRoleSpec,
    CompileVariant,
    RuntimePolicyBinding,
    RuntimePolicyResult,
    RuntimeTilingPlan,
    StructuredCompileHints,
)


#: Family meta-parameter vocabulary: the tunable constexprs the planner owns.
_AUTO_VV_LAYOUT_META_PARAMETERS = frozenset({"BLOCK"})

_AUTO_VV_LAYOUT_POLICY_VERSION = "a5-auto-vv-layout-v1"

#: Wave-model parameter for the A5 vector grid.  Like the MM planner's cube
#: core count this is a host-side scoring constant, not a device query.
_A5_VECTOR_CORES = 28

#: Element size in bytes of every dtype the family understands.  Templates
#: are validated against this table so scoring can never hit an unknown type.
_DTYPE_ITEM_SIZES = {
    "bool": 1,
    "int8": 1,
    "uint8": 1,
    "float16": 2,
    "bfloat16": 2,
    "int16": 2,
    "uint16": 2,
    "float32": 4,
    "int32": 4,
    "uint32": 4,
    "float64": 8,
    "int64": 8,
    "uint64": 8,
}


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def try_create_automatic_layout_policy(
    parsed_ast: ast.AST,
    arg_names: Sequence[str],
    constexpr_names: Sequence[str],
    *,
    planner: Optional["LayoutPolicyPlanner"] = None,
):
    """Build the VV layout selector when the DSL proves the tile contract.

    The match is deliberately strict and purely structural: no kernel name,
    file, or user hint participates.  Any ambiguity returns ``None`` and
    leaves the ordinary autotune path unchanged.
    """
    func_ast = single_function_ast(parsed_ast)
    if func_ast is None:
        return None

    nodes = list(ast.walk(func_ast))
    if any(is_tl_call(node, "dot") or is_reduction_call(node) or is_scan_call(node) or is_atomic_call(node) for node in nodes):
        return None

    arange_calls = [node for node in nodes if is_tl_call(node, "arange")]
    if len(arange_calls) != 2:
        return None
    for arange in arange_calls:
        length = call_argument(arange, 1, "end")
        if not isinstance(length, ast.Name) or length.id != "BLOCK":
            return None

    layout_calls = [
        node for node in nodes
        if is_tl_call(node, "trans") or is_tl_call(node, "permute")
    ]
    if len(layout_calls) != 1:
        return None
    layout_call = layout_calls[0]

    argument_names = frozenset(arg_names)
    constexpr = frozenset(constexpr_names)
    if not _AUTO_VV_LAYOUT_META_PARAMETERS.issubset(constexpr):
        return None

    loads = [node for node in nodes if is_tl_call(node, "load")]
    stores = [node for node in nodes if is_tl_call(node, "store")]
    if len(loads) != 1 or len(stores) != 1:
        return None

    assignments = assignment_map(func_ast)
    bound_names = extent_bound_names(func_ast, assignments)
    if len(bound_names) != 2:
        return None
    for name in bound_names:
        if (
            not name.isidentifier()
            or name not in argument_names
            or name in constexpr
            or name in _AUTO_VV_LAYOUT_META_PARAMETERS
        ):
            return None

    runtime_names = argument_names - constexpr - bound_names

    # The single load must address a 2-D tile built from the arange spaces.
    load_pointer = call_argument(loads[0], 0, "pointer")
    if load_pointer is None:
        return None
    load_bases = pointer_bases(load_pointer, assignments, runtime_names)
    if len(load_bases) != 1:
        return None
    input_name = next(iter(load_bases))
    if not depends_on_arange(load_pointer, assignments):
        return None

    # The layout conversion must fold the loaded tile, and the store must
    # write its result back through the (transposed) tile addressing.
    layout_input = call_argument(layout_call, 0, "input")
    if layout_input is None or not depends_on_arange(layout_input, assignments):
        return None
    store = stores[0]
    store_pointer = call_argument(store, 0, "pointer")
    store_value = call_argument(store, 1, "value")
    if store_pointer is None or store_value is None:
        return None
    if not depends_on_arange(store_pointer, assignments):
        return None
    store_bases = pointer_bases(store_pointer, assignments, runtime_names)
    if len(store_bases) != 1:
        return None
    output_name = next(iter(store_bases))
    if output_name == input_name:
        return None
    if not expression_depends_on(store_value, layout_call, assignments):
        return None

    if bound_names & {input_name, output_name}:
        return None

    roles = ArgumentRoleSpec(
        tensor=(input_name, output_name),
        shape=tuple(sorted(bound_names)),
    )
    roles.validate(arg_names)
    resolved_planner = planner or LayoutPolicyPlanner(
        DEFAULT_A5_LAYOUT_TEMPLATES,
        top_k=3,
    )

    tensor_names = (input_name, output_name)

    def select_runtime_policy(nargs, **kwargs):
        all_args = {**nargs, **kwargs}
        facts = RuntimeFacts(
            tensors=tuple(
                TensorFacts.from_arg(all_args[name]) for name in tensor_names
            ),
            scalars={
                name: runtime_int(all_args[name]) for name in bound_names
            },
        )
        problem = LayoutProblem.from_runtime_facts(facts)
        return resolved_planner.plan(problem)

    return RuntimePolicyBinding(
        "vv-layout",
        roles,
        select_runtime_policy,
        _AUTO_VV_LAYOUT_POLICY_VERSION,
    )


@dataclass(frozen=True)
class LayoutProblem:
    """Exact runtime facts of one 2-D tile transpose launch.

    The two extents are normalized to ``extent_lo <= extent_hi`` because
    the structural contract carries no row/column order; the bucket is
    symmetric under the swap.  Values here never directly identify a
    binary; the planner's shortlist is derived from the finite
    :attr:`bucket` classes only.
    """

    extent_lo: int
    extent_hi: int
    dtype: str

    @classmethod
    def create(
        cls,
        first: Any,
        second: Any,
        dtype: Any,
    ) -> "LayoutProblem":
        dimensions = sorted(int(value) for value in (first, second))
        if any(value <= 0 for value in dimensions):
            raise ValueError("layout extents must be positive")
        return cls(dimensions[0], dimensions[1], normalize_dtype(dtype))

    @classmethod
    def from_runtime_facts(
        cls,
        facts: RuntimeFacts,
    ) -> "LayoutProblem":
        """Build the layout problem from the family-agnostic launch facts.

        Enforces the tile contract at the launch boundary: both tensors
        must expose the same dtype and, when shape/stride facts are
        available, be C-contiguous with exactly ``lo * hi`` elements.  A
        violation means the caller broke the structural contract the
        matcher already proved, so it surfaces as a hard error instead of
        a silently mis-tiled launch.
        """
        if len(facts.tensors) != 2:
            raise TypeError(
                "automatic VV layout policy expected exactly two tensor arguments"
            )
        if len(facts.scalars) != 2:
            raise TypeError(
                "automatic VV layout policy expected exactly two extent scalars"
            )
        dtypes = {tensor.normalized_dtype for tensor in facts.tensors}
        if None in dtypes:
            raise TypeError(
                "automatic VV layout policy expected every tensor argument to have a dtype"
            )
        if len(dtypes) != 1:
            raise TypeError("automatic VV layout policy requires matching tensor dtypes")
        extents = [int(value) for value in facts.scalars.values()]
        lo, hi = min(extents), max(extents)
        for tensor in facts.tensors:
            if not tensor.shape or not tensor.strides:
                # Degraded facts (no shape or no stride information) cannot
                # disprove the contract; the exact extents still bound the
                # plan below.
                continue
            expected_stride = 1
            contiguous = True
            numel = 1
            for dim, stride in zip(reversed(tensor.shape), reversed(tensor.strides)):
                if stride != expected_stride:
                    contiguous = False
                    break
                expected_stride *= dim
                numel *= dim
            if not contiguous or numel != lo * hi:
                raise ValueError(
                    "automatic VV layout policy requires C-contiguous tensors with "
                    f"exactly {lo * hi} elements, got shape {tensor.shape} with "
                    f"strides {tensor.strides}"
                )
        return cls.create(lo, hi, facts.tensors[0].dtype)

    @property
    def numel(self) -> int:
        return self.extent_lo * self.extent_hi

    @property
    def alignment_class(self) -> str:
        aligned = self.extent_lo % 16 == 0 and self.extent_hi % 16 == 0
        return "n16" if aligned else "tail"

    @property
    def scale_class(self) -> str:
        return extent_scale_class(self.numel)

    @property
    def bucket(self) -> tuple:
        return (
            self.dtype,
            self.alignment_class,
            self.scale_class,
            axis_bucket(self.extent_lo),
            axis_bucket(self.extent_hi),
        )

    def ranking_representative(self) -> "LayoutProblem":
        """Return one deterministic problem for every finite feature bucket.

        Candidate ranking must not depend on the first exact shape observed
        in a process; otherwise two calls in the same bucket can shortlist
        different top-k templates and manufacture distinct compile fragments
        even when they ultimately choose the same Config.
        """
        lo_candidates = class_representatives(
            axis_bucket(self.extent_lo), self.extent_lo % 16 == 0, self.extent_lo
        )
        hi_candidates = class_representatives(
            axis_bucket(self.extent_hi), self.extent_hi % 16 == 0, self.extent_hi
        )
        for lo in lo_candidates:
            for hi in hi_candidates:
                candidate = LayoutProblem.create(lo, hi, self.dtype)
                if candidate.bucket == self.bucket:
                    return candidate
        # The exact extents are always included as the last candidate pair,
        # so a valid LayoutProblem must always make the search succeed.
        raise AssertionError(f"failed to construct representative for bucket {self.bucket!r}")


@dataclass(frozen=True)
class LayoutTemplate:
    """One finite kernel template in the layout family catalog."""

    name: str
    block: int
    num_warps: int = 4
    dtypes: Tuple[str, ...] = ("float16", "bfloat16", "float32")
    scale_classes: Tuple[str, ...] = ("small", "medium", "large", "xlarge")
    min_numel: int = 1
    preferred_buckets: Tuple[tuple, ...] = ()

    @classmethod
    def create(
        cls,
        name: str,
        block: int,
        num_warps: int = 4,
        *,
        dtypes: Sequence[str] = ("float16", "bfloat16", "float32"),
        scale_classes: Sequence[str] = ("small", "medium", "large", "xlarge"),
        min_numel: int = 1,
        preferred_buckets: Sequence[Sequence[Any]] = (),
    ) -> "LayoutTemplate":
        dimensions = (block, num_warps, min_numel)
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in dimensions
        ):
            raise ValueError(
                "layout template block/num_warps/min_numel must be positive integers"
            )
        normalized_dtypes = tuple(normalize_dtype(dtype) for dtype in dtypes)
        unknown_dtypes = sorted(set(normalized_dtypes) - set(_DTYPE_ITEM_SIZES))
        if not normalized_dtypes or unknown_dtypes:
            raise ValueError(
                f"layout template dtypes must be non-empty and known, unknown: {unknown_dtypes}"
            )
        normalized_scale_classes = tuple(str(value) for value in scale_classes)
        valid_scale_classes = {"small", "medium", "large", "xlarge"}
        if (
            not normalized_scale_classes
            or not set(normalized_scale_classes) <= valid_scale_classes
        ):
            raise ValueError("layout template scale classes must be non-empty and valid")
        return cls(
            name=name,
            block=block,
            num_warps=num_warps,
            dtypes=normalized_dtypes,
            scale_classes=normalized_scale_classes,
            min_numel=min_numel,
            preferred_buckets=tuple(tuple(bucket) for bucket in preferred_buckets),
        )

    def is_capable(self, problem: LayoutProblem) -> bool:
        return (
            problem.dtype in self.dtypes
            and problem.scale_class in self.scale_classes
            and problem.numel >= self.min_numel
        )

    def grid_tasks(self, problem: LayoutProblem) -> int:
        return (
            _ceil_div(problem.extent_hi, self.block)
            * _ceil_div(problem.extent_lo, self.block)
        )

    def config_options(self, problem: LayoutProblem) -> dict:
        return {"BLOCK": self.block, "num_warps": self.num_warps}


class LayoutPolicyPlanner:
    """Shared shape planner with a finite layout template catalog.

    The catalog is kernel capability data.  The scoring and feature buckets
    are shared across every square-tile transpose kernel (any dtype) and
    never compare against an exact extent pair.  A transpose reads each
    ``BLOCK x BLOCK`` tile once and writes its transpose once, so the burst
    reward weighs the tile volume against both directions of the move.
    """

    def __init__(
        self,
        catalog: Sequence[LayoutTemplate],
        *,
        top_k: int = 3,
        core_count: int = _A5_VECTOR_CORES,
        vector_width_bytes: int = 256,
        schema_version: str = "a5-vv-layout-policy-v1",
    ):
        if not catalog:
            raise ValueError("layout template catalog must not be empty")
        if top_k <= 0 or core_count <= 0 or vector_width_bytes <= 0:
            raise ValueError("top_k, core_count and vector_width_bytes must be positive")
        names = [template.name for template in catalog]
        if len(names) != len(set(names)):
            raise ValueError("layout template names must be unique")
        self.catalog = tuple(catalog)
        self.top_k = top_k
        self.core_count = core_count
        self.vector_width_bytes = vector_width_bytes
        self.schema_version = schema_version

    def _score(self, problem: LayoutProblem, template: LayoutTemplate) -> tuple:
        grid_lo = _ceil_div(problem.extent_lo, template.block)
        grid_hi = _ceil_div(problem.extent_hi, template.block)
        tasks = grid_lo * grid_hi
        waves = _ceil_div(tasks, self.core_count)
        # Calibration (2026-12-13): wave-fill differences below 0.1% decided
        # rankings on pure float noise.  Quantize to the meaningful
        # granularity.
        wave_fill = round(tasks / (waves * self.core_count), 3)
        wave_penalty = (1.0 - wave_fill) * (0.30 if tasks < self.core_count * 2 else 0.08)

        padded = (grid_lo * grid_hi * template.block * template.block) / problem.numel

        item_size = _DTYPE_ITEM_SIZES[problem.dtype]
        elements_per_vector = self.vector_width_bytes // item_size
        vector_penalty = 0.0 if template.block % elements_per_vector == 0 else 0.06

        # A small problem is not a license for a huge tile: one or two
        # under-filled programs waste both the padded tail and the idle
        # vector cores, and the tile's bandwidth reward cannot pay for that
        # on an unseen small bucket member.
        small_oversized_block_penalty = (
            0.12 if problem.scale_class == "small" and template.block > 128 else 0.0
        )

        # A tile transpose moves each BLOCK x BLOCK tile twice (read + its
        # transposed write).  Reward saturates at 64 KiB of tile volume so
        # the term cannot dominate padding.
        burst_reward = min(
            template.block * template.block * item_size / 65536.0, 0.12
        )

        # Calibration (2026-12-13 device sweep): num_warps=8 never measured
        # slower than 4 in any same-block pair.  Break score ties toward the
        # measured winner; real discriminating terms still dominate this
        # small bias.
        warp_preference = 0.01 if template.num_warps >= 8 else 0.0

        total = (
            padded
            + wave_penalty
            + vector_penalty
            + small_oversized_block_penalty
            - burst_reward
            - warp_preference
        )
        return total, padded, -wave_fill, template.name

    def rank(self, problem: LayoutProblem) -> Tuple[LayoutTemplate, ...]:
        candidates = [template for template in self.catalog if template.is_capable(problem)]
        if not candidates:
            raise ValueError(
                f"no capable layout template for dtype={problem.dtype}, "
                f"scale={problem.scale_class}"
            )
        # Routing tables learned from offline measurements only ever carry
        # finite feature buckets; unknown buckets keep the analytical
        # fallback below.
        preferred = [
            template for template in candidates
            if problem.bucket in template.preferred_buckets
        ]
        if preferred:
            # A learned family is a priority, not an exclusive whitelist; the
            # bounded candidate/cache contract is preserved.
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

    def plan(self, problem: LayoutProblem) -> RuntimePolicyResult:
        ranked = self.rank(problem)[:self.top_k]
        # Candidate order is not semantically relevant to autotuning.  Keep it
        # canonical so small exact-extent score changes cannot manufacture a
        # new compile fragment when the shortlisted template set is unchanged.
        candidate_variants = []
        for template in ranked:
            candidate_variants.append(CompileVariant.create(
                ("vv-layout-template", template.name),
                template.config_options(problem),
                materialize_config=True,
            ))
        candidate_variants = tuple(sorted(
            candidate_variants,
            key=lambda candidate: repr(candidate.fingerprint),
        ))
        # Only facts that can change generated code enter the binary key.  The
        # exact extents and the dtype live in the tiling plan / the native JIT
        # signature respectively; the shortlist records every code-changing
        # tile size.
        facts = {
            "compute_pattern": "vv-layout",
        }
        actions = {
            "block_mode": "candidate-controlled",
        }
        guards = {
            "positive_extents": True,
        }
        return RuntimePolicyResult(
            CompileVariant.create(("vv-layout-policy-family", "vv-layout")),
            StructuredCompileHints.create(self.schema_version, facts, actions, guards),
            RuntimeTilingPlan.create({
                "EXTENT_LO": problem.extent_lo,
                "EXTENT_HI": problem.extent_hi,
                "NUMEL": problem.numel,
                "dtype": problem.dtype,
                "feature_bucket": problem.bucket,
            }),
            candidate_variants,
        )


DEFAULT_A5_LAYOUT_TEMPLATES = (
    LayoutTemplate.create("layout-16-w4", 16, 4),
    LayoutTemplate.create("layout-32-w4", 32, 4),
    LayoutTemplate.create("layout-32-w8", 32, 8),
    # Calibration (2026-12-13 device sweep): 64-element tiles win for fp32
    # (4096x4096: 197.7us vs 206us for 32), but the same tiles cost the
    # 16-bit transpose 72% more (195us vs 113us for 32-w8) — keep them a
    # 32-bit-only capability.
    LayoutTemplate.create("layout-64-w4", 64, 4, dtypes=("float32",)),
    LayoutTemplate.create("layout-64-w8", 64, 8, dtypes=("float32",)),
    # Calibration (2026-12-13 device sweep): the 128 tile failed BiShengIR
    # compilation (UB overflow) on every measured fp32 shape and was the
    # worst fp16 config by 74%.  It stays constructible for custom users
    # but is not part of the default catalog.
)
