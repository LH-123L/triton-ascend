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

"""VV reduce family: automatic runtime policy for flat scalar-reduce kernels.

Second non-MM family of the runtime-policy design (doc section 4.3, G6,
design section 12 phase C).  It shares the ``RuntimeFacts`` layer and the
generic :mod:`kernel_ast` structural helpers with every other family, but
owns its own structural contract, planner and template catalog.  The family
contract proven at match time is the canonical flat whole-tile reduction::

    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.sum(x)
    tl.store(out_ptr + pid, s)

* exactly one ``tl.arange`` whose length is the ``BLOCK`` constexpr (the
  family meta-parameter vocabulary);
* exactly one runtime scalar ``n`` bounds the arange-derived offset space
  through a ``<``/``>`` comparison (the mask);
* exactly one whole-tile reduction (``tl.sum``/``tl.max``/... ) whose input
  is derived from the arange offset space, with no ``axis`` spelling —
  the reduction must fold everything the program loaded;
* exactly one ``tl.load`` (the flat input tile) and one ``tl.store`` whose
  pointer is *not* arange-derived (one scalar per program, addressing
  derived from ``tl.program_id`` only) and carries no mask;
* no ``tl.dot``, no scans, no atomics, no second load or store.

Any ambiguity fails closed: the matcher returns ``None`` and the ordinary
autotune path stays in charge.  At launch time the selector requires the
input tensor to be flat, C-contiguous and exactly ``n`` elements (the same
contract the pointwise family proves); the output tensor must be
C-contiguous but keeps its own dtype, because reductions commonly
accumulate into a wider type.

The planner ranks finite feature buckets only — exact ``n`` never
identifies a binary — so all shapes inside one bucket share the shortlisted
``BLOCK``/``num_warps`` candidates and therefore one compiled program.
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
_AUTO_VV_REDUCE_META_PARAMETERS = frozenset({"BLOCK"})

_AUTO_VV_REDUCE_POLICY_VERSION = "a5-auto-vv-reduce-v1"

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


def try_create_automatic_reduce_policy(
    parsed_ast: ast.AST,
    arg_names: Sequence[str],
    constexpr_names: Sequence[str],
    *,
    planner: Optional["ReducePolicyPlanner"] = None,
):
    """Build the VV reduce selector when the DSL proves the flat contract.

    The match is deliberately strict and purely structural: no kernel name,
    file, or user hint participates.  Any ambiguity returns ``None`` and
    leaves the ordinary autotune path unchanged.
    """
    func_ast = single_function_ast(parsed_ast)
    if func_ast is None:
        return None

    nodes = list(ast.walk(func_ast))
    if any(is_tl_call(node, "dot") or is_scan_call(node) or is_atomic_call(node) for node in nodes):
        return None

    arange_calls = [node for node in nodes if is_tl_call(node, "arange")]
    if len(arange_calls) != 1:
        return None
    arange_length = call_argument(arange_calls[0], 1, "end")
    if not isinstance(arange_length, ast.Name) or arange_length.id != "BLOCK":
        return None

    reductions = [node for node in nodes if is_reduction_call(node)]
    if len(reductions) != 1:
        return None
    reduction = reductions[0]
    # Only the whole-tile spelling is provable: a single positional input,
    # no axis / keep_dims keywords, otherwise the result shape is unknown.
    if len(reduction.args) != 1 or reduction.keywords:
        return None

    argument_names = frozenset(arg_names)
    constexpr = frozenset(constexpr_names)
    if not _AUTO_VV_REDUCE_META_PARAMETERS.issubset(constexpr):
        return None

    loads = [node for node in nodes if is_tl_call(node, "load")]
    stores = [node for node in nodes if is_tl_call(node, "store")]
    if len(loads) != 1 or len(stores) != 1:
        return None

    assignments = assignment_map(func_ast)
    bound_names = extent_bound_names(func_ast, assignments)
    if len(bound_names) != 1:
        return None
    extent_name = next(iter(bound_names))
    if (
        not extent_name.isidentifier()
        or extent_name not in argument_names
        or extent_name in constexpr
        or extent_name in _AUTO_VV_REDUCE_META_PARAMETERS
    ):
        return None

    runtime_names = argument_names - constexpr - frozenset((extent_name,))

    # The single load must address the flat input tensor through the
    # arange-derived offset space.
    load_pointer = call_argument(loads[0], 0, "pointer")
    if load_pointer is None:
        return None
    load_bases = pointer_bases(load_pointer, assignments, runtime_names)
    if len(load_bases) != 1:
        return None
    input_name = next(iter(load_bases))

    # The reduction input must come from the loaded tile; a reduction over
    # anything else is not the flat contract this family can plan.
    reduction_input = reduction.args[0]
    if not depends_on_arange(reduction_input, assignments):
        return None

    # The store writes one scalar per program: its address must not touch
    # the arange offset space, and a masked store would make the output
    # shape config-dependent in ways the family cannot prove.
    store = stores[0]
    store_pointer = call_argument(store, 0, "pointer")
    if store_pointer is None:
        return None
    if depends_on_arange(store_pointer, assignments):
        return None
    store_bases = pointer_bases(store_pointer, assignments, runtime_names)
    if len(store_bases) != 1:
        return None
    output_name = next(iter(store_bases))
    if output_name == input_name:
        return None
    store_mask = call_argument(store, 2, "mask")
    if store_mask is not None and not (
        isinstance(store_mask, ast.Constant) and store_mask.value is None
    ):
        return None

    if extent_name in (input_name, output_name):
        return None

    roles = ArgumentRoleSpec(
        tensor=(input_name, output_name),
        shape=(extent_name,),
    )
    roles.validate(arg_names)
    resolved_planner = planner or ReducePolicyPlanner(
        DEFAULT_A5_REDUCE_TEMPLATES,
        top_k=3,
    )

    input_and_output = (input_name, output_name)

    def select_runtime_policy(nargs, **kwargs):
        all_args = {**nargs, **kwargs}
        facts = RuntimeFacts(
            tensors=tuple(
                TensorFacts.from_arg(all_args[name]) for name in input_and_output
            ),
            scalars={extent_name: runtime_int(all_args[extent_name])},
        )
        problem = ReduceProblem.from_runtime_facts(facts, extent_name)
        return resolved_planner.plan(problem)

    return RuntimePolicyBinding(
        "vv-reduce",
        roles,
        select_runtime_policy,
        _AUTO_VV_REDUCE_POLICY_VERSION,
    )


@dataclass(frozen=True)
class ReduceProblem:
    """Exact runtime facts of one flat whole-tile reduction launch.

    Values here never directly identify a binary; the planner's shortlist is
    derived from the finite :attr:`bucket` classes only.  ``dtype`` is the
    input dtype (the streamed volume); the output dtype may differ because
    reductions commonly accumulate into a wider type.
    """

    extent: int
    dtype: str

    @classmethod
    def create(
        cls,
        extent: Any,
        dtype: Any,
    ) -> "ReduceProblem":
        extent_value = int(extent)
        if extent_value <= 0:
            raise ValueError("reduce extent must be positive")
        return cls(extent_value, normalize_dtype(dtype))

    @classmethod
    def from_runtime_facts(
        cls,
        facts: RuntimeFacts,
        extent_name: str,
    ) -> "ReduceProblem":
        """Build the reduce problem from the family-agnostic launch facts.

        Enforces the flat contract at the launch boundary: the input tensor
        must expose a dtype and, when shape/stride facts are available, be
        C-contiguous with exactly ``extent`` elements; the output tensor
        must be C-contiguous (any dtype).  A violation means the caller
        broke the structural contract the matcher already proved, so it
        surfaces as a hard error instead of a silently mis-tiled launch.
        """
        if len(facts.tensors) != 2:
            raise TypeError(
                "automatic VV reduce policy expected exactly two tensor arguments"
            )
        input_facts, output_facts = facts.tensors
        if input_facts.dtype is None or output_facts.dtype is None:
            raise TypeError(
                "automatic VV reduce policy expected every tensor argument to have a dtype"
            )
        extent = facts.scalar(extent_name)
        for tensor, kind in ((input_facts, "input"), (output_facts, "output")):
            if not tensor.shape or not tensor.strides:
                # Degraded facts (no shape or no stride information) cannot
                # disprove the contract; the exact extent still bounds the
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
            if not contiguous:
                raise ValueError(
                    f"automatic VV reduce policy requires a C-contiguous {kind} "
                    f"tensor, got shape {tensor.shape} with strides {tensor.strides}"
                )
            if kind == "input" and numel != extent:
                raise ValueError(
                    "automatic VV reduce policy requires a flat input tensor with "
                    f"exactly {extent} elements, got shape {tensor.shape} with "
                    f"strides {tensor.strides}"
                )
        return cls.create(extent, input_facts.dtype)

    @property
    def alignment_class(self) -> str:
        return "n16" if self.extent % 16 == 0 else "tail"

    @property
    def scale_class(self) -> str:
        return extent_scale_class(self.extent)

    @property
    def extent_class(self) -> str:
        return axis_bucket(self.extent)

    @property
    def bucket(self) -> tuple:
        return (
            self.dtype,
            self.alignment_class,
            self.scale_class,
            self.extent_class,
        )

    def ranking_representative(self) -> "ReduceProblem":
        """Return one deterministic problem for every finite feature bucket.

        Candidate ranking must not depend on the first exact shape observed
        in a process; otherwise two calls in the same bucket can shortlist
        different top-k templates and manufacture distinct compile fragments
        even when they ultimately choose the same Config.
        """
        aligned = self.alignment_class == "n16"
        for value in class_representatives(self.extent_class, aligned, self.extent):
            candidate = ReduceProblem.create(value, self.dtype)
            if candidate.bucket == self.bucket:
                return candidate
        # The exact extent is always included as the last candidate value, so
        # a valid ReduceProblem must always make the search succeed.
        raise AssertionError(f"failed to construct representative for bucket {self.bucket!r}")


@dataclass(frozen=True)
class ReduceTemplate:
    """One finite kernel template in the reduce family catalog."""

    name: str
    block: int
    num_warps: int = 4
    dtypes: Tuple[str, ...] = ("float16", "bfloat16", "float32")
    scale_classes: Tuple[str, ...] = ("small", "medium", "large", "xlarge")
    min_extent: int = 1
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
        min_extent: int = 1,
        preferred_buckets: Sequence[Sequence[Any]] = (),
    ) -> "ReduceTemplate":
        dimensions = (block, num_warps, min_extent)
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in dimensions
        ):
            raise ValueError(
                "reduce template block/num_warps/min_extent must be positive integers"
            )
        normalized_dtypes = tuple(normalize_dtype(dtype) for dtype in dtypes)
        unknown_dtypes = sorted(set(normalized_dtypes) - set(_DTYPE_ITEM_SIZES))
        if not normalized_dtypes or unknown_dtypes:
            raise ValueError(
                f"reduce template dtypes must be non-empty and known, unknown: {unknown_dtypes}"
            )
        normalized_scale_classes = tuple(str(value) for value in scale_classes)
        valid_scale_classes = {"small", "medium", "large", "xlarge"}
        if (
            not normalized_scale_classes
            or not set(normalized_scale_classes) <= valid_scale_classes
        ):
            raise ValueError("reduce template scale classes must be non-empty and valid")
        return cls(
            name=name,
            block=block,
            num_warps=num_warps,
            dtypes=normalized_dtypes,
            scale_classes=normalized_scale_classes,
            min_extent=min_extent,
            preferred_buckets=tuple(tuple(bucket) for bucket in preferred_buckets),
        )

    def is_capable(self, problem: ReduceProblem) -> bool:
        return (
            problem.dtype in self.dtypes
            and problem.scale_class in self.scale_classes
            and problem.extent >= self.min_extent
        )

    def grid_tasks(self, problem: ReduceProblem) -> int:
        return _ceil_div(problem.extent, self.block)

    def config_options(self, problem: ReduceProblem) -> dict:
        return {"BLOCK": self.block, "num_warps": self.num_warps}


class ReducePolicyPlanner:
    """Shared shape planner with a finite reduce template catalog.

    The catalog is kernel capability data.  The scoring and feature buckets
    are shared across every flat whole-tile reduction (``tl.sum`` or
    ``tl.max``, any dtype) and never compare against an exact extent.  The
    workload is read-dominated — each program streams ``BLOCK`` elements
    and writes one scalar — so the burst reward weighs slightly higher
    than in the pointwise planner while the padding term stays: a padded
    tail reads real bytes that no output consumes.
    """

    def __init__(
        self,
        catalog: Sequence[ReduceTemplate],
        *,
        top_k: int = 3,
        core_count: int = _A5_VECTOR_CORES,
        vector_width_bytes: int = 256,
        schema_version: str = "a5-vv-reduce-policy-v1",
    ):
        if not catalog:
            raise ValueError("reduce template catalog must not be empty")
        if top_k <= 0 or core_count <= 0 or vector_width_bytes <= 0:
            raise ValueError("top_k, core_count and vector_width_bytes must be positive")
        names = [template.name for template in catalog]
        if len(names) != len(set(names)):
            raise ValueError("reduce template names must be unique")
        self.catalog = tuple(catalog)
        self.top_k = top_k
        self.core_count = core_count
        self.vector_width_bytes = vector_width_bytes
        self.schema_version = schema_version

    def _score(self, problem: ReduceProblem, template: ReduceTemplate) -> tuple:
        tasks = template.grid_tasks(problem)
        waves = _ceil_div(tasks, self.core_count)
        # Calibration (2026-12-13): wave-fill differences below 0.1% decided
        # rankings on pure float noise.  Quantize to the meaningful
        # granularity.
        wave_fill = round(tasks / (waves * self.core_count), 3)
        wave_penalty = (1.0 - wave_fill) * (0.30 if tasks < self.core_count * 2 else 0.08)

        padded = (tasks * template.block) / problem.extent

        item_size = _DTYPE_ITEM_SIZES[problem.dtype]
        elements_per_vector = self.vector_width_bytes // item_size
        vector_penalty = 0.0 if template.block % elements_per_vector == 0 else 0.06

        # A small extent is not a license for a huge per-program block: one
        # or two under-filled programs waste the padded read tail and the
        # idle vector cores, and the oversized block's bandwidth reward
        # cannot pay for that on an unseen small bucket member.
        small_oversized_block_penalty = (
            0.12 if problem.scale_class == "small" and template.block > 4096 else 0.0
        )

        # Read-dominated work amortizes program setup behind long contiguous
        # input bursts.  Reward saturates once each program streams a full
        # 32 KiB, which keeps the term from dominating padding.
        burst_reward = min(template.block * item_size / 32768.0, 0.18)

        # Calibration (2026-12-13 device sweep): num_warps=8 never measured
        # slower than 4 in any same-block pair, and it wins the launch-bound
        # small extents.  Break score ties toward the measured winner; real
        # discriminating terms still dominate this small bias.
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

    def rank(self, problem: ReduceProblem) -> Tuple[ReduceTemplate, ...]:
        candidates = [template for template in self.catalog if template.is_capable(problem)]
        if not candidates:
            raise ValueError(
                f"no capable reduce template for dtype={problem.dtype}, "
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

    def plan(self, problem: ReduceProblem) -> RuntimePolicyResult:
        ranked = self.rank(problem)[:self.top_k]
        # Candidate order is not semantically relevant to autotuning.  Keep it
        # canonical so small exact-extent score changes cannot manufacture a
        # new compile fragment when the shortlisted template set is unchanged.
        candidate_variants = []
        for template in ranked:
            candidate_variants.append(CompileVariant.create(
                ("vv-reduce-template", template.name),
                template.config_options(problem),
                materialize_config=True,
            ))
        candidate_variants = tuple(sorted(
            candidate_variants,
            key=lambda candidate: repr(candidate.fingerprint),
        ))
        # Only facts that can change generated code enter the binary key.  The
        # exact extent and the dtype live in the tiling plan / the native JIT
        # signature respectively; the shortlist records every code-changing
        # tile size.
        facts = {
            "compute_pattern": "vv-reduce",
        }
        actions = {
            "block_mode": "candidate-controlled",
        }
        guards = {
            "positive_extent": True,
        }
        return RuntimePolicyResult(
            CompileVariant.create(("vv-reduce-policy-family", "vv-reduce")),
            StructuredCompileHints.create(self.schema_version, facts, actions, guards),
            RuntimeTilingPlan.create({
                "N": problem.extent,
                "dtype": problem.dtype,
                "feature_bucket": problem.bucket,
            }),
            candidate_variants,
        )


DEFAULT_A5_REDUCE_TEMPLATES = (
    ReduceTemplate.create("reduce-small-512", 512, 4, scale_classes=("small",)),
    ReduceTemplate.create("reduce-small-1024", 1024, 4, scale_classes=("small",)),
    ReduceTemplate.create("reduce-small-1024-w8", 1024, 8, scale_classes=("small",)),
    ReduceTemplate.create("reduce-medium-2048", 2048, 4, scale_classes=("small", "medium")),
    ReduceTemplate.create("reduce-medium-2048-w8", 2048, 8, scale_classes=("small", "medium")),
    # Calibration (2026-12-13 device sweep): at the largest scales the
    # 8192 block beat the 4096 block by 6.5% in real (above the launch
    # overhead floor) work, so the 4096 template stays a medium/large
    # capability only.
    ReduceTemplate.create("reduce-large-4096-w8", 4096, 8,
                          scale_classes=("medium", "large")),
    ReduceTemplate.create("reduce-large-8192-w8", 8192, 8,
                          scale_classes=("medium", "large", "xlarge")),
    # Calibration (2026-12-13 device sweep): a 16384-element fp32 tile
    # overflows the UB at compile time on every measured shape; keep the
    # biggest block a 16-bit-only capability.
    ReduceTemplate.create("reduce-xlarge-16384-w8", 16384, 8,
                          dtypes=("float16", "bfloat16"),
                          scale_classes=("large", "xlarge")),
)
