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

"""VV pointwise family: automatic runtime policy for flat elementwise kernels.

This module implements the first non-MM family of the runtime-policy design
(doc section 4.3, G6).  It mirrors :mod:`matmul_policy` exactly at the SPI
level: a structural matcher (:func:`try_create_automatic_pointwise_policy`)
registers under the family id ``vv-pointwise`` and returns a
:class:`RuntimePolicyBinding` built from pure structural facts — no
kernel-name selector is consulted anywhere.

The family contract proven at match time is the canonical flat pointwise
form::

    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)

* exactly one ``tl.arange`` whose length is the ``BLOCK`` constexpr (the
  family meta-parameter vocabulary);
* exactly one runtime scalar ``n`` bounds the arange-derived offset space
  through a ``<``/``>`` comparison (the mask);
* no ``tl.dot`` (the ``cc-mm`` family owns those kernels), no reduction or
  scan operators, and no atomics;
* at least one ``tl.load`` and one ``tl.store``, each with a single provable
  kernel pointer base.

Any ambiguity fails closed: the matcher returns ``None`` and the ordinary
autotune path stays in charge.  At launch time the selector additionally
requires every tensor argument to be C-contiguous with exactly ``n``
elements (the flat contract); violations raise like the MM family does,
because the structural proof has already promised this shape of call.

The planner itself only ranks finite feature buckets — exact ``n`` never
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
    depends_on_arange as _depends_on_arange,
    extent_bound_names as _extent_bound_names,
    is_atomic_call as _is_atomic_call,
    is_reduction_call as _is_reduction_call,
    is_scan_call as _is_scan_call,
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


#: tl.* operators that fold the iteration space (reductions and scans): the
#: shared vocabulary lives in kernel_ast (REDUCTION_OPERATOR_ATTRS for
#: tensor->scalar folds, SCAN_OPERATOR_ATTRS for tensor->tensor folds).
#: A pointwise kernel rejects both sets entirely.

#: Family meta-parameter vocabulary: the tunable constexprs the planner owns.
_AUTO_VV_META_PARAMETERS = frozenset({"BLOCK"})

_AUTO_VV_POLICY_VERSION = "a5-auto-vv-v1"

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


def _contains_dot_or_reduction_call(func_ast: ast.AST) -> bool:
    """Return whether the kernel folds its iteration space or uses atomics.

    ``tl.dot`` kernels belong to the ``cc-mm`` family; reductions, scans and
    atomics belong to the ``vv-reduce`` family (or fail closed).  Their
    presence means this matcher cannot prove the pointwise contract.
    """
    for node in ast.walk(func_ast):
        if not isinstance(node, ast.Call):
            continue
        if (
            is_tl_call(node, "dot")
            or _is_reduction_call(node)
            or _is_scan_call(node)
            or _is_atomic_call(node)
        ):
            return True
    return False


def try_create_automatic_pointwise_policy(
    parsed_ast: ast.AST,
    arg_names: Sequence[str],
    constexpr_names: Sequence[str],
    *,
    planner: Optional["PointwisePolicyPlanner"] = None,
):
    """Build the VV pointwise selector when the DSL proves the flat contract.

    The match is deliberately strict and purely structural: no kernel name,
    file, or user hint participates.  Any ambiguity returns ``None`` and
    leaves the ordinary autotune path unchanged.
    """
    func_ast = single_function_ast(parsed_ast)
    if func_ast is None:
        return None

    if _contains_dot_or_reduction_call(func_ast):
        return None

    arange_calls = [node for node in ast.walk(func_ast) if is_tl_call(node, "arange")]
    if len(arange_calls) != 1:
        return None
    arange_length = call_argument(arange_calls[0], 1, "end")
    if not isinstance(arange_length, ast.Name) or arange_length.id != "BLOCK":
        return None

    argument_names = frozenset(arg_names)
    constexpr = frozenset(constexpr_names)
    if not _AUTO_VV_META_PARAMETERS.issubset(constexpr):
        return None

    loads = [node for node in ast.walk(func_ast) if is_tl_call(node, "load")]
    stores = [node for node in ast.walk(func_ast) if is_tl_call(node, "store")]
    if not loads or not stores:
        return None

    assignments = assignment_map(func_ast)
    bound_names = _extent_bound_names(func_ast, assignments)
    if len(bound_names) != 1:
        return None
    extent_name = next(iter(bound_names))
    if (
        not extent_name.isidentifier()
        or extent_name not in argument_names
        or extent_name in constexpr
        or extent_name in _AUTO_VV_META_PARAMETERS
    ):
        return None

    runtime_names = argument_names - constexpr - frozenset((extent_name,))
    pointer_names = []
    for node in (*loads, *stores):
        pointer = call_argument(node, 0, "pointer")
        if pointer is None:
            return None
        bases = pointer_bases(pointer, assignments, runtime_names)
        if len(bases) != 1:
            return None
        (base,) = bases
        if base not in pointer_names:
            pointer_names.append(base)
    if not pointer_names or extent_name in pointer_names:
        return None

    roles = ArgumentRoleSpec(
        tensor=tuple(pointer_names),
        shape=(extent_name,),
    )
    roles.validate(arg_names)
    resolved_planner = planner or PointwisePolicyPlanner(
        DEFAULT_A5_POINTWISE_TEMPLATES,
        top_k=3,
    )

    tensor_names = tuple(pointer_names)

    def select_runtime_policy(nargs, **kwargs):
        all_args = {**nargs, **kwargs}
        facts = RuntimeFacts(
            tensors=tuple(
                TensorFacts.from_arg(all_args[name]) for name in tensor_names
            ),
            scalars={extent_name: runtime_int(all_args[extent_name])},
        )
        problem = PointwiseProblem.from_runtime_facts(facts, extent_name)
        return resolved_planner.plan(problem)

    return RuntimePolicyBinding(
        "vv-pointwise",
        roles,
        select_runtime_policy,
        _AUTO_VV_POLICY_VERSION,
    )


@dataclass(frozen=True)
class PointwiseProblem:
    """Exact runtime facts of one flat pointwise launch.

    Values here never directly identify a binary; the planner's shortlist is
    derived from the finite :attr:`bucket` classes only.
    """

    extent: int
    dtype: str

    @classmethod
    def create(
        cls,
        extent: Any,
        dtype: Any,
    ) -> "PointwiseProblem":
        extent_value = int(extent)
        if extent_value <= 0:
            raise ValueError("pointwise extent must be positive")
        return cls(extent_value, normalize_dtype(dtype))

    @classmethod
    def from_runtime_facts(
        cls,
        facts: RuntimeFacts,
        extent_name: str,
    ) -> "PointwiseProblem":
        """Build the pointwise problem from the family-agnostic launch facts.

        Enforces the flat contract at the launch boundary: every tensor must
        expose the same dtype and, when shape/stride facts are available, be
        C-contiguous with exactly ``extent`` elements.  A violation means the
        caller broke the structural contract the matcher already proved, so
        it surfaces as a hard error instead of a silently mis-tiled launch.
        """
        dtypes = {tensor.normalized_dtype for tensor in facts.tensors}
        if None in dtypes:
            raise TypeError(
                "automatic VV policy expected every tensor argument to have a dtype"
            )
        if len(dtypes) != 1:
            raise TypeError("automatic VV policy requires matching tensor dtypes")
        extent = facts.scalar(extent_name)
        for tensor in facts.tensors:
            if not tensor.shape or not tensor.strides:
                # Degraded facts (no shape or no stride information) cannot
                # disprove the contract; the exact extent still bounds the
                # plan below.
                continue
            expected_stride = 1
            contiguous = True
            for dim, stride in zip(reversed(tensor.shape), reversed(tensor.strides)):
                if stride != expected_stride:
                    contiguous = False
                    break
                expected_stride *= dim
            numel = 1
            for dim in tensor.shape:
                numel *= dim
            if not contiguous or numel != extent:
                raise ValueError(
                    "automatic VV policy requires flat C-contiguous tensors with "
                    f"exactly {extent} elements, got shape {tensor.shape} with "
                    f"strides {tensor.strides}"
                )
        return cls.create(extent, facts.tensors[0].dtype)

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

    def ranking_representative(self) -> "PointwiseProblem":
        """Return one deterministic problem for every finite feature bucket.

        Candidate ranking must not depend on the first exact shape observed
        in a process; otherwise two calls in the same bucket can shortlist
        different top-k templates and manufacture distinct compile fragments
        even when they ultimately choose the same Config.
        """
        aligned = self.alignment_class == "n16"
        for value in class_representatives(self.extent_class, aligned, self.extent):
            candidate = PointwiseProblem.create(value, self.dtype)
            if candidate.bucket == self.bucket:
                return candidate
        # The exact extent is always included as the last candidate value, so
        # a valid PointwiseProblem must always make the search succeed.
        raise AssertionError(f"failed to construct representative for bucket {self.bucket!r}")


@dataclass(frozen=True)
class PointwiseTemplate:
    """One finite kernel template in the pointwise family catalog."""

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
    ) -> "PointwiseTemplate":
        dimensions = (block, num_warps, min_extent)
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in dimensions
        ):
            raise ValueError(
                "pointwise template block/num_warps/min_extent must be positive integers"
            )
        normalized_dtypes = tuple(normalize_dtype(dtype) for dtype in dtypes)
        unknown_dtypes = sorted(set(normalized_dtypes) - set(_DTYPE_ITEM_SIZES))
        if not normalized_dtypes or unknown_dtypes:
            raise ValueError(
                f"pointwise template dtypes must be non-empty and known, unknown: {unknown_dtypes}"
            )
        normalized_scale_classes = tuple(str(value) for value in scale_classes)
        valid_scale_classes = {"small", "medium", "large", "xlarge"}
        if (
            not normalized_scale_classes
            or not set(normalized_scale_classes) <= valid_scale_classes
        ):
            raise ValueError("pointwise template scale classes must be non-empty and valid")
        return cls(
            name=name,
            block=block,
            num_warps=num_warps,
            dtypes=normalized_dtypes,
            scale_classes=normalized_scale_classes,
            min_extent=min_extent,
            preferred_buckets=tuple(tuple(bucket) for bucket in preferred_buckets),
        )

    def is_capable(self, problem: PointwiseProblem) -> bool:
        return (
            problem.dtype in self.dtypes
            and problem.scale_class in self.scale_classes
            and problem.extent >= self.min_extent
        )

    def grid_tasks(self, problem: PointwiseProblem) -> int:
        return _ceil_div(problem.extent, self.block)

    def config_options(self, problem: PointwiseProblem) -> dict:
        return {"BLOCK": self.block, "num_warps": self.num_warps}


class PointwisePolicyPlanner:
    """Shared shape planner with a finite pointwise template catalog.

    The catalog is kernel capability data.  The scoring and feature buckets
    are shared across every flat pointwise kernel (two loads or one, any
    dtype) and never compare against an exact extent.
    """

    def __init__(
        self,
        catalog: Sequence[PointwiseTemplate],
        *,
        top_k: int = 3,
        core_count: int = _A5_VECTOR_CORES,
        vector_width_bytes: int = 256,
        schema_version: str = "a5-vv-policy-v1",
    ):
        if not catalog:
            raise ValueError("pointwise template catalog must not be empty")
        if top_k <= 0 or core_count <= 0 or vector_width_bytes <= 0:
            raise ValueError("top_k, core_count and vector_width_bytes must be positive")
        names = [template.name for template in catalog]
        if len(names) != len(set(names)):
            raise ValueError("pointwise template names must be unique")
        self.catalog = tuple(catalog)
        self.top_k = top_k
        self.core_count = core_count
        self.vector_width_bytes = vector_width_bytes
        self.schema_version = schema_version

    def _score(self, problem: PointwiseProblem, template: PointwiseTemplate) -> tuple:
        tasks = template.grid_tasks(problem)
        waves = _ceil_div(tasks, self.core_count)
        # Calibration (2026-12-13): wave-fill differences below 0.1% decided
        # rankings on pure float noise (4096 vs 8192 at 10M differed by 1e-6
        # while measuring 5% apart).  Quantize to the meaningful granularity.
        wave_fill = round(tasks / (waves * self.core_count), 3)
        wave_penalty = (1.0 - wave_fill) * (0.30 if tasks < self.core_count * 2 else 0.08)

        padded = (tasks * template.block) / problem.extent

        item_size = _DTYPE_ITEM_SIZES[problem.dtype]
        elements_per_vector = self.vector_width_bytes // item_size
        vector_penalty = 0.0 if template.block % elements_per_vector == 0 else 0.06

        # A small extent is not a license for a huge per-program block: one
        # or two under-filled programs waste both the padded tail and the
        # idle vector cores, and the oversized block's bandwidth reward
        # cannot pay for that on an unseen small bucket member.
        small_oversized_block_penalty = (
            0.12 if problem.scale_class == "small" and template.block > 2048 else 0.0
        )

        # Bandwidth-bound elementwise work amortizes program setup behind
        # long contiguous bursts.  Reward saturates once each program streams
        # a full 32 KiB, which keeps the term from dominating padding.
        burst_reward = min(template.block * item_size / 32768.0, 0.15)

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

    def rank(self, problem: PointwiseProblem) -> Tuple[PointwiseTemplate, ...]:
        candidates = [template for template in self.catalog if template.is_capable(problem)]
        if not candidates:
            raise ValueError(
                f"no capable pointwise template for dtype={problem.dtype}, "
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

    def plan(self, problem: PointwiseProblem) -> RuntimePolicyResult:
        ranked = self.rank(problem)[:self.top_k]
        # Candidate order is not semantically relevant to autotuning.  Keep it
        # canonical so small exact-extent score changes cannot manufacture a
        # new compile fragment when the shortlisted template set is unchanged.
        candidate_variants = []
        for template in ranked:
            candidate_variants.append(CompileVariant.create(
                ("vv-template", template.name),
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
            "compute_pattern": "vv-pointwise",
        }
        actions = {
            "block_mode": "candidate-controlled",
        }
        guards = {
            "positive_extent": True,
        }
        return RuntimePolicyResult(
            CompileVariant.create(("vv-policy-family", "vv-pointwise")),
            StructuredCompileHints.create(self.schema_version, facts, actions, guards),
            RuntimeTilingPlan.create({
                "N": problem.extent,
                "dtype": problem.dtype,
                "feature_bucket": problem.bucket,
            }),
            candidate_variants,
        )


DEFAULT_A5_POINTWISE_TEMPLATES = (
    PointwiseTemplate.create("small-256", 256, 4, scale_classes=("small",)),
    PointwiseTemplate.create("small-256-w8", 256, 8, scale_classes=("small",)),
    PointwiseTemplate.create("small-512", 512, 4, scale_classes=("small",)),
    PointwiseTemplate.create("small-512-w8", 512, 8, scale_classes=("small",)),
    PointwiseTemplate.create("medium-1024", 1024, 4, scale_classes=("small", "medium")),
    PointwiseTemplate.create("medium-1024-w8", 1024, 8, scale_classes=("small", "medium")),
    PointwiseTemplate.create("medium-2048", 2048, 4, scale_classes=("small", "medium")),
    # Calibration (2026-12-13 device sweep): at xlarge scale the 4096 block
    # never beat the 8192 block (2-7% behind in fp32, tied at best in fp16),
    # so it stays a medium/large capability — same contract as the reduce
    # family's 4096 template.
    PointwiseTemplate.create("medium-4096", 4096, 8, scale_classes=("medium", "large")),
    PointwiseTemplate.create("large-8192", 8192, 8, scale_classes=("medium", "large", "xlarge")),
    # Calibration (2026-12-13 device sweep): a 16384-element fp32 tile
    # overflows the UB at compile time on every measured shape, while the
    # 16-bit variants compile and win the 10M-element case.  Keep the
    # biggest block a 16-bit-only capability.
    PointwiseTemplate.create("xlarge-16384", 16384, 8,
                             dtypes=("float16", "bfloat16"),
                             scale_classes=("large", "xlarge")),
)
