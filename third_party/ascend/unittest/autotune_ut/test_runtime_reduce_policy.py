# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import ast

import pytest

from triton.backends.ascend.runtime.autotuner import DEFAULT_RUNTIME_POLICY_REGISTRY
from triton.backends.ascend.runtime.pointwise_policy import (
    try_create_automatic_pointwise_policy,
)
from triton.backends.ascend.runtime.reduce_policy import (
    DEFAULT_A5_REDUCE_TEMPLATES,
    ReducePolicyPlanner,
    ReduceProblem,
    ReduceTemplate,
    try_create_automatic_reduce_policy,
)


_SUM_ARGS = ("x_ptr", "out_ptr", "n", "BLOCK")

_AUTO_MM_META = (
    "BLOCK_M",
    "BLOCK_N",
    "BLOCK_K",
    "GROUP_M",
    "DOT_PAD_ONLY_K",
    "DIRECT_PID",
    "VECTOR_N1",
    "STATIC_K_TILES",
    "M_FAST_PID",
)


def _sum_ast():
    """Canonical flat whole-tile reduction: one load, tl.sum, scalar store."""
    source = """
def sum_kernel(x_ptr, out_ptr, n, BLOCK):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    s = tl.sum(x)
    tl.store(out_ptr + pid, s)
"""
    return ast.parse(source)


def _sum_inline_load_ast():
    """Same contract with the load written inside the reduction call."""
    source = """
def sum_kernel(x_ptr, out_ptr, n, BLOCK):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    s = tl.sum(tl.load(x_ptr + offs, mask=mask))
    tl.store(out_ptr + pid, s)
"""
    return ast.parse(source)


def _max_ast():
    """Same contract with a different whole-tile reduction operator."""
    source = """
def max_kernel(x_ptr, out_ptr, n, BLOCK):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=float("-inf"))
    s = tl.max(x)
    tl.store(out_ptr + pid, s)
"""
    return ast.parse(source)


def _pointwise_add_ast():
    """Canonical flat binary add kernel (belongs to the pointwise family)."""
    source = """
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)
"""
    return ast.parse(source)


def _mm_ast():
    source = """
def mm_kernel(a_ptr, b_ptr, out_ptr, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K,
              GROUP_M, DOT_PAD_ONLY_K, DIRECT_PID, VECTOR_N1,
              STATIC_K_TILES, M_FAST_PID):
    rm = tl.arange(0, BLOCK_M)
    rn = tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    a = tl.load(a_ptr + rm[:, None] * K + rk[None, :],
                mask=(rm[:, None] < M) & (rk[None, :] < K))
    b_ptrs = b_ptr + rk[:, None] + rn[None, :] * K
    b = tl.load(b_ptrs, mask=(rk[:, None] < K) & (rn[None, :] < N))
    acc = tl.dot(a, b)
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], acc,
             mask=(rm[:, None] < M) & (rn[None, :] < N))
"""
    return ast.parse(source)


class _FakeTensor:

    def __init__(self, dtype, shape, strides):
        self.dtype = dtype
        self.shape = shape
        self._strides = strides

    def stride(self):
        return self._strides


def _fakes(dtype="float16", numel=1000, out_dtype=None):
    return {
        "x_ptr": _FakeTensor(dtype, (numel,), (1,)),
        "out_ptr": _FakeTensor(
            out_dtype or dtype,
            (max(1, numel // 16384),),
            (1,),
        ),
    }


# ---------------------------------------------------------------------------//
# Structural matcher: positive cases
# ---------------------------------------------------------------------------//


def test_reduce_policy_binds_sum_kernel():
    binding = try_create_automatic_reduce_policy(_sum_ast(), _SUM_ARGS, ("BLOCK",))

    assert binding is not None
    assert binding.family == "vv-reduce"
    roles, selector, version = binding
    assert roles.tensor == ("x_ptr", "out_ptr")
    assert roles.shape == ("n",)
    assert roles.stride == ()
    assert roles.scalar == ()
    assert version == "a5-auto-vv-reduce-v1"


def test_reduce_policy_binds_inline_load_reduction():
    binding = try_create_automatic_reduce_policy(
        _sum_inline_load_ast(), _SUM_ARGS, ("BLOCK",)
    )

    assert binding is not None
    assert binding.roles.tensor == ("x_ptr", "out_ptr")


def test_reduce_policy_binds_other_reduction_operators():
    binding = try_create_automatic_reduce_policy(_max_ast(), _SUM_ARGS, ("BLOCK",))

    assert binding is not None
    assert binding.family == "vv-reduce"
    assert binding.roles.shape == ("n",)


# ---------------------------------------------------------------------------//
# Structural matcher: fail-closed negative cases
# ---------------------------------------------------------------------------//


def _rejects(source, arg_names, constexpr_names=("BLOCK",)):
    parsed_ast = ast.parse(source)
    binding = try_create_automatic_reduce_policy(parsed_ast, arg_names, constexpr_names)
    return binding is None


def test_reduce_policy_rejects_pointwise_kernels():
    # No reduction call: the flat pointwise contract, not this family.
    assert _rejects(
        """
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)
""",
        ("x_ptr", "y_ptr", "out_ptr", "n", "BLOCK"),
    )


def test_reduce_policy_rejects_dot_kernels():
    source = """
def dot_like_kernel(x_ptr, out_ptr, n, BLOCK):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n)
    s = tl.sum(tl.dot(x, x))
    tl.store(out_ptr + pid, s)
"""
    assert _rejects(source, _SUM_ARGS)


def test_reduce_policy_rejects_atomic_kernels():
    source = """
def atomic_kernel(x_ptr, out_ptr, n, BLOCK):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    tl.atomic_add(out_ptr, tl.sum(x))
"""
    assert _rejects(source, _SUM_ARGS)


def test_reduce_policy_rejects_scan_kernels():
    source = """
def scan_kernel(x_ptr, out_ptr, n, BLOCK):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    c = tl.cumsum(x)
    tl.store(out_ptr + pid, tl.sum(c))
"""
    assert _rejects(source, _SUM_ARGS)


def test_reduce_policy_rejects_two_reductions():
    source = """
def minmax_kernel(x_ptr, out_ptr, n, BLOCK):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.sum(x) + tl.max(x)
    tl.store(out_ptr + pid, s)
"""
    assert _rejects(source, _SUM_ARGS)


def test_reduce_policy_rejects_axis_reduction_spelling():
    source = """
def sum_axis_kernel(x_ptr, out_ptr, n, BLOCK):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.sum(x, axis=0)
    tl.store(out_ptr + pid, s)
"""
    assert _rejects(source, _SUM_ARGS)


def test_reduce_policy_rejects_multiple_aranges():
    source = """
def two_d_reduce_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK_M, BLOCK_N):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rm[:, None] < n_rows) & (rn[None, :] < n_cols)
    x = tl.load(x_ptr + rm[:, None] * n_cols + rn[None, :], mask=mask)
    s = tl.sum(x)
    tl.store(out_ptr + pid_m, s)
"""
    binding = try_create_automatic_reduce_policy(
        ast.parse(source),
        ("x_ptr", "out_ptr", "n_rows", "n_cols", "BLOCK_M", "BLOCK_N"),
        ("BLOCK_M", "BLOCK_N"),
    )
    assert binding is None


def test_reduce_policy_rejects_foreign_arange_length():
    source = """
def sum_kernel(x_ptr, out_ptr, n, BLOCK, OTHER):
    pid = tl.program_id(0)
    offs = pid * OTHER + tl.arange(0, OTHER)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + pid, tl.sum(x))
"""
    binding = try_create_automatic_reduce_policy(
        ast.parse(source), ("x_ptr", "out_ptr", "n", "BLOCK", "OTHER"), ("BLOCK", "OTHER")
    )
    assert binding is None


def test_reduce_policy_rejects_missing_block_constexpr():
    binding = try_create_automatic_reduce_policy(_sum_ast(), _SUM_ARGS, ())
    assert binding is None


def test_reduce_policy_rejects_constexpr_extent():
    binding = try_create_automatic_reduce_policy(
        _sum_ast(), _SUM_ARGS, ("BLOCK", "n")
    )
    assert binding is None


def test_reduce_policy_rejects_multiple_extent_names():
    source = """
def sum_kernel(x_ptr, out_ptr, n, m, BLOCK):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = (offs < n) & (offs < m)
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + pid, tl.sum(x))
"""
    assert _rejects(source, ("x_ptr", "out_ptr", "n", "m", "BLOCK"))


def test_reduce_policy_rejects_unmasked_kernel():
    source = """
def sum_kernel(x_ptr, out_ptr, n, BLOCK):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    tl.store(out_ptr + pid, tl.sum(x))
"""
    assert _rejects(source, _SUM_ARGS)


def test_reduce_policy_rejects_unknown_extent_name():
    source = """
def sum_kernel(x_ptr, out_ptr, n, BLOCK):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < ntotal
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + pid, tl.sum(x))
"""
    assert _rejects(source, _SUM_ARGS)


def test_reduce_policy_rejects_two_loads():
    source = """
def paired_reduce_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + pid, tl.sum(x) + tl.sum(y))
"""
    assert _rejects(source, ("x_ptr", "y_ptr", "out_ptr", "n", "BLOCK"))


def test_reduce_policy_rejects_two_stores():
    source = """
def sum_kernel(x_ptr, out_ptr, scratch_ptr, n, BLOCK):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.sum(x)
    tl.store(out_ptr + pid, s)
    tl.store(scratch_ptr + pid, s)
"""
    assert _rejects(source, ("x_ptr", "out_ptr", "scratch_ptr", "n", "BLOCK"))


def test_reduce_policy_rejects_arange_derived_store():
    # A store through the offset space is pointwise output, not one scalar
    # per program: fail closed instead of guessing the output geometry.
    source = """
def broadcast_reduce_kernel(x_ptr, out_ptr, n, BLOCK):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, tl.sum(x), mask=mask)
"""
    assert _rejects(source, ("x_ptr", "out_ptr", "n", "BLOCK"))


def test_reduce_policy_rejects_masked_scalar_store():
    source = """
def sum_kernel(x_ptr, out_ptr, num_programs, n, BLOCK):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.sum(x)
    tl.store(out_ptr + pid, s, mask=pid < num_programs)
"""
    assert _rejects(source, ("x_ptr", "out_ptr", "num_programs", "n", "BLOCK"))


def test_reduce_policy_rejects_in_place_output():
    source = """
def sum_kernel(x_ptr, n, BLOCK):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(x_ptr + pid, tl.sum(x))
"""
    assert _rejects(source, ("x_ptr", "n", "BLOCK"))


def test_reduce_policy_rejects_non_arange_reduction_input():
    source = """
def scalar_reduce_kernel(x_ptr, out_ptr, n, BLOCK):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + pid, tl.sum(n))
"""
    assert _rejects(source, _SUM_ARGS)


# ---------------------------------------------------------------------------//
# Runtime selector: facts extraction and plans
# ---------------------------------------------------------------------------//


def _sum_binding():
    return try_create_automatic_reduce_policy(_sum_ast(), _SUM_ARGS, ("BLOCK",))


def test_reduce_policy_extracts_runtime_facts_and_plans_candidates():
    binding = _sum_binding()
    assert binding is not None
    _, selector, _ = binding

    policy = selector(_fakes(numel=1000), n=1000)

    plan = dict(policy.tiling_plan.data)
    assert plan["N"] == 1000
    assert plan["dtype"] == "float16"
    assert plan["feature_bucket"] == ("float16", "tail", "medium", "le1024")
    assert len(policy.candidates) == 3
    for candidate in policy.candidates:
        options = dict(candidate.options)
        assert isinstance(options["BLOCK"], int)
        assert isinstance(options["num_warps"], int)
        assert candidate.materialize_config


def test_reduce_policy_same_bucket_shares_compile_fragment():
    _, selector, _ = _sum_binding()

    first = selector(_fakes(numel=1000), n=1000)
    second = selector(_fakes(numel=1004), n=1004)

    assert first.compile_key_fragment == second.compile_key_fragment
    # The exact extents stay in the per-call tiling plan only.
    assert dict(first.tiling_plan.data)["N"] == 1000
    assert dict(second.tiling_plan.data)["N"] == 1004


def test_reduce_policy_distinguishes_feature_buckets():
    _, selector, _ = _sum_binding()

    aligned = selector(_fakes(numel=1024), n=1024)
    tail = selector(_fakes(numel=1000), n=1000)

    aligned_bucket = dict(aligned.tiling_plan.data)["feature_bucket"]
    tail_bucket = dict(tail.tiling_plan.data)["feature_bucket"]
    assert aligned_bucket != tail_bucket
    assert aligned_bucket == ("float16", "n16", "medium", "le1024")


def test_reduce_policy_allows_wider_output_dtype():
    _, selector, _ = _sum_binding()

    policy = selector(_fakes(numel=1000, out_dtype="float32"), n=1000)

    assert dict(policy.tiling_plan.data)["dtype"] == "float16"
    assert len(policy.candidates) == 3


def test_reduce_policy_rejects_missing_dtype():
    _, selector, _ = _sum_binding()
    tensors = _fakes(numel=1000)
    tensors["x_ptr"] = _FakeTensor(None, (1000,), (1,))

    with pytest.raises(TypeError):
        selector(tensors, n=1000)


def test_reduce_policy_rejects_non_contiguous_input():
    _, selector, _ = _sum_binding()
    tensors = _fakes(numel=1000)
    tensors["x_ptr"] = _FakeTensor("float16", (1000,), (2,))

    with pytest.raises(ValueError):
        selector(tensors, n=1000)


def test_reduce_policy_rejects_extent_mismatch():
    _, selector, _ = _sum_binding()
    tensors = _fakes(numel=999)

    with pytest.raises(ValueError):
        selector(tensors, n=1000)


def test_reduce_policy_rejects_non_contiguous_output():
    _, selector, _ = _sum_binding()
    tensors = _fakes(numel=1000)
    tensors["out_ptr"] = _FakeTensor("float16", (64,), (0,))

    with pytest.raises(ValueError):
        selector(tensors, n=1000)


def test_reduce_policy_rejects_non_positive_extent():
    _, selector, _ = _sum_binding()

    with pytest.raises(ValueError):
        selector(
            {
                "x_ptr": _FakeTensor("float16", (), ()),
                "out_ptr": _FakeTensor("float16", (), ()),
            },
            n=0,
        )


# ---------------------------------------------------------------------------//
# Planner: representative ranking and template validation
# ---------------------------------------------------------------------------//


def test_reduce_planner_rank_uses_bucket_representatives():
    planner = ReducePolicyPlanner(DEFAULT_A5_REDUCE_TEMPLATES, top_k=3)

    first_names = [template.name for template in planner.rank(ReduceProblem.create(1000, "float16"))]
    second_names = [template.name for template in planner.rank(ReduceProblem.create(1004, "float16"))]

    assert first_names == second_names


def test_reduce_planner_rejects_uncapable_problems():
    planner = ReducePolicyPlanner(
        (ReduceTemplate.create("fp64-only", 1024, 4, dtypes=("float64",)),)
    )

    with pytest.raises(ValueError):
        planner.plan(ReduceProblem.create(1000, "float16"))


def test_reduce_problem_rejects_non_positive_extent():
    with pytest.raises(ValueError):
        ReduceProblem.create(0, "float16")


def test_reduce_problem_classifies_finite_buckets():
    problem = ReduceProblem.create(512, "fp16")
    assert problem.dtype == "float16"
    assert problem.alignment_class == "n16"
    assert problem.scale_class == "small"
    assert problem.extent_class == "le512"

    representative = problem.ranking_representative()
    assert representative.bucket == problem.bucket


def test_reduce_template_validation():
    with pytest.raises(ValueError):
        ReduceTemplate.create("bad-block", 0, 4)
    with pytest.raises(ValueError):
        ReduceTemplate.create("bad-warps", 1024, 0)
    with pytest.raises(ValueError):
        ReduceTemplate.create("bad-dtype", 1024, 4, dtypes=("int128",))
    with pytest.raises(ValueError):
        ReduceTemplate.create("bad-scales", 1024, 4, scale_classes=())

    template = ReduceTemplate.create("capable", 1024, 4, dtypes=("float16",), min_extent=512)
    assert template.is_capable(ReduceProblem.create(1000, "float16"))
    assert not template.is_capable(ReduceProblem.create(100, "float16"))
    assert not template.is_capable(ReduceProblem.create(1000, "float32"))
    assert template.config_options(ReduceProblem.create(1000, "float16")) == {
        "BLOCK": 1024,
        "num_warps": 4,
    }


# ---------------------------------------------------------------------------//
# Registry: G6 multi-family acceptance
# ---------------------------------------------------------------------------//


def test_registry_routes_sum_kernel_to_reduce_family():
    binding = DEFAULT_RUNTIME_POLICY_REGISTRY.resolve(_sum_ast(), _SUM_ARGS, ("BLOCK",))

    assert binding is not None
    assert binding.family == "vv-reduce"


def test_registry_routes_add_kernel_to_pointwise_family():
    add_args = ("x_ptr", "y_ptr", "out_ptr", "n", "BLOCK")
    binding = DEFAULT_RUNTIME_POLICY_REGISTRY.resolve(
        _pointwise_add_ast(), add_args, ("BLOCK",)
    )

    assert binding is not None
    assert binding.family == "vv-pointwise"


def test_registry_prefers_matmul_family_for_dot_kernels():
    mm_args = (
        "a_ptr", "b_ptr", "out_ptr", "M", "N", "K", *_AUTO_MM_META
    )
    binding = DEFAULT_RUNTIME_POLICY_REGISTRY.resolve(_mm_ast(), mm_args, _AUTO_MM_META)

    assert binding is not None
    assert binding.family == "cc-mm"


def test_registry_routes_unmatched_reduction_variants_to_generic():
    # A two-reduction kernel matches no structural family; the generic
    # family is the registry's bounded passthrough of last resort.
    source = """
def minmax_kernel(x_ptr, out_ptr, n, BLOCK):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.sum(x) + tl.max(x)
    tl.store(out_ptr + pid, s)
"""
    binding = DEFAULT_RUNTIME_POLICY_REGISTRY.resolve(
        ast.parse(source), ("x_ptr", "out_ptr", "n", "BLOCK"), ("BLOCK",)
    )

    assert binding is not None
    assert binding.family == "generic"
