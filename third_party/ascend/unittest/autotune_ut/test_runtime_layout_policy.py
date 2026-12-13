# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import ast

import pytest

from triton.backends.ascend.runtime.autotuner import DEFAULT_RUNTIME_POLICY_REGISTRY
from triton.backends.ascend.runtime.layout_policy import (
    DEFAULT_A5_LAYOUT_TEMPLATES,
    LayoutPolicyPlanner,
    LayoutProblem,
    LayoutTemplate,
    try_create_automatic_layout_policy,
)


_TRANSPOSE_ARGS = ("x_ptr", "out_ptr", "n_rows", "n_cols", "BLOCK")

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


def _transpose_ast(layout_op="tl.trans(x)", swap_store=True):
    """Canonical square-tile 2-D transpose: one load, one layout op, one store."""
    if swap_store:
        store_line = (
            "tl.store(out_ptr + rn[:, None] * n_rows + rm[None, :], t,\n"
            "             mask=(rm[:, None] < n_rows) & (rn[None, :] < n_cols))"
        )
    else:
        store_line = (
            "tl.store(out_ptr + rm[:, None] * n_cols + rn[None, :], t,\n"
            "             mask=(rm[:, None] < n_rows) & (rn[None, :] < n_cols))"
        )
    source = """
def transpose_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK + tl.arange(0, BLOCK)
    rn = pid_n * BLOCK + tl.arange(0, BLOCK)
    mask = (rm[:, None] < n_rows) & (rn[None, :] < n_cols)
    x = tl.load(x_ptr + rm[:, None] * n_cols + rn[None, :], mask=mask)
    t = %s
    %s
""" % (layout_op, store_line)
    return ast.parse(source)


def _pointwise_add_ast():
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


def _sum_ast():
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


def _relu_mm_ast():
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
    b = tl.load(b_ptrs,
                mask=(rk[:, None] < K) & (rn[None, :] < N))
    acc = tl.dot(a, b)
    acc = tl.maximum(acc, 0.0)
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


def _fakes(rows=1000, cols=512, dtype="float32"):
    numel = rows * cols
    return {
        "x_ptr": _FakeTensor(dtype, (rows, cols), (cols, 1)),
        "out_ptr": _FakeTensor(dtype, (rows, cols), (cols, 1)),
    }


# ---------------------------------------------------------------------------//
# Structural matcher: positive cases
# ---------------------------------------------------------------------------//


def test_layout_policy_binds_transpose_kernel():
    binding = try_create_automatic_layout_policy(
        _transpose_ast(), _TRANSPOSE_ARGS, ("BLOCK",)
    )

    assert binding is not None
    assert binding.family == "vv-layout"
    roles, selector, version = binding
    assert roles.tensor == ("x_ptr", "out_ptr")
    assert roles.shape == ("n_cols", "n_rows")
    assert roles.stride == ()
    assert roles.scalar == ()
    assert version == "a5-auto-vv-layout-v1"


def test_layout_policy_binds_permute_kernel():
    binding = try_create_automatic_layout_policy(
        _transpose_ast(layout_op="tl.permute(x, (1, 0))"),
        _TRANSPOSE_ARGS,
        ("BLOCK",),
    )

    assert binding is not None
    assert binding.family == "vv-layout"


def test_layout_policy_binds_non_transposed_store_addressing():
    # The policy plans the tiling; it does not prove the transpose semantics
    # itself.  A store that keeps the load order is still a layout problem.
    binding = try_create_automatic_layout_policy(
        _transpose_ast(swap_store=False), _TRANSPOSE_ARGS, ("BLOCK",)
    )

    assert binding is not None
    assert binding.family == "vv-layout"


# ---------------------------------------------------------------------------//
# Structural matcher: fail-closed negative cases
# ---------------------------------------------------------------------------//


def _rejects(source, arg_names, constexpr_names=("BLOCK",)):
    parsed_ast = ast.parse(source)
    binding = try_create_automatic_layout_policy(parsed_ast, arg_names, constexpr_names)
    return binding is None


def test_layout_policy_rejects_kernel_without_layout_op():
    source = """
def copy2d_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK + tl.arange(0, BLOCK)
    rn = pid_n * BLOCK + tl.arange(0, BLOCK)
    mask = (rm[:, None] < n_rows) & (rn[None, :] < n_cols)
    x = tl.load(x_ptr + rm[:, None] * n_cols + rn[None, :], mask=mask)
    tl.store(out_ptr + rm[:, None] * n_cols + rn[None, :], x, mask=mask)
"""
    assert _rejects(source, _TRANSPOSE_ARGS)


def test_layout_policy_rejects_two_layout_ops():
    source = """
def double_transpose_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK + tl.arange(0, BLOCK)
    rn = pid_n * BLOCK + tl.arange(0, BLOCK)
    mask = (rm[:, None] < n_rows) & (rn[None, :] < n_cols)
    x = tl.load(x_ptr + rm[:, None] * n_cols + rn[None, :], mask=mask)
    t = tl.trans(tl.trans(x))
    tl.store(out_ptr + rm[:, None] * n_cols + rn[None, :], t, mask=mask)
"""
    assert _rejects(source, _TRANSPOSE_ARGS)


def test_layout_policy_rejects_single_arange_gather():
    # A flat modular-index transpose has one arange: that is the pointwise
    # family's flat element space, not a 2-D tile layout problem.
    source = """
def gather_transpose_kernel(x_ptr, out_ptr, n, n_rows, n_cols, BLOCK):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    src = (offs % n_cols) * n_rows + offs // n_cols
    x = tl.load(x_ptr + src, mask=mask)
    tl.store(out_ptr + offs, x, mask=mask)
"""
    assert _rejects(source, ("x_ptr", "out_ptr", "n", "n_rows", "n_cols", "BLOCK"))


def test_layout_policy_rejects_three_aranges():
    source = """
def weird_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK, OTHER):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK + tl.arange(0, BLOCK)
    rn = pid_n * BLOCK + tl.arange(0, BLOCK)
    ro = tl.arange(0, OTHER)
    mask = (rm[:, None] < n_rows) & (rn[None, :] < n_cols)
    x = tl.load(x_ptr + rm[:, None] * n_cols + rn[None, :], mask=mask)
    t = tl.trans(x)
    tl.store(out_ptr + rn[:, None] * n_rows + rm[None, :], t, mask=mask)
"""
    binding = try_create_automatic_layout_policy(
        ast.parse(source),
        ("x_ptr", "out_ptr", "n_rows", "n_cols", "BLOCK", "OTHER"),
        ("BLOCK", "OTHER"),
    )
    assert binding is None


def test_layout_policy_rejects_foreign_arange_length():
    source = """
def transpose_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK, OTHER):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK + tl.arange(0, OTHER)
    rn = pid_n * BLOCK + tl.arange(0, OTHER)
    mask = (rm[:, None] < n_rows) & (rn[None, :] < n_cols)
    x = tl.load(x_ptr + rm[:, None] * n_cols + rn[None, :], mask=mask)
    t = tl.trans(x)
    tl.store(out_ptr + rn[:, None] * n_rows + rm[None, :], t, mask=mask)
"""
    binding = try_create_automatic_layout_policy(
        ast.parse(source),
        ("x_ptr", "out_ptr", "n_rows", "n_cols", "BLOCK", "OTHER"),
        ("BLOCK", "OTHER"),
    )
    assert binding is None


def test_layout_policy_rejects_dot_kernels():
    source = """
def dot_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK + tl.arange(0, BLOCK)
    rn = pid_n * BLOCK + tl.arange(0, BLOCK)
    mask = (rm[:, None] < n_rows) & (rn[None, :] < n_cols)
    x = tl.load(x_ptr + rm[:, None] * n_cols + rn[None, :], mask=mask)
    t = tl.trans(tl.dot(x, x))
    tl.store(out_ptr + rm[:, None] * n_cols + rn[None, :], t, mask=mask)
"""
    assert _rejects(source, _TRANSPOSE_ARGS)


def test_layout_policy_rejects_reduction_kernels():
    source = """
def rowsum_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK + tl.arange(0, BLOCK)
    rn = pid_n * BLOCK + tl.arange(0, BLOCK)
    mask = (rm[:, None] < n_rows) & (rn[None, :] < n_cols)
    x = tl.load(x_ptr + rm[:, None] * n_cols + rn[None, :], mask=mask)
    t = tl.sum(x)
    tl.store(out_ptr + pid_m, t, mask=None)
"""
    assert _rejects(source, _TRANSPOSE_ARGS)


def test_layout_policy_rejects_atomic_kernels():
    source = """
def atomic_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK + tl.arange(0, BLOCK)
    rn = pid_n * BLOCK + tl.arange(0, BLOCK)
    mask = (rm[:, None] < n_rows) & (rn[None, :] < n_cols)
    x = tl.load(x_ptr + rm[:, None] * n_cols + rn[None, :], mask=mask)
    t = tl.trans(x)
    tl.atomic_add(out_ptr + rn[:, None] * n_rows + rm[None, :], t, mask=mask)
"""
    assert _rejects(source, _TRANSPOSE_ARGS)


def test_layout_policy_rejects_missing_block_constexpr():
    binding = try_create_automatic_layout_policy(
        _transpose_ast(), _TRANSPOSE_ARGS, ()
    )
    assert binding is None


def test_layout_policy_rejects_constexpr_extent():
    binding = try_create_automatic_layout_policy(
        _transpose_ast(), _TRANSPOSE_ARGS, ("BLOCK", "n_rows")
    )
    assert binding is None


def test_layout_policy_rejects_single_extent():
    # A row mask only: the column geometry is unprovable, fail closed.
    source = """
def transpose_kernel(x_ptr, out_ptr, n_rows, BLOCK):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK + tl.arange(0, BLOCK)
    rn = pid_n * BLOCK + tl.arange(0, BLOCK)
    mask = rm[:, None] < n_rows
    x = tl.load(x_ptr + rm[:, None] * BLOCK + rn[None, :], mask=mask)
    t = tl.trans(x)
    tl.store(out_ptr + rn[:, None] * BLOCK + rm[None, :], t, mask=mask)
"""
    assert _rejects(source, ("x_ptr", "out_ptr", "n_rows", "BLOCK"))


def test_layout_policy_rejects_three_extents():
    source = """
def transpose_kernel(x_ptr, out_ptr, n_rows, n_cols, n_other, BLOCK):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK + tl.arange(0, BLOCK)
    rn = pid_n * BLOCK + tl.arange(0, BLOCK)
    mask = (rm[:, None] < n_rows) & (rn[None, :] < n_cols) & (rm[None, :] < n_other)
    x = tl.load(x_ptr + rm[:, None] * n_cols + rn[None, :], mask=mask)
    t = tl.trans(x)
    tl.store(out_ptr + rn[:, None] * n_rows + rm[None, :], t, mask=mask)
"""
    binding = try_create_automatic_layout_policy(
        ast.parse(source),
        ("x_ptr", "out_ptr", "n_rows", "n_cols", "n_other", "BLOCK"),
        ("BLOCK",),
    )
    assert binding is None


def test_layout_policy_rejects_unknown_extent_name():
    source = """
def transpose_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK + tl.arange(0, BLOCK)
    rn = pid_n * BLOCK + tl.arange(0, BLOCK)
    mask = (rm[:, None] < rows_total) & (rn[None, :] < n_cols)
    x = tl.load(x_ptr + rm[:, None] * n_cols + rn[None, :], mask=mask)
    t = tl.trans(x)
    tl.store(out_ptr + rn[:, None] * n_rows + rm[None, :], t, mask=mask)
"""
    assert _rejects(source, _TRANSPOSE_ARGS)


def test_layout_policy_rejects_ambiguous_pointer_bases():
    source = """
def transpose_kernel(x_ptr, y_ptr, out_ptr, n_rows, n_cols, BLOCK):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK + tl.arange(0, BLOCK)
    rn = pid_n * BLOCK + tl.arange(0, BLOCK)
    mask = (rm[:, None] < n_rows) & (rn[None, :] < n_cols)
    x = tl.load(x_ptr + y_ptr + rm[:, None] * n_cols + rn[None, :], mask=mask)
    t = tl.trans(x)
    tl.store(out_ptr + rn[:, None] * n_rows + rm[None, :], t, mask=mask)
"""
    binding = try_create_automatic_layout_policy(
        ast.parse(source),
        ("x_ptr", "y_ptr", "out_ptr", "n_rows", "n_cols", "BLOCK"),
        ("BLOCK",),
    )
    assert binding is None


def test_layout_policy_rejects_store_not_from_layout_result():
    # The store writes the raw load result, bypassing the layout op: the
    # conversion is dead and the family cannot prove the pipeline.
    source = """
def transpose_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK + tl.arange(0, BLOCK)
    rn = pid_n * BLOCK + tl.arange(0, BLOCK)
    mask = (rm[:, None] < n_rows) & (rn[None, :] < n_cols)
    x = tl.load(x_ptr + rm[:, None] * n_cols + rn[None, :], mask=mask)
    t = tl.trans(x)
    tl.store(out_ptr + rn[:, None] * n_rows + rm[None, :], x, mask=mask)
"""
    assert _rejects(source, _TRANSPOSE_ARGS)


def test_layout_policy_rejects_non_tile_store_addressing():
    # A store through the program id only is a scalar-per-program write,
    # not a 2-D tile move.
    source = """
def transpose_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK + tl.arange(0, BLOCK)
    rn = pid_n * BLOCK + tl.arange(0, BLOCK)
    mask = (rm[:, None] < n_rows) & (rn[None, :] < n_cols)
    x = tl.load(x_ptr + rm[:, None] * n_cols + rn[None, :], mask=mask)
    t = tl.trans(x)
    tl.store(out_ptr + pid_m, tl.sum(t), mask=None)
"""
    assert _rejects(source, _TRANSPOSE_ARGS)


def test_layout_policy_rejects_in_place_output():
    source = """
def transpose_kernel(x_ptr, n_rows, n_cols, BLOCK):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK + tl.arange(0, BLOCK)
    rn = pid_n * BLOCK + tl.arange(0, BLOCK)
    mask = (rm[:, None] < n_rows) & (rn[None, :] < n_cols)
    x = tl.load(x_ptr + rm[:, None] * n_cols + rn[None, :], mask=mask)
    t = tl.trans(x)
    tl.store(x_ptr + rn[:, None] * n_rows + rm[None, :], t, mask=mask)
"""
    assert _rejects(source, ("x_ptr", "n_rows", "n_cols", "BLOCK"))


# ---------------------------------------------------------------------------//
# Runtime selector: facts extraction and plans
# ---------------------------------------------------------------------------//


def _transpose_binding():
    return try_create_automatic_layout_policy(
        _transpose_ast(), _TRANSPOSE_ARGS, ("BLOCK",)
    )


def test_layout_policy_extracts_runtime_facts_and_plans_candidates():
    binding = _transpose_binding()
    assert binding is not None
    _, selector, _ = binding

    policy = selector(_fakes(rows=1000, cols=512), n_rows=1000, n_cols=512)

    plan = dict(policy.tiling_plan.data)
    assert (plan["EXTENT_LO"], plan["EXTENT_HI"]) == (512, 1000)
    assert plan["NUMEL"] == 512000
    assert plan["dtype"] == "float32"
    assert len(policy.candidates) == 3
    for candidate in policy.candidates:
        options = dict(candidate.options)
        assert isinstance(options["BLOCK"], int)
        assert isinstance(options["num_warps"], int)
        assert candidate.materialize_config


def test_layout_policy_problem_is_symmetric_under_extent_swap():
    _, selector, _ = _transpose_binding()

    first = selector(_fakes(rows=1000, cols=512), n_rows=1000, n_cols=512)
    second = selector(_fakes(rows=512, cols=1000), n_rows=512, n_cols=1000)

    assert first.compile_key_fragment == second.compile_key_fragment


def test_layout_policy_same_bucket_shares_compile_fragment():
    _, selector, _ = _transpose_binding()

    first = selector(_fakes(rows=1000, cols=512), n_rows=1000, n_cols=512)
    second = selector(_fakes(rows=1004, cols=512), n_rows=1004, n_cols=512)

    assert first.compile_key_fragment == second.compile_key_fragment
    # The exact extents stay in the per-call tiling plan only.
    assert dict(first.tiling_plan.data)["NUMEL"] == 512000
    assert dict(second.tiling_plan.data)["NUMEL"] == 514048


def test_layout_policy_distinguishes_feature_buckets():
    _, selector, _ = _transpose_binding()

    aligned = selector(_fakes(rows=1024, cols=512), n_rows=1024, n_cols=512)
    tail = selector(_fakes(rows=1000, cols=512), n_rows=1000, n_cols=512)

    aligned_bucket = dict(aligned.tiling_plan.data)["feature_bucket"]
    tail_bucket = dict(tail.tiling_plan.data)["feature_bucket"]
    assert aligned_bucket != tail_bucket
    assert aligned_bucket == ("float32", "n16", "xlarge", "le512", "le1024")


def test_layout_policy_rejects_mismatched_dtypes():
    _, selector, _ = _transpose_binding()
    tensors = _fakes(rows=1000, cols=512)
    tensors["out_ptr"] = _FakeTensor("float16", (1000, 512), (512, 1))

    with pytest.raises(TypeError):
        selector(tensors, n_rows=1000, n_cols=512)


def test_layout_policy_rejects_missing_dtype():
    _, selector, _ = _transpose_binding()
    tensors = _fakes(rows=1000, cols=512)
    tensors["x_ptr"] = _FakeTensor(None, (1000, 512), (512, 1))

    with pytest.raises(TypeError):
        selector(tensors, n_rows=1000, n_cols=512)


def test_layout_policy_rejects_non_contiguous_tensors():
    _, selector, _ = _transpose_binding()
    tensors = _fakes(rows=1000, cols=512)
    tensors["x_ptr"] = _FakeTensor("float32", (1000, 512), (1, 1000))

    with pytest.raises(ValueError):
        selector(tensors, n_rows=1000, n_cols=512)


def test_layout_policy_rejects_numel_mismatch():
    _, selector, _ = _transpose_binding()
    tensors = {
        "x_ptr": _FakeTensor("float32", (1000, 512), (512, 1)),
        "out_ptr": _FakeTensor("float32", (999, 512), (512, 1)),
    }

    with pytest.raises(ValueError):
        selector(tensors, n_rows=1000, n_cols=512)


def test_layout_policy_rejects_non_positive_extents():
    _, selector, _ = _transpose_binding()

    with pytest.raises(ValueError):
        selector(
            {
                "x_ptr": _FakeTensor("float32", (), ()),
                "out_ptr": _FakeTensor("float32", (), ()),
            },
            n_rows=0,
            n_cols=512,
        )


# ---------------------------------------------------------------------------//
# Planner: representative ranking and template validation
# ---------------------------------------------------------------------------//


def test_layout_planner_rank_uses_bucket_representatives():
    planner = LayoutPolicyPlanner(DEFAULT_A5_LAYOUT_TEMPLATES, top_k=3)

    first_names = [
        template.name
        for template in planner.rank(LayoutProblem.create(1000, 512, "float16"))
    ]
    second_names = [
        template.name
        for template in planner.rank(LayoutProblem.create(1004, 512, "float16"))
    ]

    assert first_names == second_names


def test_layout_planner_rank_is_symmetric_under_extent_swap():
    planner = LayoutPolicyPlanner(DEFAULT_A5_LAYOUT_TEMPLATES, top_k=3)

    first_names = [
        template.name
        for template in planner.rank(LayoutProblem.create(1000, 512, "float16"))
    ]
    second_names = [
        template.name
        for template in planner.rank(LayoutProblem.create(512, 1000, "float16"))
    ]

    assert first_names == second_names


def test_layout_planner_rejects_uncapable_problems():
    planner = LayoutPolicyPlanner(
        (LayoutTemplate.create("fp64-only", 64, 4, dtypes=("float64",)),)
    )

    with pytest.raises(ValueError):
        planner.plan(LayoutProblem.create(1000, 512, "float16"))


def test_layout_problem_rejects_non_positive_extents():
    with pytest.raises(ValueError):
        LayoutProblem.create(0, 512, "float16")
    with pytest.raises(ValueError):
        LayoutProblem.create(-8, 512, "float16")


def test_layout_problem_classifies_finite_buckets():
    problem = LayoutProblem.create(512, 256, "fp16")
    assert problem.dtype == "float16"
    assert problem.extent_lo == 256
    assert problem.extent_hi == 512
    assert problem.numel == 131072
    assert problem.alignment_class == "n16"
    assert problem.scale_class == "xlarge"
    assert problem.bucket == ("float16", "n16", "xlarge", "le256", "le512")

    representative = problem.ranking_representative()
    assert representative.bucket == problem.bucket


def test_layout_template_validation():
    with pytest.raises(ValueError):
        LayoutTemplate.create("bad-block", 0, 4)
    with pytest.raises(ValueError):
        LayoutTemplate.create("bad-warps", 64, 0)
    with pytest.raises(ValueError):
        LayoutTemplate.create("bad-dtype", 64, 4, dtypes=("int128",))
    with pytest.raises(ValueError):
        LayoutTemplate.create("bad-scales", 64, 4, scale_classes=())

    template = LayoutTemplate.create("capable", 64, 4, dtypes=("float16",), min_numel=131072)
    assert template.is_capable(LayoutProblem.create(512, 256, "float16"))
    assert not template.is_capable(LayoutProblem.create(128, 128, "float16"))
    assert not template.is_capable(LayoutProblem.create(512, 256, "float32"))
    assert template.config_options(LayoutProblem.create(512, 256, "float16")) == {
        "BLOCK": 64,
        "num_warps": 4,
    }


# ---------------------------------------------------------------------------//
# Registry: five-family routing acceptance
# ---------------------------------------------------------------------------//


def test_registry_routes_transpose_to_layout_family():
    binding = DEFAULT_RUNTIME_POLICY_REGISTRY.resolve(
        _transpose_ast(), _TRANSPOSE_ARGS, ("BLOCK",)
    )

    assert binding is not None
    assert binding.family == "vv-layout"


def test_registry_routes_add_kernel_to_pointwise_family():
    add_args = ("x_ptr", "y_ptr", "out_ptr", "n", "BLOCK")
    binding = DEFAULT_RUNTIME_POLICY_REGISTRY.resolve(
        _pointwise_add_ast(), add_args, ("BLOCK",)
    )

    assert binding is not None
    assert binding.family == "vv-pointwise"


def test_registry_routes_sum_kernel_to_reduce_family():
    binding = DEFAULT_RUNTIME_POLICY_REGISTRY.resolve(
        _sum_ast(), ("x_ptr", "out_ptr", "n", "BLOCK"), ("BLOCK",)
    )

    assert binding is not None
    assert binding.family == "vv-reduce"


def test_registry_routes_relu_mm_to_cv_family():
    mm_args = ("a_ptr", "b_ptr", "out_ptr", "M", "N", "K", *_AUTO_MM_META)
    binding = DEFAULT_RUNTIME_POLICY_REGISTRY.resolve(
        _relu_mm_ast(), mm_args, _AUTO_MM_META
    )

    assert binding is not None
    assert binding.family == "cv-pipeline"


def test_registry_routes_unmatched_variants_to_generic_fallback():
    # A dot kernel with a reduction epilogue matches no structural family:
    # the generic family is the registry's bounded passthrough of last
    # resort, so routing stays total over observable kernels.
    source = """
def mixed_kernel(a_ptr, out_ptr, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K,
                 GROUP_M, DOT_PAD_ONLY_K, DIRECT_PID, VECTOR_N1,
                 STATIC_K_TILES, M_FAST_PID):
    rm = tl.arange(0, BLOCK_M)
    rn = tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    a = tl.load(a_ptr + rm[:, None] * K + rk[None, :],
                mask=(rm[:, None] < M) & (rk[None, :] < K))
    acc = tl.dot(a, tl.trans(a))
    acc = tl.sum(acc)
    tl.store(out_ptr + rm, acc, mask=rm < M)
"""
    mm_args = ("a_ptr", "out_ptr", "M", "N", "K", *_AUTO_MM_META)
    binding = DEFAULT_RUNTIME_POLICY_REGISTRY.resolve(
        ast.parse(source), mm_args, _AUTO_MM_META
    )

    assert binding is not None
    assert binding.family == "generic"


def test_registry_family_order_puts_generic_last():
    families = DEFAULT_RUNTIME_POLICY_REGISTRY.families
    assert set(families) == {
        "cc-mm", "cv-pipeline", "vv-pointwise", "vv-reduce",
        "vv-layout", "generic",
    }
    assert families[-1] == "generic"
