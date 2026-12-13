# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import ast

import pytest

from triton.backends.ascend.runtime.autotuner import DEFAULT_RUNTIME_POLICY_REGISTRY
from triton.backends.ascend.runtime.cv_pipeline_policy import (
    CvPipelinePolicyPlanner,
    try_create_automatic_cv_pipeline_policy,
)
from triton.backends.ascend.runtime.matmul_policy import (
    DEFAULT_A5_MATMUL_TEMPLATES,
    MatmulPolicyPlanner,
    MatmulProblem,
    try_create_automatic_matmul_policy,
)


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

_MM_ARGS = ("a_ptr", "b_ptr", "out_ptr", "M", "N", "K", *_AUTO_MM_META)


def _cv_ast(
    epilogue="acc = tl.maximum(acc, 0.0)",
    dot_statement="acc = tl.dot(a, b)",
    pre_dot="",
    extra_args=(),
    extra_constexpr=(),
):
    """Build a dot-kernel AST with an optional straight-line epilogue."""
    extra_parameters = "".join(f", {name}" for name in extra_args)
    extra_constexpr_parameters = "".join(f", {name}" for name in extra_constexpr)
    lines = []
    if pre_dot:
        lines.append(pre_dot)
    lines.append(dot_statement)
    if epilogue:
        lines.append(epilogue)
    body = "\n    ".join(lines)
    source = """
def cv_kernel(a_ptr, b_ptr, out_ptr, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K,
              GROUP_M, DOT_PAD_ONLY_K, DIRECT_PID, VECTOR_N1,
              STATIC_K_TILES, M_FAST_PID%s%s):
    rm = tl.arange(0, BLOCK_M)
    rn = tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    a = tl.load(a_ptr + rm[:, None] * K + rk[None, :],
                mask=(rm[:, None] < M) & (rk[None, :] < K))
    b_ptrs = b_ptr + rk[:, None] + rn[None, :] * K
    b = tl.load(b_ptrs,
                mask=(rk[:, None] < K) & (rn[None, :] < N))
    %s
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], acc,
             mask=(rm[:, None] < M) & (rn[None, :] < N))
""" % (extra_parameters, extra_constexpr_parameters, body)
    return ast.parse(source)


def _bias_args():
    return ("a_ptr", "b_ptr", "bias_ptr", "out_ptr", "M", "N", "K", *_AUTO_MM_META)


class _FakeTensor:

    def __init__(self, dtype, strides):
        self.dtype = dtype
        self._strides = strides

    def stride(self):
        return self._strides


# ---------------------------------------------------------------------------//
# Structural matcher: positive cases
# ---------------------------------------------------------------------------//


def test_cv_policy_binds_relu_epilogue_kernel():
    binding = try_create_automatic_cv_pipeline_policy(_cv_ast(), _MM_ARGS, _AUTO_MM_META)

    assert binding is not None
    assert binding.family == "cv-pipeline"
    roles, selector, version = binding
    assert roles.tensor == ("a_ptr", "b_ptr", "out_ptr")
    assert roles.shape == ("M", "N", "K")
    assert roles.stride == ()
    assert roles.scalar == ()
    assert version == "a5-auto-cv-v1"


def test_cv_policy_binds_multistatement_epilogue_chain():
    binding = try_create_automatic_cv_pipeline_policy(
        _cv_ast(epilogue="acc = acc * 2.0\n    acc = acc + 1.0"),
        _MM_ARGS,
        _AUTO_MM_META,
    )

    assert binding is not None
    assert binding.family == "cv-pipeline"


def test_cv_policy_binds_bias_load_epilogue():
    binding = try_create_automatic_cv_pipeline_policy(
        _cv_ast(
            epilogue="bias = tl.load(bias_ptr + rn[None, :], mask=rn[None, :] < N)\n    acc = acc + bias",
            extra_args=("bias_ptr",),
        ),
        _bias_args(),
        _AUTO_MM_META,
    )

    assert binding is not None
    assert binding.family == "cv-pipeline"
    assert binding.roles.tensor == ("a_ptr", "b_ptr", "out_ptr")
    assert "bias_ptr" not in binding.roles.tensor


def test_cv_policy_binds_augassign_accumulator_with_epilogue():
    binding = try_create_automatic_cv_pipeline_policy(
        _cv_ast(
            pre_dot="acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)",
            dot_statement="acc += tl.dot(a, b)",
        ),
        _MM_ARGS,
        _AUTO_MM_META,
    )

    assert binding is not None
    assert binding.family == "cv-pipeline"
    assert binding.roles.shape == ("M", "N", "K")


def test_cv_policy_binds_augassign_accumulator_multistep_epilogue():
    binding = try_create_automatic_cv_pipeline_policy(
        _cv_ast(
            pre_dot="acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)",
            dot_statement="acc += tl.dot(a, b)",
            epilogue="acc = acc * 0.5\n    acc = tl.maximum(acc, 0.0)",
        ),
        _MM_ARGS,
        _AUTO_MM_META,
    )

    assert binding is not None
    assert binding.family == "cv-pipeline"


def test_cv_policy_also_binds_pure_mm_when_asked_directly():
    # The registry keeps canonical MM in cc-mm via priority; the CV matcher
    # itself is a superset and binds the pure form too (same tiling problem).
    binding = try_create_automatic_cv_pipeline_policy(
        _cv_ast(epilogue=""), _MM_ARGS, _AUTO_MM_META
    )

    assert binding is not None
    assert binding.family == "cv-pipeline"


# ---------------------------------------------------------------------------//
# Structural matcher: fail-closed negative cases
# ---------------------------------------------------------------------------//


def test_cv_policy_rejects_reduction_epilogue():
    binding = try_create_automatic_cv_pipeline_policy(
        _cv_ast(epilogue="acc = tl.sum(acc)"), _MM_ARGS, _AUTO_MM_META
    )

    assert binding is None


def test_cv_policy_rejects_scan_epilogue():
    binding = try_create_automatic_cv_pipeline_policy(
        _cv_ast(epilogue="acc = tl.cumsum(acc, axis=1)"), _MM_ARGS, _AUTO_MM_META
    )

    assert binding is None


def test_cv_policy_rejects_atomic_epilogue():
    binding = try_create_automatic_cv_pipeline_policy(
        _cv_ast(epilogue="tl.atomic_add(out_ptr, acc)"), _MM_ARGS, _AUTO_MM_META
    )

    assert binding is None


def test_cv_policy_rejects_two_dots():
    binding = try_create_automatic_cv_pipeline_policy(
        _cv_ast(epilogue="acc2 = tl.dot(acc, acc)\n    acc = acc + acc2"),
        _MM_ARGS,
        _AUTO_MM_META,
    )

    assert binding is None


def test_cv_policy_rejects_store_without_dot_result():
    # The only store writes a value that never derives from the dot result:
    # the family cannot prove a fused pipeline output.
    source = """
def cv_kernel(a_ptr, b_ptr, out_ptr, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K,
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
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], b,
             mask=(rm[:, None] < M) & (rn[None, :] < N))
"""
    binding = try_create_automatic_cv_pipeline_policy(
        ast.parse(source), _MM_ARGS, _AUTO_MM_META
    )

    assert binding is None


def test_cv_policy_rejects_in_place_output():
    source = """
def cv_kernel(a_ptr, b_ptr, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K,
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
    tl.store(a_ptr + rm[:, None] * N + rn[None, :], acc,
             mask=(rm[:, None] < M) & (rn[None, :] < N))
"""
    arg_names = ("a_ptr", "b_ptr", "M", "N", "K", *_AUTO_MM_META)
    binding = try_create_automatic_cv_pipeline_policy(ast.parse(source), arg_names, _AUTO_MM_META)

    assert binding is None


def test_cv_policy_rejects_missing_meta_constexpr():
    binding = try_create_automatic_cv_pipeline_policy(
        _cv_ast(), _MM_ARGS, ("BLOCK_M", "BLOCK_N", "BLOCK_K")
    )

    assert binding is None


def test_cv_policy_rejects_constexpr_shape():
    binding = try_create_automatic_cv_pipeline_policy(
        _cv_ast(), _MM_ARGS, _AUTO_MM_META + ("M",)
    )

    assert binding is None


# ---------------------------------------------------------------------------//
# Runtime selector: facts extraction and plans
# ---------------------------------------------------------------------------//


def _cv_binding():
    return try_create_automatic_cv_pipeline_policy(_cv_ast(), _MM_ARGS, _AUTO_MM_META)


def test_cv_policy_extracts_runtime_facts_and_plans_candidates():
    binding = _cv_binding()
    assert binding is not None
    _, selector, _ = binding

    policy = selector(
        {
            "a_ptr": _FakeTensor("float16", (513, 1)),
            "b_ptr": _FakeTensor("float16", (513, 1)),
        },
        M=127,
        N=255,
        K=513,
    )

    plan = dict(policy.tiling_plan.data)
    assert (plan["M"], plan["N"], plan["K"]) == (127, 255, 513)
    assert plan["a_strides"] == (513, 1)
    assert plan["b_strides"] == (513, 1)
    assert len(policy.candidates) == 3
    for candidate in policy.candidates:
        options = dict(candidate.options)
        assert isinstance(options["BLOCK_M"], int)
        assert candidate.materialize_config


def test_cv_policy_emits_finite_grid_hints_when_declared():
    grid_meta = _AUTO_MM_META + ("GRID_M_HINT", "GRID_N_HINT")
    arg_names = ("a_ptr", "b_ptr", "out_ptr", "M", "N", "K", *grid_meta)
    binding = try_create_automatic_cv_pipeline_policy(
        _cv_ast(extra_constexpr=("GRID_M_HINT", "GRID_N_HINT")),
        arg_names,
        grid_meta,
    )

    assert binding is not None
    _, selector, _ = binding
    policy = selector(
        {
            "a_ptr": _FakeTensor("float16", (515, 1)),
            "b_ptr": _FakeTensor("float16", (515, 1)),
        },
        M=129,
        N=257,
        K=515,
    )
    grid_options = [dict(candidate.options) for candidate in policy.candidates]
    assert any(
        options["GRID_M_HINT"] == 2 and options["GRID_N_HINT"] == 5
        for options in grid_options
    )


def test_cv_policy_rejects_mismatched_input_dtypes():
    _, selector, _ = _cv_binding()

    with pytest.raises(TypeError):
        selector(
            {
                "a_ptr": _FakeTensor("float16", (513, 1)),
                "b_ptr": _FakeTensor("float32", (513, 1)),
            },
            M=127,
            N=255,
            K=513,
        )


def test_cv_policy_rejects_missing_dtype():
    _, selector, _ = _cv_binding()

    with pytest.raises(TypeError):
        selector(
            {
                "a_ptr": _FakeTensor(None, (513, 1)),
                "b_ptr": _FakeTensor("float16", (513, 1)),
            },
            M=127,
            N=255,
            K=513,
        )


def test_cv_policy_rejects_non_positive_dimensions():
    _, selector, _ = _cv_binding()

    with pytest.raises(ValueError):
        selector(
            {
                "a_ptr": _FakeTensor("float16", (513, 1)),
                "b_ptr": _FakeTensor("float16", (513, 1)),
            },
            M=0,
            N=255,
            K=513,
        )


# ---------------------------------------------------------------------------//
# Planner: relabeled family identity, inherited search
# ---------------------------------------------------------------------------//


def test_cv_planner_relabeled_family_identity():
    planner = CvPipelinePolicyPlanner(DEFAULT_A5_MATMUL_TEMPLATES, top_k=3)

    problem = MatmulProblem.create(127, 255, 513, "float16", (513, 1), (513, 1))
    policy = planner.plan(problem)

    facts = dict(policy.hints.facts)
    assert facts["compute_pattern"] == "cv-pipeline"
    assert policy.variant.template_id == ("cv-policy-family", "cv-pipeline")
    for candidate in policy.candidates:
        assert candidate.template_id[0] == "cv-template"


def test_cv_planner_inherits_mm_search_unchanged():
    problem = MatmulProblem.create(127, 255, 513, "float16", (513, 1), (513, 1))

    mm_planner = MatmulPolicyPlanner(DEFAULT_A5_MATMUL_TEMPLATES, top_k=3)
    cv_planner = CvPipelinePolicyPlanner(DEFAULT_A5_MATMUL_TEMPLATES, top_k=3)

    mm_options = [dict(candidate.options) for candidate in mm_planner.plan(problem).candidates]
    cv_options = [dict(candidate.options) for candidate in cv_planner.plan(problem).candidates]
    assert mm_options == cv_options


def test_mm_planner_keeps_canonical_labels():
    planner = MatmulPolicyPlanner(DEFAULT_A5_MATMUL_TEMPLATES, top_k=3)

    problem = MatmulProblem.create(127, 255, 513, "float16", (513, 1), (513, 1))
    policy = planner.plan(problem)

    facts = dict(policy.hints.facts)
    assert facts["compute_pattern"] == "cc-mm"
    assert policy.variant.template_id == ("mm-policy-family", "cc-mm")


# ---------------------------------------------------------------------------//
# Registry: family boundary against cc-mm
# ---------------------------------------------------------------------------//


def test_registry_routes_relu_epilogue_to_cv_family():
    binding = DEFAULT_RUNTIME_POLICY_REGISTRY.resolve(_cv_ast(), _MM_ARGS, _AUTO_MM_META)

    assert binding is not None
    assert binding.family == "cv-pipeline"


def test_registry_keeps_pure_mm_in_cc_mm_family():
    binding = DEFAULT_RUNTIME_POLICY_REGISTRY.resolve(
        _cv_ast(epilogue=""), _MM_ARGS, _AUTO_MM_META
    )

    assert binding is not None
    assert binding.family == "cc-mm"


def test_registry_keeps_single_new_name_epilogue_in_cc_mm_family():
    # A single-assignment epilogue temporary is provable under the strict
    # cc-mm SSA contract; only reused temporaries need the CV family.
    source = """
def cv_kernel(a_ptr, b_ptr, out_ptr, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K,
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
    relu_acc = tl.maximum(acc, 0.0)
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], relu_acc,
             mask=(rm[:, None] < M) & (rn[None, :] < N))
"""
    binding = DEFAULT_RUNTIME_POLICY_REGISTRY.resolve(
        ast.parse(source), _MM_ARGS, _AUTO_MM_META
    )

    assert binding is not None
    assert binding.family == "cc-mm"


def test_registry_routes_reduction_epilogue_to_generic_fallback():
    binding = DEFAULT_RUNTIME_POLICY_REGISTRY.resolve(
        _cv_ast(epilogue="acc = tl.sum(acc)"), _MM_ARGS, _AUTO_MM_META
    )

    # No structural family claims a reduction epilogue on a dot kernel;
    # routing stays total through the generic passthrough of last resort.
    assert binding is not None
    assert binding.family == "generic"
