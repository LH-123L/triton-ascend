# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import ast

import pytest

from triton.backends.ascend.runtime.matmul_policy import (
    DEFAULT_A5_MATMUL_TEMPLATES,
    MatmulPolicyPlanner,
    MatmulProblem,
    MatmulTemplate,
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


def _automatic_mm_ast(
    extra_dot="", dot_statement="acc = tl.dot(a, b)", grid_hints=False
):
    grid_parameters = ", GRID_M_HINT, GRID_N_HINT" if grid_hints else ""
    source = """
def mm_kernel(a_ptr, b_ptr, out_ptr, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K,
              GROUP_M, DOT_PAD_ONLY_K, DIRECT_PID, VECTOR_N1,
              STATIC_K_TILES, M_FAST_PID%s):
    rm = tl.arange(0, BLOCK_M)
    rn = tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    a = tl.load(a_ptr + rm[:, None] * K + rk[None, :],
                mask=(rm[:, None] < M) & (rk[None, :] < K))
    b_ptrs = b_ptr + rk[:, None] + rn[None, :] * K
    b = tl.load(b_ptrs,
                mask=(rk[:, None] < K) & (rn[None, :] < N))
    %s
    %s
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], acc,
             mask=(rm[:, None] < M) & (rn[None, :] < N))
""" % (grid_parameters, dot_statement, extra_dot)
    return ast.parse(source)


class _FakeTensor:

    def __init__(self, dtype, strides):
        self.dtype = dtype
        self._strides = strides

    def stride(self):
        return self._strides


def test_automatic_matmul_policy_extracts_runtime_facts_and_input_tensors():
    arg_names = (
        "a_ptr", "b_ptr", "out_ptr", "M", "N", "K", *_AUTO_MM_META
    )
    binding = try_create_automatic_matmul_policy(
        _automatic_mm_ast(), arg_names, _AUTO_MM_META
    )

    assert binding is not None
    roles, selector, version = binding
    assert roles.tensor == ("a_ptr", "b_ptr", "out_ptr")
    assert roles.shape == ("M", "N", "K")
    assert roles.stride == ()
    assert version == "a5-auto-mm-v1"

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


def test_automatic_matmul_policy_emits_finite_grid_hints_when_declared():
    grid_meta = _AUTO_MM_META + ("GRID_M_HINT", "GRID_N_HINT")
    arg_names = (
        "a_ptr", "b_ptr", "out_ptr", "M", "N", "K", *grid_meta
    )
    binding = try_create_automatic_matmul_policy(
        _automatic_mm_ast(grid_hints=True), arg_names, grid_meta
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
    assert policy.tiling_plan.data


def test_automatic_matmul_policy_rejects_multiple_dot_sites():
    arg_names = (
        "a_ptr", "b_ptr", "out_ptr", "M", "N", "K", *_AUTO_MM_META
    )
    binding = try_create_automatic_matmul_policy(
        _automatic_mm_ast("acc += tl.dot(a, b)"),
        arg_names,
        _AUTO_MM_META,
    )

    assert binding is None


def test_automatic_matmul_policy_traces_canonical_dot_accumulator_update():
    arg_names = (
        "a_ptr", "b_ptr", "out_ptr", "M", "N", "K", *_AUTO_MM_META
    )
    binding = try_create_automatic_matmul_policy(
        _automatic_mm_ast(
            dot_statement="acc = tl.zeros((BLOCK_M, BLOCK_N)); acc += tl.dot(a, b)"
        ),
        arg_names,
        _AUTO_MM_META,
    )

    assert binding is not None
    assert binding.roles.tensor == ("a_ptr", "b_ptr", "out_ptr")


def test_automatic_matmul_policy_rejects_reassigned_dot_accumulator():
    arg_names = (
        "a_ptr", "b_ptr", "out_ptr", "M", "N", "K", *_AUTO_MM_META
    )
    binding = try_create_automatic_matmul_policy(
        _automatic_mm_ast(
            extra_dot="acc = tl.zeros((BLOCK_M, BLOCK_N))",
            dot_statement="acc = tl.zeros((BLOCK_M, BLOCK_N)); acc += tl.dot(a, b)",
        ),
        arg_names,
        _AUTO_MM_META,
    )

    assert binding is None


def test_automatic_matmul_policy_rejects_kernels_without_a_dot_site():
    parsed_ast = _automatic_mm_ast()
    for node in ast.walk(parsed_ast):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "dot"):
            node.func.attr = "maximum"

    arg_names = (
        "a_ptr", "b_ptr", "out_ptr", "M", "N", "K", *_AUTO_MM_META
    )
    assert try_create_automatic_matmul_policy(
        parsed_ast, arg_names, _AUTO_MM_META
    ) is None


def test_automatic_matmul_policy_rejects_unmapped_shape_arguments():
    arg_names = (
        "a_ptr", "b_ptr", "out_ptr", "M", "K", *_AUTO_MM_META
    )
    assert try_create_automatic_matmul_policy(
        _automatic_mm_ast(), arg_names, _AUTO_MM_META
    ) is None


@pytest.mark.parametrize(
    "old,new",
    [
        ("a_ptr + rm", "a_ptr + b_ptr + rm"),
        ("out_ptr + rm", "out_ptr + a_ptr + rm"),
    ],
)
def test_automatic_matmul_policy_rejects_ambiguous_pointer_bases(old, new):
    parsed_ast = _automatic_mm_ast()
    source = ast.unparse(parsed_ast).replace(old, new)
    arg_names = (
        "a_ptr", "b_ptr", "out_ptr", "M", "N", "K", *_AUTO_MM_META
    )

    assert try_create_automatic_matmul_policy(
        ast.parse(source), arg_names, _AUTO_MM_META
    ) is None


def test_automatic_matmul_policy_rejects_reassigned_dot_operands():
    parsed_ast = _automatic_mm_ast(
        "a = tl.load(a_ptr + rm[:, None] * K + rk[None, :])"
    )
    arg_names = (
        "a_ptr", "b_ptr", "out_ptr", "M", "N", "K", *_AUTO_MM_META
    )

    assert try_create_automatic_matmul_policy(
        parsed_ast, arg_names, _AUTO_MM_META
    ) is None


def test_automatic_matmul_policy_rejects_mixed_input_dtypes_at_runtime():
    arg_names = (
        "a_ptr", "b_ptr", "out_ptr", "M", "N", "K", *_AUTO_MM_META
    )
    _, selector, _ = try_create_automatic_matmul_policy(
        _automatic_mm_ast(), arg_names, _AUTO_MM_META
    )

    with pytest.raises(TypeError, match="matching input tensor dtypes"):
        selector(
            {
                "a_ptr": _FakeTensor("float16", (513, 1)),
                "b_ptr": _FakeTensor("bfloat16", (513, 1)),
            },
            M=127,
            N=255,
            K=513,
        )


def test_automatic_matmul_policy_requires_supported_compile_controls():
    arg_names = (
        "a_ptr", "b_ptr", "out_ptr", "M", "N", "K", *_AUTO_MM_META
    )
    constexpr_names = tuple(name for name in _AUTO_MM_META if name != "M_FAST_PID")

    assert try_create_automatic_matmul_policy(
        _automatic_mm_ast(), arg_names, constexpr_names
    ) is None


def test_a5_matmul_planner_defaults_to_28_cube_cores():
    planner = MatmulPolicyPlanner(DEFAULT_A5_MATMUL_TEMPLATES, top_k=1)
    assert planner.core_count == 28


def test_matmul_problem_extracts_finite_feature_classes():
    problem = MatmulProblem.create(
        127, 255, 513, "torch.float16", a_strides=(513, 1), b_strides=(513, 1)
    )

    assert problem.dtype == "float16"
    assert problem.alignment_class == "tail-000"
    assert problem.aspect_class == "balanced"
    assert problem.scale_class == "small"
    assert problem.reduction_class == "k-medium"
    assert (problem.m_class, problem.n_class, problem.k_class) == (
        "le128",
        "le256",
        "le1024",
    )
    assert problem.layout_class == "row-major-nt"


def test_matmul_planner_shares_policy_across_exact_shapes_in_same_bucket():
    catalog = (
        MatmulTemplate.create("tail-64", 64, 64, 128, 2, 1, direct_pid=True),
        MatmulTemplate.create("tail-32", 32, 64, 128, 2, 1, direct_pid=True),
    )
    planner = MatmulPolicyPlanner(catalog, top_k=2)
    first = planner.plan(MatmulProblem.create(191, 319, 639, "float16"))
    second = planner.plan(MatmulProblem.create(223, 383, 607, "float16"))

    assert first.compile_key_fragment == second.compile_key_fragment
    assert first.plan_fingerprint != second.plan_fingerprint
    assert len(first.candidates) == 2
    assert all(candidate.materialize_config for candidate in first.candidates)


def test_matmul_planner_compile_key_changes_for_feature_not_exact_value():
    planner = MatmulPolicyPlanner(DEFAULT_A5_MATMUL_TEMPLATES, top_k=2)
    aligned = planner.plan(MatmulProblem.create(128, 256, 512, "float16"))
    tail = planner.plan(MatmulProblem.create(127, 255, 513, "float16"))

    assert aligned.compile_key_fragment != tail.compile_key_fragment


def test_default_planner_shortlist_is_stable_within_one_feature_bucket():
    planner = MatmulPolicyPlanner(DEFAULT_A5_MATMUL_TEMPLATES, top_k=3)
    first = MatmulProblem.create(
        127, 255, 513, "float16", a_strides=(513, 1), b_strides=(513, 1)
    )
    second = MatmulProblem.create(
        95, 223, 607, "float16", a_strides=(607, 1), b_strides=(607, 1)
    )

    assert first.bucket == second.bucket
    assert tuple(item.name for item in planner.rank(first)[:3]) == tuple(
        item.name for item in planner.rank(second)[:3]
    )
    assert planner.plan(first).compile_key_fragment == planner.plan(
        second
    ).compile_key_fragment


@pytest.mark.parametrize(
    "shape",
    [
        (129, 257, 515),
        (255, 511, 1023),
    ],
)
def test_default_planner_small_unseen_shapes_keep_small_tile_family(shape):
    planner = MatmulPolicyPlanner(DEFAULT_A5_MATMUL_TEMPLATES, top_k=3)
    problem = MatmulProblem.create(*shape, "float16")

    ranked = planner.rank(problem)

    assert problem.scale_class == "small"
    assert ranked[0].name == "small-balanced-tail-112x64"
    assert all(
        max(template.block_m, template.block_n) <= 128
        for template in ranked[:3]
    )
    assert all(
        not template.name.startswith("medium-small-tail-")
        for template in ranked[:3]
    )
    options = [dict(candidate.options) for candidate in planner.plan(problem).candidates]
    assert any(
        (item["BLOCK_M"], item["BLOCK_N"]) == (112, 64)
        and item["DIRECT_PID"] is True
        and item["DOT_PAD_ONLY_K"] is True
        and "runtime_shape_bounds" not in item
        and "runtime_shape_lower_bounds" not in item
        for item in options
    )


def test_default_planner_medium_small_tail_family_keeps_k_reduction_variants_scoped():
    planner = MatmulPolicyPlanner(DEFAULT_A5_MATMUL_TEMPLATES, top_k=4)
    medium_k = MatmulProblem.create(257, 513, 1025, "float16")
    medium_k_small = MatmulProblem.create(511, 1007, 511, "float16")

    medium_names = {item.name for item in planner.rank(medium_k)[:4]}
    small_k_names = {item.name for item in planner.rank(medium_k_small)[:4]}
    assert "medium-small-tail-80x128-bk384-grid-w16" in medium_names
    assert "medium-k-small-wide-tail-144x160" in small_k_names
    assert "medium-k-small-wide-tail-144x160-s4" in small_k_names
    assert "medium-k-small-wide-tail-144x160" not in medium_names
    assert "medium-small-tail-80x128-bk384-grid-w16" not in small_k_names


def test_default_planner_small_tail_family_includes_bounded_k384_candidate():
    planner = MatmulPolicyPlanner(DEFAULT_A5_MATMUL_TEMPLATES, top_k=4)
    wide = MatmulProblem.create(255, 511, 1023, "float16")
    narrow = MatmulProblem.create(129, 257, 515, "float16")
    wide_names = {item.name for item in planner.rank(wide)[:4]}
    narrow_names = {item.name for item in planner.rank(narrow)[:4]}
    assert "small-balanced-tail-80x128-bk384-w16" in wide_names
    assert "small-balanced-tail-80x128-bk384-w16" not in narrow_names


def test_default_planner_small_tail_family_is_bucket_scoped():
    planner = MatmulPolicyPlanner(DEFAULT_A5_MATMUL_TEMPLATES, top_k=1)
    targeted = MatmulProblem.create(255, 511, 1023, "float16")
    adjacent = MatmulProblem.create(127, 255, 513, "float16")

    assert planner.rank(targeted)[0].name == "small-balanced-tail-112x64"
    assert planner.rank(adjacent)[0].name == "small-balanced-64"
    assert targeted.bucket != adjacent.bucket
    candidates = MatmulPolicyPlanner(
        DEFAULT_A5_MATMUL_TEMPLATES, top_k=3
    ).plan(targeted).candidates
    assert any(
        candidate.template_id[1] == "small-balanced-tail-112x64-w8"
        and dict(candidate.options)["num_warps"] == 8
        for candidate in candidates
    )


def test_default_planner_long_boundary_sequence_keeps_binary_variants_bounded():
    planner = MatmulPolicyPlanner(DEFAULT_A5_MATMUL_TEMPLATES, top_k=3)
    problems = [
        MatmulProblem.create(m, n, k, "float16")
        for m in range(129, 256, 7)
        for n in range(257, 512, 11)
        for k in range(513, 1024, 13)
    ]

    buckets = {problem.bucket for problem in problems}
    compile_fragments = {
        planner.plan(problem).compile_key_fragment for problem in problems
    }

    assert len(problems) > 1000
    assert len(buckets) == 8
    # The bucket-prioritized learned families and one range-bounded M family
    # add only a bounded number of fragments; they must not become one
    # fragment per exact shape.
    assert len(compile_fragments) <= len(buckets) + 6


@pytest.mark.parametrize(
    "problem",
    [
        MatmulProblem.create(127, 255, 513, "float16"),
        MatmulProblem.create(513, 1023, 513, "float16"),
        MatmulProblem.create(4096, 8192, 1024, "float16"),
        MatmulProblem.create(8191, 1, 4095, "float32"),
        MatmulProblem.create(1, 4095, 8191, "bfloat16"),
        MatmulProblem.create(
            9000,
            1024,
            512,
            "float16",
            a_strides=(512, 1),
            b_strides=(1, 1024),
        ),
        MatmulProblem.create(
            255,
            511,
            1023,
            "float16",
            a_strides=(1, 1023),
            b_strides=(1, 1023),
        ),
    ],
)
def test_matmul_ranking_representative_preserves_feature_bucket(problem):
    assert problem.ranking_representative().bucket == problem.bucket


def test_matmul_planner_reuses_binary_for_exact_shapes_in_same_bound_class():
    template = MatmulTemplate.create("shared", 64, 64, 128, 2, 1)
    planner = MatmulPolicyPlanner((template,), top_k=1)
    small = planner.plan(MatmulProblem.create(192, 256, 512, "float16"))
    wider = planner.plan(MatmulProblem.create(224, 256, 512, "float16"))

    assert small.compile_key_fragment == wider.compile_key_fragment
    assert small.plan_fingerprint != wider.plan_fingerprint


def test_matmul_planner_uses_family_bucket_training_without_exact_shape_match():
    first = MatmulProblem.create(191, 319, 639, "float16")
    second = MatmulProblem.create(223, 383, 607, "float16")
    assert first.bucket == second.bucket
    learned = MatmulTemplate.create(
        "learned", 32, 64, 128, 2, 1,
        preferred_buckets=(first.bucket,),
    )
    analytically_cheaper = MatmulTemplate.create("fallback", 64, 64, 128, 2, 1)
    planner = MatmulPolicyPlanner((learned, analytically_cheaper), top_k=1)

    assert planner.rank(first)[0].name == "learned"
    assert planner.rank(second)[0].name == "learned"


def test_default_a5_catalog_routes_medium_balanced_tail_family_without_exact_shape_key():
    planner = MatmulPolicyPlanner(DEFAULT_A5_MATMUL_TEMPLATES, top_k=1)
    first = MatmulProblem.create(
        513, 1023, 513, "float16", a_strides=(513, 1), b_strides=(513, 1)
    )
    second = MatmulProblem.create(
        600, 900, 550, "float16", a_strides=(550, 1), b_strides=(550, 1)
    )

    assert first.bucket == second.bucket
    assert planner.rank(first)[0].name == "medium-balanced-tail-112x128"
    assert planner.rank(second)[0].name == "medium-balanced-tail-112x128"
    first_plan = planner.plan(first)
    second_plan = planner.plan(second)
    first_options = dict(first_plan.candidates[0].options)
    second_options = dict(second_plan.candidates[0].options)
    assert first_options["BLOCK_M"] == second_options["BLOCK_M"] == 112
    assert first_options["BLOCK_N"] == second_options["BLOCK_N"] == 128
    assert first_options["runtime_shape_bounds"] is None
    assert first_plan.compile_key_fragment == second_plan.compile_key_fragment


def test_default_a5_catalog_routes_medium_small_k_tail_family_without_exact_shape_key():
    planner = MatmulPolicyPlanner(DEFAULT_A5_MATMUL_TEMPLATES, top_k=3)
    first = MatmulProblem.create(
        257, 513, 1025, "float16", a_strides=(1025, 1), b_strides=(1025, 1)
    )
    second = MatmulProblem.create(
        385, 769, 1537, "float16", a_strides=(1537, 1), b_strides=(1537, 1)
    )

    assert first.bucket == second.bucket
    assert planner.rank(first)[0].name == "medium-small-tail-64x128-bk256"
    assert planner.rank(second)[0].name == "medium-small-tail-64x128-bk256"
    candidates = planner.plan(first).candidates
    names = {candidate.template_id[1] for candidate in candidates}
    assert "medium-small-tail-64x128-bk256" in names
    assert "medium-small-tail-96x64-bk256" in names
    options = [dict(candidate.options) for candidate in candidates]
    assert any(
        item["BLOCK_K"] == 256
        and item["STATIC_K_TILES"] == 5
        and item["runtime_shape_lower_bounds"] == (("K", 1024),)
        for item in options
    )


def test_default_a5_catalog_routes_medium_k_small_tail_family_without_exact_shape_key():
    planner = MatmulPolicyPlanner(DEFAULT_A5_MATMUL_TEMPLATES, top_k=3)
    first = MatmulProblem.create(
        511, 1007, 511, "float16", a_strides=(511, 1), b_strides=(511, 1)
    )
    second = MatmulProblem.create(
        500, 900, 500, "float16", a_strides=(500, 1), b_strides=(500, 1)
    )

    assert first.bucket == second.bucket
    assert planner.rank(first)[0].name == "medium-k-small-wide-tail-144x160"
    assert planner.rank(second)[0].name == "medium-k-small-wide-tail-144x160"
    names = {candidate.template_id[1] for candidate in planner.plan(first).candidates}
    assert "medium-k-small-wide-tail-144x160" in names
    assert "medium-k-small-wide-tail-144x160-s4" in names
    options = [dict(candidate.options) for candidate in planner.plan(first).candidates]
    assert any(
        item["BLOCK_M"] == 144
        and item["BLOCK_N"] == 160
        and item["BLOCK_K"] == 192
        and item["STATIC_K_TILES"] == 3
        and item["runtime_shape_lower_bounds"] == (("K", 384),)
        for item in options
    )


def test_default_a5_catalog_routes_medium_k_medium_wide_tail_family_without_exact_shape_key():
    planner = MatmulPolicyPlanner(DEFAULT_A5_MATMUL_TEMPLATES, top_k=3)
    first = MatmulProblem.create(
        513, 1025, 513, "float16", a_strides=(513, 1), b_strides=(513, 1)
    )
    second = MatmulProblem.create(
        600, 1500, 700, "float16", a_strides=(700, 1), b_strides=(700, 1)
    )

    assert first.bucket == second.bucket
    assert planner.rank(first)[0].name in {
        "medium-k-medium-wide-tail-144x160",
        "medium-k-medium-wide-tail-144x160-s4",
    }
    assert planner.rank(second)[0].name in {
        "medium-k-medium-wide-tail-144x160",
        "medium-k-medium-wide-tail-144x160-s4",
    }
    names = {candidate.template_id[1] for candidate in planner.plan(first).candidates}
    assert "medium-k-medium-wide-tail-144x160" in names
    assert "medium-k-medium-wide-tail-144x160-w8" in names
    assert "medium-k-medium-wide-tail-144x160-s4" in names
    options = [dict(candidate.options) for candidate in planner.plan(first).candidates]
    assert any(
        item["BLOCK_M"] == 144
        and item["BLOCK_N"] == 160
        and item["BLOCK_K"] == 192
        and item["STATIC_K_TILES"] == 3
        and item["runtime_shape_lower_bounds"] == (("K", 384),)
        for item in options
    )


def test_default_a5_catalog_routes_large_k_medium_rect_tail_family_without_exact_shape_key():
    planner = MatmulPolicyPlanner(DEFAULT_A5_MATMUL_TEMPLATES, top_k=2)
    first = MatmulProblem.create(
        1025, 2049, 1025, "float16", a_strides=(1025, 1), b_strides=(1025, 1)
    )
    second = MatmulProblem.create(
        1500, 3000, 1500, "float16", a_strides=(1500, 1), b_strides=(1500, 1)
    )

    assert first.bucket == second.bucket
    assert planner.rank(first)[0].name == "large-k-medium-rect-tail-192x256"
    assert planner.rank(second)[0].name == "large-k-medium-rect-tail-192x256"
    options = dict(planner.plan(first).candidates[0].options)
    assert (options["BLOCK_M"], options["BLOCK_N"], options["BLOCK_K"]) == (
        192,
        256,
        192,
    )
    assert options["STATIC_K_TILES"] == 6
    assert options["runtime_shape_lower_bounds"] == (("K", 960),)


def test_default_a5_catalog_routes_large_k_large_rect_tail_family_without_exact_shape_key():
    planner = MatmulPolicyPlanner(DEFAULT_A5_MATMUL_TEMPLATES, top_k=1)
    first = MatmulProblem.create(
        2049, 3073, 2049, "float16", a_strides=(2049, 1), b_strides=(2049, 1)
    )
    second = MatmulProblem.create(
        3000, 3500, 3000, "float16", a_strides=(3000, 1), b_strides=(3000, 1)
    )

    assert first.bucket == second.bucket
    assert planner.rank(first)[0].name == "large-k-large-rect-tail-192x256-g8"
    assert planner.rank(second)[0].name == "large-k-large-rect-tail-192x256-g8"
    options = dict(planner.plan(first).candidates[0].options)
    assert (options["BLOCK_M"], options["BLOCK_N"], options["BLOCK_K"]) == (
        192,
        256,
        192,
    )
    assert options["GROUP_M"] == 8
    assert options["STATIC_K_TILES"] == 0
    assert options.get("runtime_shape_lower_bounds") is None


def test_default_a5_catalog_routes_large_k_medium_wide_family_without_exact_shape_key():
    planner = MatmulPolicyPlanner(DEFAULT_A5_MATMUL_TEMPLATES, top_k=1)
    first = MatmulProblem.create(
        4097, 2049, 1025, "float16", a_strides=(1025, 1), b_strides=(1025, 1)
    )
    second = MatmulProblem.create(
        8190, 4093, 1021, "float16", a_strides=(1021, 1), b_strides=(1021, 1)
    )

    assert first.bucket != second.bucket
    assert planner.rank(first)[0].name == "large-k-medium-wide-192x256-g8"
    assert planner.rank(second)[0].name == "large-k-medium-wide-192x256-g8"
    options = dict(planner.plan(first).candidates[0].options)
    assert (options["BLOCK_M"], options["BLOCK_N"], options["BLOCK_K"]) == (
        192,
        256,
        192,
    )
    assert options["GROUP_M"] == 8
    assert options["STATIC_K_TILES"] == 6
    assert options["runtime_shape_lower_bounds"] == (("K", 960),)


def test_default_a5_catalog_routes_medium_balanced_aligned_family():
    planner = MatmulPolicyPlanner(DEFAULT_A5_MATMUL_TEMPLATES, top_k=1)
    problem = MatmulProblem.create(
        512, 1024, 512, "float16", a_strides=(512, 1), b_strides=(512, 1)
    )

    assert planner.rank(problem)[0].name == "medium-balanced-aligned-112x128"
    options = dict(planner.plan(problem).candidates[0].options)
    assert (options["BLOCK_M"], options["BLOCK_N"], options["BLOCK_K"]) == (
        112, 128, 128
    )
    assert options["DIRECT_PID"] is True


def test_matmul_planner_uses_finite_static_k_loop_classes():
    template = MatmulTemplate.create("basic", 64, 64, 128, 2, 1)
    planner = MatmulPolicyPlanner((template,), top_k=1, static_k_loop_classes=(4, 5))
    static_plan = planner.plan(MatmulProblem.create(128, 256, 513, "float16"))
    runtime_plan = planner.plan(MatmulProblem.create(128, 256, 769, "float16"))
    static_options = dict(static_plan.candidates[0].options)
    runtime_options = dict(runtime_plan.candidates[0].options)

    assert static_options["STATIC_K_TILES"] == 5
    assert runtime_options["STATIC_K_TILES"] == 0


def test_matmul_planner_emits_finite_runtime_shape_bounds():
    template = MatmulTemplate.create("basic", 144, 160, 192, 2, 1)
    planner = MatmulPolicyPlanner((template,), top_k=1)

    first = planner.plan(MatmulProblem.create(513, 1023, 513, "float16"))
    second = planner.plan(MatmulProblem.create(600, 900, 550, "float16"))
    huge = planner.plan(MatmulProblem.create(9000, 1024, 512, "float16"))
    aligned = planner.plan(MatmulProblem.create(512, 1024, 512, "float16"))

    first_options = dict(first.candidates[0].options)
    second_options = dict(second.candidates[0].options)
    huge_options = dict(huge.candidates[0].options)
    aligned_options = dict(aligned.candidates[0].options)
    expected = (("M", 1024), ("N", 1024), ("K", 1024))
    assert first_options["runtime_shape_bounds"] == expected
    assert second_options["runtime_shape_bounds"] == expected
    assert first_options["runtime_shape_lower_bounds"] == (("K", 384),)
    assert second_options["runtime_shape_lower_bounds"] == (("K", 384),)
    assert first.compile_key_fragment == second.compile_key_fragment
    assert huge_options["runtime_shape_bounds"] == (("N", 1024), ("K", 512))
    assert "runtime_shape_bounds" not in aligned_options
    assert "runtime_shape_lower_bounds" not in aligned_options


def test_matmul_policy_disables_overflow_guards_only_for_profitable_proven_i32_offsets():
    template = MatmulTemplate.create("basic", 128, 128, 128, 2, 1)
    safe = MatmulProblem.create(
        513,
        1023,
        513,
        "float16",
        a_strides=(513, 1),
        b_strides=(513, 1),
    )
    unsafe = MatmulProblem.create(
        65536,
        65536,
        64,
        "float16",
        a_strides=(64, 1),
        b_strides=(64, 1),
    )
    safe_but_large = MatmulProblem.create(
        2047,
        4095,
        2047,
        "float16",
        a_strides=(2047, 1),
        b_strides=(2047, 1),
    )

    assert template.uses_safe_i32_offsets(safe_but_large)
    assert template.config_options(safe, (1, 2, 3, 4))["sanitize_overflow"] is False
    assert "sanitize_overflow" not in template.config_options(
        safe_but_large, (1, 2, 3, 4)
    )
    assert "sanitize_overflow" not in template.config_options(
        unsafe, (1, 2, 3, 4)
    )


def test_matmul_template_emits_bounded_compile_hint_profiles_for_one_tiling():
    template = MatmulTemplate.create(
        "uncertain-tail",
        144,
        160,
        192,
        2,
        1,
        direct_pid=True,
        compile_profiles=(
            {},
            {"enable_hivm_auto_cv_balance": True},
            {
                "enable_hivm_auto_cv_balance": True,
                "tile_mix_cube_loop": 2,
            },
        ),
    )
    planner = MatmulPolicyPlanner((template,), top_k=1)

    first = planner.plan(MatmulProblem.create(513, 1023, 513, "float16"))
    second = planner.plan(MatmulProblem.create(600, 900, 550, "float16"))

    assert len(first.candidates) == 3
    assert first.compile_key_fragment == second.compile_key_fragment
    options = [dict(candidate.options) for candidate in first.candidates]
    assert any("enable_hivm_auto_cv_balance" not in item for item in options)
    assert any(item.get("enable_hivm_auto_cv_balance") is True for item in options)
    assert any(item.get("tile_mix_cube_loop") == 2 for item in options)


def test_matmul_template_rejects_duplicate_compile_profiles():
    with pytest.raises(ValueError, match="compile profiles must be unique"):
        MatmulTemplate.create(
            "duplicate-profiles",
            64,
            64,
            128,
            2,
            1,
            compile_profiles=({}, {}),
        )


def test_matmul_template_level_multibuffer_mode_replaces_num_stages():
    mode = (("gm", 2), ("l1", 1), ("l0c", 1), ("ub", 2))
    template = MatmulTemplate.create(
        "l1-full-load",
        176,
        128,
        528,
        2,
        1,
        extra_options={"multibuffer_mode": mode},
    )
    problem = MatmulProblem.create(513, 1023, 513, "float16")

    options = template.config_options(problem, (1, 2, 3, 4))

    assert options["multibuffer_mode"] == mode
    assert "num_stages" not in options


def test_matmul_planner_materializes_static_ta_dot_padding_rule_for_dynamic_shape():
    template = MatmulTemplate.create("large-tail", 256, 256, 128, 2, 1)
    planner = MatmulPolicyPlanner((template,), top_k=1)

    large_tail = planner.plan(
        MatmulProblem.create(4095, 4095, 1023, "float16")
    )
    large_bf16_tail = planner.plan(
        MatmulProblem.create(4095, 4095, 2047, "bfloat16")
    )
    small_tail = planner.plan(MatmulProblem.create(127, 255, 513, "float16"))
    aligned = planner.plan(MatmulProblem.create(4096, 4096, 1024, "float16"))

    assert dict(large_tail.candidates[0].options)["DOT_PAD_ONLY_K"] is True
    assert dict(large_bf16_tail.candidates[0].options)["DOT_PAD_ONLY_K"] is True
    assert dict(small_tail.candidates[0].options)["DOT_PAD_ONLY_K"] is False
    assert dict(aligned.candidates[0].options)["DOT_PAD_ONLY_K"] is False


def test_matmul_planner_materializes_mfast_contract_for_complete_dynamic_waves():
    template = MatmulTemplate.create("large-tail", 256, 235, 256, 2, 1)
    planner = MatmulPolicyPlanner((template,), top_k=1)

    complete_waves = planner.plan(
        MatmulProblem.create(4095, 8191, 1023, "float16")
    )
    incomplete_waves = planner.plan(
        MatmulProblem.create(4095, 4095, 1023, "float16")
    )
    very_large_square = planner.plan(
        MatmulProblem.create(8191, 8191, 1023, "float16")
    )
    aligned = planner.plan(
        MatmulProblem.create(4096, 8192, 1024, "float16")
    )

    complete_options = dict(complete_waves.candidates[0].options)
    assert complete_options["M_FAST_PID"] is True
    assert complete_options["runtime_contiguous_mfast"] is True
    assert dict(incomplete_waves.candidates[0].options)["M_FAST_PID"] is False
    assert dict(very_large_square.candidates[0].options)["M_FAST_PID"] is True
    assert dict(aligned.candidates[0].options)["M_FAST_PID"] is False


def test_matmul_planner_routes_degenerate_axes_by_capability():
    planner = MatmulPolicyPlanner(DEFAULT_A5_MATMUL_TEMPLATES, top_k=1)

    n1 = planner.plan(MatmulProblem.create(8191, 1, 4095, "float32"))
    m1 = planner.plan(MatmulProblem.create(1, 4095, 8191, "bfloat16"))

    assert n1.candidates[0].template_id[2] == "vector-n1"
    assert m1.candidates[0].template_id[2] == "vector-m1"


@pytest.mark.parametrize("shape", [(0, 1, 1), (1, -1, 1), (1, 1, 0)])
def test_matmul_problem_rejects_non_positive_dimensions(shape):
    with pytest.raises(ValueError, match="positive"):
        MatmulProblem.create(*shape, "float16")
