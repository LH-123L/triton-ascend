# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import ast

import pytest

from triton.backends.ascend.runtime.autotuner import DEFAULT_RUNTIME_POLICY_REGISTRY
from triton.backends.ascend.runtime.generic_policy import (
    _GENERIC_PASSTHROUGH_PLAN,
    _GENERIC_POLICY_SCHEMA_VERSION,
    _GENERIC_POLICY_VERSION,
    try_create_automatic_generic_policy,
)


def _mixed_dot_reduce_ast():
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
    return ast.parse(source)


def _multi_arange_ast():
    source = """
def odd_kernel(x_ptr, out_ptr, n, BLOCK, OTHER):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    aux = tl.arange(0, OTHER)
    mask = offs < n
    x = tl.load(x_ptr + offs + aux.sum() * 0, mask=mask)
    tl.store(out_ptr + offs, x, mask=mask)
"""
    return ast.parse(source)


def _empty_module_ast():
    return ast.parse("CONST = 1\n")


def _two_function_ast():
    source = """
def first_kernel(x_ptr, n, BLOCK):
    pass


def second_kernel(x_ptr, n, BLOCK):
    pass
"""
    return ast.parse(source)


# ---------------------------------------------------------------------------//
# Matcher: total over observable kernels, fail closed on unusable AST
# ---------------------------------------------------------------------------//


def test_generic_policy_binds_mixed_dot_reduce_kernel():
    binding = try_create_automatic_generic_policy(
        _mixed_dot_reduce_ast(),
        ("a_ptr", "out_ptr", "M", "N", "K", "BLOCK_M", "BLOCK_N", "BLOCK_K",
         "GROUP_M", "DOT_PAD_ONLY_K", "DIRECT_PID", "VECTOR_N1",
         "STATIC_K_TILES", "M_FAST_PID"),
        ("BLOCK_M", "BLOCK_N", "BLOCK_K", "GROUP_M", "DOT_PAD_ONLY_K",
         "DIRECT_PID", "VECTOR_N1", "STATIC_K_TILES", "M_FAST_PID"),
    )

    assert binding is not None
    assert binding.family == "generic"
    roles, selector, version = binding
    assert roles.is_empty
    assert version == "a5-auto-generic-v1"


def test_generic_policy_binds_multi_arange_kernel():
    binding = try_create_automatic_generic_policy(
        _multi_arange_ast(), ("x_ptr", "out_ptr", "n", "BLOCK", "OTHER"),
        ("BLOCK", "OTHER"),
    )

    assert binding is not None
    assert binding.family == "generic"


def test_generic_policy_binds_kernel_without_arguments():
    source = """
def constant_kernel():
    pass
"""
    binding = try_create_automatic_generic_policy(ast.parse(source), (), ())
    assert binding is not None
    assert binding.family == "generic"


def test_generic_policy_rejects_module_without_functions():
    assert try_create_automatic_generic_policy(_empty_module_ast(), (), ()) is None


def test_generic_policy_rejects_ambiguous_module():
    assert try_create_automatic_generic_policy(_two_function_ast(), ("x_ptr", "n", "BLOCK"), ("BLOCK",)) is None


# ---------------------------------------------------------------------------//
# Plan: bounded passthrough contract
# ---------------------------------------------------------------------------//


def test_generic_plan_is_a_constant_shared_result():
    binding = try_create_automatic_generic_policy(_mixed_dot_reduce_ast(), (), ())
    _, selector, _ = binding

    first = selector({"anything": 1})
    second = selector({}, unexpected="kwarg")

    assert first is second
    assert first is _GENERIC_PASSTHROUGH_PLAN


def test_generic_plan_candidates_stay_empty_for_user_config_passthrough():
    policy = _GENERIC_PASSTHROUGH_PLAN

    assert policy.candidates == ()
    assert dict(policy.variant.options) == {}
    assert not policy.variant.materialize_config


def test_generic_plan_compile_fragment_is_constant():
    policy = _GENERIC_PASSTHROUGH_PLAN

    assert policy.compile_key_fragment == (
        policy.variant.fingerprint,
        policy.hints.fingerprint,
        (),
    )
    assert dict(policy.hints.facts) == {"compute_pattern": "generic"}
    assert policy.hints.schema_version == _GENERIC_POLICY_SCHEMA_VERSION


def test_generic_plan_records_static_fallback_reason_only():
    plan = dict(_GENERIC_PASSTHROUGH_PLAN.tiling_plan.data)

    assert plan["compute_pattern"] == "generic"
    assert plan["planner"] == "passthrough"
    assert plan["fallback_reason"] == "no structural family matched"
    # No per-call shape facts: the plan cache stores exactly one entry.
    assert _GENERIC_PASSTHROUGH_PLAN.tiling_plan.launch_args == ()
    assert _GENERIC_PASSTHROUGH_PLAN.tiling_plan.launch_grid == ()
    assert _GENERIC_PASSTHROUGH_PLAN.tiling_plan.abi_version == 1


# ---------------------------------------------------------------------------//
# Registry: total routing over all six families
# ---------------------------------------------------------------------------//


def test_registry_routes_any_single_function_kernel_to_generic():
    for parsed_ast in (_mixed_dot_reduce_ast(), _multi_arange_ast()):
        binding = DEFAULT_RUNTIME_POLICY_REGISTRY.resolve(parsed_ast, (), ())
        assert binding is not None
        assert binding.family == "generic"


def test_registry_family_order_puts_generic_last():
    families = DEFAULT_RUNTIME_POLICY_REGISTRY.families

    assert families == (
        "cc-mm", "cv-pipeline", "vv-pointwise", "vv-layout", "vv-reduce",
        "generic",
    )
