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

import pytest
import torch
import triton.language as tl

from triton.backends.ascend.runtime.autotuner import AutoTilingTuner, Config
from triton.backends.ascend.runtime.runtime_policy import (
    ArgumentRoleSpec,
    BoundedRuntimePolicyCache,
    CompileVariant,
    RuntimePolicyResult,
    RuntimePolicyBinding,
    RuntimePolicyRegistry,
    RuntimeTilingPlan,
    StructuredCompileHints,
)


def _make_tuner(arg_names, specialized_names):
    tuner = object.__new__(AutoTilingTuner)
    tuner.arg_names = arg_names
    tuner.specialize_runtime_args = AutoTilingTuner._validate_specialize_runtime_args(
        arg_names, specialized_names
    )
    tuner._specialize_runtime_arg_indices = {
        name: arg_names.index(name) for name in tuner.specialize_runtime_args
    }
    return tuner


def test_runtime_shape_values_are_wrapped_only_at_launch_boundary():
    tuner = _make_tuner(["a_ptr", "M", "N", "K"], ("M", "N", "K"))
    original_args = (object(), 127, 255)
    original_kwargs = {"K": 513, "BLOCK_M": 64}

    launch_args, launch_kwargs = tuner._specialize_runtime_call_args(
        original_args, original_kwargs
    )

    assert original_args[1:] == (127, 255)
    assert original_kwargs["K"] == 513
    assert isinstance(launch_args[1], tl.constexpr)
    assert isinstance(launch_args[2], tl.constexpr)
    assert isinstance(launch_kwargs["K"], tl.constexpr)
    assert (launch_args[1].value, launch_args[2].value, launch_kwargs["K"].value) == (
        127,
        255,
        513,
    )
    assert launch_kwargs["BLOCK_M"] == 64


@pytest.mark.parametrize(
    "names,error_type",
    [
        ("M", TypeError),
        (("M", "M"), ValueError),
        (("UNKNOWN",), ValueError),
        (("M", 1), TypeError),
    ],
)
def test_runtime_shape_specialization_validates_argument_names(names, error_type):
    with pytest.raises(error_type):
        AutoTilingTuner._validate_specialize_runtime_args(["a_ptr", "M"], names)


def test_runtime_shape_specialization_rejects_tensor_arguments():
    tuner = _make_tuner(["a_ptr", "M"], ("M",))
    with pytest.raises(TypeError, match="must be a scalar"):
        tuner._specialize_runtime_call_args((object(), torch.empty(1)), {})


def test_runtime_shape_specialization_reports_missing_argument():
    tuner = _make_tuner(["a_ptr", "M"], ("M",))
    with pytest.raises(ValueError, match="was not supplied"):
        tuner._specialize_runtime_call_args((object(),), {})


def test_runtime_shape_specialization_requires_shape_in_autotune_key():
    AutoTilingTuner._validate_runtime_specialization_key(
        ["M", "N", "K"], ("M", "N", "K")
    )
    with pytest.raises(ValueError, match="must also be present"):
        AutoTilingTuner._validate_runtime_specialization_key(
            ["M", "N"], ("M", "N", "K")
        )


def test_runtime_config_selector_is_installed_as_early_pruner():
    selector = lambda configs, nargs, **kwargs: configs[:1]
    prune = AutoTilingTuner._install_runtime_config_selector(None, selector)
    assert prune["early_config_prune"] is selector

    with pytest.raises(ValueError, match="conflicts"):
        AutoTilingTuner._install_runtime_config_selector(
            {"early_config_prune": lambda configs, nargs, **kwargs: configs},
            selector,
        )


def test_parallel_compile_workers_do_not_require_psutil():
    workers = AutoTilingTuner._parallel_compile_workers(6, 3, 4)
    assert 1 <= workers <= 6


def test_runtime_specialization_resolves_config_dependent_grid():
    tuner = _make_tuner(["a_ptr", "M", "N", "K"], ("M", "N", "K"))
    grid = lambda meta: (
        ((meta["M"] + meta["BLOCK_M"] - 1) // meta["BLOCK_M"])
        * ((meta["N"] + meta["BLOCK_N"] - 1) // meta["BLOCK_N"]),
    )
    original = {"grid": grid, "BLOCK_M": 64, "BLOCK_N": 64}

    resolved = tuner._resolve_specialized_grid(
        (object(), 127, 255, 513), original
    )

    assert original["grid"] is grid
    assert resolved["grid"] == (8,)
    assert resolved["grid_num_tiles"] == 8


def test_runtime_specialization_can_disable_grid_num_tiles_per_config():
    tuner = _make_tuner(["a_ptr", "M", "N", "K"], ("M", "N", "K"))
    grid = lambda meta: (
        ((meta["M"] + meta["BLOCK_M"] - 1) // meta["BLOCK_M"])
        * ((meta["N"] + meta["BLOCK_N"] - 1) // meta["BLOCK_N"]),
    )

    resolved = tuner._resolve_specialized_grid(
        (object(), 513, 1023, 513),
        {
            "grid": grid,
            "BLOCK_M": 144,
            "BLOCK_N": 152,
            "runtime_grid_num_tiles": False,
        },
    )

    assert resolved["grid"] == (28,)
    assert "grid_num_tiles" not in resolved
    assert "runtime_grid_num_tiles" not in resolved


def test_bounded_runtime_policy_injects_only_catalogued_grid_tile_class():
    tuner = _make_tuner(["a_ptr", "M", "N", "K"], ())
    tuner.current_runtime_policy = object()
    grid = lambda meta: (
        ((meta["M"] + meta["BLOCK_M"] - 1) // meta["BLOCK_M"])
        * ((meta["N"] + meta["BLOCK_N"] - 1) // meta["BLOCK_N"]),
    )
    config = {
        "grid": grid,
        "BLOCK_M": 144,
        "BLOCK_N": 160,
        "runtime_grid_num_tile_classes": (28,),
    }

    matched = tuner._resolve_specialized_grid(
        (object(), 513, 1023, 513), config
    )
    unmatched = tuner._resolve_specialized_grid(
        (object(), 577, 1023, 513), config
    )

    assert matched["grid"] == (28,)
    assert matched["grid_num_tiles"] == 28
    assert "runtime_grid_num_tile_classes" not in matched
    assert unmatched["grid"] == (35,)
    assert "grid_num_tiles" not in unmatched
    assert "runtime_grid_num_tile_classes" not in unmatched


@pytest.mark.parametrize(
    "classes", [28, (0,), (True,), (28, "32")]
)
def test_bounded_runtime_policy_rejects_invalid_grid_tile_classes(classes):
    tuner = _make_tuner(["a_ptr", "M", "N", "K"], ())
    tuner.current_runtime_policy = object()

    with pytest.raises(TypeError, match="runtime_grid_num_tile_classes"):
        tuner._resolve_specialized_grid(
            (object(), 513, 1023, 513),
            {
                "grid": (28,),
                "runtime_grid_num_tile_classes": classes,
            },
        )


def test_bounded_runtime_policy_keeps_resolved_grid_out_of_binary_options():
    tuner = _make_tuner(["a_ptr", "M", "N", "K"], ())
    tuner.current_runtime_policy = object()
    grid = lambda meta: (
        ((meta["M"] + meta["BLOCK_M"] - 1) // meta["BLOCK_M"])
        * ((meta["N"] + meta["BLOCK_N"] - 1) // meta["BLOCK_N"]),
    )

    resolved = tuner._resolve_specialized_grid(
        (object(), 191, 319, 639),
        {"grid": grid, "BLOCK_M": 64, "BLOCK_N": 64},
    )

    assert resolved["grid"] == (15,)
    assert "grid_num_tiles" not in resolved


def test_bounded_runtime_policy_can_override_exact_launch_grid():
    tuner = _make_tuner(["a_ptr", "M", "N", "K"], ())
    tuner.current_runtime_policy = RuntimePolicyResult(
        CompileVariant.create("tail-wave", {"TAIL_SPLIT_N": 4}),
        StructuredCompileHints.create("v1"),
        RuntimeTilingPlan.create(
            {"original_grid": 256, "logical_grid": 268},
            launch_grid=(268,),
        ),
    )

    resolved = tuner._resolve_specialized_grid(
        (object(), 4095, 4095, 1023),
        {"grid": lambda meta: (256,), "BLOCK_M": 256, "BLOCK_N": 256},
    )

    assert resolved["grid"] == (268,)
    assert "grid_num_tiles" not in resolved


@pytest.mark.parametrize("grid", [0, (), (1, 2, 3, 4), (1, -1), (True,)])
def test_runtime_tiling_plan_rejects_invalid_launch_grid(grid):
    with pytest.raises((TypeError, ValueError), match="launch_grid"):
        RuntimeTilingPlan.create(launch_grid=grid)


@pytest.mark.parametrize("version", ["mm-v2", 2, None])
def test_runtime_policy_version_validation_accepts_stable_scalars(version):
    assert AutoTilingTuner._validate_runtime_policy_version(version) == version


@pytest.mark.parametrize("version", [True, 1.5, object()])
def test_runtime_policy_version_validation_rejects_unstable_values(version):
    with pytest.raises(TypeError, match="string or integer"):
        AutoTilingTuner._validate_runtime_policy_version(version)


@pytest.mark.parametrize("capacity", [0, -1, True, 1.5])
def test_runtime_cache_capacity_must_be_a_positive_integer(capacity):
    with pytest.raises(ValueError, match="positive integer"):
        AutoTilingTuner._validate_runtime_cache_max_entries(capacity)


def test_runtime_winner_cache_uses_lru_eviction():
    tuner = object.__new__(AutoTilingTuner)
    tuner.cache = {}
    tuner.runtime_cache_max_entries = 2

    tuner._remember_runtime_cache_entry("shape-a", "config-a")
    tuner._remember_runtime_cache_entry("shape-b", "config-b")
    tuner._touch_runtime_cache_entry("shape-a")
    tuner._remember_runtime_cache_entry("shape-c", "config-c")

    assert tuner.cache == {
        "shape-a": "config-a",
        "shape-c": "config-c",
    }


def test_runtime_argument_roles_validate_and_have_stable_fingerprint():
    first = ArgumentRoleSpec.from_value(
        ["a_ptr", "b_ptr", "M", "N", "stride_am"],
        {
            "shape": ("M", "N"),
            "tensor": ("a_ptr", "b_ptr"),
            "stride": ("stride_am",),
        },
    )
    second = ArgumentRoleSpec.from_value(
        ["a_ptr", "b_ptr", "M", "N", "stride_am"],
        {
            "stride": ["stride_am"],
            "tensor": ["a_ptr", "b_ptr"],
            "shape": ["M", "N"],
        },
    )

    assert first.fingerprint == second.fingerprint
    assert first.role_of("M") == "shape"
    assert first.role_of("stride_am") == "stride"


def test_runtime_argument_roles_reject_overlap_and_unknown_names():
    with pytest.raises(ValueError, match="assigned to both"):
        ArgumentRoleSpec.from_value(
            ["x", "M"], {"shape": ("M",), "scalar": ("M",)}
        )
    with pytest.raises(ValueError, match="unknown kernel arguments"):
        ArgumentRoleSpec.from_value(["x", "M"], {"shape": ("N",)})


def test_exact_runtime_tiling_data_is_excluded_from_compile_key():
    variant = CompileVariant.create(
        "mm-basic", {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 128}
    )
    hints = StructuredCompileHints.create(
        "mm-hints-v1",
        facts={"alignment": "unaligned", "tail": "small"},
        actions={"dot_padding": "only_k"},
    )
    shape_a = RuntimePolicyResult(
        variant,
        hints,
        RuntimeTilingPlan.create({"M": 127, "N": 255, "K": 513, "grid": 8}),
    )
    shape_b = RuntimePolicyResult(
        variant,
        hints,
        RuntimeTilingPlan.create({"M": 191, "N": 319, "K": 769, "grid": 15}),
    )

    assert shape_a.compile_key_fragment == shape_b.compile_key_fragment
    assert shape_a.plan_fingerprint != shape_b.plan_fingerprint


def test_compile_hints_are_canonical_and_part_of_compile_key():
    variant = CompileVariant.create("vv-contiguous", {"BLOCK": 1024})
    hints_a = StructuredCompileHints.create(
        "vv-v1",
        facts={"layout": "contiguous", "alignment": 32},
        actions={"linearize": True},
    )
    hints_a_reordered = StructuredCompileHints.create(
        "vv-v1",
        facts={"alignment": 32, "layout": "contiguous"},
        actions={"linearize": True},
    )
    hints_b = StructuredCompileHints.create(
        "vv-v1",
        facts={"layout": "strided", "alignment": 32},
        actions={"linearize": False},
    )

    plan = RuntimeTilingPlan.create({"elements": 4096})
    policy_a = RuntimePolicyResult(variant, hints_a, plan)
    policy_a_reordered = RuntimePolicyResult(variant, hints_a_reordered, plan)
    policy_b = RuntimePolicyResult(variant, hints_b, plan)

    assert policy_a.compile_key_fragment == policy_a_reordered.compile_key_fragment
    assert policy_a.compile_key_fragment != policy_b.compile_key_fragment


def test_runtime_argument_roles_build_exact_plan_signature():
    roles = ArgumentRoleSpec.from_value(
        ["a_ptr", "M", "stride_am"],
        {"tensor": ("a_ptr",), "shape": ("M",), "stride": ("stride_am",)},
    )
    tensor = torch.empty((7, 11))

    first = roles.runtime_signature({"a_ptr": tensor, "M": 7, "stride_am": 11})
    second = roles.runtime_signature({"a_ptr": tensor, "M": 8, "stride_am": 11})

    assert first != second
    assert roles.dynamic_names == ("M", "stride_am")


def test_runtime_policy_cache_is_lru_and_keeps_exact_plans_separate():
    cache = BoundedRuntimePolicyCache(max_entries=2)
    variant = CompileVariant.create("mm-basic", {"BLOCK_M": 64})
    hints = StructuredCompileHints.create("v1")

    def make_policy(m):
        return RuntimePolicyResult(variant, hints, RuntimeTilingPlan.create({"M": m}))

    policy_a = make_policy(127)
    policy_b = make_policy(191)
    cache.put("a", policy_a)
    cache.put("b", policy_b)
    assert policy_a.tiling_plan.data != policy_b.tiling_plan.data
    assert cache.get("a") is policy_a
    cache.put("c", make_policy(255))

    assert cache.get("b") is None
    assert cache.get("a") is not None
    assert cache.get("c") is not None


def test_runtime_policy_cache_reports_hit_miss_and_eviction_counts():
    cache = BoundedRuntimePolicyCache(max_entries=1)
    policy = RuntimePolicyResult(
        CompileVariant.create("mm-basic"),
        StructuredCompileHints.create("v1"),
        RuntimeTilingPlan.create({"M": 7}),
    )

    assert cache.get("missing") is None
    cache.put("a", policy)
    assert cache.get("a") is policy
    cache.put("b", policy)

    assert cache.stats == {
        "entries": 1,
        "hits": 1,
        "misses": 1,
        "evictions": 1,
    }


def test_runtime_policy_hit_does_not_call_selector_again():
    calls = []

    def selector(nargs, **kwargs):
        calls.append(kwargs["M"])
        return RuntimePolicyResult(
            CompileVariant.create("mm-family", {"BLOCK_M": 64}),
            StructuredCompileHints.create("v1"),
            RuntimeTilingPlan.create({"M": kwargs["M"]}),
        )

    tuner = object.__new__(AutoTilingTuner)
    tuner.runtime_policy_selector = selector
    tuner.runtime_arg_roles = ArgumentRoleSpec.from_value(
        ["a_ptr", "M"], {"tensor": ("a_ptr",), "shape": ("M",)}
    )
    tuner._runtime_policy_cache = BoundedRuntimePolicyCache(8)
    tuner._runtime_compile_variants = set()
    tuner.runtime_variant_limit = 4
    tuner.nargs = {"a_ptr": torch.empty(1)}

    first = tuner._resolve_runtime_policy({"a_ptr": tuner.nargs["a_ptr"], "M": 7})
    second = tuner._resolve_runtime_policy({"a_ptr": tuner.nargs["a_ptr"], "M": 7})
    third = tuner._resolve_runtime_policy({"a_ptr": tuner.nargs["a_ptr"], "M": 8})

    assert first is second
    assert third.tiling_plan != first.tiling_plan
    assert calls == [7, 8]
    assert tuner._runtime_policy_cache.stats["hits"] == 1
    assert tuner._runtime_policy_cache.stats["misses"] == 2
    assert len(tuner._runtime_compile_variants) == 1


def test_runtime_argument_roles_merge_explicit_and_inferred_metadata():
    explicit = ArgumentRoleSpec.from_value(
        ["a", "b", "out", "M", "N", "K", "alpha"],
        {"tensor": ("out",), "scalar": ("alpha",)},
    )
    inferred = ArgumentRoleSpec.from_value(
        ["a", "b", "out", "M", "N", "K", "alpha"],
        {"tensor": ("a", "b", "out"), "shape": ("M", "N", "K")},
    )

    merged = explicit.merged_with(
        inferred,
        ["a", "b", "out", "M", "N", "K", "alpha"],
    )

    assert merged.tensor == ("out", "a", "b")
    assert merged.shape == ("M", "N", "K")
    assert merged.scalar == ("alpha",)


def test_runtime_argument_roles_reject_conflicting_inferred_metadata():
    explicit = ArgumentRoleSpec(shape=("M",))
    inferred = ArgumentRoleSpec(scalar=("M",))

    with pytest.raises(ValueError, match="assigned to both"):
        explicit.merged_with(inferred, ["M"])


def test_runtime_policy_registry_is_ordered_and_fail_closed():
    registry = RuntimePolicyRegistry()
    roles = ArgumentRoleSpec(shape=("M",))
    selector = lambda nargs, **kwargs: None

    def broken(*args):
        raise ValueError("unrecognized AST")

    registry.register("broken", broken, priority=20)
    registry.register(
        "mm",
        lambda *args: RuntimePolicyBinding("mm", roles, selector, "v1"),
        priority=10,
    )

    binding = registry.resolve(object(), ("M",), ())

    assert registry.families == ("broken", "mm")
    assert binding.family == "mm"
    assert binding.roles == roles
    assert binding.selector is selector


def test_runtime_policy_registry_rejects_duplicate_family():
    registry = RuntimePolicyRegistry()
    registry.register("mm", lambda *args: None)

    with pytest.raises(ValueError, match="already registered"):
        registry.register("mm", lambda *args: None)


def test_runtime_policy_registry_rejects_mislabeled_or_invalid_binding():
    registry = RuntimePolicyRegistry()
    selector = lambda nargs, **kwargs: None
    registry.register(
        "mm",
        lambda *args: RuntimePolicyBinding(
            "other-family",
            ArgumentRoleSpec(shape=("M",)),
            selector,
            "v1",
        ),
        priority=20,
    )
    registry.register(
        "invalid-roles",
        lambda *args: RuntimePolicyBinding(
            "invalid-roles",
            ArgumentRoleSpec(shape=("UNKNOWN",)),
            selector,
            "v1",
        ),
        priority=10,
    )

    assert registry.resolve(object(), ("M",), ()) is None


@pytest.mark.parametrize(
    "schema_version,facts,error_type",
    [
        (None, None, TypeError),
        ("", None, TypeError),
        (True, None, TypeError),
        ("v1", (), TypeError),
        ("v1", {1: "bad-key"}, ValueError),
    ],
)
def test_structured_compile_hints_validate_versioned_schema(
    schema_version, facts, error_type
):
    with pytest.raises(error_type):
        StructuredCompileHints.create(schema_version, facts=facts)


def test_runtime_tiling_plan_version_is_plan_only_and_fail_closed_at_launch():
    variant = CompileVariant.create("mm")
    hints = StructuredCompileHints.create("v1")
    version_one = RuntimePolicyResult(
        variant,
        hints,
        RuntimeTilingPlan.create({"M": 127}, abi_version=1),
    )
    version_two = RuntimePolicyResult(
        variant,
        hints,
        RuntimeTilingPlan.create({"M": 127}, abi_version=2),
    )

    assert version_one.compile_key_fragment == version_two.compile_key_fragment
    assert version_one.plan_fingerprint != version_two.plan_fingerprint

    tuner = object.__new__(AutoTilingTuner)
    tuner.current_runtime_policy = version_two
    with pytest.raises(RuntimeError, match="unsupported runtime tiling ABI version"):
        tuner._apply_runtime_tiling_plan((), {})


def test_runtime_policy_stats_expose_cache_and_variant_telemetry():
    tuner = object.__new__(AutoTilingTuner)
    tuner._runtime_policy_cache = BoundedRuntimePolicyCache(1)
    plan = RuntimePolicyResult(
        CompileVariant.create("mm"),
        StructuredCompileHints.create("v1"),
        RuntimeTilingPlan.create({"M": 127}),
    )
    assert tuner._runtime_policy_cache.get("missing") is None
    tuner._runtime_policy_cache.put("first", plan)
    tuner._runtime_policy_cache.put("second", plan)
    tuner._runtime_compile_variants = {plan.compile_key_fragment}
    tuner.cache = {("winner",): Config({})}

    assert tuner.runtime_policy_stats == {
        "plan_cache_entries": 1,
        "plan_cache_hits": 0,
        "plan_cache_misses": 1,
        "plan_cache_evictions": 1,
        "winner_cache_entries": 1,
        "compile_variants": 1,
    }


def test_compile_variant_matches_config_options_as_subset():
    variant = CompileVariant.create("mm-tail", {"BLOCK_M": 64, "DOT_PAD_ONLY_K": True})

    assert variant.matches_config_options(
        {"BLOCK_M": 64, "BLOCK_N": 64, "DOT_PAD_ONLY_K": True, "num_stages": 2}
    )
    assert not variant.matches_config_options(
        {"BLOCK_M": 32, "DOT_PAD_ONLY_K": True}
    )


def test_runtime_policy_mode_rejects_exact_specialization_overlap():
    tuner = object.__new__(AutoTilingTuner)
    tuner.runtime_policy_selector = lambda nargs, **kwargs: None
    tuner.runtime_arg_roles = ArgumentRoleSpec.from_value(
        ["a_ptr", "M"], {"tensor": ("a_ptr",), "shape": ("M",)}
    )
    tuner.specialize_runtime_args = ("M",)

    with pytest.raises(ValueError, match="cannot also use exact specialization"):
        tuner._validate_runtime_policy_mode()


def test_runtime_shape_and_stride_roles_disable_native_jit_specialization():
    class FakeParam:
        def __init__(self, is_constexpr=False):
            self.is_constexpr = is_constexpr
            self.do_not_specialize = False
            self.do_not_specialize_on_alignment = False

    class FakeJitFunction:
        def __init__(self):
            self.params = [FakeParam(), FakeParam(), FakeParam()]

    tuner = object.__new__(AutoTilingTuner)
    tuner.fn = FakeJitFunction()
    tuner.arg_names = ["a_ptr", "M", "stride_am"]
    tuner.runtime_policy_selector = lambda nargs, **kwargs: None
    tuner.runtime_arg_roles = ArgumentRoleSpec.from_value(
        tuner.arg_names,
        {"tensor": ("a_ptr",), "shape": ("M",), "stride": ("stride_am",)},
    )

    tuner._configure_runtime_dynamic_jit_args()

    assert tuner.fn.params[0].do_not_specialize is False
    for param in tuner.fn.params[1:]:
        assert param.do_not_specialize is True
        assert param.do_not_specialize_on_alignment is True


def test_runtime_policy_filter_selects_finite_variant_configs():
    class FakeConfig:
        def __init__(self, **options):
            self.options = options

        def all_kwargs(self):
            return self.options

    tuner = object.__new__(AutoTilingTuner)
    tuner.current_runtime_policy = RuntimePolicyResult(
        CompileVariant.create("mm-64", {"BLOCK_M": 64}),
        StructuredCompileHints.create("v1"),
        RuntimeTilingPlan.create({"M": 127}),
    )
    configs = [FakeConfig(BLOCK_M=32), FakeConfig(BLOCK_M=64, BLOCK_N=64)]

    assert tuner._filter_runtime_policy_configs(configs) == [configs[1]]


def test_runtime_policy_can_shortlist_multiple_finite_candidates():
    class FakeConfig:
        def __init__(self, **options):
            self.options = options

        def all_kwargs(self):
            return self.options

    tuner = object.__new__(AutoTilingTuner)
    tuner.current_runtime_policy = RuntimePolicyResult(
        CompileVariant.create("mm-tail-bucket"),
        StructuredCompileHints.create("v1"),
        RuntimeTilingPlan.create({"M": 127}),
        candidates=(
            CompileVariant.create("mm-32", {"BLOCK_M": 32}),
            CompileVariant.create("mm-64", {"BLOCK_M": 64}),
        ),
    )
    configs = [
        FakeConfig(BLOCK_M=16),
        FakeConfig(BLOCK_M=32),
        FakeConfig(BLOCK_M=64),
        FakeConfig(BLOCK_M=128),
    ]

    assert tuner._filter_runtime_policy_configs(configs) == configs[1:3]


def test_runtime_policy_can_materialize_a_finite_planner_config():
    tuner = object.__new__(AutoTilingTuner)
    tuner.current_runtime_policy = RuntimePolicyResult(
        CompileVariant.create("mm-tail-bucket"),
        StructuredCompileHints.create("v1"),
        RuntimeTilingPlan.create({"M": 127}),
        candidates=(
            CompileVariant.create(
                "mm-64",
                {
                    "BLOCK_M": 64,
                    "BLOCK_N": 64,
                    "num_warps": 8,
                    "num_stages": 2,
                },
                materialize_config=True,
            ),
        ),
    )

    matched = tuner._filter_runtime_policy_configs(
        [Config({"BLOCK_M": 32, "BLOCK_N": 32})]
    )

    assert len(matched) == 1
    assert matched[0].kwargs == {"BLOCK_M": 64, "BLOCK_N": 64}
    assert matched[0].num_warps == 8
    assert matched[0].num_stages == 2


def test_runtime_policy_materializes_level_multibuffer_without_num_stages():
    tuner = object.__new__(AutoTilingTuner)
    mode = (("gm", 2), ("l1", 1), ("l0c", 1), ("ub", 2))
    variant = CompileVariant.create(
        "mm-l1-full-load",
        {"BLOCK_M": 176, "multibuffer_mode": mode},
        materialize_config=True,
    )

    config = tuner._materialize_runtime_policy_config(variant)

    assert dict(config.kwargs["multibuffer_mode"]) == dict(mode)
    assert config.num_stages is None


def test_runtime_policy_reuses_declared_config_before_materializing():
    declared = Config({"BLOCK_M": 64}, num_stages=2)
    tuner = object.__new__(AutoTilingTuner)
    tuner.current_runtime_policy = RuntimePolicyResult(
        CompileVariant.create("mm-tail-bucket"),
        StructuredCompileHints.create("v1"),
        RuntimeTilingPlan.create({"M": 127}),
        candidates=(
            CompileVariant.create(
                "mm-64",
                {"BLOCK_M": 64, "num_stages": 2},
                materialize_config=True,
            ),
        ),
    )

    assert tuner._filter_runtime_policy_configs([declared]) == [declared]


def test_runtime_policy_enforces_finite_compile_variant_budget():
    tuner = object.__new__(AutoTilingTuner)
    tuner.runtime_policy_selector = lambda nargs, **kwargs: RuntimePolicyResult(
        CompileVariant.create(f"shape-{kwargs['M']}", {"BLOCK_M": 64}),
        StructuredCompileHints.create("v1"),
        RuntimeTilingPlan.create({"M": kwargs["M"]}),
    )
    tuner.runtime_arg_roles = ArgumentRoleSpec.from_value(
        ["a_ptr", "M"], {"tensor": ("a_ptr",), "shape": ("M",)}
    )
    tuner._runtime_policy_cache = BoundedRuntimePolicyCache(8)
    tuner._runtime_compile_variants = set()
    tuner.runtime_variant_limit = 1
    tuner.nargs = {"a_ptr": torch.empty(1)}

    tuner._resolve_runtime_policy({"a_ptr": tuner.nargs["a_ptr"], "M": 7})
    with pytest.raises(RuntimeError, match="finite compile-variant limit"):
        tuner._resolve_runtime_policy({"a_ptr": tuner.nargs["a_ptr"], "M": 8})


def test_runtime_tiling_plan_launch_args_do_not_change_compile_key():
    variant = CompileVariant.create("tail-split", {"TAIL_KIND": 1})
    hints = StructuredCompileHints.create("v1")
    first = RuntimePolicyResult(
        variant,
        hints,
        RuntimeTilingPlan.create(
            {"M": 4095, "grid": 268},
            launch_args={"tail_begin": 256, "tail_count": 12},
        ),
    )
    second = RuntimePolicyResult(
        variant,
        hints,
        RuntimeTilingPlan.create(
            {"M": 8191, "grid": 524},
            launch_args={"tail_begin": 512, "tail_count": 12},
        ),
    )

    assert first.compile_key_fragment == second.compile_key_fragment
    assert first.plan_fingerprint != second.plan_fingerprint


def test_runtime_tiling_plan_is_applied_only_at_launch_boundary():
    tuner = _make_tuner(
        ["a_ptr", "M", "tail_begin", "tail_count"],
        (),
    )
    tuner.runtime_arg_roles = ArgumentRoleSpec.from_value(
        tuner.arg_names,
        {
            "tensor": ("a_ptr",),
            "shape": ("M",),
            "scalar": ("tail_begin", "tail_count"),
        },
    )
    tuner.current_runtime_policy = RuntimePolicyResult(
        CompileVariant.create("tail-split"),
        StructuredCompileHints.create("v1"),
        RuntimeTilingPlan.create(
            {"grid": 268},
            launch_args={"tail_begin": 256, "tail_count": 12},
        ),
    )
    original_args = (object(), 4095, 0)
    original_kwargs = {"tail_count": 0}

    launch_args, launch_kwargs = tuner._specialize_runtime_call_args(
        original_args, original_kwargs
    )

    assert original_args[2] == 0 and original_kwargs["tail_count"] == 0
    assert launch_args[2] == 256
    assert launch_kwargs["tail_count"] == 12
