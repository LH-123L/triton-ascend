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

"""Unit tests for the family-agnostic runtime facts layer (design 4.2)."""

import pytest

from triton.backends.ascend.runtime.facts import (
    RuntimeFacts,
    TensorFacts,
    axis_bucket,
    axis_class_bounds,
    axis_upper_bound,
    class_representatives,
    divisibility_bits,
    extent_scale_class,
    matrix_pair_layout,
    matrix_strides,
    normalize_dtype,
    runtime_int,
    tensor_strides,
)
from triton.backends.ascend.runtime.matmul_policy import MatmulProblem


class constexpr:  # noqa: N801 - matches the production triton constexpr type name
    def __init__(self, value):
        self.value = value


class _FakeTensor:
    def __init__(self, dtype, shape, strides):
        self.dtype = dtype
        self.shape = shape
        self._strides = strides

    def stride(self):
        return self._strides


# ---------------------------------------------------------------------------//
# extraction
# ---------------------------------------------------------------------------//


@pytest.mark.parametrize(
    "value,expected",
    [
        (7, 7),
        (constexpr(19), 19),
        (constexpr(None), "raises"),
    ],
)
def test_runtime_int(value, expected):
    if expected == "raises":
        with pytest.raises((TypeError, ValueError)):
            runtime_int(value)
    else:
        assert runtime_int(value) == expected


def test_runtime_int_unwraps_constexpr_only_with_value():
    class _NamedLikeConstexpr:
        pass

    _NamedLikeConstexpr.__name__ = "constexpr"
    # A constexpr-named object without .value must fall through to int().
    with pytest.raises((TypeError, ValueError)):
        runtime_int(_NamedLikeConstexpr())


def test_tensor_strides_ranks_and_degenerates():
    assert tensor_strides(_FakeTensor("float16", (4, 4), (4, 1))) == (4, 1)
    assert tensor_strides(_FakeTensor("float16", (2, 3, 4), (12, 4, 1))) == (12, 4, 1)
    assert tensor_strides(_FakeTensor("float16", (4,), (1,))) == (1,)

    class _NoStride:
        dtype = "float16"
        shape = (4, 4)

    assert tensor_strides(_NoStride()) == ()


def test_matrix_strides_rank_two_semantics():
    assert matrix_strides(_FakeTensor("float16", (4, 4), (4, 1))) == (4, 1)
    # rank-3 and rank-1 degenerate to the empty tuple
    assert matrix_strides(_FakeTensor("float16", (2, 3, 4), (12, 4, 1))) == ()
    assert matrix_strides(_FakeTensor("float16", (4,), (1,))) == ()


@pytest.mark.parametrize(
    "dtype,expected",
    [
        ("float16", "float16"),
        ("torch.float32", "float32"),
        ("tl.bfloat16", "bfloat16"),
        ("half", "float16"),
        ("fp16", "float16"),
        ("bf16", "bfloat16"),
        ("FP32", "float32"),
    ],
)
def test_normalize_dtype(dtype, expected):
    assert normalize_dtype(dtype) == expected


# ---------------------------------------------------------------------------//
# finite classification
# ---------------------------------------------------------------------------//


@pytest.mark.parametrize(
    "value,expected",
    [
        (1, "1"),
        (2, "le128"),
        (128, "le128"),
        (129, "le256"),
        (8192, "le8192"),
        (8193, "gt8192"),
    ],
)
def test_axis_bucket(value, expected):
    assert axis_bucket(value) == expected


@pytest.mark.parametrize(
    "value,expected",
    [
        (1, 128),
        (128, 128),
        (129, 256),
        (8192, 8192),
        (8193, None),
    ],
)
def test_axis_upper_bound(value, expected):
    assert axis_upper_bound(value) == expected


@pytest.mark.parametrize(
    "axis_class,expected",
    [
        ("1", (1, 1)),
        ("le128", (2, 128)),
        ("le256", (129, 256)),
        ("le8192", (4097, 8192)),
        ("gt8192", (8193, 16384)),
    ],
)
def test_axis_class_bounds(axis_class, expected):
    assert axis_class_bounds(axis_class) == expected


def test_axis_class_bounds_rejects_unknown_class():
    with pytest.raises(ValueError):
        axis_class_bounds("le100")
    with pytest.raises(ValueError):
        axis_class_bounds("garbage")


def test_class_representatives_stay_in_bounds_and_aligned():
    values = class_representatives("le1024", True, 1008)
    assert values
    assert all(2 <= value <= 1024 for value in values)
    assert all(value % 16 == 0 for value in values)
    assert 1008 in values  # a pre-aligned exact value survives conforming


def test_class_representatives_unaligned_avoids_div16():
    values = class_representatives("le128", False, 64)
    assert values
    assert all(value % 16 != 0 for value in values)
    assert all(2 <= value <= 128 for value in values)


def test_class_representatives_prefer_low_ordering():
    low_first = class_representatives("le512", True, 500, prefer_low=True)
    high_first = class_representatives("le512", True, 500, prefer_low=False)
    assert low_first[0] <= low_first[-1]
    assert high_first[0] >= high_first[-1]


def test_class_representatives_degenerate_bucket():
    assert class_representatives("1", False, 1) == (1,)
    # With an aligned request the only in-bounds extent (1) conforms out of
    # the bucket, so no representative exists; family code must handle that.
    assert class_representatives("1", True, 1) == ()


@pytest.mark.parametrize(
    "extent,expected",
    [
        (1, "small"),
        (512, "small"),
        (513, "medium"),
        (2048, "medium"),
        (2049, "large"),
        (8192, "large"),
        (8193, "xlarge"),
        (100000, "xlarge"),
    ],
)
def test_extent_scale_class(extent, expected):
    assert extent_scale_class(extent) == expected


def test_divisibility_bits():
    assert divisibility_bits((16, 32, 64)) == (True, True, True)
    assert divisibility_bits((16, 32, 8)) == (True, True, False)
    assert divisibility_bits((16, 17, 33)) == (True, False, False)
    assert divisibility_bits((1, 15, 31)) == (False, False, False)
    assert divisibility_bits((7, 14), divisor=7) == (True, True)


def test_matrix_pair_layout_classes():
    assert matrix_pair_layout((), ()) == "row-major-nt"
    assert matrix_pair_layout((128, 1), (128, 1)) == "row-major-nt"
    assert matrix_pair_layout((128, 1), (1, 128)) == "one-inner-contiguous"
    assert matrix_pair_layout((1, 128), (128, 1)) == "one-inner-contiguous"
    assert matrix_pair_layout((1, 128), (1, 128)) == "general-strided"


# ---------------------------------------------------------------------------//
# section 4.2 containers
# ---------------------------------------------------------------------------//


def test_tensor_facts_from_arg():
    tensor = _FakeTensor("torch.float16", (1, 512), (512, 1))
    facts = TensorFacts.from_arg(tensor)
    assert facts.dtype == "torch.float16"
    assert facts.shape == (1, 512)
    assert facts.strides == (512, 1)
    assert facts.normalized_dtype == "float16"
    assert facts.degenerate_axes == (0,)
    assert facts.matrix_strides() == (512, 1)


def test_tensor_facts_from_arg_without_metadata():
    class _Bare:
        pass

    facts = TensorFacts.from_arg(_Bare())
    assert facts.dtype is None
    assert facts.shape == ()
    assert facts.strides == ()
    assert facts.normalized_dtype is None
    assert facts.degenerate_axes == ()


def test_runtime_facts_accessors():
    lhs = _FakeTensor("float16", (64, 64), (64, 1))
    rhs = _FakeTensor("float16", (64, 64), (64, 1))
    facts = RuntimeFacts(
        tensors=(TensorFacts.from_arg(lhs), TensorFacts.from_arg(rhs)),
        scalars={"M": 64, "N": constexpr(128), "K": 256},
    )
    assert facts.scalar("M") == 64
    assert facts.scalar("N") == 128  # constexpr unwrapping on access
    assert facts.scalar("K") == 256
    assert facts.matrix_strides(0) == (64, 1)
    with pytest.raises(KeyError):
        facts.scalar("missing")


def test_runtime_facts_matrix_strides_rank_degenerates():
    lhs = _FakeTensor("float16", (2, 3, 4), (12, 4, 1))
    facts = RuntimeFacts(tensors=(TensorFacts.from_arg(lhs),), scalars={})
    assert facts.matrix_strides(0) == ()


# ---------------------------------------------------------------------------//
# MatmulProblem delegation stays consistent with the facts layer
# ---------------------------------------------------------------------------//


@pytest.mark.parametrize(
    "m,n,k",
    [
        (64, 64, 64),
        (1, 999, 513),
        (129, 2049, 8193),
        (17, 33, 4096),
    ],
)
def test_matmul_problem_classes_delegate_to_facts(m, n, k):
    problem = MatmulProblem.create(m, n, k, "float16")
    assert problem.m_class == axis_bucket(m)
    assert problem.n_class == axis_bucket(n)
    assert problem.k_class == axis_bucket(k)
    assert problem.scale_class == extent_scale_class(max(m, n))
    assert problem.reduction_class == f"k-{extent_scale_class(k)}"
    bits = divisibility_bits((m, n, k))
    assert problem.alignment_class == (
        "mnk16" if all(bits) else "tail-{}{}{}".format(*(int(bit) for bit in bits))
    )
    assert problem.layout_class == matrix_pair_layout((), ())


def test_matmul_problem_from_runtime_facts_matches_create():
    lhs = _FakeTensor("float16", (128, 128), (128, 1))
    rhs = _FakeTensor("float16", (128, 128), (128, 1))
    facts = RuntimeFacts(
        tensors=(TensorFacts.from_arg(lhs), TensorFacts.from_arg(rhs)),
        scalars={"M": 128, "N": 256, "K": 512},
    )
    from_facts = MatmulProblem.from_runtime_facts(facts, "M", "N", "K")
    direct = MatmulProblem.create(128, 256, 512, "float16", a_strides=(128, 1), b_strides=(128, 1))
    assert from_facts.bucket == direct.bucket
    assert from_facts.ranking_representative().bucket == direct.ranking_representative().bucket


def test_matmul_problem_from_runtime_facts_rejects_rank_three():
    lhs = _FakeTensor("float16", (2, 3, 4), (12, 4, 1))
    rhs = _FakeTensor("float16", (2, 3, 4), (12, 4, 1))
    facts = RuntimeFacts(
        tensors=(TensorFacts.from_arg(lhs), TensorFacts.from_arg(rhs)),
        scalars={"M": 2, "N": 3, "K": 4},
    )
    with pytest.raises(ValueError):
        MatmulProblem.from_runtime_facts(facts, "M", "N", "K")
