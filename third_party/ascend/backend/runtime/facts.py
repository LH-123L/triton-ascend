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

"""Family-agnostic runtime facts extraction and finite classification.

This module is the ``RuntimeFacts`` layer of the runtime-policy design
(design doc section 4.2).  It owns two concerns that every policy family
(MM today, VV/CV/Reduce and others later) shares:

1. Extraction of exact values from the actual launch arguments (tensors
   and ordinary runtime scalars) at the launch boundary.
2. Classification of those exact values into the finite class vocabulary
   that is allowed to influence compile identity.

Family-specific projections (which axes are M/N/K, aspect ratios,
degenerate-vector spellings, core/wave fit) stay in the family modules;
this module must stay free of any MM vocabulary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------//
# Extraction: actual launch arguments -> exact values
# ---------------------------------------------------------------------------//


def runtime_int(value: Any) -> int:
    """Return the exact integer behind a runtime scalar argument."""
    constexpr_value = getattr(value, "value", None)
    if type(value).__name__ == "constexpr" and constexpr_value is not None:
        value = constexpr_value
    return int(value)


def tensor_strides(value: Any) -> Tuple[int, ...]:
    """Return the exact stride tuple of a tensor-like argument.

    An empty tuple is returned when the argument exposes no usable stride
    information (missing attribute, non-iterable, or non-integral items).
    """
    stride = getattr(value, "stride", None)
    if callable(stride):
        stride = stride()
    if stride is None:
        return ()
    try:
        return tuple(int(item) for item in stride)
    except TypeError:
        return ()


def matrix_strides(value: Any) -> Tuple[int, ...]:
    """Return the stride tuple of a rank-2 tensor-like argument.

    Same as :func:`tensor_strides` except that any argument whose stride
    tuple does not have exactly two entries degenerates to the empty tuple,
    so callers can treat "not a 2-D matrix" and "strides unavailable"
    identically.
    """
    strides = tensor_strides(value)
    return strides if len(strides) == 2 else ()


def normalize_dtype(dtype: Any) -> str:
    """Normalize a dtype-like object to the canonical policy spelling."""
    value = str(dtype).lower()
    for prefix in ("torch.", "tl."):
        if value.startswith(prefix):
            value = value[len(prefix):]
    aliases = {"half": "float16", "fp16": "float16", "bf16": "bfloat16", "fp32": "float32"}
    return aliases.get(value, value)


# ---------------------------------------------------------------------------//
# Finite classification: exact values -> bounded class strings
# ---------------------------------------------------------------------------//


#: Extent bucket upper bounds; the bucket of a value is the first bound it
#: does not exceed.  A value above the last bound classifies as "gt8192".
AXIS_BUCKET_BOUNDS: Tuple[int, ...] = (128, 256, 512, 1024, 2048, 4096, 8192)


def axis_bucket(value: int) -> str:
    """Return the finite extent bucket of one exact axis value."""
    if value == 1:
        return "1"
    for upper in AXIS_BUCKET_BOUNDS:
        if value <= upper:
            return f"le{upper}"
    return "gt8192"


def axis_upper_bound(value: int) -> Optional[int]:
    """Return the inclusive upper bound of the bucket holding *value*."""
    for upper in AXIS_BUCKET_BOUNDS:
        if value <= upper:
            return upper
    return None


def axis_class_bounds(axis_class: str) -> Tuple[int, int]:
    """Return the inclusive (lower, upper) extent range of an axis bucket."""
    if axis_class == "1":
        return 1, 1
    if axis_class == "gt8192":
        return 8193, 16384
    if not axis_class.startswith("le"):
        raise ValueError(f"unknown axis class: {axis_class}")
    upper = int(axis_class[2:])
    if upper not in AXIS_BUCKET_BOUNDS:
        raise ValueError(f"unknown axis class: {axis_class}")
    previous = {bound: (AXIS_BUCKET_BOUNDS[i - 1] if i else 1) for i, bound in enumerate(AXIS_BUCKET_BOUNDS)}[upper]
    return previous + 1, upper


def class_representatives(
    axis_class: str,
    aligned: bool,
    exact_value: int,
    *,
    prefer_low: bool = False,
) -> Tuple[int, ...]:
    """Return deterministic extent representatives inside an axis bucket.

    The representatives are used to rank candidates on a problem that is
    representative of its whole finite bucket instead of the first exact
    shape a process happens to observe.  The exact value is always included
    as the last candidate so the search can never miss the real shape.
    """
    lower, upper = axis_class_bounds(axis_class)

    def conform(value: int) -> Optional[int]:
        value = max(lower, min(upper, value))
        if aligned:
            value -= value % 16
            if value < lower:
                value += 16
        elif value % 16 == 0:
            value = value - 1 if value - 1 >= lower else value + 1
        return value if lower <= value <= upper else None

    middle = lower + (upper - lower) // 2
    ordered = (lower, middle, upper) if prefer_low else (upper, middle, lower)
    values = []
    for raw in (*ordered, exact_value):
        value = conform(raw)
        if value is not None and value not in values:
            values.append(value)
    return tuple(values)


#: Extent scale thresholds shared by every "how big is this problem"
#: family classification.  MM projects these onto scale_class (outer extent)
#: and reduction_class (contraction extent).
EXTENT_SCALE_BOUNDS: Tuple[int, ...] = (512, 2048, 8192)


def extent_scale_class(extent: int) -> str:
    """Return the finite scale class of one exact extent."""
    if extent <= 512:
        return "small"
    if extent <= 2048:
        return "medium"
    if extent <= 8192:
        return "large"
    return "xlarge"


def divisibility_bits(dims: Sequence[int], divisor: int = 16) -> Tuple[bool, ...]:
    """Return per-axis divisibility flags used by alignment/tail classes."""
    return tuple(int(value) % divisor == 0 for value in dims)


def matrix_pair_layout(a_strides: Sequence[int], b_strides: Sequence[int]) -> str:
    """Return the finite layout class of a pair of 2-D operand strides.

    ``row-major-nt``: both operands inner-contiguous on the last axis (the
    classic NT matmul).  ``one-inner-contiguous``: exactly one operand is.
    ``general-strided``: neither.  Empty stride tuples mean "unavailable"
    and default to ``row-major-nt``.
    """
    if not a_strides and not b_strides:
        return "row-major-nt"
    a_inner = bool(a_strides) and a_strides[1] == 1
    b_inner = bool(b_strides) and b_strides[1] == 1
    if a_inner and b_inner:
        return "row-major-nt"
    if a_inner or b_inner:
        return "one-inner-contiguous"
    return "general-strided"


# ---------------------------------------------------------------------------//
# Section 4.2 containers
# ---------------------------------------------------------------------------//


@dataclass(frozen=True)
class TensorFacts:
    """Exact facts of one tensor argument at the launch boundary."""

    #: Raw dtype attribute of the argument (``None`` when it carries none).
    dtype: Any
    #: Exact shape entries; empty when the argument exposes no shape.
    shape: Tuple[int, ...]
    #: Exact stride entries; empty when unavailable (see tensor_strides).
    strides: Tuple[int, ...]

    @classmethod
    def from_arg(cls, value: Any) -> "TensorFacts":
        shape = getattr(value, "shape", None)
        if shape is None:
            shape = ()
        try:
            shape = tuple(int(item) for item in shape)
        except (TypeError, ValueError):
            shape = ()
        return cls(
            dtype=getattr(value, "dtype", None),
            shape=shape,
            strides=tensor_strides(value),
        )

    @property
    def normalized_dtype(self) -> Optional[str]:
        if self.dtype is None:
            return None
        return normalize_dtype(self.dtype)

    @property
    def degenerate_axes(self) -> Tuple[int, ...]:
        """Indices of the axes whose exact extent is 1 (design 4.2)."""
        return tuple(index for index, extent in enumerate(self.shape) if extent == 1)

    def matrix_strides(self) -> Tuple[int, ...]:
        """Rank-2 view of the strides: full tuple for matrices, else empty."""
        return self.strides if len(self.strides) == 2 else ()


@dataclass(frozen=True)
class RuntimeFacts:
    """Family-agnostic exact facts of one kernel launch (design 4.2).

    ``tensors`` holds one :class:`TensorFacts` per tensor argument the
    binding extracted; ``scalars`` maps runtime scalar argument names to
    their exact integers.  Exact values must only feed plan computation and
    the host plan key; anything that enters a compile key has to go
    through a finite classification first.
    """

    tensors: Tuple[TensorFacts, ...]
    scalars: Mapping[str, int]

    def scalar(self, name: str) -> int:
        """Return the exact integer of runtime scalar argument *name*."""
        return runtime_int(self.scalars[name])

    def matrix_strides(self, index: int) -> Tuple[int, ...]:
        """Return the rank-2 stride tuple of tensor argument *index*."""
        return self.tensors[index].matrix_strides()


__all__ = [
    "AXIS_BUCKET_BOUNDS",
    "EXTENT_SCALE_BOUNDS",
    "RuntimeFacts",
    "TensorFacts",
    "axis_bucket",
    "axis_class_bounds",
    "axis_upper_bound",
    "class_representatives",
    "divisibility_bits",
    "extent_scale_class",
    "matrix_pair_layout",
    "matrix_strides",
    "normalize_dtype",
    "runtime_int",
    "tensor_strides",
]
