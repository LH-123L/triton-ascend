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

"""End-to-end checks for the automatic vv-pointwise runtime policy.

Two structurally different kernels (binary add and unary scale) are declared
without any runtime-policy metadata; the registry must bind both to the
``vv-pointwise`` family purely from their DSL structure, plan a finite
BLOCK/num_warps shortlist from runtime facts, and produce correct results on
the device across different feature buckets.
"""

import os

import pytest
import torch
import torch_npu
import triton
import triton.backends.ascend.runtime
import triton.language as tl

os.environ['TRITON_PRINT_AUTOTUNING'] = '0'


@triton.autotune(
    configs=[
        triton.Config({'BLOCK': 1024}, num_warps=4),
        triton.Config({'BLOCK': 2048}, num_warps=4),
        triton.Config({'BLOCK': 4096}, num_warps=8),
        triton.Config({'BLOCK': 8192}, num_warps=8),
        triton.Config({'BLOCK': 16384}, num_warps=8),
    ],
    key=["n"],
    hints={"auto_gen_config": False},
)
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({'BLOCK': 1024}, num_warps=4),
        triton.Config({'BLOCK': 4096}, num_warps=8),
        triton.Config({'BLOCK': 16384}, num_warps=8),
    ],
    key=["n"],
    hints={"auto_gen_config": False},
)
@triton.jit
def scale_kernel(x_ptr, out_ptr, n, alpha, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x * alpha, mask=mask)


def test_pointwise_policy_autobinds_both_kernel_structures():
    # No explicit runtime_arg_roles / runtime_policy_selector was declared:
    # the registry matched both kernels purely from their DSL structure.
    assert add_kernel.runtime_policy_selector is not None
    assert add_kernel.runtime_arg_roles.shape == ("n",)
    assert tuple(add_kernel.runtime_arg_roles.tensor) == ("x_ptr", "y_ptr", "out_ptr")

    assert scale_kernel.runtime_policy_selector is not None
    assert scale_kernel.runtime_arg_roles.shape == ("n",)
    assert tuple(scale_kernel.runtime_arg_roles.tensor) == ("x_ptr", "out_ptr")


def _run_add(n):
    x = torch.randn(n, dtype=torch.float16, device="npu")
    y = torch.randn(n, dtype=torch.float16, device="npu")
    out = torch.empty_like(x)
    add_kernel[(lambda meta: (triton.cdiv(n, meta["BLOCK"]), 1, 1))](x, y, out, n)
    torch.testing.assert_close(x + y, out, rtol=1e-3, atol=1e-3)
    return out


@pytest.mark.autotune
@pytest.mark.parametrize('n', [1_000_000, 1_000_004, 1024])
def test_add_kernel_runs_correctly_across_buckets(n):
    _run_add(n)

    stats = add_kernel.runtime_policy_stats
    assert stats["plan_cache_entries"] >= 1
    # A bounded policy must never turn every exact shape into a new binary.
    assert stats["compile_variants"] <= len(add_kernel.configs)


@pytest.mark.autotune
def test_scale_kernel_runs_correctly():
    n = 500_000
    x = torch.randn(n, dtype=torch.float16, device="npu")
    out = torch.empty_like(x)
    scale_kernel[(lambda meta: (triton.cdiv(n, meta["BLOCK"]), 1, 1))](x, out, n, 0.5)
    torch.testing.assert_close(x * 0.5, out, rtol=1e-3, atol=1e-3)
