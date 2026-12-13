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

"""End-to-end checks for the automatic vv-reduce runtime policy.

Two structurally different whole-tile reductions (``tl.sum`` and ``tl.max``)
are declared without any runtime-policy metadata; the registry must bind
both to the ``vv-reduce`` family purely from their DSL structure, plan a
finite BLOCK/num_warps shortlist from runtime facts, and produce correct
partial results on the device across different feature buckets.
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
def sum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    s = tl.sum(x)
    tl.store(out_ptr + pid, s)


@triton.autotune(
    configs=[
        triton.Config({'BLOCK': 2048}, num_warps=4),
        triton.Config({'BLOCK': 4096}, num_warps=8),
        triton.Config({'BLOCK': 8192}, num_warps=8),
    ],
    key=["n"],
    hints={"auto_gen_config": False},
)
@triton.jit
def max_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    s = tl.max(x)
    tl.store(out_ptr + pid, s)


# The smallest BLOCK in the declared configs: the output buffer sized for
# that grid is large enough for every config the autotuner may benchmark.
_MIN_BLOCK = 1024


def _run_sum(n):
    x = torch.randn(n, dtype=torch.float32, device="npu")
    out = torch.zeros((triton.cdiv(n, _MIN_BLOCK),), dtype=torch.float32, device="npu")
    sum_kernel[(lambda meta: (triton.cdiv(n, meta["BLOCK"]), 1, 1))](x, out, n)
    # Autotune benchmarking may have written partials for other candidate
    # grids; only the prefix of the selected config's grid is meaningful.
    grid = triton.cdiv(n, sum_kernel.best_config.kwargs["BLOCK"])
    torch.testing.assert_close(out[:grid].sum(), x.sum(), rtol=1e-4, atol=1e-3)
    return out


@pytest.mark.autotune
@pytest.mark.parametrize('n', [1_000_000, 1000, 1024])
def test_sum_kernel_runs_correctly_across_buckets(n):
    _run_sum(n)

    stats = sum_kernel.runtime_policy_stats
    assert stats["plan_cache_entries"] >= 1
    # A bounded policy must never turn every exact shape into a new binary.
    assert stats["compile_variants"] <= len(sum_kernel.configs)


@pytest.mark.autotune
def test_max_kernel_runs_correctly():
    n = 500_000
    x = torch.rand(n, dtype=torch.float32, device="npu") + 1.0
    # -inf-initialize: programs beyond the selected config's grid stay -inf
    # and cannot win the host-side fold of the partial maxima.
    out = torch.full((triton.cdiv(n, _MIN_BLOCK),), float("-inf"),
                     dtype=torch.float32, device="npu")
    max_kernel[(lambda meta: (triton.cdiv(n, meta["BLOCK"]), 1, 1))](x, out, n)
    # Autotune benchmarking may have written partials for other candidate
    # grids; only the prefix of the selected config's grid is meaningful.
    grid = triton.cdiv(n, max_kernel.best_config.kwargs["BLOCK"])
    # Every lane holds a value >= 1, so the 0.0 padding of masked lanes can
    # never win the partial maxima and folding them is exact.
    torch.testing.assert_close(out[:grid].max(), x.max(), rtol=0.0, atol=0.0)


def test_reduce_policy_autobinds_both_kernel_structures():
    # No explicit runtime_arg_roles / runtime_policy_selector was declared:
    # the registry matched both kernels purely from their DSL structure.
    assert sum_kernel.runtime_policy_selector is not None
    assert sum_kernel.runtime_arg_roles.shape == ("n",)
    assert tuple(sum_kernel.runtime_arg_roles.tensor) == ("x_ptr", "out_ptr")

    assert max_kernel.runtime_policy_selector is not None
    assert max_kernel.runtime_arg_roles.shape == ("n",)
    assert tuple(max_kernel.runtime_arg_roles.tensor) == ("x_ptr", "out_ptr")
