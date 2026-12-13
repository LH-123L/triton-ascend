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

"""End-to-end checks for the automatic vv-layout runtime policy.

A square-tile 2-D transpose is declared without any runtime-policy
metadata; the registry must bind it to the ``vv-layout`` family purely
from its DSL structure, plan a finite BLOCK/num_warps shortlist from
runtime facts, and produce a correct transposed copy on the device across
tail and aligned feature buckets.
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
        triton.Config({'BLOCK': 32}, num_warps=4),
        triton.Config({'BLOCK': 64}, num_warps=4),
        triton.Config({'BLOCK': 128}, num_warps=8),
    ],
    key=["n_rows", "n_cols"],
    hints={"auto_gen_config": False},
)
@triton.jit
def transpose_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK + tl.arange(0, BLOCK)
    rn = pid_n * BLOCK + tl.arange(0, BLOCK)
    mask = (rm[:, None] < n_rows) & (rn[None, :] < n_cols)
    x = tl.load(x_ptr + rm[:, None] * n_cols + rn[None, :], mask=mask)
    t = tl.trans(x)
    # The store addressing is transposed, so the store mask must be built in
    # the transposed orientation too: elementwise pairing would otherwise
    # swap the row/column bounds on tail tiles.
    tl.store(out_ptr + rn[:, None] * n_rows + rm[None, :], t,
             mask=(rn[:, None] < n_cols) & (rm[None, :] < n_rows))


def test_layout_policy_autobinds_transpose_kernel():
    # No explicit runtime_arg_roles / runtime_policy_selector was declared:
    # the registry matched the kernel purely from its DSL structure.
    assert transpose_kernel.runtime_policy_selector is not None
    assert tuple(transpose_kernel.runtime_arg_roles.tensor) == ("x_ptr", "out_ptr")
    assert transpose_kernel.runtime_arg_roles.shape == ("n_cols", "n_rows")


@pytest.mark.autotune
@pytest.mark.parametrize('n_rows,n_cols', [(1000, 512), (129, 257)])
def test_transpose_kernel_runs_correctly(n_rows, n_cols):
    x = torch.randn(n_rows, n_cols, dtype=torch.float32, device="npu")
    out = torch.empty((n_cols, n_rows), dtype=torch.float32, device="npu")

    grid = (lambda meta: (
        triton.cdiv(n_rows, meta["BLOCK"]),
        triton.cdiv(n_cols, meta["BLOCK"]),
        1,
    ))
    transpose_kernel[grid](x, out, n_rows, n_cols)

    # A transpose is a pure data movement: the comparison is exact.
    torch.testing.assert_close(out, x.t().contiguous(), rtol=0.0, atol=0.0)

    stats = transpose_kernel.runtime_policy_stats
    assert stats["plan_cache_entries"] >= 1
    # A bounded policy must never turn every exact shape into a new binary.
    assert stats["compile_variants"] <= len(transpose_kernel.configs)
