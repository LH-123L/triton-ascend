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

"""End-to-end checks for the automatic cv-pipeline runtime policy.

A ReLU-epilogue GEMM is declared without any runtime-policy metadata; the
registry must bind it to the ``cv-pipeline`` family purely from its DSL
structure (``cc-mm`` rejects the reused-accumulator epilogue), plan a
finite BLOCK_M/BLOCK_N/BLOCK_K shortlist, and produce correct results on
the device.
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
        triton.Config({
            'BLOCK_M': 64, 'BLOCK_N': 128, 'BLOCK_K': 64, 'GROUP_M': 1,
            'DOT_PAD_ONLY_K': False, 'DIRECT_PID': False, 'VECTOR_N1': False,
            'STATIC_K_TILES': 0, 'M_FAST_PID': False,
        }, num_warps=4),
    ],
    key=["M", "N", "K"],
    hints={"auto_gen_config": False},
)
@triton.jit
def relu_gemm_kernel(a_ptr, b_ptr, out_ptr, M, N, K,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                     BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
                     DOT_PAD_ONLY_K: tl.constexpr, DIRECT_PID: tl.constexpr,
                     VECTOR_N1: tl.constexpr, STATIC_K_TILES: tl.constexpr,
                     M_FAST_PID: tl.constexpr):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + rm[:, None] * K + rk[None, :]
    b_ptrs = b_ptr + rk[:, None] * N + rn[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        b = tl.load(b_ptrs, mask=(rk[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * N
    acc = acc.to(tl.float16)
    acc = tl.maximum(acc, 0.0)
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], acc,
             mask=(rm[:, None] < M) & (rn[None, :] < N))


def test_cv_pipeline_policy_autobinds_relu_gemm():
    # No explicit runtime_arg_roles / runtime_policy_selector was declared:
    # the registry matched the kernel purely from its DSL structure.
    assert relu_gemm_kernel.runtime_policy_selector is not None
    assert tuple(relu_gemm_kernel.runtime_arg_roles.tensor) == ("a_ptr", "b_ptr", "out_ptr")
    assert relu_gemm_kernel.runtime_arg_roles.shape == ("M", "N", "K")


@pytest.mark.autotune
@pytest.mark.parametrize('m,n,k', [(256, 512, 256), (129, 257, 128)])
def test_relu_gemm_runs_correctly(m, n, k):
    torch.manual_seed(0)
    a = torch.randn(m, k, dtype=torch.float16, device="npu")
    b = torch.randn(k, n, dtype=torch.float16, device="npu")
    out = torch.empty((m, n), dtype=torch.float16, device="npu")

    grid = (lambda meta: (triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]), 1, 1))
    relu_gemm_kernel[grid](a, b, out, m, n, k)

    expected = torch.relu(a @ b)
    torch.testing.assert_close(out, expected, rtol=2e-2, atol=2e-2)

    stats = relu_gemm_kernel.runtime_policy_stats
    assert stats["plan_cache_entries"] >= 1
    # A bounded policy must never turn every exact shape into a new binary.
    assert stats["compile_variants"] <= 8
