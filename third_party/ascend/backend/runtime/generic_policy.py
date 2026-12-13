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

"""Generic family: the bounded fallback of last resort.

Fifth family of the runtime-policy design (doc sections 4.3 and 8,
design section 12 phase C.3 "Reduce/Generic fallback").  The design's
fallback order is::

    1. the current family's other legal finite candidates;
    2. the Generic Triton Autotune / original configuration path;
    3. the product dispatcher's ACLNN fallback (G4, deferred).

This module implements step 2 as the lowest-priority registry entry.
A kernel that no structural family claimed (MM, CV pipeline, VV
pointwise, VV reduce, VV layout) is still bound here so the registry
SPI stays total — every single-function kernel has an observable
family — while the planned behaviour is deliberately a passthrough:

* no argument roles are declared, so JIT specialization, the launch
  signature and the autotune cache identity are byte-identical to the
  ordinary path;
* the plan candidates carry no options, so the runtime config filter
  returns the user's declared autotune configs untouched and the
  ordinary benchmark picks the winner;
* the compile-key fragment is a single constant variant, so the finite
  compile-variant budget can never grow through this family;
* the tiling plan records only static telemetry (the fallback reason),
  never per-call shape facts: with an empty role set the host plan
  cache stores exactly one entry, and per-call facts would silently
  pin the first call's shapes onto every later launch.

Anything that cannot be observed (a module with zero or several
functions) fails closed and returns ``None``; the kernel then runs the
ordinary path with no policy at all, which is observably the same
passthrough without the generic telemetry tag.
"""

from __future__ import annotations

import ast
from typing import Any, Optional, Sequence

from .kernel_ast import single_function_ast
from .runtime_policy import (
    ArgumentRoleSpec,
    CompileVariant,
    RuntimePolicyBinding,
    RuntimePolicyResult,
    RuntimeTilingPlan,
    StructuredCompileHints,
)


_GENERIC_POLICY_VERSION = "a5-auto-generic-v1"

_GENERIC_POLICY_SCHEMA_VERSION = "a5-generic-policy-v1"

#: The one plan every generic launch reuses.  Frozen dataclasses make the
#: shared instance immutable; the empty candidate options are what turns
#: ``_filter_runtime_policy_configs`` into the original config path.
_GENERIC_PASSTHROUGH_PLAN = RuntimePolicyResult(
    CompileVariant.create(("generic-policy-family", "passthrough"), {}),
    StructuredCompileHints.create(
        _GENERIC_POLICY_SCHEMA_VERSION,
        facts={"compute_pattern": "generic"},
        actions={},
        guard_schema={},
    ),
    RuntimeTilingPlan.create({
        "compute_pattern": "generic",
        "planner": "passthrough",
        "fallback_reason": "no structural family matched",
    }),
)


def try_create_automatic_generic_policy(
    parsed_ast: ast.AST,
    arg_names: Sequence[str],
    constexpr_names: Sequence[str],
) -> Optional[RuntimePolicyBinding]:
    """Bind the generic passthrough family to any single-function kernel.

    The matcher is deliberately total over observable kernels and purely
    structural: it never inspects argument roles, call shapes or kernel
    names.  Only an unusable AST fails closed, and that leaves the kernel
    on the ordinary no-policy path.
    """
    func_ast = single_function_ast(parsed_ast)
    if func_ast is None:
        return None

    def select_runtime_policy(nargs, **kwargs) -> RuntimePolicyResult:
        # Roles are empty, so the host plan cache signature is constant and
        # this selector is evaluated once per process: per-call arguments
        # must not (and cannot) leak into the shared plan.
        del nargs, kwargs
        return _GENERIC_PASSTHROUGH_PLAN

    return RuntimePolicyBinding(
        "generic",
        ArgumentRoleSpec(),
        select_runtime_policy,
        _GENERIC_POLICY_VERSION,
    )
