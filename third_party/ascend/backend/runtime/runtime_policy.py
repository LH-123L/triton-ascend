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

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass, is_dataclass
from enum import Enum
from threading import RLock
from typing import Any, Callable, Mapping, Sequence, Tuple


_ARGUMENT_ROLE_NAMES = ("tensor", "shape", "stride", "scalar", "constexpr")


def _canonicalize(value: Any) -> Any:
    """Convert policy metadata to an immutable, deterministic cache-key value."""
    if is_dataclass(value):
        value = asdict(value)
    if isinstance(value, Enum):
        return _canonicalize(value.value)
    if isinstance(value, Mapping):
        items = ((_canonicalize(key), _canonicalize(item)) for key, item in value.items())
        return tuple(sorted(items, key=lambda item: repr(item[0])))
    if isinstance(value, (list, tuple)):
        return tuple(_canonicalize(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((_canonicalize(item) for item in value), key=repr))
    if value is None or isinstance(value, (str, bytes, bool, int, float)):
        return value
    raise TypeError(f"runtime policy metadata contains unsupported value type: {type(value).__name__}")


def _runtime_value_signature(value: Any) -> Any:
    """Return stable host facts for an exact runtime-plan cache entry."""
    constexpr_value = getattr(value, "value", None)
    if type(value).__name__ == "constexpr" and constexpr_value is not None:
        return _runtime_value_signature(constexpr_value)
    if value is None or isinstance(value, (str, bytes, bool, int, float)):
        return value

    dtype = getattr(value, "dtype", None)
    shape = getattr(value, "shape", None)
    stride = getattr(value, "stride", None)
    device = getattr(value, "device", None)
    if dtype is not None or shape is not None or stride is not None:
        if callable(stride):
            stride = stride()
        try:
            shape = None if shape is None else tuple(int(item) for item in shape)
        except TypeError:
            shape = repr(shape)
        try:
            stride = None if stride is None else tuple(int(item) for item in stride)
        except TypeError:
            stride = repr(stride)
        return (
            type(value).__module__,
            type(value).__qualname__,
            str(dtype),
            shape,
            stride,
            str(device),
        )
    return _canonicalize(value)


def _normalize_names(role: str, values: Any) -> Tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, str) or not isinstance(values, Sequence):
        raise TypeError(f"runtime argument role '{role}' must be a sequence of argument names")
    names = tuple(values)
    if not all(isinstance(name, str) for name in names):
        raise TypeError(f"runtime argument role '{role}' must contain only strings")
    if len(set(names)) != len(names):
        raise ValueError(f"runtime argument role '{role}' contains duplicate argument names")
    return names


@dataclass(frozen=True)
class ArgumentRoleSpec:
    """Declares how runtime kernel arguments participate in policy selection."""

    tensor: Tuple[str, ...] = ()
    shape: Tuple[str, ...] = ()
    stride: Tuple[str, ...] = ()
    scalar: Tuple[str, ...] = ()
    constexpr: Tuple[str, ...] = ()

    @classmethod
    def from_value(cls, arg_names: Sequence[str], value: Any) -> "ArgumentRoleSpec":
        if value is None:
            return cls()
        if isinstance(value, cls):
            spec = value
        elif isinstance(value, Mapping):
            unknown_roles = sorted(set(value) - set(_ARGUMENT_ROLE_NAMES))
            if unknown_roles:
                raise ValueError(
                    "unknown runtime argument roles: {}".format(", ".join(unknown_roles))
                )
            spec = cls(**{
                role: _normalize_names(role, value.get(role))
                for role in _ARGUMENT_ROLE_NAMES
            })
        else:
            raise TypeError("runtime_arg_roles must be a mapping or ArgumentRoleSpec")
        spec.validate(arg_names)
        return spec

    def validate(self, arg_names: Sequence[str]) -> None:
        known_names = set(arg_names)
        assigned = {}
        for role in _ARGUMENT_ROLE_NAMES:
            names = _normalize_names(role, getattr(self, role))
            unknown_names = sorted(set(names) - known_names)
            if unknown_names:
                raise ValueError(
                    "runtime argument role '{}' contains unknown kernel arguments: {}".format(
                        role, ", ".join(unknown_names)
                    )
                )
            for name in names:
                previous = assigned.get(name)
                if previous is not None:
                    raise ValueError(
                        f"kernel argument '{name}' is assigned to both '{previous}' and '{role}'"
                    )
                assigned[name] = role

    @property
    def fingerprint(self) -> tuple:
        return tuple((role, tuple(getattr(self, role))) for role in _ARGUMENT_ROLE_NAMES)

    def role_of(self, arg_name: str):
        for role in _ARGUMENT_ROLE_NAMES:
            if arg_name in getattr(self, role):
                return role
        return None

    @property
    def is_empty(self) -> bool:
        return not any(getattr(self, role) for role in _ARGUMENT_ROLE_NAMES)

    @property
    def dynamic_names(self) -> Tuple[str, ...]:
        """Arguments whose exact values must not identify a compiled binary."""
        return self.shape + self.stride

    def runtime_signature(self, named_args: Mapping[str, Any]) -> tuple:
        """Build the exact call signature used only by the host plan cache."""
        signature = []
        for role in _ARGUMENT_ROLE_NAMES:
            for name in getattr(self, role):
                if name not in named_args:
                    raise ValueError(
                        f"runtime policy argument '{name}' with role '{role}' was not supplied"
                    )
                signature.append((role, name, _runtime_value_signature(named_args[name])))
        return tuple(signature)

    def merged_with(
        self,
        other: "ArgumentRoleSpec",
        arg_names: Sequence[str],
    ) -> "ArgumentRoleSpec":
        """Merge compatible explicit and inferred roles without losing order.

        Explicit metadata may contain more information than an automatic family
        matcher (for example, the output tensor or extra runtime scalars).  It
        is safe to add missing inferred roles, but assigning the same argument
        to two different roles would make the host-plan signature unsound and
        is therefore rejected.
        """
        if not isinstance(other, ArgumentRoleSpec):
            raise TypeError("runtime argument roles can only be merged with ArgumentRoleSpec")

        assigned = {}
        merged = {role: [] for role in _ARGUMENT_ROLE_NAMES}
        for spec in (self, other):
            for role in _ARGUMENT_ROLE_NAMES:
                for name in getattr(spec, role):
                    previous = assigned.get(name)
                    if previous is not None and previous != role:
                        raise ValueError(
                            f"kernel argument '{name}' is assigned to both '{previous}' and '{role}'"
                        )
                    assigned[name] = role
                    if name not in merged[role]:
                        merged[role].append(name)

        result = ArgumentRoleSpec(**{
            role: tuple(merged[role]) for role in _ARGUMENT_ROLE_NAMES
        })
        result.validate(arg_names)
        return result


@dataclass(frozen=True)
class RuntimePolicyBinding:
    """One backend registry match expressed using the existing runtime API."""

    family: str
    roles: ArgumentRoleSpec
    selector: Callable[..., "RuntimePolicyResult"]
    version: Any

    def __post_init__(self) -> None:
        if not isinstance(self.family, str) or not self.family:
            raise ValueError("runtime policy family must be a non-empty string")
        if not isinstance(self.roles, ArgumentRoleSpec):
            raise TypeError("runtime policy binding roles must be ArgumentRoleSpec")
        if not callable(self.selector):
            raise TypeError("runtime policy binding selector must be callable")
        if not isinstance(self.version, (str, int)) or isinstance(self.version, bool):
            raise TypeError("runtime policy binding version must be a string or integer")

    def __iter__(self):
        """Keep the former ``roles, selector, version = binding`` API working."""
        yield self.roles
        yield self.selector
        yield self.version


class RuntimePolicyRegistry:
    """Ordered backend registry for automatic family-policy matchers.

    A matcher consumes compiler facts and either returns a
    :class:`RuntimePolicyBinding` or ``None``.  Matchers are optional inference
    helpers, so analysis failures are fail-closed and the next registered
    family is tried.  Explicit user selectors bypass this registry entirely.
    """

    def __init__(self):
        self._entries = []
        self._registration_index = 0
        self._lock = RLock()

    def register(
        self,
        family: str,
        matcher: Callable[..., RuntimePolicyBinding | None],
        *,
        priority: int = 0,
    ) -> None:
        if not isinstance(family, str) or not family:
            raise ValueError("runtime policy family must be a non-empty string")
        if not callable(matcher):
            raise TypeError("runtime policy matcher must be callable")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise TypeError("runtime policy matcher priority must be an integer")
        with self._lock:
            if any(entry[2] == family for entry in self._entries):
                raise ValueError(f"runtime policy family '{family}' is already registered")
            self._entries.append((priority, self._registration_index, family, matcher))
            self._registration_index += 1
            self._entries.sort(key=lambda entry: (-entry[0], entry[1]))

    @property
    def families(self) -> Tuple[str, ...]:
        with self._lock:
            return tuple(entry[2] for entry in self._entries)

    def resolve(
        self,
        parsed_ast: Any,
        arg_names: Sequence[str],
        constexpr_names: Sequence[str],
    ) -> RuntimePolicyBinding | None:
        with self._lock:
            entries = tuple(self._entries)
        for _, _, family, matcher in entries:
            try:
                binding = matcher(parsed_ast, arg_names, constexpr_names)
            except Exception:
                # Automatic inference must never make an otherwise valid
                # kernel fail to construct.  Explicit policy paths still
                # surface their own validation errors normally.
                continue
            if binding is None:
                continue
            if not isinstance(binding, RuntimePolicyBinding):
                try:
                    roles, selector, version = binding
                    binding = RuntimePolicyBinding(family, roles, selector, version)
                except Exception:
                    continue
            if binding.family != family:
                # A matcher is registered as the authority for exactly one
                # family.  Accepting a differently labelled binding would make
                # priority and duplicate-family checks meaningless.
                continue
            try:
                binding.roles.validate(arg_names)
            except (TypeError, ValueError):
                continue
            return binding
        return None


@dataclass(frozen=True)
class CompileVariant:
    """Finite, compile-affecting part of a runtime policy decision."""

    template_id: Any
    options: tuple = ()
    materialize_config: bool = False

    @classmethod
    def create(
        cls,
        template_id: Any,
        options: Mapping[str, Any] | None = None,
        *,
        materialize_config: bool = False,
    ) -> "CompileVariant":
        if not isinstance(materialize_config, bool):
            raise TypeError("materialize_config must be a boolean")
        return cls(
            _canonicalize(template_id),
            _canonicalize(options or {}),
            materialize_config,
        )

    @property
    def fingerprint(self) -> tuple:
        return self.template_id, self.options, self.materialize_config

    def matches_config_options(self, config_options: Mapping[str, Any]) -> bool:
        """Whether a concrete Triton config implements this finite variant."""
        return all(
            name in config_options and _canonicalize(config_options[name]) == expected
            for name, expected in self.options
        )


@dataclass(frozen=True)
class StructuredCompileHints:
    """Versioned compile facts/actions that must participate in the binary key."""

    schema_version: Any
    facts: tuple = ()
    actions: tuple = ()
    guard_schema: tuple = ()

    @classmethod
    def create(
        cls,
        schema_version: Any,
        facts: Mapping[str, Any] | None = None,
        actions: Mapping[str, Any] | None = None,
        guard_schema: Mapping[str, Any] | None = None,
    ) -> "StructuredCompileHints":
        if (
            not isinstance(schema_version, (str, int))
            or isinstance(schema_version, bool)
            or schema_version == ""
        ):
            raise TypeError(
                "compile hint schema_version must be a non-empty string or integer"
            )

        def validate_mapping(name: str, value: Mapping[str, Any] | None) -> None:
            if value is None:
                return
            if not isinstance(value, Mapping):
                raise TypeError(f"compile hint {name} must be a mapping")
            if any(not isinstance(key, str) or not key for key in value):
                raise ValueError(
                    f"compile hint {name} keys must be non-empty strings"
                )

        validate_mapping("facts", facts)
        validate_mapping("actions", actions)
        validate_mapping("guard_schema", guard_schema)
        return cls(
            _canonicalize(schema_version),
            _canonicalize(facts or {}),
            _canonicalize(actions or {}),
            _canonicalize(guard_schema or {}),
        )

    @property
    def fingerprint(self) -> tuple:
        return self.schema_version, self.facts, self.actions, self.guard_schema


@dataclass(frozen=True)
class RuntimeTilingPlan:
    """Exact per-call tiling data; deliberately excluded from the binary key."""

    data: tuple
    launch_args: tuple = ()
    launch_grid: tuple = ()
    abi_version: int = 1

    @classmethod
    def create(
        cls,
        data: Mapping[str, Any] | None = None,
        launch_args: Mapping[str, Any] | None = None,
        launch_grid: Sequence[int] | int | None = None,
        *,
        abi_version: int = 1,
    ) -> "RuntimeTilingPlan":
        if (
            not isinstance(abi_version, int)
            or isinstance(abi_version, bool)
            or abi_version <= 0
        ):
            raise ValueError("runtime tiling ABI version must be a positive integer")
        if data is not None and not isinstance(data, Mapping):
            raise TypeError("runtime tiling data must be a mapping")
        if launch_args is not None and not isinstance(launch_args, Mapping):
            raise TypeError("runtime tiling launch_args must be a mapping")
        if launch_args is not None and any(
            not isinstance(name, str) or not name for name in launch_args
        ):
            raise ValueError(
                "runtime tiling launch argument names must be non-empty strings"
            )
        if launch_grid is None:
            normalized_grid = ()
        elif isinstance(launch_grid, int) and not isinstance(launch_grid, bool):
            normalized_grid = (launch_grid,)
        elif isinstance(launch_grid, Sequence) and not isinstance(launch_grid, (str, bytes)):
            normalized_grid = tuple(launch_grid)
            if not normalized_grid:
                raise ValueError("runtime tiling launch_grid must not be empty")
        else:
            raise TypeError("runtime tiling launch_grid must be an int or integer sequence")
        if normalized_grid and (
            len(normalized_grid) > 3
            or any(
                not isinstance(value, int)
                or isinstance(value, bool)
                or value <= 0
                for value in normalized_grid
            )
        ):
            raise ValueError("runtime tiling launch_grid must contain one to three positive integers")
        return cls(
            _canonicalize(data or {}),
            _canonicalize(launch_args or {}),
            normalized_grid,
            abi_version,
        )


@dataclass(frozen=True)
class RuntimePolicyResult:
    variant: CompileVariant
    hints: StructuredCompileHints
    tiling_plan: RuntimeTilingPlan
    candidates: Tuple[CompileVariant, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.variant, CompileVariant):
            raise TypeError("runtime policy variant must be CompileVariant")
        if not isinstance(self.hints, StructuredCompileHints):
            raise TypeError("runtime policy hints must be StructuredCompileHints")
        if not isinstance(self.tiling_plan, RuntimeTilingPlan):
            raise TypeError("runtime policy tiling_plan must be RuntimeTilingPlan")
        if not isinstance(self.candidates, tuple) or any(
            not isinstance(candidate, CompileVariant)
            for candidate in self.candidates
        ):
            raise TypeError("runtime policy candidates must be a tuple of CompileVariant")
        fingerprints = tuple(candidate.fingerprint for candidate in self.candidates)
        if len(fingerprints) != len(set(fingerprints)):
            raise ValueError("runtime policy candidates must be unique")

    @property
    def compile_key_fragment(self) -> tuple:
        return (
            self.variant.fingerprint,
            self.hints.fingerprint,
            tuple(candidate.fingerprint for candidate in self.candidates),
        )

    @property
    def plan_fingerprint(self) -> tuple:
        return (
            self.compile_key_fragment,
            self.tiling_plan.data,
            self.tiling_plan.launch_args,
            self.tiling_plan.launch_grid,
            self.tiling_plan.abi_version,
        )


class BoundedRuntimePolicyCache:
    """Thread-safe LRU for exact runtime plans, independent of binary caching."""

    def __init__(self, max_entries: int | None = None):
        if max_entries is not None and (
            not isinstance(max_entries, int)
            or isinstance(max_entries, bool)
            or max_entries <= 0
        ):
            raise ValueError("runtime policy cache capacity must be a positive integer")
        self.max_entries = max_entries
        self._entries = OrderedDict()
        self._lock = RLock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def get(self, key: Any):
        with self._lock:
            if key not in self._entries:
                self._misses += 1
                return None
            self._hits += 1
            value = self._entries.pop(key)
            self._entries[key] = value
            return value

    def put(self, key: Any, value: RuntimePolicyResult) -> None:
        if not isinstance(value, RuntimePolicyResult):
            raise TypeError("runtime policy cache values must be RuntimePolicyResult")
        with self._lock:
            self._entries.pop(key, None)
            self._entries[key] = value
            if self.max_entries is not None:
                while len(self._entries) > self.max_entries:
                    self._entries.popitem(last=False)
                    self._evictions += 1

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def stats(self) -> Mapping[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
            }


__all__ = [
    "ArgumentRoleSpec",
    "BoundedRuntimePolicyCache",
    "CompileVariant",
    "RuntimePolicyBinding",
    "RuntimePolicyRegistry",
    "RuntimePolicyResult",
    "RuntimeTilingPlan",
    "StructuredCompileHints",
]
