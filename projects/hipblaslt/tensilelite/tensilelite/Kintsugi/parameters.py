# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Solution parameters that hipBLASLt can override at launch, read from one table.

``tunable_parameters.json`` is the single description of each runtime-tunable
parameter. The planner, the hipBLASLt Kintsugi utility and the C++ runtime all
read it, so supporting a new parameter starts with one new table entry.

This module uses only the Python standard library. Tools that never load the
kernel generator can import it without rocisa or a ROCm toolchain.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from types import MappingProxyType

TABLE = Path(__file__).with_name("tunable_parameters.json")
SCHEMA = "kintsugi.tunable-parameters/1"

_RUNTIME_FIELDS = ("tuning_field", "problem_setter", "support_field")


@dataclass(frozen=True)
class TunableParameter:
    """One runtime-tunable solution parameter.

    ``neutral`` turns the mechanism off (a split of one, a mapping of one).
    ``alternative`` is the value proposed when the incumbent is at ``neutral``.
    ``automatic`` is the stored value that the runtime resolves per launch, if any.
    ``automatic_resolver`` names an offline resolver for that value, if available.
    A true flag in ``blocked_by`` rules out the override even on a supported kernel.
    For a ``directional`` parameter an edit to ``neutral`` is a removal and an edit
    from ``neutral`` is an addition; every other edit is a change.
    """

    name: str
    label: str
    description: str
    support_flag: str
    minimum: int
    maximum: int
    neutral: int
    alternative: int
    automatic: int | None
    directional: bool
    cache_column: str
    bench_option: str
    runtime: Mapping[str, str] = field(hash=False)
    automatic_resolver: str | None = None
    blocked_by: Mapping[str, tuple[str, ...]] = field(default_factory=dict, hash=False)

    def accepts(self, value: object) -> bool:
        """Whether ``value`` is a valid launch override for this parameter."""
        return type(value) is int and self.minimum <= value <= self.maximum

    def direction(self, before: int, after: int) -> str:
        """Classify an edit from ``before`` to ``after`` as removal, addition or change."""
        if before == after:
            raise ValueError(f"{self.name} edit does not change the value {before}")
        if self.directional and after == self.neutral:
            return "removal"
        if self.directional and before == self.neutral:
            return "addition"
        return "change"


def _blocked_by(groups: object) -> Mapping[str, tuple[str, ...]]:
    if not isinstance(groups, dict) or groups.keys() - {"problem_type", "internal_support"}:
        raise ValueError("blocked_by accepts only problem_type and internal_support flags")
    for key, flags in groups.items():
        if not isinstance(flags, list) or not all(
            isinstance(flag, str) and flag.isidentifier() and not flag.startswith("_")
            for flag in flags
        ):
            raise ValueError(f"blocked_by.{key} must be a list of flag names")
    return MappingProxyType({key: tuple(flags) for key, flags in groups.items()})


def _parameter(entry: object) -> TunableParameter:
    if not isinstance(entry, dict):
        raise ValueError("Each tunable parameter must be a JSON object")
    blocked_by = _blocked_by(entry.get("blocked_by", {}))
    try:
        low, high = entry["range"]
        runtime = {field: entry["runtime"][field] for field in _RUNTIME_FIELDS}
        parameter = TunableParameter(
            name=entry["name"],
            label=entry["label"],
            description=entry["description"],
            support_flag=entry["support_flag"],
            minimum=low,
            maximum=high,
            neutral=entry["neutral"],
            alternative=entry["alternative"],
            automatic=entry["automatic"],
            directional=entry["directional"],
            cache_column=entry["cache_column"],
            bench_option=entry["bench_option"],
            runtime=MappingProxyType(runtime),
            automatic_resolver=entry.get("automatic_resolver"),
            blocked_by=blocked_by,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Incomplete tunable parameter entry: {error}") from None

    texts = [parameter.name, parameter.label, parameter.description, parameter.support_flag]
    texts += [parameter.cache_column, parameter.bench_option, *runtime.values()]
    if not all(isinstance(text, str) and text for text in texts):
        raise ValueError(f"{parameter.name}: names and descriptions must be non-empty strings")
    if not all(
        type(value) is int for value in (low, high, parameter.neutral, parameter.alternative)
    ):
        raise ValueError(f"{parameter.name}: range and values must be integers")
    if not 0 < low <= high or not parameter.accepts(parameter.neutral):
        raise ValueError(f"{parameter.name}: invalid override range")
    if not parameter.accepts(parameter.alternative) or parameter.alternative == parameter.neutral:
        raise ValueError(f"{parameter.name}: the alternative must be a different valid override")
    if parameter.automatic is not None and (
        type(parameter.automatic) is not int or parameter.accepts(parameter.automatic)
    ):
        raise ValueError(f"{parameter.name}: the automatic value must not be a valid override")
    if type(parameter.directional) is not bool:
        raise ValueError(f"{parameter.name}: directional must be true or false")
    resolver = parameter.automatic_resolver
    if resolver is not None:
        if not isinstance(resolver, str) or not resolver:
            raise ValueError(f"{parameter.name}: automatic_resolver must be a non-empty string")
        if parameter.automatic is None:
            raise ValueError(f"{parameter.name}: automatic_resolver requires an automatic value")
    return parameter


@cache
def tunable_parameters(table: Path = TABLE) -> Mapping[str, TunableParameter]:
    """Load and validate the table, keyed by TensileLite parameter name in table order."""
    document = json.loads(Path(table).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise ValueError(f"{table} is not a {SCHEMA} document")
    entries = [_parameter(entry) for entry in document.get("parameters") or []]
    if not entries:
        raise ValueError(f"{table} lists no parameters")
    for key in ("name", "label", "cache_column", "bench_option"):
        values = [getattr(entry, key) for entry in entries]
        if len(set(values)) != len(values):
            raise ValueError(f"{table}: duplicate {key}")
    return MappingProxyType({entry.name: entry for entry in entries})


def tunable_parameter(name: str) -> TunableParameter:
    """Return one parameter, or raise ValueError naming the supported ones."""
    parameters = tunable_parameters()
    if name not in parameters:
        raise ValueError(f"{name!r} is not runtime-tunable; supported: {', '.join(parameters)}")
    return parameters[name]
