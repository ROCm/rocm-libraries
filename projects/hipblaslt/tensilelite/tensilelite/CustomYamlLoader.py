# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from math import isnan
from pathlib import Path
from typing import List

import yaml

try:
    DEFAULT_YAML_LOADER = yaml.CSafeLoader
except:
    print('CSafeLoader is not installed.')
    DEFAULT_YAML_LOADER = yaml.SafeLoader

_SCALAR_CACHE_LIMIT = 8192


def _parse_event(event, get_event, convert_scalar):
    if isinstance(event, yaml.ScalarEvent):
        return convert_scalar(event.value, event.style)
    if isinstance(event, yaml.SequenceStartEvent):
        items = []
        while not isinstance(item := get_event(), yaml.SequenceEndEvent):
            items.append(_parse_event(item, get_event, convert_scalar))
        return items
    if isinstance(event, yaml.MappingStartEvent):
        entries = {}
        key = None
        while not isinstance(item := get_event(), yaml.MappingEndEvent):
            if key is None:
                assert isinstance(item, yaml.ScalarEvent)
                key = convert_scalar(item.value, item.style)
            else:
                entries[key] = _parse_event(item, get_event, convert_scalar)
                key = None
        return entries
    raise ValueError(f"Unexpected YAML event: {event!r}")


def parse_general(loader: yaml.Loader):
    get_event = loader.get_event
    return _parse_event(get_event(), get_event, _convert_scalar)


def _skip_general(loader: yaml.Loader) -> None:
    """Discard one complete YAML value (scalar, sequence, or mapping) without building objects."""
    evt = loader.get_event()
    if isinstance(evt, (yaml.MappingStartEvent, yaml.SequenceStartEvent)):
        depth = 1
        while depth:
            evt = loader.get_event()
            if isinstance(evt, (yaml.MappingStartEvent, yaml.SequenceStartEvent)):
                depth += 1
            elif isinstance(evt, (yaml.MappingEndEvent, yaml.SequenceEndEvent)):
                depth -= 1


def is_float(value):
    try:
        float(value)
        return True
    except ValueError:
        return False

def parse_scalar(loader: yaml.Loader):
    assert loader.check_event(yaml.ScalarEvent)
    event = loader.get_event()
    return _convert_scalar(event.value, event.style)


def _convert_scalar(value: str, style: str | None):
    value_lower = value.lower()

    # Only accept true/false (case-insensitive), NOT yes/no or 0/1
    # This matches StrictTypeLoader behavior to ensure type consistency
    if value_lower == 'true':
        return True
    elif value_lower == 'false':
        return False
    elif value_lower in ('null', '', '~'):
        if not style:
            return None
    elif value_lower.lstrip('+-').isnumeric():
        return int(value_lower)
    elif is_float(value_lower):
        return float(value_lower)

    return value

def load_yaml_stream(yaml_path: Path, loader_type: yaml.Loader):
    scalar_cache = {}

    def convert_scalar(value, style):
        key = (value, style)
        try:
            return scalar_cache[key]
        except KeyError:
            converted = _convert_scalar(value, style)

        # Keep distinct NaNs. Reusing the same object can collapse NaN dict keys.
        if type(converted) is float and isnan(converted):
            return converted
        if len(scalar_cache) == _SCALAR_CACHE_LIMIT:
            scalar_cache.clear()
        scalar_cache[key] = converted
        return converted

    with open(yaml_path, 'r') as f:
        loader = loader_type(f)
        get_event = loader.get_event
        assert loader.check_event(yaml.StreamStartEvent)
        get_event()
        assert loader.check_event(yaml.DocumentStartEvent)
        get_event()
        logic = _parse_event(get_event(), get_event, convert_scalar)
        assert loader.check_event(yaml.DocumentEndEvent)
        get_event()
        assert loader.check_event(yaml.StreamEndEvent)
        return logic

def load_yaml_sequence_item(yaml_path: Path, loader_type: yaml.Loader, idx: int):
    with open(yaml_path, 'r') as f:
        loader = loader_type(f)
        assert loader.check_event(yaml.StreamStartEvent)
        loader.get_event()
        assert loader.check_event(yaml.DocumentStartEvent)
        loader.get_event()

        # assume the root element is a sequence
        if not loader.check_event(yaml.SequenceStartEvent):
            raise RuntimeError('Root of YAML is not a sequence')

        loader.get_event()
        cur_idx = 0
        ret = None

        while not loader.check_event(yaml.SequenceEndEvent):
            obj = parse_general(loader)

            if cur_idx == idx:
                ret = obj
                break

            cur_idx += 1

        return ret

def load_yaml_dict_item(yaml_path: Path, loader_type: yaml.Loader, key: str):
    with open(yaml_path, 'r') as f:
        loader = loader_type(f)
        assert loader.check_event(yaml.StreamStartEvent)
        loader.get_event()
        assert loader.check_event(yaml.DocumentStartEvent)
        loader.get_event()

        # assume the root element is a map
        if not loader.check_event(yaml.MappingStartEvent):
            raise RuntimeError('Root of YAML is not a map')

        loader.get_event()
        k, v = None, None

        while not loader.check_event(yaml.MappingEndEvent):
            if k is None:
                k = parse_scalar(loader)
            else:
                value = parse_general(loader)

                if k == key:
                    v = value
                    break
                k = None

        return v


_LOGIC_SOLUTION_KEYS = frozenset(("ProblemType", "DefaultSolution", "Solutions"))


def load_logic_solutions_section(yaml_path: Path, loader_type: yaml.Loader = DEFAULT_YAML_LOADER):
    """Stream only ``ProblemType``, optional ``DefaultSolution``, and ``Solutions`` from a logic YAML.

    Stops reading as soon as those fields are parsed so trailing ``ExactLogic`` /
    ``RangeLogic`` tables are never tokenized or materialized. Returns
    ``(problemType, fileDefaults, solutions)`` where ``fileDefaults`` is a dict for
    mapping-format files (empty dict when ``DefaultSolution`` is absent/null) and
    ``None`` for positional sequence-format files.
    """
    with open(yaml_path, "r") as f:
        loader = loader_type(f)
        assert loader.check_event(yaml.StreamStartEvent)
        loader.get_event()
        assert loader.check_event(yaml.DocumentStartEvent)
        loader.get_event()

        if loader.check_event(yaml.SequenceStartEvent):
            loader.get_event()
            problem_type = None
            solutions = None
            cur_idx = 0
            while not loader.check_event(yaml.SequenceEndEvent):
                if cur_idx == 4:
                    problem_type = parse_general(loader)
                elif cur_idx == 5:
                    solutions = parse_general(loader)
                    break
                else:
                    _skip_general(loader)
                cur_idx += 1
            return problem_type, None, solutions or []

        if loader.check_event(yaml.MappingStartEvent):
            loader.get_event()
            found = {}
            while not loader.check_event(yaml.MappingEndEvent):
                key = parse_scalar(loader)
                if key in _LOGIC_SOLUTION_KEYS:
                    found[key] = parse_general(loader)
                    if len(found) == len(_LOGIC_SOLUTION_KEYS):
                        break
                else:
                    _skip_general(loader)
            return (
                found.get("ProblemType"),
                found.get("DefaultSolution") or {},
                found.get("Solutions") or [],
            )

        raise RuntimeError(f"Root of logic YAML {yaml_path} is neither a mapping nor a sequence")


def load_logic_gfx_arch(yaml_path: Path, loader_type: yaml.Loader = DEFAULT_YAML_LOADER):
    try:
        GFX_ARCH_IDX = 2
        arch = load_yaml_sequence_item(yaml_path, loader_type, GFX_ARCH_IDX)

        if isinstance(arch, dict):
            return arch['Architecture']
        else:
            return arch
    except RuntimeError as e:
        return load_yaml_dict_item(yaml_path, loader_type, 'ArchitectureName')

def archMatch(arch: str, archs: List[str]) -> bool:
    """Return True if a logic file's declared gfx `arch` belongs to `archs`.

    An exact match, or one where only the request's target features or predicate
    differ, so a bare "gfx942" header matches "gfx942:xnack+" and
    "gfx942[cu=64]". Whole-name, not prefix, or "gfx1250" would also claim a
    request for "gfx1250-strict".

    Stripped inline rather than via baseArchName to keep this module free of
    Tensile imports: TensileLogic filters with the raw CMake spec, predicates
    and all.
    """
    return (arch in archs) or any(a.split("[")[0].split(":")[0] == arch for a in archs)

def load_logic_schedule_name(yaml_path: Path, loader_type: yaml.Loader = DEFAULT_YAML_LOADER):
    try:
        SCHEDULE_NAME_IDX = 1
        return load_yaml_sequence_item(yaml_path, loader_type, SCHEDULE_NAME_IDX)
    except RuntimeError:
        return load_yaml_dict_item(yaml_path, loader_type, 'ScheduleName')

def load_logic_cu_count(yaml_path: Path, loader_type: yaml.Loader = DEFAULT_YAML_LOADER):
    """Return the header's CUCount (an int for a CU-limited SKU, else None),
    from either dialect: the positional form nests it inside the same
    sequence item as the gfx arch (``- {Architecture: gfx942, CUCount: 20}``),
    the mapping form carries it as its own top-level key."""
    try:
        ARCH_IDX = 2
        arch = load_yaml_sequence_item(yaml_path, loader_type, ARCH_IDX)
        return arch.get('CUCount') if isinstance(arch, dict) else None
    except RuntimeError:
        return load_yaml_dict_item(yaml_path, loader_type, 'CUCount')

def load_logic_problem_type(yaml_path: Path, loader_type: yaml.Loader = DEFAULT_YAML_LOADER):
    """Return the raw ``ProblemType`` mapping from either dialect (list index 4
    in the positional form, the ``ProblemType`` key in the mapping form), or
    ``None`` if the file has none. Defaults the file omits are not filled in."""
    try:
        PROBLEM_TYPE_IDX = 4
        return load_yaml_sequence_item(yaml_path, loader_type, PROBLEM_TYPE_IDX)
    except RuntimeError:
        return load_yaml_dict_item(yaml_path, loader_type, 'ProblemType')

def load_logic_perf_metric(yaml_path: Path, loader_type: yaml.Loader = DEFAULT_YAML_LOADER):
    """Return the raw ``PerfMetric`` from either dialect (list index 10 in the
    positional form, the ``PerfMetric`` key in the mapping form), or ``None``
    if the file has none. The field follows ``Solutions``, so this reads the
    whole file."""
    try:
        PERF_METRIC_IDX = 10
        return load_yaml_sequence_item(yaml_path, loader_type, PERF_METRIC_IDX)
    except RuntimeError:
        return load_yaml_dict_item(yaml_path, loader_type, 'PerfMetric')

def load_logic_device_names(yaml_path: Path, loader_type: yaml.Loader = DEFAULT_YAML_LOADER):
    """Return the header's raw ``DeviceNames`` sequence (a list of
    ``"Device ...."`` strings), or ``None`` if the header has no such field.
    Uses the same event-based partial parse as ``load_logic_gfx_arch`` /
    ``load_logic_schedule_name``, so it naturally handles a DeviceNames list
    that wraps onto multiple physical lines -- a regex line-scan does not."""
    try:
        DEVICE_NAMES_IDX = 3
        return load_yaml_sequence_item(yaml_path, loader_type, DEVICE_NAMES_IDX)
    except RuntimeError:
        return load_yaml_dict_item(yaml_path, loader_type, 'DeviceNames')
