# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Required settings of a zero-shot build, which are what a request requires of every kernel.

``kernel_parameters`` are solution parameters set to one value on every candidate before
TensileLite derives it, so legality, MAP-Elites and Origami's ranking all see them
(``StreamK``). A value the generator refuses for a type fails that library; it is never
dropped.

``epilogue`` lists ProblemType epilogue features written onto a library after its kernels are
chosen, as real tunings add them. Origami does not model them. A feature is attached only
where shipped logic carries it for the (architecture, data types) (``shipped_table``, a digest
of the shipped headers made by ``survey``) and where TensileLite derives every selected kernel
again with it without changing its tile; anything else is reported as refused, never forced.

The module, ``AlwaysOn`` and its attributes ``in_process`` (the kernel parameters) and
``post_selection`` (the epilogue features) use another name for these settings than records
and messages, which use the names above. ``names`` also reads a value written with the keys
``in_process`` and ``post_selection``.
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from . import names as names_module

SCHEMA = "kintsugi.shipped-patterns/1"
# TensileLite's registry values of the pinnable gene parameters (genes.PINNABLE); a boolean
# parameter is pinned with 0 or 1.
IN_PROCESS = {"StreamK": (0, 3, 4, 5), "UseDualFMAC": (0, 1)}
# Epilogue feature -> the ProblemType fields it sets, in attachment order.
PATTERNS = {
    "Activation": ("Activation", "ActivationType"),
    "UseBias": ("UseBias",),
    "BiasDataTypeList": ("BiasDataTypeList",),
    "UseScaleAlphaVec": ("UseScaleAlphaVec",),
    "UseScaleAB": ("UseScaleAB",),
    "UseScaleCD": ("UseScaleCD",),
}
REQUIRES = {"BiasDataTypeList": "UseBias"}
HEADER_FIELDS = tuple(f for fields in PATTERNS.values() for f in fields)
# Fields that fix a kernel's tile and launch; an attachment may not change any of them.
TILE_FIELDS = (
    "MacroTile0",
    "MacroTile1",
    "DepthU",
    "MatrixInstruction",
    "MIWaveTile",
    "MIWaveGroup",
    "ThreadTile",
    "WorkGroup",
    "NumThreads",
    "GlobalSplitU",
    "StreamK",
    "TileProcessingStrategy",
    "GlobalReadVectorWidthA",
    "GlobalReadVectorWidthB",
    "VectorWidthA",
    "VectorWidthB",
    "PrefetchGlobalRead",
    "1LDSBuffer",
    "WorkAssignment",
    "LocalSplitU",
    "DirectToLds",
    "DirectToVgprA",
    "DirectToVgprB",
    "SourceSwap",
    "UseSubtileImpl",
    "UseDualFMAC",
)
SHIPPED_FILE = Path(__file__).with_name("shipped_patterns.json")


class AlwaysOnError(ValueError):
    """A required setting that cannot be honoured because it is unknown, malformed or refused."""


@dataclass(frozen=True)
class AlwaysOn:
    in_process: dict = field(default_factory=dict)
    post_selection: tuple = ()

    def __bool__(self):
        return bool(self.in_process or self.post_selection)

    def as_dict(self):
        """The settings as a record and a reply hold them."""
        return {"kernel_parameters": dict(self.in_process), "epilogue": list(self.post_selection)}


def parse(value):
    """``AlwaysOn`` from None, an ``AlwaysOn`` or ``{"kernel_parameters": {...}, "epilogue": ...}``.

    ``epilogue`` is a list of ``PATTERNS`` names or ``"shipped"`` (all of them). A value with
    the keys ``in_process`` and ``post_selection`` is read the same way (``names``).
    """
    if value is None:
        return AlwaysOn()
    if isinstance(value, AlwaysOn):
        return value
    if isinstance(value, dict):
        # Only the keys are read under the current names. The values are checked below as they
        # were given, whatever they are.
        today = names_module.current("required_settings", {key: key for key in value})
        value = {name: value[key] for name, key in today.items()}
    if not isinstance(value, dict) or set(value) - {"kernel_parameters", "epilogue"}:
        raise AlwaysOnError(
            "required_settings takes {'kernel_parameters': {...}, 'epilogue': [...]}"
        )
    pins = value.get("kernel_parameters")
    if pins is None:
        pins = {}
    if not isinstance(pins, dict):
        raise AlwaysOnError(
            f"kernel_parameters is a mapping of parameter name to value, not {pins!r}"
        )
    for name, pinned in pins.items():
        if name not in IN_PROCESS:
            raise AlwaysOnError(f"kernel_parameters takes only {sorted(IN_PROCESS)}, not {name!r}")
        if type(pinned) is not int or pinned not in IN_PROCESS[name]:
            raise AlwaysOnError(f"{name} must be one of {list(IN_PROCESS[name])}, not {pinned!r}")
    post = value.get("epilogue")
    if post is None:
        post = ()
    if post == "shipped":
        post = tuple(PATTERNS)
    # Only a list or tuple of names. A mapping would enable its keys, even ones set to false.
    if not isinstance(post, (list, tuple)) or not all(isinstance(name, str) for name in post):
        raise AlwaysOnError("epilogue is 'shipped' or a list of epilogue feature names")
    unknown = sorted(set(post) - set(PATTERNS))
    if unknown:
        raise AlwaysOnError(f"unknown epilogue features {unknown}; known: {list(PATTERNS)}")
    for name, needed in REQUIRES.items():
        if name in post and needed not in post:
            raise AlwaysOnError(f"epilogue feature {name} needs {needed}")
    return AlwaysOn(pins, tuple(name for name in PATTERNS if name in post))


def merge(*settings):
    """The union of several settings; a parameter pinned to two values is an error."""
    pins, post = {}, set()
    for item in map(parse, settings):
        for name, pinned in item.in_process.items():
            if pins.setdefault(name, pinned) != pinned:
                raise AlwaysOnError(f"{name} is pinned to both {pins[name]} and {pinned}")
        post |= set(item.post_selection)
    return parse({"kernel_parameters": pins, "epilogue": sorted(post)})


def from_cli(pins=(), attach=()):
    """``AlwaysOn`` from ``--pin NAME=VALUE`` and ``--attach PATTERN|shipped`` values."""
    parsed = {}
    for item in pins:
        name, sep, text = item.partition("=")
        if not sep:
            raise AlwaysOnError(f"--pin takes NAME=VALUE, not {item!r}")
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            raise AlwaysOnError(f"--pin {item!r}: the value is not JSON") from None
        if parsed.setdefault(name.strip(), value) != value:
            raise AlwaysOnError(
                f"{name.strip()} is pinned to both {parsed[name.strip()]} and {value}"
            )
    post = "shipped" if "shipped" in attach else list(attach)
    return parse({"kernel_parameters": parsed, "epilogue": post})


# --- required kernel parameters --------------------------------------------------------------


def pin(params, pins):
    """``params`` with ``pins`` set; a StreamK pin replaces the AutoGSU split."""
    if not pins:
        return params
    params = dict(params, **pins)
    if pins.get("StreamK"):
        params.pop("GlobalSplitU", None)
    return params


def check_pins(states, pins):
    """Raise ``AlwaysOnError`` unless every selected kernel carries every required kernel
    parameter as the runtime and Origami read it (``scoring.runtime_fields``)."""
    from .scoring import runtime_fields

    for state in states:
        seen = runtime_fields(state)
        for name, pinned in pins.items():
            if seen.get(name) != pinned:
                raise AlwaysOnError(
                    f"selected kernel {state.get('SolutionNameMin')} has {name}={seen.get(name)}, "
                    f"not the required {pinned}"
                )


# --- required epilogue features --------------------------------------------------------------


# Shipped headers of mixed 8-bit inputs name the pair in both DataTypeA and DataTypeB.
_MIXED = {
    "F8B8": ("F8", "B8"),
    "B8F8": ("B8", "F8"),
    "F8B8N": ("F8N", "B8N"),
    "B8F8N": ("B8N", "F8N"),
}


def type_key(state):
    """``A,B,D,compute`` type chars of a ProblemType state (DataType objects or ints)."""
    from tensilelite.Common.DataType import DataType

    names = ("DataTypeA", "DataTypeB", "DestDataType", "ComputeDataType")
    a, b, d, c = (DataType(state.get(n, state.get("DataType"))).toChar() for n in names)
    if a == b and a in _MIXED:
        a, b = _MIXED[a]
    return ",".join((a, b, d, c))


def shipped_table(path=SHIPPED_FILE):
    return json.loads(Path(path).read_text())


def evidence(arch, key, table=None):
    """``(header, source)``, the shipped header patterns for (arch, types), or ``(None, why)``.

    The arch's Origami libraries win, then the arch's other logic, then the most common header
    of the types across all shipped logic; the source says which (and what was missing)."""
    table = table or shipped_table()
    missing = []
    for scope, rows in (
        (f"{arch} Origami", table["origami"].get(arch, {})),
        (f"{arch} logic", table["arch"].get(arch, {})),
        ("all shipped logic", table["any"]),
    ):
        if key in rows:
            gap = f"; no {' or '.join(missing)} carries it" if missing else ""
            return rows[key]["header"], f"{scope} ({rows[key]['files']} files{gap})"
        missing.append(scope)
    return None, f"no shipped logic carries {key}"


def on(name, header):
    """Whether shipped ``header`` turns pattern ``name`` on, and the fields it then sets."""
    value = {f: header.get(f) for f in PATTERNS[name]}
    enabled = {
        "Activation": header.get("ActivationType") not in (None, "none"),
        "UseBias": bool(header.get("UseBias")),
        "BiasDataTypeList": bool(header.get("UseBias")) and bool(header.get("BiasDataTypeList")),
        "UseScaleAlphaVec": bool(header.get("UseScaleAlphaVec")),
        "UseScaleAB": header.get("UseScaleAB") not in (None, ""),
        "UseScaleCD": bool(header.get("UseScaleCD")),
    }[name]
    return enabled, value


def plan(arch, key, names, table=None):
    """``{"fields": {pattern: fields}, "refused": {pattern: why}, "source": ...}``."""
    header, source = evidence(arch, key, table)
    fields, refused = {}, {}
    for name in names:
        if header is None:
            refused[name] = source
            continue
        enabled, value = on(name, header)
        if not enabled:
            shown = ", ".join(f"{k}={header.get(k)!r}" for k in PATTERNS[name])
            refused[name] = f"shipped {key} libraries carry {shown} ({source})"
        elif REQUIRES.get(name) in refused:
            refused[name] = f"needs {REQUIRES[name]}, which is refused"
        else:
            fields[name] = value
    return {"fields": fields, "refused": refused, "source": source, "type_key": key}


def attach(arch, base, certificates, names, *, table=None):
    """Attach the patterns ``names`` to the selected ``certificates`` of oracle ``base``.

    Returns ``(oracle, certificates, report)``, the oracle and re-derived certificates of the
    attached type, or ``(None, None, report)`` when nothing could be attached.
    """
    from . import oracle as oracle_module

    key = type_key(base.problem.state)
    planned = plan(arch, key, names, table)
    refused = dict(planned["refused"])
    work = {"trials": 0, "derivations": 0}  # of every trial, the refused ones included

    def trial(chosen):
        ptype = dict(base.requested_type)
        for name in chosen:
            ptype.update(planned["fields"][name])
        work["trials"] += 1
        try:
            oracle = type(base)(arch, ptype)
        except oracle_module.ProblemRefused as error:
            return None, str(error)[:300]
        derived = oracle.derive_many([c.genome for c in certificates])
        work["derivations"] += len(derived)
        for old, new in zip(certificates, derived):
            if not new.legal:
                return None, f"{old.state.get('SolutionNameMin')}: {'; '.join(new.reasons)[:240]}"
            moved = [f for f in TILE_FIELDS if old.state.get(f) != new.state.get(f)]
            if moved:
                return None, f"{old.state.get('SolutionNameMin')} would change {moved}"
        return (oracle, derived), None

    wanted = list(planned["fields"])
    result, _ = trial(wanted) if wanted else (None, None)
    kept = wanted if result else []
    if wanted and result is None:
        # Some pattern is refused, so keep each one TensileLite accepts on top of the kept ones.
        for name in wanted:
            if REQUIRES.get(name) in refused:
                refused[name] = f"needs {REQUIRES[name]}, which is refused"
                continue
            attempt, why = trial(kept + [name])
            if attempt is None:
                refused[name] = f"TensileLite: {why}"
            else:
                kept, result = kept + [name], attempt
    report = {
        "requested": list(names),
        "attached": kept,
        "refused": refused,
        "fields": {f: v for name in kept for f, v in planned["fields"][name].items()},
        "evidence": planned["source"],
        "type_key": key,
        **work,
    }
    if result is None:
        return None, None, report
    oracle, derived = result
    for old, new in zip(certificates, derived):
        new.genome_compact = getattr(old, "genome_compact", old.genome)
    report["problem_type"] = oracle.problem_name
    report["changed_state_fields"] = sorted(
        {
            f
            for old, new in zip(certificates, derived)
            for f in set(old.state) | set(new.state)
            if old.state.get(f) != new.state.get(f) and not f.startswith("SolutionName")
        }
        - {"KernelNameMin", "Kernel", "ProblemType"}
    )
    return oracle, derived, report


# --- survey of shipped logic -----------------------------------------------------------------


def _header(path):
    """``(ArchitectureName, ProblemType)`` of a logic file (list or mapping layout), read
    without its solutions; ProblemType fields it omits take TensileLite's defaults."""
    import yaml
    from tensilelite.SolutionStructs.Problem import _defaultProblemType

    with open(path) as handle:
        first = handle.readline()
        if first.startswith("- "):  # list layout, with header items and then "- - " solutions
            rest = itertools.islice(handle, 2000)
            lines = [first, *itertools.takewhile(lambda line: not line.startswith("- - "), rest)]
        else:  # mapping layout, with top-level scalars and then the ProblemType block
            lines, block = [], False
            for line in itertools.chain([first], handle):
                if block and not line[:1].isspace():
                    break
                block = block or line.startswith("ProblemType:")
                lines.append(line)
    try:
        doc = yaml.safe_load("".join(lines))
    except yaml.YAMLError:
        return None, None
    if isinstance(doc, list) and len(doc) > 4 and isinstance(doc[4], dict):
        arch, header = doc[2], doc[4]
    elif isinstance(doc, dict) and isinstance(doc.get("ProblemType"), dict):
        arch, header = doc.get("ArchitectureName"), doc["ProblemType"]
    else:
        return None, None
    if isinstance(arch, dict):  # list layout with a CU-specific {Architecture: ..., CUCount: ...}
        arch = arch.get("Architecture")
    arch = str(arch).split(":")[0] if arch else None
    return arch, {**{f: _defaultProblemType.get(f) for f in HEADER_FIELDS}, **header}


def survey(logic_root):
    """The shipped patterns table from a shipped logic tree (``.../Tensile/Logic/asm_full``),
    keyed by each file's ArchitectureName (not its directory). It holds Origami headers, all of
    the arch's headers, and all headers."""
    root = Path(logic_root)
    tables = {
        scope: collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
        for scope in ("origami", "arch")
    }
    every = collections.defaultdict(collections.Counter)
    files = 0
    for directory, _, names in os.walk(root):
        for name in sorted(names):
            if not name.endswith(".yaml"):
                continue
            arch, header = _header(Path(directory) / name)
            if header is None or "DataType" not in header or not arch:
                continue
            files += 1
            key = type_key(header)
            value = json.dumps({f: header[f] for f in HEADER_FIELDS}, sort_keys=True)
            every[key][value] += 1
            tables["arch"][arch][key][value] += 1
            if "Origami" in Path(directory).relative_to(root).parts:
                tables["origami"][arch][key][value] += 1

    def best(counter):
        value, _ = max(counter.items(), key=lambda item: (item[1], item[0]))
        return {"header": json.loads(value), "files": sum(counter.values())}

    def per_arch(table):
        return {
            arch: {key: best(c) for key, c in sorted(keys.items())}
            for arch, keys in sorted(table.items())
        }

    return {
        "schema": SCHEMA,
        "logic_root": "/".join(root.resolve().parts[-8:]),
        "fields": list(HEADER_FIELDS),
        "files": files,
        "origami": per_arch(tables["origami"]),
        "arch": per_arch(tables["arch"]),
        "any": {key: best(c) for key, c in sorted(every.items())},
    }


def dumps(table):
    """``table`` as JSON with one (arch, type key) row per line."""

    def rows(mapping, indent):
        pad = " " * indent
        items = [
            f"{pad}{json.dumps(k)}: {json.dumps(v, sort_keys=True)}" for k, v in mapping.items()
        ]
        return "{\n" + ",\n".join(items) + "\n" + pad[:-1] + "}"

    out = []
    for name, value in sorted(table.items()):
        if name == "any":
            text = rows(value, 2)
        elif name in ("origami", "arch"):
            text = (
                "{\n"
                + ",\n".join(f"  {json.dumps(a)}: {rows(keys, 3)}" for a, keys in value.items())
                + "\n }"
            )
        else:
            text = json.dumps(value)
        out.append(f" {json.dumps(name)}: {text}")
    return "{\n" + ",\n".join(out) + "\n}\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m kintsugi.advisor.zeroshot.always_on",
        description="Write the shipped epilogue patterns table from a logic tree.",
    )
    parser.add_argument("logic_root", help="a Tensile/Logic/asm_full directory")
    parser.add_argument("--output", default=str(SHIPPED_FILE))
    args = parser.parse_args(argv)
    table = survey(args.logic_root)
    Path(args.output).write_text(dumps(table))
    print(f"{table['files']} headers, {len(table['any'])} type keys -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
