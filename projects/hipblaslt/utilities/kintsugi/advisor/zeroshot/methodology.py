# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The GPU evaluation methodology of a frozen zero-shot job. This module holds the default
Kintsugi ships, how a caller changes it, and how its commands are rendered. Nothing here runs a
GPU, reads a dataset or tests a kernel's output.

A methodology (``kintsugi.eval-methodology/2``) holds command templates (``steps``), named
``settings`` and the bench arguments of run-time ``conditions`` (``conditions.py``). Every
entry names a ``source`` and a ``status``, which is documented, owner-instruction, inferred, or
override (set by an override that gave no source). The default is
``default_methodology.json`` beside this module, the product team's hipblaslt-bench recipe, one
copy for every architecture. It states the conditions whose arguments a document gives, with
the product dashboard's host alpha and paddings and the bench's default workspace; a plan
names the ones it leaves to an override. What depends on the architecture or the
problem (the bench's names of a problem's types, the iteration count of a case) is derived
when a plan is rendered, and recorded there.

``resolve`` layers a server's and a call's choices over the default. A choice is a complete
replacement, or overrides merged entry by entry (a JSON merge patch, where objects merge,
``null`` removes and any other value replaces). An override that names an unknown step, setting
or field is refused, and the merged document is checked like any other (``check``). The result
records the effective document, where it comes from and every value an override changed.

``SETTINGS`` and ``STEPS`` are registries. A new setting is one entry there and one in the
default; neither the merge nor the record names a setting.

A command is plain words, and its placeholders are plain ``{name}`` substitutions, so the
words of a rendered command are known before it is rendered. ``RUNNERS`` holds what each
option of a known bench executable means (``hipblaslt-bench``). There a setting can only be
rendered through the option that carries it. Any other executable is a replacement runner,
checked for its structure and against its ``--help`` capture.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import re
import stat
import string
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from ...schema import SchemaError, decode

SCHEMA = "kintsugi.eval-methodology/2"
OVERRIDE = "override"
STATUSES = ("documented", "owner-instruction", "inferred", OVERRIDE)
DEFAULT_FILE = Path(__file__).with_name("default_methodology.json")
HEADER = ("schema", "name", "version", "description")
PROVENANCE = ("source", "status", "note")
FIELDS = {
    "steps": ("command", "bench", *PROVENANCE),
    "settings": ("value", "flag", *PROVENANCE),
    "conditions": ("arguments", "parameters", *PROVENANCE),
}
# What an entry of a section must hold.
CONTENT = {"steps": "command", "settings": "value", "conditions": "arguments"}
TYPE_NAMES = ("a_type", "b_type", "c_type", "d_type", "compute_type")
SIDES = ("zero-shot", "baseline")
# Placeholders a timing case gives a template, besides those of the settings.
CASE = ("m", "n", "k", "batch", "type", "layout", "trans_a", "trans_b", "side", "condition")
# Case placeholders that render whole words of their own (a group of options) or nothing.
# Each stands alone in a command, and its words are checked when the command is rendered.
# {condition} holds the arguments of a run-time condition (the ``conditions`` section).
STANDALONE = {"condition"}
TYPE_FIELDS = ({"type"}, set(TYPE_NAMES))
LAYOUT_FIELDS = ({"layout"}, {"trans_a", "trans_b"})
MAX_DOCUMENT_BYTES = 1 << 20
INT32_MAX = 2**31 - 1
WORD = re.compile(r"[A-Za-z0-9_@%+=:,./{}-]+")
OPTION = re.compile(r"--?[A-Za-z][\w-]*")
# A negative number, as the value of an option. It is no option name (-1, -.5, -1E+2).
NUMBER = re.compile(r"-(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
ASSIGNMENT = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=(.*)")


class EvaluationError(RuntimeError):
    """A methodology, a plan or a result set that is refused."""


def _sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def canonical(document):
    """sha256 of a JSON document, whatever the order of its keys."""
    return _sha(json.dumps(document, sort_keys=True))


def _same(a, b):
    # JSON equality, where true is not 1.
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _fields(template):
    """The placeholders of a template; EvaluationError unless each is a plain ``{name}``. A
    format specification, a conversion, an index or a positional field would render a word
    the checks never saw."""
    names = set()
    try:
        parsed = list(string.Formatter().parse(template))
    except ValueError as error:
        raise EvaluationError(f"malformed template: {error}") from None
    for literal, name, spec, conversion in parsed:
        if "{" in literal or "}" in literal:
            raise EvaluationError("a doubled brace is not a placeholder: write {name}")
        if name is None:
            continue
        if not name.isidentifier() or spec or conversion:
            written = name + (f"!{conversion}" if conversion else "") + (f":{spec}" if spec else "")
            raise EvaluationError(f"placeholder {{{written}}} must be a plain {{name}}")
        names.add(name)
    return names


def _words(command):
    """The words of a command; EvaluationError unless each is plain, so that a word is one
    argument whatever runs the command (no quoting, escapes or shell syntax)."""
    words = command.split()
    odd = [word for word in words if not WORD.fullmatch(word)]
    if odd:
        raise EvaluationError(
            f"words that are not plain arguments {odd[:3]}: a command holds no quotes, "
            "escapes or shell syntax"
        )
    return words


def _split(words):
    """``(unset, assigned, executable, arguments)`` of a command's words, which are an optional
    ``env -u NAME`` prefix, ``NAME=value`` assignments, the executable and its arguments."""
    index, unset, assigned = 0, [], {}
    if words[:1] == ["env"]:
        index = 1
        while words[index : index + 1] == ["-u"]:
            if not words[index + 1 : index + 2] or not words[index + 1].isidentifier():
                raise EvaluationError("env -u is followed by the name of a variable")
            unset.append(words[index + 1])
            index += 2
    while index < len(words) and ASSIGNMENT.fullmatch(words[index]):
        name, value = ASSIGNMENT.fullmatch(words[index]).groups()
        assigned[name] = value
        index += 1
    if index >= len(words) or words[index].startswith("-"):
        raise EvaluationError("the command names no executable")
    return unset, assigned, words[index], words[index + 1 :]


def _options(arguments, arity, strict):
    """``(options, problems)`` of a command's arguments. ``arity`` says which options take a
    value, where that is known. ``strict`` says that the executable reads nothing but its
    options and the one value of each, as the next word."""
    options, problems, before = [], [], None

    def unfed():
        if before is not None and arity.get(before) is True:
            problems.append(f"{before} takes a value")

    for word in arguments:
        if word.startswith("-") and not NUMBER.fullmatch(word):
            name, joined, _ = word.partition("=")
            unfed()
            before = None
            if not OPTION.fullmatch(name):
                problems.append(f"{word}: not the name of an option")
                continue
            if joined and strict:
                problems.append(f"{word}: the value of an option is the next word")
            options.append(name)
            before = None if joined else name
        elif before is None:
            if strict:
                problems.append(f"{word}: a value no option takes")
        else:
            if arity.get(before) is False:
                problems.append(f"{before} takes no value ({word})")
            before = None
    unfed()
    return options, problems


class Capture:
    """A bench ``--help`` capture, with the options it lists and, where it uses hipblaslt-bench's
    layout (one option a line, spellings joined by ``|``, ``<value>`` after those that take
    one), whether each takes a value."""

    LINE = re.compile(r"\s*(--?[A-Za-z][\w-]*(?:\s*\|\s*--?[A-Za-z][\w-]*)*)(\s+<[^<>]*>)?(?=\s|$)")

    def __init__(self, text):
        self.text = text if isinstance(text, str) else ""
        self.arity = {}
        for line in self.text.splitlines():
            found = self.LINE.match(line)
            for name in re.split(r"\s*\|\s*", found.group(1)) if found else ():
                self.arity.setdefault(name, bool(found.group(2)))  # the option's own line is first

    def __bool__(self):
        return bool(self.text.strip())

    def holds(self, option, listed=False):
        """Whether the capture names ``option``, with ``listed`` on a line of its own, as
        hipblaslt-bench prints it."""
        return option in self.arity or (
            not listed and bool(re.search(rf"(?<![\w-]){re.escape(option)}(?![\w-])", self.text))
        )


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _name(value):
    # One token, because a value is rendered into a command and must not carry a flag of its own.
    return isinstance(value, str) and bool(re.fullmatch(r"[A-Za-z0-9_.]+", value))


def _path(value):
    return (
        isinstance(value, str)
        and bool(re.fullmatch(r"[A-Za-z0-9_@%+:,./-]+", value))
        and not value.startswith("-")
    )


def _count(value, minimum=0):
    return type(value) is int and value >= minimum


def _number(value, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        return False
    return value > 0 if positive else value >= 0


# --- settings --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    """A command template, with what it must bind and whether it runs once per timing case and
    side (else once for the job, without placeholders)."""

    binds: frozenset
    per_case: bool = True


@dataclass(frozen=True)
class Setting:
    """A named setting. ``problem(entry)`` says what is wrong with an entry, or None.
    ``placeholders`` are what it gives the timing command (None for its own name, empty when it
    only describes). ``render(entry, case, rendering)`` gives their values for one case; without
    it the value is rendered as it is, and a true or false one as its ``flag`` or nothing."""

    problem: Callable
    required: bool = True
    placeholders: tuple | None = None
    render: Callable | None = None
    per_case: bool = False  # recorded in every timing entry


def _value(valid, wanted):
    return lambda entry: None if valid(entry["value"]) else f"value must be {wanted}"


def _switch(entry):
    if type(entry["value"]) is not bool:
        return "value must be true or false"
    flag = entry.get("flag")
    if not isinstance(flag, str) or not re.fullmatch(r"--?[A-Za-z][\w-]*", flag):
        return "a switch names the one flag it renders when true (flag)"
    return None


RULE = {"target_ms", "overhead_us", "device"}
DEVICE = {"hbm_gbps", "peak_tflops"}  # the device limits the rule reads


def _limits(device):
    """What is wrong with the device limits of an iteration rule, or None. It may hold only
    limits the rule reads, each a positive number, the peak rates by a type class of the device
    model."""
    from .. import models

    if not isinstance(device, dict) or not device or not set(device) <= DEVICE:
        return "device holds hbm_gbps, peak_tflops or both"
    peaks = device.get("peak_tflops", {"f16": 1})
    if not _number(device.get("hbm_gbps", 1), positive=True):
        return "device.hbm_gbps must be a positive number"
    if not isinstance(peaks, dict) or not peaks:
        return "device.peak_tflops must hold a rate by type class"
    # A class the model never looks up would be recorded and change nothing.
    unknown = sorted(str(name) for name in peaks if name not in models.PEAK_CLASSES)
    if unknown:
        return (
            f"device.peak_tflops has no type class {', '.join(unknown)}; the classes are "
            + ", ".join(models.PEAK_CLASSES)
        )
    if not all(_number(peak, positive=True) for peak in peaks.values()):
        return "device.peak_tflops rates must be positive numbers"
    return None


def _iterations(entry):
    value = entry["value"]
    if _count(value, 1):
        return None
    wanted = (
        "value must be a positive integer, or {target_ms, overhead_us} with an optional device "
        "{hbm_gbps, peak_tflops by type class}"
    )
    if not isinstance(value, dict) or not {"target_ms", "overhead_us"} <= set(value) <= RULE:
        return wanted
    target = value["target_ms"]
    # The target is used in microseconds, so that product must be a number too.
    if not _number(target, positive=True) or not math.isfinite(target * 1000):
        return wanted + "; target_ms is not a positive number of milliseconds"
    if not _number(value["overhead_us"]):
        return wanted
    return _limits(value["device"]) if "device" in value else None


def _warmup(entry):
    value = entry["value"]
    ratio = (
        isinstance(value, dict)
        and set(value) == {"iterations_divided_by"}
        and _count(value["iterations_divided_by"], 1)
    )
    if _count(value) or ratio:
        return None
    return "value must be a non-negative integer, or {iterations_divided_by: a positive integer}"


def _type_names(entry):
    value = entry["value"]
    tables = isinstance(value, dict) and set(value) == {"storage", "compute"}
    if tables and all(
        isinstance(table, dict) and table and all(_name(k) and _name(v) for k, v in table.items())
        for table in value.values()
    ):
        return None
    return "value must be {storage, compute}: the bench's name of each TensileLite type"


def _library_dirs(entry):
    value = entry["value"]
    sides = isinstance(value, dict) and set(value) == set(SIDES)
    if sides and all(_path(found) for found in value.values()):
        if len({os.path.normpath(found) for found in value.values()}) == len(SIDES):
            return None
    return (
        f"value must be {{{', '.join(SIDES)}}}: the library directory of each side, two "
        "different plain paths"
    )


def _device(rule, rendering):
    """The device limits an iteration rule sizes with, which are the architecture's nominal
    ones with the rule's own on top. Recorded in ``rendering.derived``."""
    if rendering.device is None:
        from .. import models

        given = rule.get("device") or {}
        try:
            nominal = models.hardware(rendering.arch)
        except ValueError:
            nominal = None
        hbm = given.get("hbm_gbps", nominal and nominal.hbm_gbps)
        # A rate given for one type class keeps the nominal rates of the others.
        peaks = {**(nominal.peak_tflops if nominal else {}), **given.get("peak_tflops", {})}
        if hbm is None or not peaks:
            raise EvaluationError(
                f"the iteration rule has no device limits for {rendering.arch}: give the rule a "
                "device with hbm_gbps and peak_tflops, or set iterations to a count"
            )
        if nominal is None:
            source = "given with the rule"
            device = models.Hardware(rendering.arch, rendering.arch, 0, 0.0, hbm, 0, peaks)
        else:
            source = f"{nominal.source} (advisor/models.py)"
            source += ", with the rule's device on top" if given else ""
            device = replace(nominal, hbm_gbps=hbm, peak_tflops=peaks)
        rendering.device = device
        rendering.derived["device"] = {
            "name": device.name,
            "hbm_gbps": hbm,
            "peak_tflops": peaks,
            "source": source,
            "use": "sizes the iteration count of each case; it is not a measurement",
        }
    return rendering.device


def _problem_type(label, what):
    """The ProblemType fields of a label; EvaluationError if TensileLite has no such type."""
    from . import coverage

    try:
        return coverage.fields(label)
    except KeyError:
        raise EvaluationError(
            f"{what} {label}: it is not a problem type of TensileLite's table"
        ) from None


def _render_iterations(entry, case, rendering):
    rule = entry["value"]
    if type(rule) is int:
        return {"iterations": rule}
    from .. import models

    device = _device(rule, rendering)
    fields = _problem_type(case["type"], "the iteration rule cannot size")
    try:
        types = models.Types.of(fields)
        problem = {name: case[name] for name in ("m", "n", "k", "batch")}
        # The roofline time of one launch plus the rule's overhead, in microseconds.
        each = models.ideal_us(problem, types, replace(device, launch_us=rule["overhead_us"]))
        count = rule["target_ms"] * 1000 / each
    except KeyError:
        raise EvaluationError(
            f"the iteration rule cannot size {case['type']}: the device has no peak rate for "
            "its type class and no f16 rate to derive one from (add it to the rule's device, "
            "or set iterations to a count)"
        ) from None
    except (OverflowError, ZeroDivisionError):
        count = math.inf
    if not math.isfinite(count):
        raise EvaluationError(f"the iteration rule gives {case['type']} no finite count")
    return {"iterations": max(1, math.ceil(count))}


def _render_warmup(entry, case, rendering):
    value = entry["value"]
    if type(value) is int:
        return {"warmup_iterations": value}
    # Rounded up, in integers, because a count can be larger than a float holds.
    return {"warmup_iterations": -(-case["iterations"] // value["iterations_divided_by"])}


def _render_type_names(entry, case, rendering):
    label = case["type"]
    fields = _problem_type(label, "type_names cannot name")
    a, d = fields["DataType"], fields["DestDataType"]
    compute = "X" if fields.get("F32XdlMathOp") else fields["ComputeDataType"]
    wanted = {
        "a_type": ("storage", a),
        "b_type": ("storage", fields.get("DataTypeB", a)),
        "c_type": ("storage", d),
        "d_type": ("storage", d),
        "compute_type": ("compute", compute),
    }
    tables = entry["value"]
    missing = sorted(
        {f"{kind} type {char}" for kind, char in wanted.values() if char not in tables[kind]}
    )
    if missing:
        raise EvaluationError(
            f"type_names has no bench name for the {', '.join(missing)} of {label}: add it with "
            "an override of settings.type_names"
        )
    return {name: tables[kind][char] for name, (kind, char) in wanted.items()}


def _render_library_dir(entry, case, rendering):
    return {"library_dir": entry["value"][case["side"]]}


STEPS = {
    "timing": Step(frozenset({"m", "n", "k"})),
    "library_load_proof": Step(frozenset(), per_case=False),
}
# In rendering order, so a setting can read what an earlier one rendered for the case.
SETTINGS = {
    "initialization": Setting(_value(_name, "a name")),
    "rotating_buffer": Setting(_value(_count, "a non-negative integer (0: no rotation)")),
    "icache_flush": Setting(_switch),
    "gpu_timer": Setting(_switch, required=False),
    "iterations": Setting(_iterations, render=_render_iterations, per_case=True),
    "warmup_iterations": Setting(_warmup, render=_render_warmup, per_case=True),
    "type_names": Setting(
        _type_names, required=False, placeholders=TYPE_NAMES, render=_render_type_names
    ),
    "library_dirs": Setting(
        _library_dirs,
        placeholders=("library_dir",),
        render=_render_library_dir,
        per_case=True,
    ),
    "load_evidence": Setting(
        _value(_text, "a description of what each side's run records of the library it loads"),
        placeholders=(),
    ),
    "uid_capture": Setting(
        _value(lambda v: _text(v) or v is True, "true or a description of the capture"),
        placeholders=(),
    ),
    # At most how many evaluation sizes each run-time condition of a library is timed on, and
    # how a result reports the request the client issued.
    "condition_sizes": Setting(
        _value(lambda v: _count(v, 1), "a positive integer"), required=False, placeholders=()
    ),
    "request_capture": Setting(
        _value(lambda v: _text(v) or v is True, "true or a description of the capture"),
        required=False,
        placeholders=(),
    ),
    "aggregation": Setting(
        _value(lambda v: v == "geomean", '"geomean", the aggregate the results compute'),
        placeholders=(),
    ),
}
# The entries each section may hold. Conditions are those of the run-time catalog
# (``conditions.conditions``), read when a document is checked.
SECTIONS = {"steps": STEPS, "settings": SETTINGS, "conditions": None}


def _known(section):
    """The names a section may hold, or None when they cannot be read (no catalog)."""
    if SECTIONS[section] is not None:
        return SECTIONS[section]
    from . import conditions

    try:
        return {found.setting or found.name: found for found in conditions.conditions()}
    except conditions.CatalogError:
        return None


def _placeholders(name):
    found = SETTINGS[name].placeholders
    return (name,) if found is None else found


# --- known bench executables -----------------------------------------------------------------


@dataclass(frozen=True)
class Runner:
    """What the options of a bench executable mean, so that a setting is rendered through
    the option that carries it and with a value the executable accepts."""

    options: dict  # option -> the placeholder that is its value
    switches: dict  # flag -> the true-or-false setting it renders
    names: dict  # setting -> the values the executable accepts
    limits: dict  # placeholder -> (lowest, highest) count the executable holds
    types: dict  # storage or compute -> TensileLite type -> the executable's names of it
    unset: dict  # variable that must be cleared -> what it changes when set
    legacy: dict  # an earlier spelling the executable still reads -> the option it means
    library: str  # the variable of its environment that names the library directory it loads

    def spelled(self, words):
        """``words`` with each earlier spelling replaced by the option it means, as the
        executable rewrites its arguments before it reads them."""
        return [self.legacy.get(word, word) for word in words]

    @property
    def arity(self):
        return {**dict.fromkeys(self.options, True), **dict.fromkeys(self.switches, False)}


def _spellings(table):
    return {name: tuple(names.split()) for name, names in table.items()}


# hipblaslt-bench, from the option table and the parsers of clients/bench/src/client.cpp,
# clients/common/include/hipblaslt_datatype2string.hpp and
# library/src/amd_detail/include/hipblaslt_type_strings.hpp. It reads its arguments as exact
# option names, each value as the next word, and holds its counts as signed 32-bit integers.
BENCH = Runner(
    options={
        "-m": "m",
        "--sizem": "m",
        "-n": "n",
        "--sizen": "n",
        "-k": "k",
        "--sizek": "k",
        "--batch_count": "batch",
        "--transA": "trans_a",
        "--transB": "trans_b",
        **{f"--{name}": name for name in TYPE_NAMES},
        "--initialization": "initialization",
        "--rotating": "rotating_buffer",
        "--iters": "iterations",
        "-i": "iterations",
        "--cold_iters": "warmup_iterations",
        "-j": "warmup_iterations",
    },
    switches={"--flush": "icache_flush", "--use_gpu_timer": "gpu_timer"},
    names={
        "initialization": frozenset(
            "rand_int trig_float hpl special zero norm_dist uniform_01 integer_exact "
            "fp16_accumulator_probe inf neg_zero neg_inf nan norm_dist_one_special inf_neg_inf "
            "uniform_low_precision maf1_0 maf2_0 maf2_0_unit_scale".split()
        )
    },
    limits={
        "rotating_buffer": (0, INT32_MAX),
        "iterations": (1, INT32_MAX),
        "warmup_iterations": (0, INT32_MAX),
    },
    types={
        "storage": _spellings(
            {
                "S": "f32_r s",
                "D": "f64_r d",
                "C": "f32_c c",
                "Z": "f64_c z",
                "H": "f16_r h",
                "B": "bf16_r",
                "I": "i32_r i",
                "I8": "i8_r i8",
                "I4": "i4_r",
                "F8": "f8_r",
                "B8": "bf8_r",
                "F8N": "f8_fnuz_r",
                "B8N": "bf8_fnuz_r",
                "F6": "f6_r",
                "B6": "bf6_r",
                "F4": "f4_r",
            }
        ),
        "compute": _spellings(
            {
                "S": "f32_r s",
                "D": "f64_r d",
                "C": "f32_c c",
                "Z": "f64_c z",
                "I": "i32_r i",
                "X": "xf32_r x",
            }
        ),
    },
    unset={
        "HIPBLASLT_TUNING_FILE": "with it the bench flushes the instruction cache without "
        "its flag"
    },
    legacy={"--batch": "--batch_count"},  # fix_batch of clients/bench/src/client.cpp
    library="HIPBLASLT_TENSILE_LIBPATH",  # read by the library's tensile_host.cpp
)
RUNNERS = {"hipblaslt-bench": BENCH}


def _runner(executable):
    return RUNNERS.get(os.path.basename(executable))


def runner_of(command):
    """The known bench executable a command or its template runs (``RUNNERS``), or None."""
    try:
        return _runner(_split(_words(command))[2])
    except EvaluationError:
        return None


def _meaning(runner, words, unset, assigned, settings):
    """What a template for a known executable gets wrong about that executable's options.
    ``settings`` holds the entries that passed their own checks."""
    problems = []
    carried = set(runner.options.values())
    for index, word in enumerate(words):
        before = words[index - 1] if index else None
        if word in runner.options:
            wanted = "{" + runner.options[word] + "}"
            if words[index + 1 : index + 2] != [wanted]:
                problems.append(f"{word} takes {wanted}: that is what the option means")
        elif word in runner.switches:
            name = runner.switches[word]
            problems.append(f"{word} is rendered by the setting {name}, as {{{name}}}")
        for field in sorted(_fields(word) & carried):
            if word != "{" + field + "}" or runner.options.get(before) != field:
                spelled = " or ".join(o for o, f in runner.options.items() if f == field)
                problems.append(f"{{{field}}} is the value of {spelled} and of nothing else")
    for variable, why in runner.unset.items():
        if variable not in unset or variable in assigned:
            problems.append(f"the command starts with env -u {variable}: {why}")
    for flag, name in runner.switches.items():
        if name in settings and settings[name]["flag"] != flag:
            problems.append(f"setting {name}: its flag is {flag}")
    for name, accepted in runner.names.items():
        if name in settings and settings[name]["value"] not in accepted:
            problems.append(f"setting {name}: the value is one of {', '.join(sorted(accepted))}")
    for name, (low, high) in runner.limits.items():
        value = settings.get(name, {}).get("value")
        if type(value) is int and not low <= value <= high:
            problems.append(f"setting {name}: the count is {low} to {high}")
    for kind, table in settings.get("type_names", {}).get("value", {}).items():
        for char, given in table.items():
            known = runner.types[kind].get(char)
            if known is None:
                problems.append(f"setting type_names: no {kind} name of {char} is known")
            elif given not in known:
                problems.append(
                    f"setting type_names: the {kind} name of {char} is {' or '.join(known)}, "
                    f"not {given}"
                )
    return problems


def _emitted(words, settings):
    """A template's words with its true-or-false settings rendered, each as its flag or as
    nothing, and without its ``STANDALONE`` placeholders, as ``(words, problems)``."""
    switches = {name: entry for name, entry in settings.items() if type(entry.get("value")) is bool}
    emitted, problems = [], []
    for word in words:
        inside = [name for name in (*switches, *STANDALONE) if "{" + name + "}" in word]
        if not inside:
            emitted.append(word)
        elif word != "{" + inside[0] + "}":
            problems.append(f"{{{inside[0]}}} is whole words or nothing: it stands alone")
        elif inside[0] in switches and switches[inside[0]]["value"]:
            emitted.append(switches[inside[0]]["flag"])
    return emitted, problems


def _inspect(words, capture):
    """``(options, problems, absent)`` of the words of a bench command, a template's (with
    its placeholders) or a rendered one. The problems are of its structure and a known
    executable's counts, and ``absent`` lists the options the capture does not name."""
    try:
        _, _, executable, arguments = _split(words)
    except EvaluationError as error:
        return [], [str(error)], []
    runner = _runner(executable)
    arguments = runner.spelled(arguments) if runner else arguments
    # Another executable's help may use another layout, so only a known one's arity is read.
    arity = {**capture.arity, **runner.arity} if runner else {}
    options, problems = _options(arguments, arity, strict=runner is not None)
    absent = sorted(
        {option for option in options if not capture.holds(option, listed=runner is not None)}
    )
    for index, word in enumerate(arguments[:-1]):
        limit = runner and runner.limits.get(runner.options.get(word))
        value = arguments[index + 1]
        if limit and not value.startswith("{"):
            if not value.isdigit() or not limit[0] <= int(value) <= limit[1]:
                problems.append(f"{word} {value}: the count is {limit[0]} to {limit[1]}")
    return options, problems, absent if capture else []


def rendered_problems(command, capture):
    """What is wrong with one rendered bench command, as a list. An entry is a word the
    executable would not read as planned, an option the capture lacks, or a count the
    executable cannot hold."""
    _, problems, absent = _inspect(command.split(), capture)
    if absent:
        problems.append(f"flags absent from the bench --help capture: {absent}")
    return problems


# --- check -----------------------------------------------------------------------------------


def check(document, help_text=None):
    """``(steps, settings, validation)`` of a methodology; EvaluationError if it is incomplete,
    names something unknown, a step does not bind what it is about, or a bench command would
    not be read the way the settings say. ``validation`` is ``{"validated", "detail"}``, and
    ``validated`` is true only when a bench ``--help`` capture holds every option the bench
    steps emit."""
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise EvaluationError(f"the methodology must be a {SCHEMA} document")
    steps, settings, stated = (document.get(section) or {} for section in SECTIONS)
    if not all(isinstance(entries, dict) for entries in (steps, settings, stated)):
        raise EvaluationError("methodology refused: steps, settings and conditions must be objects")
    problems = []
    unknown = sorted(set(document) - set(HEADER) - set(SECTIONS))
    if unknown:
        problems.append(f"unknown fields {unknown}")
    for section, entries in (("steps", steps), ("settings", settings), ("conditions", stated)):
        known = _known(section)
        for name in sorted(set(entries) - set(known if known is not None else entries)):
            if SECTIONS[section] is None:
                problems.append(f"{section[:-1]} {name}: not a condition of the catalog")
            else:
                problems.append(f"{section[:-1]} {name}: unknown; known: {', '.join(known)}")

    def declared(section, name, item):
        kind, needs = section[:-1], CONTENT[section]
        if not isinstance(item, dict):
            problems.append(f"{kind} {name}: missing")
            return False
        extra = sorted(set(item) - set(FIELDS[section]))
        if extra:
            problems.append(f"{kind} {name}: unknown fields {extra}")
        if item.get("status") not in STATUSES:
            problems.append(f"{kind} {name}: status must be one of {', '.join(STATUSES)}")
        if not _text(item.get("source")):
            problems.append(f"{kind} {name}: no source for its {item.get('status')} status")
        if "note" in item and not _text(item["note"]):
            problems.append(f"{kind} {name}: a note is text")
        if needs not in item or item[needs] in (None, "", []):
            problems.append(f"{kind} {name}: no {needs}")
            return False
        return True

    valid = {}  # the settings a command can be read with, those that passed their own check
    for name, setting in SETTINGS.items():
        entry = settings.get(name)
        if name not in settings and not setting.required:
            continue
        if not declared("settings", name, entry):
            continue
        found = [setting.problem(entry)]
        if "flag" in entry and type(entry["value"]) is not bool:
            found.append("only a true or false setting has a flag")
        problems += [f"setting {name}: {problem}" for problem in found if problem]
        if not any(found):
            valid[name] = entry
    owner = {field: name for name in SETTINGS for field in _placeholders(name)}
    capture = Capture(help_text)
    emitted, absent, runner = {}, set(), None
    for name, step in STEPS.items():
        entry = steps.get(name)
        if not declared("steps", name, entry):
            continue
        command = entry["command"]
        if not isinstance(command, str):
            problems.append(f"step {name}: the command must be text")
            continue
        bench = entry.get("bench", True)
        if type(bench) is not bool:
            problems.append(f"step {name}: bench must be true or false")
        elif step.per_case and not bench:
            # Its options are what the --help capture validates.
            problems.append(f"step {name}: it is a bench command (bench cannot be false)")
        try:
            used, words = _fields(command), _words(command)
            unset, assigned, executable, _ = _split(words)
        except EvaluationError as error:
            problems.append(f"step {name}: {error}")
            continue
        unknown = used - set(CASE) - set(owner)
        if unknown:
            problems.append(f"step {name}: unknown placeholders {sorted(unknown)}")
        if not step.per_case and used - unknown:
            problems.append(
                f"step {name}: placeholders with no value in this step, which runs once for "
                f"the job {sorted(used - unknown)}"
            )
        undeclared = sorted({owner[field] for field in used & set(owner)} - set(settings))
        if undeclared:
            problems.append(f"step {name}: placeholders of undeclared settings {undeclared}")
        unbound = sorted(step.binds - used)
        if step.per_case:
            for what, choices in (("type", TYPE_FIELDS), ("layout", LAYOUT_FIELDS)):
                if not any(choice <= used for choice in choices):
                    unbound.append(what)
            # A declared setting the command does not use would be a claim nothing executes.
            unbound += [
                setting
                for setting in SETTINGS
                if setting in settings
                and _placeholders(setting)
                and not used & set(_placeholders(setting))
            ]
        if unbound:
            problems.append(f"step {name}: the command does not bind {', '.join(unbound)}")
        if bench is False:
            continue
        found = []
        if step.per_case:
            runner = _runner(executable)  # of the command a condition's arguments join
        if _runner(executable):
            found += _meaning(
                _runner(executable), _runner(executable).spelled(words), unset, assigned, valid
            )
        words, odd = _emitted(words, valid)
        emitted[name], wrong, missing = _inspect(words, capture)
        absent.update(missing)
        problems += [f"step {name}: {problem}" for problem in found + odd + wrong]
    for name, entry in stated.items():
        # The arguments are placed at {condition} of the timing command and checked as its words.
        if not declared("conditions", name, entry):
            continue
        if not isinstance(entry["arguments"], str):
            problems.append(f"condition {name}: the arguments must be text")
            continue
        try:
            used, words = _fields(entry["arguments"]), _words(entry["arguments"])
        except EvaluationError as error:
            problems.append(f"condition {name}: {error}")
            continue
        from . import conditions

        unknown = used - set(CASE) - set(owner) - set(conditions.PLACEHOLDERS)
        if unknown or "condition" in used:
            problems.append(f"condition {name}: unknown placeholders {sorted(unknown)}")
        arity = {**capture.arity, **runner.arity} if runner else {}
        words = runner.spelled(words) if runner else words
        # Whether the capture lists an option is checked on the commands a plan renders, because
        # a condition no library admits emits nothing.
        _, wrong = _options(words, arity, strict=runner is not None)
        carried = {**runner.options, **runner.switches} if runner else {}
        # The case and the settings are the timing command's. A condition that restated one
        # would run another experiment than the plan records.
        wrong += [
            f"{word} carries {carried[word]} of the timing command: a condition does not state it"
            for word in words
            if word in carried
        ]
        problems += [f"condition {name}: {problem}" for problem in wrong]
    if problems:
        raise EvaluationError("methodology refused: " + "; ".join(problems))
    if not capture:
        return steps, settings, {"validated": False, "detail": "no bench --help capture"}
    # Only what a command emits. The flag of a switch that is off is in no command.
    if absent:
        raise EvaluationError(f"flags absent from the bench --help capture: {sorted(absent)}")
    bare = [name for name in STEPS if name in emitted and not emitted[name]]
    if bare or not emitted:
        detail = f"no flag to check in {', '.join(bare)}" if bare else "no bench step"
        return steps, settings, {"validated": False, "detail": detail}
    other = [name for name in STEPS if name not in emitted]
    detail = "every flag is in the capture"
    if other:
        detail += f"; not a bench command: {', '.join(other)}"
    return steps, settings, {"validated": True, "detail": detail}


# --- the default and its overrides -----------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _default_text():
    return DEFAULT_FILE.read_text()


def default():
    """A copy of the methodology Kintsugi ships."""
    return json.loads(_default_text())


def default_identity():
    """``{name, version, sha256}`` of the shipped default."""
    document = default()
    return {
        "name": document["name"],
        "version": document["version"],
        "sha256": canonical(document),
    }


def recipe(document):
    """sha256 of what a methodology makes a plan do, computed over ``document`` without its
    version, its description and the ``source`` and ``note`` of its entries."""
    kept = {key: value for key, value in document.items() if key not in ("version", "description")}
    for section in SECTIONS:
        if isinstance(kept.get(section), dict):
            kept[section] = {
                name: (
                    {key: value for key, value in entry.items() if key not in ("source", "note")}
                    if isinstance(entry, dict)
                    else entry
                )
                for name, entry in kept[section].items()
            }
    return canonical(kept)


# Earlier versions of the shipped default, ``{version: (its sha256, its recipe)}``. One whose
# recipe is today's differs from today's default in sentences only, so a plan issued under it
# is re-derived from today's default (``layers_of``). A change of a command, a value, a
# parameter or a status changes the recipe, and such a plan is refused.
EARLIER_DEFAULTS = {
    4: (
        "d04d9f8b0801bbb100710abcbbfd40703ad3afc326af3f243bc0edee42f76fe6",
        "8d1d02ad19b03336e84a768539824c4a2a7b9440212013eeab0bcbbc07c61444",
    ),
}


@functools.lru_cache(maxsize=2)
def _parsed(text):
    return json.loads(text)


def _shipped():
    # The shipped document, parsed once for its text. Read here, never changed or handed out.
    return _parsed(_default_text())


def default_parameter(condition, name):
    """A parameter of a condition in the shipped default, the one default of that input."""
    return _shipped()["conditions"][condition]["parameters"][name]


def default_type_names(kind):
    """A copy of the bench's type names in the shipped default. ``kind`` is storage or
    compute."""
    return dict(_shipped()["settings"]["type_names"]["value"][kind])


def parse(data, what="the document"):
    """The JSON object in ``data`` (UTF-8 bytes); EvaluationError unless it is one object
    without a repeated key or a non-finite number (``schema.decode``). A repeated key would
    drop one of its two values without a trace."""
    try:
        found = decode(data)
    except SchemaError as error:
        raise EvaluationError(f"{what}: {error}") from None
    except ValueError as error:  # not JSON, or not UTF-8
        raise EvaluationError(f"{what} is not JSON: {error}") from None
    if not isinstance(found, dict):
        raise EvaluationError(f"{what} must be a JSON object, not {type(found).__name__}")
    return found


def read(path, what="the document"):
    """The JSON object in the file ``path`` (``parse``); EvaluationError unless it is a
    regular file of at most ``MAX_DOCUMENT_BYTES``."""
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):  # before opening, because a pipe would block
            raise EvaluationError(f"{what} is not a regular file")
        with open(path, "rb") as handle:
            data = handle.read(MAX_DOCUMENT_BYTES + 1)
    except OSError as error:
        raise EvaluationError(f"{what} cannot be read: {type(error).__name__}") from None
    if len(data) > MAX_DOCUMENT_BYTES:
        raise EvaluationError(f"{what} is larger than {MAX_DOCUMENT_BYTES} bytes")
    return parse(data, what)


def _without_nulls(value):
    if not isinstance(value, dict):
        return value
    return {key: _without_nulls(item) for key, item in value.items() if item is not None}


def _merge(base, patch, path, changes):
    """``base`` with ``patch`` merged in (JSON merge patch); every changed leaf is appended to
    ``changes`` as ``{path, from, to}`` (``from`` null means absent, ``to`` null means removed)."""
    merged = dict(base)
    for key, value in patch.items():
        where = f"{path}.{key}" if path else key
        if value is None:
            if key in merged:
                changes.append({"path": where, "from": merged.pop(key), "to": None})
        elif isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value, where, changes)
        elif key not in merged or not _same(merged[key], value):
            changes.append({"path": where, "from": merged.get(key), "to": _without_nulls(value)})
            merged[key] = _without_nulls(value)
    return merged


def check_overrides(overrides, shipped=False):
    """EvaluationError unless ``overrides`` is a partial methodology of known steps, settings
    and fields. Its values are checked once merged (``check``). With ``shipped`` they are laid
    over the shipped default, whose conditions hold a value for every parameter. A parameter
    name a condition does not take would leave that value in place, and is refused."""
    if not isinstance(overrides, dict):
        raise EvaluationError("overrides refused: give an object holding steps or settings")
    problems = []
    for section, entries in overrides.items():
        if section not in SECTIONS:
            problems.append(f"unknown section {section!r}; overrides hold {' and '.join(SECTIONS)}")
            continue
        if not isinstance(entries, dict):
            problems.append(f"{section} must be an object")
            continue
        kind, known = section[:-1], _known(section)
        for name, entry in entries.items():
            if known is not None and name not in known:
                problems.append(f"unknown {kind} {name!r}; known: {', '.join(known)}")
            elif entry is not None and not isinstance(entry, dict):
                problems.append(f"{kind} {name} must be an object of fields, or null to remove it")
            elif entry:
                extra = sorted(set(entry) - set(FIELDS[section]))
                if extra:
                    problems.append(
                        f"{kind} {name}: unknown fields {extra}; an entry holds "
                        f"{', '.join(FIELDS[section])}"
                    )
                given = entry.get("parameters")
                if not shipped or section != "conditions" or known is None or given is None:
                    continue
                takes = (*known[name].parameters, *known[name].optional)
                if not isinstance(given, dict):
                    problems.append(f"{kind} {name}: parameters must be an object")
                elif set(given) - set(takes):
                    problems.append(
                        f"{kind} {name}: unknown parameters {sorted(set(given) - set(takes))}; "
                        f"it takes {', '.join(takes) or 'none'}"
                    )
    if problems:
        raise EvaluationError("overrides refused: " + "; ".join(problems))


def _apply(document, overrides, by, shipped=False):
    """``(document with the overrides merged in, changes)``. For ``shipped`` see
    ``check_overrides``."""
    check_overrides(overrides, shipped)
    changes = []
    merged = _merge(document, overrides, "", changes)
    for section, entries in overrides.items():
        for name, given in entries.items():
            entry = merged[section].get(name)
            if not isinstance(entry, dict) or not isinstance(given, dict):
                continue
            before = (document.get(section) or {}).get(name) or {}
            content = [field for field in FIELDS[section] if field not in PROVENANCE]
            if all(_same(before.get(field), entry.get(field)) for field in content):
                continue
            # A changed value does not have the earlier source, so say whose it is.
            if "status" not in given:
                entry["status"] = OVERRIDE
            if "source" not in given:
                entry["source"] = f"{by} override"
    return merged, [dict(change, by=by) for change in changes]


def select(methodology=None, overrides=None, server=None):
    """The layers ``resolve`` reads. They are a call's complete ``methodology`` or its
    ``overrides``, over the ``server``'s own (``{"methodology", "overrides"}``), over the
    default. A call's complete methodology replaces the server's layers too, and says so."""
    server = server or {}
    if methodology is not None and overrides is not None:
        raise EvaluationError("give a complete methodology or overrides of the default, not both")
    if methodology is not None:
        skipped = [f"server {name}" for name in ("methodology", "overrides") if server.get(name)]
        return {
            "base": {"by": "call", "document": methodology},
            "overrides": [],
            "not_applied": skipped,
        }
    base = server.get("methodology")
    given = (("server", server.get("overrides")), ("call", overrides))
    return {
        "base": None if base is None else {"by": "server", "document": base},
        "overrides": [{"by": by, "document": found} for by, found in given if found is not None],
        "not_applied": [],
    }


def resolve(layers=None):
    """The effective methodology of ``layers`` (``select``; the default without any) and where
    it comes from, as ``{sha256, name, document, source, base, overrides, overridden,
    not_applied}``. ``overridden`` lists every leaf an override changed, with who changed it.
    The merged document is not checked here (``check``)."""
    layers = layers or select()
    base = layers.get("base")
    if base is None:
        document, origin = default(), dict(default_identity(), by="default")
        source = "built-in default"
    else:
        document = base["document"]
        check(document)  # a replacement is complete before anything is merged into it
        origin = {"by": base["by"], "sha256": canonical(document), "document": document}
        source = f"replacement ({base['by']})"
    overridden = []
    for layer in layers.get("overrides") or []:
        document, changes = _apply(document, layer["document"], layer["by"], base is None)
        overridden += changes
    return {
        "sha256": canonical(document),
        "name": document.get("name"),
        "document": document,
        "source": source + (" with overrides" if overridden else ""),
        "base": origin,
        "overrides": [
            dict(layer, sha256=canonical(layer["document"]))
            for layer in layers.get("overrides") or []
        ],
        "overridden": overridden,
        "not_applied": list(layers.get("not_applied") or []),
    }


def layers_of(record):
    """The layers a recorded methodology was resolved from, so ``resolve`` reproduces it.
    EvaluationError if it was resolved from another default than the one shipped here, unless
    that one held the same recipe (``EARLIER_DEFAULTS``)."""
    base = record["base"]
    if base["by"] == "default":
        shipped = default_identity()
        earlier = EARLIER_DEFAULTS.get(base.get("version"), (None, None))
        same_recipe = (
            base.get("name") == shipped["name"]
            and base.get("sha256") == earlier[0]
            and earlier[1] == recipe(default())
        )
        if not same_recipe and any(base.get(key) != value for key, value in shipped.items()):
            raise EvaluationError(
                f"it was issued under default methodology version {base.get('version')} "
                f"({str(base.get('sha256'))[:12]}); this Kintsugi ships version "
                f"{shipped['version']} ({shipped['sha256'][:12]})"
            )
    return {
        "base": None if base["by"] == "default" else {k: base[k] for k in ("by", "document")},
        "overrides": [{k: layer[k] for k in ("by", "document")} for layer in record["overrides"]],
        "not_applied": record.get("not_applied") or [],
    }


def summary(record):
    """What a result and a tool reply repeat of a methodology record. That is the effective
    document, its source and what was overridden, without the layers it was resolved from."""
    kept = ("sha256", "name", "source", "overridden", "not_applied", "derived", "document")
    return {key: record[key] for key in kept if key in record}


# --- rendering -------------------------------------------------------------------------------


class Rendering:
    """The settings of a checked methodology rendered for the cases of one architecture.
    ``derived`` holds what was derived from the architecture, for the plan."""

    def __init__(self, document, arch):
        self.settings, self.arch = document["settings"], arch
        self.device = None
        self.derived = {"arch": arch}

    def case(self, label, layout, size, side=SIDES[0]):
        """``(values, per_case)`` of one timing case on one side, which are every setting
        placeholder and the values that differ from entry to entry."""
        case = {name: size[name] for name in ("m", "n", "k")}
        case.update(batch=size.get("batch", 1), type=label, layout=layout, side=side)
        values, per_case = {}, {}
        for name, setting in SETTINGS.items():
            entry = self.settings.get(name)
            if entry is None or not _placeholders(name):
                continue
            if setting.render:
                found = setting.render(entry, case, self)
            else:
                value = entry["value"]
                found = {name: (entry["flag"] if value else "") if type(value) is bool else value}
            values.update(found)
            case.update(found)
            if setting.per_case:
                per_case.update(found)
        return values, per_case
