# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Every GEMM problem type of an architecture, from TensileLite's own tables, and a coverage gate.

The candidates are TensileLite's typed-GEMM table (``Problem._validGEMMTypes``, keyed by the
MAC types of A and B, the output type and the compute type), plus fp32 with TF32 math, each in
every layout (complex types also in the conjugate layouts). Nothing is listed by hand. Each
(type, layout) gets one verdict.

- ``served`` means Kintsugi synthesizes it (a matrix instruction Origami models, or vector FMA).
- ``gap`` means a kernel TensileLite writes for it assembles for the target, but Kintsugi
  cannot synthesize it. It fails the gate.
- ``inconclusive`` means no kernel assembled in the bounded search, and no capability fact
  explains why. It fails the gate.
- ``excluded`` means a capability fact rules it out. hipBLASLt's API never requests it, the
  target computes the other fp8 encoding, or TensileLite refuses the problem type, writes
  kernels of the types for another target only, or has no matrix instruction for the types
  on the target (its MI tables, its asmCaps, or the assembler rejecting the instruction
  itself). The reason is the rule or the tool's own words.
- ``error`` means the probe itself failed (toolchain, scorer). It fails the gate.

Every other key of TensileLite's ProblemType is classified in ``axes`` as enumerated, fixed,
excluded or delegated, each with its evidence. The enumerated ones give the forms a request
can carry on top of a type (scaled, converted input, swizzled input, AmaxD, grouped, aux,
gradient and the rest of ``axes.forms``). ``variants`` probes each form of each served type in
each layout. The result is ``scoped`` (a kernel assembles), ``refused`` (TensileLite's words),
``unreachable`` (the public API cannot request it there) or ``unresolved``.

The MX keys are ``mx``'s, which registers here as their owner. MX block scaling and the types
with a 4- or 6-bit input get one verdict per stage there, a served case is a required library,
and the report and the job gate include them (``report``'s ``mx_rows``).

``report`` gates a zero-shot job. Every served (type, layout) in the job's scope needs an
accepted library whose logic file is in the job's directory and which TensileLite reads as
that problem type, key by key. ``architecture_complete`` also needs every form the target
supports to have a library that admits it.

A build of the driver's command line has the logic files of its gate and of its freeze
parsed by check processes beside those loops (``beside``, ``checking``, ``window``). The
list below says what that rests on and what is outside it.

- Python 3.12 or newer, a new pipe that holds 64 KiB, an interpreter path and arguments of
  less than half of that (an estimate of what a new process is sent at its start, not a
  bound on it), and the signal a pool ends its processes with neither ignored nor blocked
  (``poolable``). Otherwise no check process is started and the loops are the plain ones.
- At most ``min(items, the build's workers, 128)`` check processes.
- Only what pickle writes itself is taken from a check process (lists, tuples and dicts of
  text, bytes, integers, booleans, None and floats that are numbers), and only where this
  process parses as a new process does. The interpreter, its text encoding and its limit
  on integer digits, and the code and tables of PyYAML's safe loaders are what a check
  process tells of itself (``_fingerprint``). A process in which that was changed at run
  time where the comparison sees it (a constructor or resolver added, a function or class
  replaced, another limit) has no check processes and parses in place.
- Nothing is read ahead of what is not a regular file. The audits of a library's helpers
  are read with the library's own files, in the plain loop's order, ahead of its turn, and
  sealed as they were judged; a library whose helpers are not accounted for, or with a
  helper's audit that could keep a reader waiting, ends the reading ahead.
- Outside it is a change the comparison cannot see, such as another object under a name that
  a function of PyYAML uses, or code run during a parse that answers differently in another
  process. The gate or the freeze of such a build can then differ from the plain one.
- A check process that dies, or cannot start, leaves the rest to the loop. If a parse that
  was handed out had not reported by then, the session's audit holds a refusal for every
  check process of that loop. What they checked did not all come back, so the audit is
  not clean. So it is when the loop ends after a check process was interrupted outside a
  parse and the parse ended without its report. This does not survive what the interpreter's
  own process pool does not survive, which is a process stopped, or killed while it sends,
  from outside, or a host that cannot start a process or a thread.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import functools
import hashlib
import json
import os
import re
import stat
import sys
import threading
from pathlib import Path

from . import axes, names
from . import stages as stages_module

# Schema 3 classifies every ProblemType key and lists forms per layout and class.
SCHEMA = "kintsugi.type-coverage/3"
ALL_FORMS = "all"
JOB_SCHEMAS = (
    "kintsugi.zero-shot-job/1",
    "kintsugi.zero-shot-job/2",
    "kintsugi.zero-shot-job/3",
    "kintsugi.zero-shot-job/4",
)
LAYOUTS = ("NN", "NT", "TN", "TT")
CONJUGATE_LAYOUTS = ("NC", "CN", "TC", "CT", "CC")  # C is transposed and conjugated
FAILING = ("gap", "inconclusive", "error")
# How a printed line says each problem-type status; reports and records keep the values.
STATUS_WORDS = {
    "served": "supported",
    "gap": "not buildable",
    "inconclusive": "undetermined",
    "excluded": "not supported",
    "error": "check error",
}
# What hipBLASLt's API can request, from rocblaslt/src/include/tensile_type_map.hpp (checked
# against that file by the tests; the library-free server may not read it).
API_UNREACHABLE_STORAGE = {
    "4xi8": "no hipDataType maps to TensileLite's Int8x4 (hipDataType_to_tensile_type)",
}
API_UNREACHABLE_COMPUTE = {
    "H": "hipBLASLt computes HIPBLAS_COMPUTE_16F in fp32 "
    "(rocComputeType_to_tensile_type maps rocblaslt_compute_f16 to Float)",
}
VECTOR_FMA_TYPES = ("S", "D", "C", "Z")  # inputs with native vector fused multiply-add
FP8_ENCODING = {"F8": "OCP", "B8": "OCP", "F8N": "FNUZ", "B8N": "FNUZ"}
MX_TYPES = ("F8", "B8", "F6", "B6", "F4")
# TensileLite's asmCaps of the instruction family a MAC type needs.
FAMILY_CAPS = {t: ("HasMFMA_f8f6f4", "HasWMMA_f8f6f4") for t in ("F6", "B6", "F4")}
# TensileLite's MI tables refusing the instruction for the types on the target.
_TABLE_REFUSAL = re.compile(
    r"Invalid S?(MFMA|WMMA)|WMMA only support|MatrixInstruction not supported for"
)
# The whole reason TensileLite's generator gives for a data type it writes kernels of for one
# target only. It names the data types and that target.
_TARGET_REFUSAL = re.compile(
    r"(?P<types>\w+(?:/\w+)*) kernels are supported only on (?P<target>\w+)"
)
# The assembler rejecting a matrix instruction itself (not its operands or the kernel).
_ISA_REFUSAL = re.compile(
    r"^(invalid instruction|instruction not supported on this GPU)[^:]*: v_(s?mfma|s?wmma)"
)
VARIANT_STATUSES = ("scoped", "unresolved", "refused", "unreachable")
VARIANT_SCOPE = (
    "a form is a set of non-base ProblemType fields on top of a type, named by the fields "
    "(type+Key=value). 'scoped': a kernel assembles for the target; 'refused': TensileLite "
    "refuses the problem type, or the target does not compute a storage type's encoding; "
    "'unreachable': the public API cannot request it in that layout; 'unresolved': no kernel "
    "assembled in the probe's search and nothing refused the form, so the architecture is "
    "not complete. A form counts as covered only by a built library the runtime's "
    "predicates admit it to"
)
# TensileLite's printExit while it writes a kernel (oracle.Oracle._codegen).
_GENERATOR_REFUSAL = "Tensile::FATAL"
# A zero-shot job builds the forms its scope names (``driver.build_all(variants=...)``).
FORMS_BUILT = True
MX_FORM = {"MXBlockA": 32, "MXBlockB": 32}
# The data type labels of a schema 1 job, as problem types.
LEGACY_LABELS = {
    "fp32": "f32->f32/f32",
    "fp64": "f64->f64/f64",
    "tf32": "f32->f32/xf32",
    "fp16": "f16->f16/f32",
    "bf16": "bf16->bf16/f32",
    "int8": "i8->i32/i32",
    "fp8": "f8->b8/f32",
    "bf8": "b8->b8/f32",
    "fp8 x bf8": "f8xb8->b8/f32",
    "bf8 x fp8": "b8xf8->b8/f32",
    "fp6": "fp6->f32/f32",
    "bf6": "bf6->f32/f32",
    "fp4": "fp4->f32/f32",
}


class CoverageError(RuntimeError):
    """The enumeration cannot run here. Its verdicts would not be TensileLite's."""


class JobError(CoverageError):
    """The job cannot be gated because it is malformed, unscoped or of an unknown schema."""


class ProbeDied(CoverageError):
    """A probe process ended before it answered."""


def _tables():
    import importlib

    problem = importlib.import_module("tensilelite.SolutionStructs.Problem")
    return problem._validGEMMTypes, set(problem._HPATypes)


@functools.lru_cache(maxsize=None)
def _type_name(char):
    """TensileLite's short name of a type, or its char where two types share the name."""
    from tensilelite.Common.DataType import DataType

    abbrev = DataType(char).toNameAbbrev()
    clash = {row["char"] for row in DataType.properties if row["nameAbbrev"] == abbrev}
    return abbrev if len(clash) == 1 else char.lower()


@functools.lru_cache(maxsize=None)
def candidates():
    """``{label: {"key", "fields", "api_unreachable"}}`` in TensileLite's table order."""
    valid, hpa = _tables()
    out = {}
    for key in valid:
        a, b, d, c = key
        variants = [False, True] if a == b == "S" and d == c == "S" else [False]
        for xdl in variants:
            inputs = _type_name(a) if a == b else f"{_type_name(a)}x{_type_name(b)}"
            label = f"{inputs}->{_type_name(d)}/{'xf32' if xdl else _type_name(c)}"
            fields = dict(
                DataType=a,
                DestDataType=d,
                ComputeDataType=c,
                HighPrecisionAccumulate=key in hpa or c != a,
            )
            if b != a:
                fields["DataTypeB"] = b
            if xdl:
                fields["F32XdlMathOp"] = "x"
            unreachable = [
                API_UNREACHABLE_STORAGE[t] for t in (a, b) if t in API_UNREACHABLE_STORAGE
            ]
            if c in API_UNREACHABLE_COMPUTE:
                unreachable.append(API_UNREACHABLE_COMPUTE[c])
            out[label] = {
                "key": list(key) + (["X"] if xdl else []),
                "fields": fields,
                "api_unreachable": sorted(set(unreachable)),
            }
    return out


def base(label):
    """The type of a label. That is the label itself unless it names a form (``type+Key=value``)."""
    return label.split("+", 1)[0]


def known(label):
    """Whether ``label`` is a candidate type, or one with a form the classification accepts."""
    try:
        return base(label) in candidates() and (label == base(label) or bool(fields(label)))
    except (ValueError, axes.Unclassified):
        return False


def fields(label):
    """The ProblemType fields of a label, its type's and then its form's (KeyError or
    ValueError for an unknown one)."""
    if label == base(label):
        return dict(candidates()[label]["fields"])
    return axes.fields(label)


@functools.lru_cache(maxsize=None)
def _complex(char):
    """Whether TensileLite's type table calls the type of ``char`` complex. The table is read
    without the generator, which ``DataType`` needs."""
    from tensilelite.Utilities.DataTypes import TYPE_PROPERTIES

    return any(row.isComplex for row in TYPE_PROPERTIES.values() if row.char == char)


def layouts(label):
    """The layouts of a label. Complex types add the conjugate ones."""
    complex_ = any(_complex(t) for t in candidates()[base(label)]["key"][:2])
    return LAYOUTS + CONJUGATE_LAYOUTS if complex_ else LAYOUTS


def labels_for(a, b=None, d=None, compute=None):
    """Candidate labels of these type chars (``X`` is TF32 math); None leaves a field open."""
    b = b or a
    tf32 = a == "X" or b == "X"
    a, b = ("S" if t == "X" else t for t in (a, b))
    return [
        label
        for label, row in candidates().items()
        if row["key"][:2] == [a, b]
        and (row["key"][4:] == ["X"]) == tf32
        and d in (None, row["key"][2])
        and compute in (None, row["key"][3])
    ]


def mi_shapes(fields_):
    """Every matrix instruction TensileLite's tables list for the MAC types (MFMA, bf16-1k, WMMA)."""
    from tensilelite.Common.ValidParameters import makeValidMFMA, makeValidWMMA

    mfma = makeValidMFMA()
    mac_a = fields_.get("MacDataTypeA", fields_["DataType"])
    pair = mac_a + fields_.get("MacDataTypeB", fields_.get("DataTypeB", fields_["DataType"]))
    shapes = mfma.get(pair, []) + (mfma["B1k"] if pair == "BB" else []) + makeValidWMMA()
    if fields_.get("F32XdlMathOp"):
        shapes = mfma["XX"] + shapes
    seen, out = set(), []
    for shape in shapes:
        if len(shape) == 4 and tuple(shape) not in seen:
            seen.add(tuple(shape))
            out.append(list(shape))
    return out


@functools.lru_cache(maxsize=None)
def fp8_encodings(arch):
    """The 8-bit float encodings ``arch`` computes natively, as HIP's headers define them.

    The fp8 instruction mnemonics are the same for OCP and FNUZ, so the assembler accepts
    either; the hardware reads one. ``HIP_FP8_TYPE_OCP``/``HIP_FP8_TYPE_FNUZ`` of the ROCm
    toolchain for the target say which.
    """
    import subprocess

    from tensilelite.Toolchain.Validators import ToolchainDefaults, validateToolchain

    # TensileLite reports a ROCm installation it cannot use as an ImportError.
    try:
        command = [
            validateToolchain(ToolchainDefaults.CXX_COMPILER),
            *("-x hip --cuda-device-only -nogpulib -E -dM -".split()),
            f"--offload-arch={arch}",
        ]
        defines = subprocess.run(
            command,
            input="#include <hip/hip_fp8.h>\n",
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        ).stdout
    except (OSError, ImportError, subprocess.SubprocessError) as error:
        raise CoverageError(f"cannot read HIP's fp8 encoding for {arch}: {error}") from None
    found = {name for name in ("OCP", "FNUZ") if f"#define HIP_FP8_TYPE_{name} 1" in defines}
    if not found:
        raise CoverageError(f"HIP's headers define no fp8 encoding for {arch}")
    return frozenset(found)


@functools.lru_cache(maxsize=None)
def asm_caps(arch):
    """TensileLite's assembler capabilities of ``arch`` (probed with the ROCm assembler)."""
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.Kintsugi.logic_loader import _toolchain

    try:
        _, capabilities = _toolchain(arch)
    except Exception as error:  # noqa: BLE001 - reported as the reason the gate cannot run
        raise CoverageError(f"TensileLite cannot probe {arch}: {error}") from None
    return dict(capabilities[gfxToIsa(arch)].asmCaps)


_SCORER = {}


def preflight(arch):
    """Raise CoverageError unless the toolchain answers for ``arch`` and assembles a kernel.

    The scorer is checked but not required. Without it the legal types are listed as gaps.
    """
    from . import oracle as oracle_module
    from . import synth
    from .scoring import probe_native

    asm_caps(arch)
    fp8_encodings(arch)
    fp32 = next(label for label, row in candidates().items() if row["key"] == ["S"] * 4)
    try:
        oracle = oracle_module.Oracle(arch, oracle_module.problem_type(fp32, "NN", False))
        legal = [
            c
            for c in oracle.derive_many(
                [synth.mac_params(g) for g in synth.seed_genomes("mac")[:24]]
            )
            if c.legal
        ]
        why = oracle.assembles(legal[0]) if legal else "no fp32 MAC kernel derived"
    except (oracle_module.ToolError, oracle_module.ProblemRefused) as error:
        raise CoverageError(f"TensileLite cannot assemble for {arch}: {error}") from None
    if why is not None:
        raise CoverageError(f"the {arch} assembler refused TensileLite's fp32 MAC kernel: {why}")
    _SCORER[arch] = probe_native(arch=arch)


def _foreign_encoding(arch, types):
    """Why ``arch`` does not compute one of the 8-bit float ``types``, or None."""
    foreign = sorted({FP8_ENCODING[t] for t in types if t in FP8_ENCODING} - fp8_encodings(arch))
    if not foreign:
        return None
    return (
        f"{arch} computes 8-bit floats as {'/'.join(sorted(fp8_encodings(arch)))}, "
        f"not {'/'.join(foreign)} (HIP_FP8_TYPE_* of the ROCm toolchain for {arch})"
    )


def _rule(arch, row):
    """A capability rule that excludes the type in every layout, or None."""
    if row["api_unreachable"]:
        return "hipBLASLt API: " + "; ".join(row["api_unreachable"])
    foreign = _foreign_encoding(arch, row["key"][:3])
    if foreign:
        return foreign
    caps = asm_caps(arch)
    for t in row["key"][:2]:
        if t in FAMILY_CAPS and not any(caps.get(name) for name in FAMILY_CAPS[t]):
            return (
                f"{arch} has no f8f6f4 matrix instructions (TensileLite asmCaps "
                f"{' and '.join(FAMILY_CAPS[t])} are false), and the vector ALU has no "
                f"arithmetic for {_type_name(t)}"
            )
    return None


def _other_target(reason, arch, data_type):
    """Whether ``reason`` is TensileLite's whole sentence that it writes kernels of ``data_type``
    for one target only, and that target is not ``arch``."""
    found = _TARGET_REFUSAL.fullmatch(reason)
    return bool(found) and data_type in found["types"].split("/") and found["target"] != arch


def _search(oracle, shapes, fma, grid=True, pins=None, classify=True, elsewhere=None):
    """The first matrix instruction (or MAC kernel) of ``oracle`` that assembles, and why not.

    ``refusals`` maps each refused shape to ``(kind, why)``, where the kind is ``tensilelite``
    (its MI tables), ``target`` (its generator writes the types for another target only),
    ``isa`` (the assembler rejects the instruction itself) or ``inconclusive``. ``pins`` are
    set on every kernel tried; ``classify`` asks the assembler about each unexplained shape.
    ``elsewhere(reason)`` says whether a reason is the generator's rule for another target.
    A shape is ``target`` only if that rule refused every kernel tried for it.
    """
    from . import synth

    pins = pins or {}
    refusals = {}
    rejected = False  # a shape none of whose kernels TensileLite derived
    for shape in shapes:
        depth = max(32, shape[2])
        genomes = (
            [
                dict(wt0=t, wt1=t, wg0=2, wg1=2, du=du, pgr=2, lds1=0, sk=0)
                for t in (2, 1, 4)
                for du in (depth, 2 * depth)
            ]
            if grid
            else [None]
        )
        certificates = oracle.derive_many(
            [
                dict(synth.mi_params(g, shape) if g else synth.mi_probe(shape), **pins)
                for g in genomes
            ]
        )
        diagnostics = []
        for certificate in certificates:
            if certificate.legal:
                why = oracle.assembles(certificate)
                if why is None:
                    return {"mi": shape, "mac": False, "refusals": refusals}
                diagnostics.append(why)
        rejected = rejected or not diagnostics
        if diagnostics:
            kind = "isa" if all(_ISA_REFUSAL.search(d) for d in diagnostics) else "inconclusive"
            refusals[str(shape)] = (kind, diagnostics[0])
        else:
            given = [[str(r) for r in c.reasons] for c in certificates]
            reasons = [r for found in given for r in found]
            table = next((r for r in reasons if _TABLE_REFUSAL.search(r)), None)
            ruled = [
                next((r for r in found if elsewhere and elsewhere(r)), None) for found in given
            ]
            if table:
                refusals[str(shape)] = ("tensilelite", table)
            elif ruled and all(ruled):
                refusals[str(shape)] = ("target", ruled[0])
            else:
                # The first kernel the rule does not explain says why the shape is open.
                open_ = next((found for found, rule in zip(given, ruled) if not rule), [])
                refusals[str(shape)] = ("inconclusive", (open_ or reasons or ["?"])[0])
    for shape, (kind, why) in list(refusals.items()) if classify else ():
        if kind == "inconclusive":
            mnemonic, refused = oracle.instruction(json.loads(shape))
            if mnemonic and refused:
                refusals[shape] = ("isa", f"{refused}: {mnemonic} (bare mnemonic)")
    if fma:
        seeds = synth.seed_genomes("mac")[: 96 if grid else 12]
        first = None
        for start in range(0, len(seeds), 12):
            for certificate in oracle.derive_many(
                [dict(synth.mac_params(g), **pins) for g in seeds[start : start + 12]]
            ):
                if not certificate.legal:
                    first = first or str(certificate.reasons[:1])
                    continue
                why = oracle.assembles(certificate)
                if why is None:
                    return {"mi": None, "mac": True, "refusals": refusals}
                first = first or why
        refusals["MAC"] = (
            "inconclusive",
            f"none of {len(seeds)} starting MAC kernels is legal and assembles: {first}",
        )
    return {"mi": None, "mac": False, "refusals": refusals, "rejected": rejected}


def mx_module():
    from . import mx

    return mx


def probe(arch, label, layout="NN"):
    """One candidate's verdict on ``arch`` in one layout."""
    from . import oracle as oracle_module
    from . import synth

    row = candidates()[label]
    verdict = {"type": label, "layout": layout, "key": row["key"]}

    def out(status, reason, **extra):
        return dict(verdict, status=status, served=status == "served", reason=reason, **extra)

    rule = _rule(arch, row)
    if rule:
        return out("excluded", rule, layout_independent=True)
    if mx_module().narrow(row["key"]):
        return mx_module().base_probe(arch, label, layout)
    xdl = bool(row["fields"].get("F32XdlMathOp"))
    fma = row["fields"]["DataType"] in VECTOR_FMA_TYPES and not xdl
    try:
        plain = oracle_module.Oracle(arch, oracle_module.problem_type(label, layout, False))
        found = _search(
            plain,
            mi_shapes(candidates()[label]["fields"]),
            fma,
            elsewhere=functools.partial(
                _other_target, arch=arch, data_type=row["fields"]["DataType"]
            ),
        )
    except oracle_module.ProblemRefused as error:
        return out("excluded", str(error), layout_independent=True)
    except oracle_module.ToolError as error:
        return out("error", f"toolchain: {error}")
    legal_mi = found["mi"]
    if legal_mi or found["mac"]:
        scorer = _SCORER.get(arch) or {"available": True}
        if not scorer["available"]:
            return out(
                "gap",
                f"legal on {arch} (kernel assembles), but origami-score cannot rank for it: "
                f"{scorer.get('detail')}",
                legal_matrix_instruction=legal_mi,
            )
        try:
            synthesis = synth.Synthesis(arch, label, layout, progress=lambda _m: None)
            seeding = synthesis.choose_mode()
            mi_ok = synthesis.mode == "mi" and (
                synthesis.oracle.assembles(
                    synthesis.oracle.derive(synth.mi_probe(synthesis.instruction))
                )
                is None
            )
        except oracle_module.ToolError as error:
            return out("error", f"toolchain: {error}")
        except Exception as error:  # noqa: BLE001 - Kintsugi's own limit on a legal type
            return out(
                "gap",
                f"legal on {arch}, but Kintsugi cannot synthesize it: "
                f"{type(error).__name__}: {error}"[:600],
                legal_matrix_instruction=legal_mi,
            )
        details = dict(
            problem_type=synthesis.oracle.problem_name,
            epilogue=synthesis.epilogue,
            notes=synthesis.notes,
            kernel_family=seeding,
            legal_matrix_instruction=legal_mi,
        )
        if mi_ok:
            return out("served", "", ranked_by_origami=True, **details)
        if fma and not found["mac"]:  # the search stopped at an instruction Kintsugi cannot use
            try:
                found["mac"] = _search(plain, [], True)["mac"]
            except oracle_module.ToolError as error:
                return out("error", f"toolchain: {error}")
        if found["mac"]:
            return out(
                "served",
                "no matrix instruction on the target that Origami models for this type; MAC "
                "kernels, chosen under the runtime's fallback order",
                ranked_by_origami=False,
                **details,
            )
        cause = (
            f"choose_mode took {synthesis.instruction}, which does not assemble"
            if synthesis.mode == "mi"
            else "Origami's profile ranks none of the instructions TensileLite derives: "
            + "; ".join(seeding.get("refused") or ["none derived"])
        )
        return out(
            "gap",
            f"TensileLite writes and the {arch} assembler accepts matrix instruction "
            f"{legal_mi}, but Kintsugi cannot synthesize it: {cause}"[:900],
            **details,
        )
    refusals = found["refusals"]
    unknown = {shape: why for shape, (kind, why) in refusals.items() if kind == "inconclusive"}
    if unknown:
        shape, why = next(iter(unknown.items()))
        return out(
            "inconclusive",
            f"no kernel assembled for {len(refusals)} instruction(s) and no capability rule "
            f"explains {len(unknown)} of them; {shape}: {why}"[:600],
            refusals=refusals,
        )
    kept = next((item for item in refusals.items() if item[1][0] == "target"), None)
    ordered = sorted(refusals.items(), key=lambda item: item[1][0] != "isa")
    first = kept or (ordered[0] if ordered else ("", ("", "")))
    by = {
        "tensilelite": "TensileLite's MI tables",
        "target": "TensileLite's generator",
        "isa": f"the {arch} assembler",
    }
    if kept:
        reason = f"TensileLite writes no kernel of these types for {arch}"
    elif xdl:
        reason = f"{arch} has no XF32 matrix instruction TensileLite certifies; tf32 is then fp32"
    else:
        reason = (
            f"no matrix instruction for these MAC types on {arch}, and the vector ALU has no "
            "arithmetic for them"
        )
    return out(
        "excluded",
        f"{reason}; {by.get(first[1][0], '')} refused {first[0]}: "
        f"{first[1][1].split(': {')[0]}"[:600],
        refusals=refusals,
        layout_independent=True,
    )


def _same_kernel(arch, label, layout, nn):
    """NN's served verdict for ``layout`` if NN's kind of kernel assembles there, else None.

    Synthesis choices depend on the types, not the layout; legality is checked per layout.
    """
    from . import oracle as oracle_module

    if nn["status"] != "served":
        return None
    instruction = (
        (nn.get("kernel_family") or {}).get("matrix_instruction")
        if nn["ranked_by_origami"]
        else None
    )
    try:
        plain = oracle_module.Oracle(arch, oracle_module.problem_type(label, layout, False))
        found = _search(plain, [instruction] if instruction else [], not instruction)
    except (oracle_module.ProblemRefused, oracle_module.ToolError):
        return None  # the full probe reports it
    if not (found["mi"] or found["mac"]):
        return None
    return dict(
        nn, layout=layout, reason=nn["reason"] or f"NN's {instruction} assembles in {layout}"
    )


def _inherited(label):
    """``_same_kernel`` for a type whose other layouts may take NN's served verdict; None for a
    type with a 4- or 6-bit input. Its kernel rules vary by layout, so every layout gets its
    own staged verdict (``mx.base_probe``)."""
    return None if mx_module().narrow(candidates()[label]["key"]) else _same_kernel


def _other_layout(inherit, full, arch, label, layout, nn):
    """One non-NN layout of a type from its NN verdict ``nn``. It is NN's where ``inherit``
    (``_inherited``) gives it, else the ``full`` probe's. Serial and parallel discovery both
    decide here; the functions are arguments so that a probe process runs the caller's."""
    return (inherit(arch, label, layout, nn) if inherit else None) or full(arch, label, layout)


_RANK = {"error": 0, "inconclusive": 1, "gap": 2, "served": 3, "excluded": 4}


def _row(label, verdicts):
    """A label's row with the details of one layout, per-layout verdicts and the most severe
    status.

    The details say how the type is served (``ranked_by_origami``, ``kernel_family``). They are
    those of the first served layout Origami scores, so that the row holds a matrix instruction
    whenever a served layout uses one, else of the first served layout, else NN's. NN is the
    first layout, so a row keeps NN's unless NN is not served, or takes MAC kernels where
    another layout, probed on its own, takes a matrix instruction."""
    nn = verdicts["NN"]
    served = [v for v in verdicts.values() if v["served"]]
    scored = [v for v in served if v.get("ranked_by_origami")]
    details = (scored or served or [nn])[0]
    statuses = {v["status"] for v in verdicts.values()}
    status = min(statuses, key=_RANK.get)
    first = next((v for v in verdicts.values() if v["status"] == status), nn)
    return dict(
        details,
        layout=None,
        status=status,
        served=any(v["served"] for v in verdicts.values()),
        reason=first["reason"],
        layouts={
            layout: {
                key: v[key]
                for key in ("status", "reason", "ranked_by_origami")
                if v.get(key) is not None
            }
            for layout, v in verdicts.items()
        },
    )


# MX kernels need TensileLite's subtile path. This is the kernel of its MXFP8 subtile smoke test
# (Tests/common/gemm/<arch>/subtile_mxfp8_tail_loop_smoke.yaml), in TN, per K>=128 instruction.
MX_KERNEL = dict(
    UseSubtileImpl=True,
    PrefetchGlobalRead=1,
    PrefetchLocalRead=1,
    DepthU=256,
    ScheduleIterAlg=3,
    DirectToLds=1,
    TileProcessingStrategy="StreamK",
    WorkAssignment="StaticGrid",
    StaggerU=0,
    WorkGroupMapping=1,
)


def _mx_kernels(oracle, shapes):
    """The first subtile MX kernel that assembles, as ``_search`` reports it, or None."""
    from . import synth

    for shape in (s for s in shapes if s[2] >= 128):
        params = synth.mi_params(
            dict(wt0=4, wt1=4, wg0=2, wg1=2, du=256, pgr=1, lds1=0, sk=0), shape
        )
        certificate = oracle.derive(dict(params, **MX_KERNEL))
        if certificate.legal and oracle.assembles(certificate) is None:
            return {"mi": shape, "mac": False, "refusals": {}}
    return None


def _variant(arch, row, form, layout, instruction, fixed_kernel=False):
    """One form of a type in one layout, as ``(status, reason, pins)``.

    The status is one of ``VARIANT_STATUSES``. ``pins`` are the parameters of a kernel that
    needed one of the form's alternative parameter sets (``axes.pin_sets``), else None.
    ``instruction`` is the matrix instruction the type is served with (tried first), or None
    for a type served by MAC kernels. ``fixed_kernel`` probes with ``MX_KERNEL`` instead."""
    from . import oracle as oracle_module

    if form.unreachable:
        return "unreachable", form.unreachable, None
    foreign = _foreign_encoding(arch, [form.fields.get(key) for key in axes._TYPE_KEYS])
    if foreign:
        return "refused", foreign, None
    label = row["type"]
    ptype = oracle_module.problem_type(label, layout, False)
    ptype.update(form.fields)
    shapes = mi_shapes(candidates()[label]["fields"])
    used = first = None
    try:
        oracle = oracle_module.Oracle(arch, ptype)
        if fixed_kernel:
            found = _mx_kernels(oracle, shapes) or _search(oracle, shapes, False, grid=False)
        else:
            fma = row["key"][0] in VECTOR_FMA_TYPES and row["key"][4:] != ["X"]
            tried = [instruction] + [s for s in shapes if s != instruction] if instruction else []
            for pins in axes.pin_sets(form, asm_caps(arch)):
                found = _search(oracle, tried, fma, grid=False, pins=pins, classify=False)
                if tried and found.get("rejected"):
                    # TensileLite rejected the one kernel per instruction for its parameters
                    # (a tile size the form needs, say), so try the type's own instruction with
                    # the grid of tiles and depths.
                    found = _search(oracle, tried[:1], False, grid=True, pins=pins, classify=False)
                if found["mi"] or found["mac"]:
                    used = pins if pins != form.pins else None
                    break
                first = first or found
            else:
                found = first
    except oracle_module.ProblemRefused as error:
        return "refused", str(error)[:240], None
    except oracle_module.ToolError as error:
        return "unresolved", f"toolchain: {error}"[:240], None
    if found["mi"] or found["mac"]:
        return "scoped", f"legal on {arch} ({found['mi'] or 'MAC'} assembles)", used
    why = str(next(iter(found["refusals"].values()), ("", "no kernel tried"))[1])
    # TensileLite ending the generation in its own words refuses the form, not one kernel.
    status = "refused" if _GENERATOR_REFUSAL in why else "unresolved"
    return status, why.split(": {")[0][:240] or "no kernel assembled", None


def variant_pairs(row):
    """``{layout: (status, reason)}`` of a form row."""
    reasons = row.get("reasons") or {}
    return {layout: (status, reasons.get(layout, "")) for layout, status in row["layouts"].items()}


def _forms_of(row):
    """``{layout: [Form]}``, the forms to probe for one matrix row, in the layouts its type
    is served in (``axes.forms``, the registered owners' forms included)."""
    return {
        layout: axes.forms(row["type"], layout)
        for layout, verdict in row["layouts"].items()
        if verdict["status"] == "served"
    }


def _variants_of(arch, row, forms, unowned_mx=False, evidence=True):
    """The form rows of one matrix row, each of ``forms`` (``_forms_of``) with its verdict,
    reason and, where an alternative did it, kernel parameters per layout.

    A row without a ``label`` is evidence only, and no job can name or build it. With
    ``unowned_mx`` no MX stage report listed its forms, so MX types get one such row from the
    built-in probe. ``evidence`` adds the row of the storage pairs the API refuses."""
    label = row["type"]
    out = {}

    def record(form, layout, status, reason, pins=None, named=True):
        entry = out.setdefault(
            form.name,
            {
                "type": label,
                "variant": form.name,
                "class": form.cls,
                **({"label": f"{label}+{form.name}"} if named else {}),
                "layouts": {},
                "reasons": {},
                **({"via": form.via} if form.via else {}),
            },
        )
        entry["layouts"][layout] = status
        entry["reasons"][layout] = reason
        if pins:
            entry.setdefault("pins", {})[layout] = pins

    family = row.get("kernel_family") or {}
    instruction = family.get("matrix_instruction") if row.get("ranked_by_origami") else None
    for layout, listed in forms.items():
        for form in listed:
            record(form, layout, *_variant(arch, row, form, layout, instruction))
    key = row["key"]
    refused = {}
    if forms and evidence:
        refused = axes.api_refused(key[0], key[1], key[3], key[4:] == ["X"])
    if refused:
        why = "; ".join(f"{count} storage pairs: {rule}" for rule, count in refused.items())
        out["DataTypeA=*+DataTypeB=*"] = {
            "type": label,
            "variant": "DataTypeA=*+DataTypeB=*",
            "class": "conversion",
            "layouts": dict.fromkeys(forms, "unreachable"),
            "reasons": dict.fromkeys(forms, why),
            "count": sum(refused.values()),
        }
    if forms and unowned_mx and all(t in MX_TYPES for t in key[:2]):
        form = axes.Form(axes.name(MX_FORM), "mx", dict(MX_FORM))
        status, reason, _ = _variant(arch, row, form, "TN", None, fixed_kernel=True)
        note = "the mx stage report is not registered: evidence only, with one fixed kernel"
        record(form, "TN", status, f"{reason}; {note}", named=False)
    for entry in out.values():
        entry["status"] = next(s for s in VARIANT_STATUSES if s in entry["layouts"].values())
    return list(out.values())


# TensileLite's native code can end the process on a problem type it does not expect.
_DIED = "TensileLite's generator process died while it probed this form"
# What ``variants`` probes in one process (``_pieces``). A type of at most WHOLE_PROBES
# probes is probed whole, since a probe process asks the assembler for the target's
# capabilities before its first probe. A larger type is probed layout by layout, cut where a
# layout holds more than PIECE_PROBES.
WHOLE_PROBES = 16
PIECE_PROBES = 150


def _pieces(forms):
    """``forms`` (``_forms_of``) as the pieces probed in a process each, in probe order.

    A type of at most ``WHOLE_PROBES`` probes is one piece. Otherwise a piece is the forms of
    one layout, and a layout of more than ``PIECE_PROBES`` is cut into the fewest runs of at
    most that many, of even size. A piece names every layout of ``forms``, because the rows
    beside the forms name each."""
    if sum(len(found) for found in forms.values()) <= WHOLE_PROBES:
        return [forms]
    pieces = []
    for layout, found in forms.items():
        count = -(-len(found) // PIECE_PROBES)
        for index in range(count):
            part = found[len(found) * index // count : len(found) * (index + 1) // count]
            pieces.append({name: part if name == layout else [] for name in forms})
    return pieces


def _merged(entries):
    """The form rows of one type from the rows of parts of its forms, in probe order. A form
    probed in several parts is one row, with every layout's verdict."""
    merged = {}
    for entry in entries:
        have = merged.setdefault(entry["variant"], entry)
        if have is not entry:
            for part in ("layouts", "reasons", "pins"):
                if part in entry:
                    have.setdefault(part, {}).update(entry[part])
    for entry in merged.values():
        entry["status"] = next(s for s in VARIANT_STATUSES if s in entry["layouts"].values())
    return list(merged.values())


def _isolated(arch, row, forms, unowned_mx, evidence=True, watch=None):
    """``_variants_of`` in a probe process of its own (``discovery.Probes``, with the session
    guard's rules, refusals journalled, stopped with whatever it started). If the process
    dies, the forms are probed in halves, down to the one that kills it, which is
    ``unresolved`` with that reason. ``watch(label, done)`` is called when the process ends
    and every ``discovery.WAIT_NOTICE_S`` until then; an error it raises stops the process."""
    from . import discovery

    def tick(done, _total):
        if watch is not None:
            watch(row["type"], bool(done))

    try:
        call = (arch, row, forms, unowned_mx, evidence)
        setup = (arch, _SCORER.get(arch))
        return discovery.each(1, _variants_of, [call], discovery.adopt_preflight, setup, tick)[0]
    except ProbeDied:
        pass
    listed = [(layout, form) for layout, found in forms.items() for form in found]
    if len(listed) <= 1:
        dead = [
            {
                "type": row["type"],
                "variant": form.name,
                "class": form.cls,
                "label": f"{row['type']}+{form.name}",
                "layouts": {layout: "unresolved"},
                "reasons": {layout: _DIED},
                "status": "unresolved",
            }
            for layout, form in listed
        ]
        # The rows beside the forms are probed without them.
        empty = dict.fromkeys(forms, [])
        if not listed:
            return dead
        return dead + _isolated(arch, row, empty, unowned_mx, evidence, watch)
    entries = []
    for index, half in enumerate((listed[: len(listed) // 2], listed[len(listed) // 2 :])):
        piece = {layout: [f for at, f in half if at == layout] for layout in forms}
        first = not index
        entries += _isolated(arch, row, piece, unowned_mx and first, evidence and first, watch)
    return _merged(entries)


def variants(arch, rows, workers=1, progress=None):
    """The forms of every type the target computes, probed per served layout.

    The forms are listed here and handed to the probes, so a worker process needs no owner
    registered. A type's forms are probed in pieces (``_pieces``, one layout or less, or a
    small type whole), each in a probe process of its own as ``_isolated`` starts one,
    ``workers`` of them at a time and every type's next piece before any type's one after, so
    that the enumeration does not wait for the type with the most to probe. A type's rows are
    merged in probe order (``_merged``), so they are the rows of one process for the whole type.

    If the process of a piece dies, nothing the type's pieces answered is kept. The type is
    probed again whole by ``_isolated``, which finds the form whose probe ends a process.
    A type that is one piece is probed by ``_isolated`` at once, and with one worker every
    type is, because one process at a time gains nothing from pieces. Every process is guarded.

    A form of a served type is tried with the type's own kernel first; MX blocks, until the
    MX stage report registers its forms, in TN with every matrix instruction of the types.
    ``progress`` hears of each piece as its process ends and every 30 s until then, which is
    where a cancelled job stops the processes.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from . import discovery

    unowned = "mx" not in axes.OWNERS
    tasks = [(row, forms) for row in rows for forms in [_forms_of(row)] if forms]
    if not tasks:
        return []
    stopped = threading.Event()
    died = set()  # the types one of whose pieces ended its process

    def watch(part):
        def report(label, done):
            if stopped.is_set():
                raise CoverageError(
                    f"the forms of {label} were not probed: the enumeration stopped"
                )
            if progress:
                progress(
                    f"{'checked' if done else 'checking'} the problem-type variants of {label} "
                    f"on {arch}{part}"
                )

        return report

    def piece(at, forms, unowned_mx, evidence, report):
        """One piece of type ``at`` in a probe process of its own, as ``_isolated`` probes a
        whole type; None if the process died, or if one of the type's did before."""
        row = tasks[at][0]
        if at in died:
            return None
        raised = []  # what ``report`` raised, the caller's own error and not a dead process

        def tick(done, _total):
            try:
                report(row["type"], bool(done))
            except BaseException as error:
                raised.append(error)
                raise

        call = (arch, row, forms, unowned_mx, evidence)
        setup = (arch, _SCORER.get(arch))
        try:
            answer = discovery.each(1, _variants_of, [call], discovery.adopt_preflight, setup, tick)
        except ProbeDied as error:
            if error in raised:
                raise
            died.add(at)
            return None
        return answer[0]

    wide = max(1, workers or 1)
    cut = [_pieces(forms) if wide > 1 else [forms] for _, forms in tasks]
    # Every type's first piece, then every type's second, and so on, so the types with the most
    # to probe have a piece in every turn.
    queue = sorted((turn, at) for at, pieces in enumerate(cut) for turn in range(len(pieces)))
    pool = ThreadPoolExecutor(max_workers=min(wide, len(queue)))
    try:
        futures = {}
        for turn, at in queue:
            row, forms = tasks[at]
            if len(cut[at]) == 1:
                futures[at, turn] = pool.submit(
                    _isolated, arch, row, forms, unowned, True, watch("")
                )
                continue
            # Only a type's last piece writes the rows beside the forms, the last of its rows.
            last = turn == len(cut[at]) - 1
            part = watch(f" (piece {turn + 1} of {len(cut[at])})")
            futures[at, turn] = pool.submit(piece, at, cut[at][turn], unowned and last, last, part)
        answers = {key: futures[key].result() for key in futures}
        again = {
            at: pool.submit(_isolated, arch, *tasks[at], unowned, True, watch(""))
            for at in sorted(died)
        }
        found = []
        for at, pieces in enumerate(cut):
            if at in again:
                found += again[at].result()
            elif len(pieces) == 1:
                found += answers[at, 0]
            else:
                entries = [entry for turn in range(len(pieces)) for entry in answers[at, turn]]
                for entry in entries:
                    del entry["status"]  # the merge writes it again as the row's last key
                found += _merged(entries)
        return found
    finally:
        # After an error or a cancelled job the pieces not started are dropped, and the
        # running ones stop at their next report.
        stopped.set()
        pool.shutdown(wait=True, cancel_futures=True)


def form_selection(spec):
    """The forms a job builds, normalized to ``{"all", "classes", "forms"}`` or None for none.

    ``spec`` is None, ``"all"`` or a list of class names (``axes.classes``) and form names
    (``UseScaleAB=Scalar``, ``axes.name`` of the form's fields). ValueError for anything else.
    """
    if isinstance(spec, dict) and set(spec) == {"all", "classes", "forms"}:
        return spec if spec["all"] or spec["classes"] or spec["forms"] else None
    if spec is None or spec == [] or spec == ():
        return None
    if spec == ALL_FORMS or spec == [ALL_FORMS]:
        return {"all": True, "classes": [], "forms": []}
    if not isinstance(spec, (list, tuple)) or not all(isinstance(item, str) for item in spec):
        raise ValueError(f"variants is '{ALL_FORMS}' or a list of class and form names")
    known, classes, names = axes.classes(), set(), set()
    for item in spec:
        if item in known:
            classes.add(item)
            continue
        try:
            names.add(axes.name(axes.split(f"+{item}")[1]))
        except ValueError as error:
            raise ValueError(
                f"{item!r} is neither a form class ({', '.join(known)}) nor a form: {error}"
            ) from None
    return {"all": False, "classes": sorted(classes), "forms": sorted(names)}


def selected(selection, row):
    """Whether a form row is in a job's ``form_selection``."""
    if not selection or "label" not in row:
        return False
    return (
        selection["all"]
        or row.get("class") in selection["classes"]
        or row["variant"] in selection["forms"]
    )


def plan_forms(variant_list, selection, types=None, built=None):
    """The form libraries a job builds for ``selection``, as ``(tasks, served_by)``.

    Every selected form with a kernel (``scoped``) in a layout needs a library that admits
    it. Before synthesis (``built`` None) a form the type's own library with the default
    epilogue would admit is left to it, and so is one a form already planned admits (a
    library scaled in A/B and C/D also serves each alone). Synthesis can drop the epilogue,
    so the job plans again afterwards with ``built``, the headers of its accepted libraries
    (``accepted_headers``). A form is then left only to a library that does admit it, and a
    planned library is taken to hold its own fields alone. ``served_by`` maps the
    ``(label, layout)`` left to another library to that library's label.
    """
    from . import oracle as oracle_module

    def state(label, layout, epilogue):
        return axes.state(oracle_module.problem_type(label, layout, epilogue))

    groups = {}
    for row in variant_list:
        if selected(selection, row) and (types is None or row["type"] in types):
            for layout, (status, _) in variant_pairs(row).items():
                if status == "scoped":
                    groups.setdefault((row["type"], layout), []).append(row["label"])
    tasks, served_by = [], {}
    for (label, layout), wanted in groups.items():
        request = {name: state(name, layout, False) for name in wanted}
        planned = {name: state(name, layout, built is None) for name in wanted}
        reach = {
            name: sum(axes.admits(planned[name], other) for other in request.values())
            for name in wanted
        }
        if built is None:
            libraries = {label: state(label, layout, True)}
        else:
            found = built.get((label, layout), {})
            libraries = dict(sorted(found.items(), key=lambda item: item[0] != label))
        for name in sorted(wanted, key=lambda n: -reach[n]):
            server = next((k for k, v in libraries.items() if axes.admits(v, request[name])), None)
            if server is None:
                libraries[name] = planned[name]
                tasks.append((name, layout))
            elif server != name:
                served_by[(name, layout)] = server
    return tasks, served_by


def accepted_headers(libraries):
    """``{(type, layout): {library label: header state}}`` of a job's accepted libraries, as
    TensileLite reads each logic file's header; a form's library is under its type."""
    out = {}
    for lib in libraries:
        if lib.get("outcome") != "built" or not lib.get("logic_file"):
            continue
        try:
            state = axes.state(_header(lib["logic_file"])[1], header=True)
        except (OSError, ValueError, TypeError, KeyError):
            continue
        out.setdefault((base(lib["type"]), lib["layout"]), {})[lib["type"]] = state
    return out


def task_form(variant_list, label, layout):
    """What a worker needs to build the form ``label`` in ``layout`` without resolving the
    label itself, that is its fields and the kernel parameters its probe assembled with."""
    form = axes.form_of(label, layout)
    row = next((row for row in variant_list if row.get("label") == label), {})
    pins = (row.get("pins") or {}).get(layout) or form.pins
    return {"name": form.name, "cls": form.cls, "fields": form.fields, "pins": pins}


def capabilities():
    """What this module builds beside base types, for whoever turns a request into a job.

    It says whether forms are built, the classes with their ProblemType keys, and how to name
    them."""
    table = axes.classification()
    return {
        "forms_built": FORMS_BUILT,
        "classes": {
            cls: sorted(key for key, axis in table.items() if axis.group == cls)
            for cls in axes.classes()
        },
        "select": "driver.build_all(variants=...): 'all', class names or form names",
        "buildable": "coverage.buildable(arch, types): the forms with a kernel on the target",
        "label": "type+Key=value (axes.name(fields)); a set flag is the bare key",
    }


def buildable(arch, types=None, variant_list=None):
    """What a job on ``arch`` can build beside the base types, for whoever turns a request
    into ``build_all(variants=...)``.

    ``classes`` holds, per class, its ProblemType keys and each form with a kernel, as
    ``{form name: {"fields", "types": {type: {"layouts", "fields"}}}}``. ``fields`` are the
    fields the name sets, and per type there are the layouts with a kernel and the full fields
    there (the MAC types a converted input implies differ by type). Pass class or form names as
    ``variants``. ``not_buildable`` holds, per class, the forms without one, by status with the
    first reason. A request for a form or class that is not under ``classes`` has no library.
    """
    rows = variant_rows(arch) if variant_list is None else variant_list
    out = {"arch": arch, "variants": ALL_FORMS, "classes": {}, "not_buildable": {}}
    for row in rows:
        if "label" not in row or (types is not None and row["type"] not in types):
            continue
        layouts_ = variant_pairs(row)
        scoped = [layout for layout, (status, _) in layouts_.items() if status == "scoped"]
        if scoped:
            entry = out["classes"].setdefault(row["class"], {"keys": [], "forms": {}})
            form = axes.form_of(row["label"])
            entry["keys"] = sorted(set(entry["keys"]) | set(axes.split(row["label"])[1]))
            explicit = axes.split(row["label"])[1]
            item = entry["forms"].setdefault(row["variant"], {"fields": explicit, "types": {}})
            item["types"][row["type"]] = {"layouts": scoped, "fields": form.fields}
        for layout, (status, reason) in layouts_.items():
            if status != "scoped":
                per = (
                    out["not_buildable"].setdefault(row["class"], {}).setdefault(row["variant"], {})
                )
                per.setdefault(status, {"reason": reason, "pairs": 0})["pairs"] += 1
    return out


_MATRIX = {}
_MX = {}
_VARIANTS = {}
_VARIANT_OWNERS = {}  # arch -> axes.providers() the rows of _VARIANTS were listed with

# --- on-disk cache of the matrix and variant rows -------------------------------------------

# Schema 3 has the generator in the key, a payload digest that follows the order of the rows'
# keys, and shape checks before a hit is used.
CACHE_SCHEMA = "kintsugi.coverage-cache/3"
CACHE_ENV = "KINTSUGI_COVERAGE_CACHE"
# None disables the cache, unless CACHE_ENV names a directory and set_cache_dir was not called.
CACHE_DIR = None
_CACHE_DIR_SET = False
# True means this process only reads the cache, as a prepare step left it (``set_cache_dir``).
CACHE_READ_ONLY = False
# Held where the settings are set and where an entry is written, so an entry goes to the
# directory, and in the mode, that are set at that moment.
_CACHE_LOCK = threading.RLock()
# State of a thread whose ``prepare`` runs. ``pending`` holds the records it will publish,
# ``kept`` the entries it read as a prepare step published them, ``matrix`` the one record of
# the matrix it holds (path, text, mark), and ``probed_from`` the mark of the record its forms
# were probed from.
_HELD = threading.local()
# In a request's snapshot (``_snapshot``), the key is computed where an entry is looked up.
_LATER = object()
_PREPARER = None  # the thread whose ``prepare`` is running; no thread writes the cache meanwhile
_PINNED = []  # why the settings may not change (``pinned``), innermost last
_VERDICT_KEYS = {"status", "reason", "ranked_by_origami"}
_VARIANT_KEYS = {"type", "variant", "class", "layouts", "reasons", "status"}
_VARIANT_OPTIONAL = {"label", "via", "pins", "count"}


def set_cache_dir(path, read_only=False):
    """Cache the matrix and variant rows under ``path`` (None disables, overriding CACHE_ENV).

    With ``read_only`` the directory is one a prepare step filled (``prepare``), and this
    process plans from it or stops. It takes an entry only as a prepare step published it
    (``_prepared``), creates or replaces nothing, not even the directory, and probes nothing.
    Where the cache has no such entry the caller gets a CoverageError that names what is
    missing (``unprepared``). The MX cases follow the same switch (``mx.matrix``). Such a
    process holds the rows it read under the directory and the key it read them with
    (``_held_as``), never the rows it probed itself or read under other settings. The
    directory is resolved when it is set, because the same words name another directory once
    the working directory has changed.
    Raises ValueError for ``read_only`` without a directory, and CoverageError for a call that
    would change the settings while they are pinned (``pinned``)."""
    if read_only and not path:
        raise ValueError("a cache that is only read needs its directory")
    directory = Path(path) if path else None
    _settle(directory.resolve() if read_only else directory, True, bool(read_only))


def _settle(directory, is_set, read_only):
    """Make these the three cache settings. This is the one place that assigns them. Raises
    CoverageError, and they stay as they are, where they are pinned (``pinned``) and these
    would be others in effect."""
    global CACHE_DIR, _CACHE_DIR_SET, CACHE_READ_ONLY
    with _CACHE_LOCK:
        wanted = (_named(directory, is_set), read_only)
        if _PINNED and wanted != (_cache_dir(), CACHE_READ_ONLY):
            raise CoverageError(f"the coverage cache settings may not change now: {_PINNED[-1]}")
        CACHE_DIR, _CACHE_DIR_SET, CACHE_READ_ONLY = directory, is_set, read_only


@contextlib.contextmanager
def cache_settings():
    """Put back, when the ``with`` ends, the cache directory and mode that were set when it
    began. What ``set_cache_dir`` sets inside holds until then. Raises CoverageError at its
    end if the settings are pinned by then (``pinned``) to others than it would put back."""
    with _CACHE_LOCK:
        before = (CACHE_DIR, _CACHE_DIR_SET, CACHE_READ_ONLY)
    try:
        yield
    finally:
        _settle(*before)


@contextlib.contextmanager
def pinned(why):
    """Hold the cache directory and its mode as they are for the length of the ``with``.

    ``set_cache_dir``, and the end of a ``cache_settings`` that began earlier, raise
    CoverageError with ``why`` where they would change them. It is for a build that reads one
    prepared cache from its first step to its last, and for the step that prepares one."""
    with _CACHE_LOCK:
        _PINNED.append(why)
    try:
        yield
    finally:
        with _CACHE_LOCK:
            _PINNED.remove(why)


def _named(directory, is_set):
    """The cache directory under these two settings, which is ``directory`` or, unless
    ``set_cache_dir`` was called (``is_set``), the one CACHE_ENV names."""
    if directory is not None or is_set:
        return directory
    env = os.environ.get(CACHE_ENV)
    return Path(env) if env else None


def _cache_dir():
    return _named(CACHE_DIR, _CACHE_DIR_SET)


def _settings():
    """``(directory, read_only)`` as they are set at this moment, read together."""
    with _CACHE_LOCK:
        return _cache_dir(), CACHE_READ_ONLY


def _pending():
    """``{path: (bytes, mark)}`` of the records this thread's ``prepare`` keeps until its
    probes have ended, each with the digest of its rows in the order they were probed, or
    None for a thread that prepares nothing."""
    return getattr(_HELD, "pending", None)


def _keep(path, mark, matrix=None):
    """For a thread that prepares the cache, note that it read the entry at ``path`` as a
    prepare step published it, with this ``mark``.

    The step then holds that record as it holds the ones it probes. What the process's memory
    says of the rows later is compared with it, not with the file. ``matrix`` is the text of
    the entry if it is the matrix, which is then the step's one matrix record
    (``_hold_matrix``). Does nothing for any other thread."""
    kept = getattr(_HELD, "kept", None)
    if kept is not None:
        kept[path] = (matrix, mark)
        if matrix is not None:
            _hold_matrix(path, matrix, mark)


def _hold_matrix(path, data, mark):
    """For a thread that prepares the cache, set the record of the matrix its step holds, as
    it probed it or read it.

    The forms are probed from a decode of it and their record names its mark
    (``_probed_matrix``, ``_bound``). That is one record for both, found by no key that is
    computed again."""
    _HELD.matrix = (path, data, mark)


def cache_writable():
    """Whether a thread may create or replace an entry of the cache.

    It may not where the cache is only read, and not while a ``prepare`` runs in the process,
    whichever thread asks (the step alone publishes, once its probes have ended). Where no
    thread may write, every thread takes an entry only as a prepare step published it
    (``_prepared``)."""
    return not (CACHE_READ_ONLY or _PREPARER is not None)


def _snapshot(arch, settings=None):
    """``(directory, read_only, key)`` of one request for rows of ``arch``.

    These are the current cache settings (or ``settings``, as the caller read them), read
    together, and for a process that only reads the cache the cache key, computed once. Its
    rows are held under that key, looked up with it and bound by it, because a key that is
    computed twice can be two keys. Any other process computes its key where it looks an entry
    up (``_LATER``)."""
    directory, read_only = settings or _settings()
    return directory, read_only, _cache_key(arch) if read_only else _LATER


def _held_as(arch, extra, snapshot):
    """What the rows of ``arch`` are held under in this process's memory.

    That is the architecture or, for a process that only reads the cache, the architecture
    with the cache directory and the full key of the entry (``extra`` is what else the rows
    depend on). Such a process never plans from rows it probed itself or read under other
    settings, nor shares an enumeration that was started under them. ``snapshot`` is
    ``_snapshot`` of the request."""
    directory, read_only, key = snapshot
    if not read_only:
        return arch
    return arch, str(directory), _canonical(dict(key or {}, **(extra or {})))


def _forget(arch):
    """Drop what this process keeps between calls of what it found for ``arch``.

    That is its rows (the matrix, the forms, the MX cases and what their stages keep), the
    scorer's answer, what the toolchain answered and the digests of the sources. A prepare
    step starts with this, so that it probes with the toolchain and under the key of that
    moment, whatever the process did before. It also ends with it after a read that the guard
    refused, which a probe turns into a verdict."""
    from . import oracle as oracle_module

    for memo in (_MATRIX, _VARIANTS, _VARIANT_OWNERS, _MX, _SCORER):
        memo.pop(arch, None)
    mx_module().forget(arch)
    _fresh_key()
    getattr(oracle_module.toolchain, "cache_clear", lambda: None)()


def _fresh_key():
    """Have the parts of the cache key computed again by whoever asks next. Otherwise what the
    toolchain answers and the digests of the generator and of the Kintsugi sources are kept
    for the process."""
    for kept in (asm_caps, fp8_encodings, source_digest, generator_digest):
        getattr(kept, "cache_clear", lambda: None)()
    with contextlib.suppress(Exception):  # without the generator there is no digest and no key
        from tensilelite.Kintsugi.space import catalog

        # TensileLite keeps the fingerprint of its sources for the process as well.
        getattr(catalog.generator_fingerprint, "cache_clear", lambda: None)()


def unprepared(arch, what):
    """The CoverageError of a process that only reads the cache and finds no entry of ``what``
    (the problem-type matrix, the form rows, the MX cases of a type) that it can use."""
    return CoverageError(
        f"the coverage cache {_cache_dir()} is read only and holds no {what} of {arch} that "
        "this process can use: no entry under its key (the architecture, toolchain, generator, "
        "Kintsugi sources, scorer and device profile), or one that no prepare step published. "
        "Nothing is probed in its place. Prepare the cache again with this toolchain and these "
        "sources (the driver's --prepare), then build"
    )


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


@functools.lru_cache(maxsize=None)
def source_digest():
    """sha256 of the Kintsugi package sources (``provenance.sources``), or None if unreadable."""
    from . import provenance

    found = provenance.sources()
    return found["sha256"] if found.get("status") == "ok" else None


def _tree_digest(root, patterns):
    """sha256 over the relative name and content hash of each file of ``root`` matching
    ``patterns``, tests and bytecode aside."""
    from .provenance import sha256_file

    skipped = {"tests", "Tests", "__pycache__"}
    digest = hashlib.sha256()
    for path in sorted({found for pattern in patterns for found in Path(root).rglob(pattern)}):
        relative = path.relative_to(root)
        if skipped.isdisjoint(relative.parts):
            digest.update(f"{relative.as_posix()}\0{sha256_file(path)}\0".encode())
    return digest.hexdigest()


@functools.lru_cache(maxsize=None)
def generator_digest():
    """sha256 of what derives a kernel, which is TensileLite's generator sources (the typed-GEMM
    table among them), its Kintsugi helpers and the rocisa module. None if any of it cannot be
    read."""
    import importlib.util

    try:
        from tensilelite.Kintsugi.space import catalog

        rocisa = importlib.util.find_spec("rocisa")  # located, not imported
        parts = {
            "generator": catalog.generator_fingerprint(),
            "helpers": _tree_digest(catalog.GENERATOR / "Kintsugi", ("*.py", "*.json")),
            "rocisa": _tree_digest(Path(rocisa.origin).parent, ("*.py", "*.so")),
        }
    except Exception:  # noqa: BLE001 - no fingerprint means no cache, never an error
        return None
    return hashlib.sha256(_canonical(parts).encode()).hexdigest()


def toolchain_digest(arch):
    """sha256 over the assembler capabilities and native fp8 encodings of ``arch``."""
    facts = {"asm_caps": asm_caps(arch), "fp8_encodings": sorted(fp8_encodings(arch))}
    return hashlib.sha256(_canonical(facts).encode()).hexdigest()


def scorer_digest(arch):
    """sha256 of the scorer module the verdicts of ``arch`` depend on; 'unavailable' without a
    scorer (the legal types are then gaps), None if its module cannot be read."""
    from .provenance import sha256_file
    from .scoring import probe_native

    module = probe_native(arch=arch).get("module")
    if not module:
        return "unavailable"
    try:
        return sha256_file(module)
    except OSError:
        return None


def profile_digest(arch):
    """sha256 of what the scorer probe says of ``arch``, that is whether it has a profile, and
    the device record and launch policy the verdicts were scored on. The operand memory
    setting (``shapes.MEMORY_SETTING``) is part of it, because it stands in for the device's
    memory and a probe without a usable budget answers "gap"."""
    from .scoring import probe_native
    from .shapes import MEMORY_SETTING

    probe = probe_native(arch=arch)
    report = probe.get("device_profile") or {}
    facts = {
        "available": probe.get("available"),
        "detail": probe.get("detail"),
        "status": report.get("status"),
        "device": report.get("device"),
        "policy": report.get("policy"),
        "operand_budget": os.environ.get(MEMORY_SETTING),
    }
    return hashlib.sha256(_canonical(facts).encode()).hexdigest()


def _cache_key(arch):
    """Everything the rows of ``arch`` are computed from, or None when a part has no digest.
    The package sources are part of it, so a cache written by other sources has another key
    and is not read."""
    key = {
        "arch": arch,
        "toolchain": toolchain_digest(arch),
        "generator": generator_digest(),
        "source": source_digest(),
        "scorer": scorer_digest(arch),
        "profile": profile_digest(arch),
    }
    return key if all(key.values()) else None


def _cache_path(directory, kind, arch, key):
    digest = hashlib.sha256(_canonical(key).encode()).hexdigest()
    return directory / f"{kind}-{re.sub(r'[^A-Za-z0-9_.+-]', '_', arch)}-{digest[:16]}.json"


# Rows hold tuples (refusal verdicts); tag them so a cache hit equals the computed rows.
def _encode(value):
    if isinstance(value, tuple):
        return {"__tuple__": [_encode(v) for v in value]}
    if isinstance(value, list):
        return [_encode(v) for v in value]
    if isinstance(value, dict):
        if all(isinstance(k, str) and not k.startswith("__") for k in value):
            return {k: _encode(v) for k, v in value.items()}
        return {"__items__": [[_encode(k), _encode(v)] for k, v in value.items()]}
    if value is None or isinstance(value, (str, int, float)):
        return value
    raise TypeError(f"cannot cache a {type(value).__name__}")


def _decode(value):
    if isinstance(value, list):
        return [_decode(v) for v in value]
    if isinstance(value, dict):
        if list(value) == ["__tuple__"]:
            return tuple(_decode(v) for v in value["__tuple__"])
        if list(value) == ["__items__"]:
            return {_decode(k): _decode(v) for k, v in value["__items__"]}
        return {k: _decode(v) for k, v in value.items()}
    return value


def _payload_digest(encoded):
    """sha256 of the encoded rows as text, with the keys of every object in their order. A
    build writes its form rows as text, so the same values in another order are other rows."""
    return hashlib.sha256(json.dumps(encoded).encode()).hexdigest()


def _valid_verdict(verdict):
    return (
        isinstance(verdict, dict)
        and set(verdict) <= _VERDICT_KEYS
        and verdict.get("status") in _RANK
        and isinstance(verdict.get("reason"), str)
        and isinstance(verdict.get("ranked_by_origami", False), bool)
    )


def _valid_matrix(rows):
    """Whether ``rows`` is a full enumeration, with every candidate in table order, every layout
    of each, and a row summary that follows from its layout verdicts as ``_row`` writes it."""
    table = candidates()
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        return False
    if [row.get("type") for row in rows] != list(table):
        return False
    for row in rows:
        label, verdicts = row["type"], row.get("layouts")
        if not isinstance(verdicts, dict) or tuple(verdicts) != tuple(layouts(label)):
            return False
        if not all(_valid_verdict(verdict) for verdict in verdicts.values()):
            return False
        statuses = [verdict["status"] for verdict in verdicts.values()]
        status = min(statuses, key=_RANK.get)
        first = next(verdict for verdict in verdicts.values() if verdict["status"] == status)
        if (
            row.get("key") != table[label]["key"]
            or row.get("layout") is not None
            or row.get("status") != status
            or row.get("served") is not ("served" in statuses)
            or row.get("reason") != first["reason"]
        ):
            return False
    return True


def _valid_variants(rows):
    """Whether ``rows`` are form rows as ``_variants_of`` writes them, that is of candidate types
    and their layouts, with a status and a reason per layout and none listed twice. Whether
    every form the probe asks is among them depends on the matrix (``_answered``)."""
    table = candidates()
    if not isinstance(rows, list):
        return False
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not (
            _VARIANT_KEYS <= set(row) <= _VARIANT_KEYS | _VARIANT_OPTIONAL
        ):
            return False
        name = (row["type"], row["variant"])
        verdicts, reasons = row["layouts"], row["reasons"]
        if (
            row["type"] not in table
            or name in seen
            or not isinstance(verdicts, dict)
            or not isinstance(reasons, dict)
            or not verdicts
            or not set(verdicts) <= set(layouts(row["type"]))
            or set(reasons) != set(verdicts)
            or not all(status in VARIANT_STATUSES for status in verdicts.values())
            or not all(isinstance(reason, str) and reason for reason in reasons.values())
            or row["status"] != next(s for s in VARIANT_STATUSES if s in verdicts.values())
        ):
            return False
        seen.add(name)
    return True


_VALID = {"matrix": _valid_matrix, "variants": _valid_variants}


def _entry_text(path):
    """The text of the cache entry at ``path``, or None if it is not a regular file. Only a
    regular file is opened and, where the platform can, without waiting, because the open of a
    pipe waits for its writer and a device's for its driver. Raises OSError as for any read,
    and for a path that cannot be examined."""
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            return None
    except (FileNotFoundError, NotADirectoryError):
        pass  # no entry, which the open below reports
    no_wait = getattr(os, "O_NONBLOCK", 0)
    if not no_wait:
        with open(path) as entry:
            return entry.read()
    try:
        fd = os.open(path, os.O_RDONLY | no_wait)
    except BlockingIOError:  # a lease on the file, or data to recall, so wait as a read does
        fd = os.open(path, os.O_RDONLY)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):  # put there since the path was examined
            return None
        os.set_blocking(fd, True)
        with open(fd, closefd=False) as entry:
            return entry.read()
    finally:
        os.close(fd)


def _cache_load(path, kind, key, complete=None):
    """The cached rows at ``path`` for ``key``, or None if the entry is absent, not a regular
    file, stale, altered, or not the full answer a fresh enumeration would give.
    ``complete(rows)`` says whether rows of the right shape are that answer, where it takes
    more than the rows to tell (for form rows, the matrix they are for)."""
    try:
        text = _entry_text(path)
        rows = None if text is None else _record_rows(json.loads(text), kind, key)
    except (OSError, ValueError, TypeError, LookupError, AttributeError):
        return None
    return rows if rows is None or complete is None or complete(rows) else None


def _record_rows(record, kind, key):
    """The rows of a parsed cache record, or None if it is not the full answer for ``key``."""
    if (
        record.get("schema") != CACHE_SCHEMA
        or record.get("kind") != kind
        or record.get("key") != key
        or record.get("rows_sha256") != _payload_digest(record["rows"])
    ):
        return None
    rows = _decode(record["rows"])
    return rows if _VALID[kind](rows) else None


def _entry(path):
    """The text of the cache entry at ``path`` for a reader that takes a prepared entry or
    none. It is that of a regular file (``_entry_text``, which opens nothing else and does not
    wait), or None, also for an entry that is absent, cannot be read or is no text."""
    try:
        return _entry_text(path)
    except (OSError, UnicodeError):
        return None


def _bound(arch, snapshot, key):
    """``(mark, rows)`` of the matrix that the form rows of ``key`` go with for the caller,
    or None without one.

    For a thread that prepares the cache it is the one matrix record its step holds
    (``_hold_matrix``), if that is the entry the key names, which is the record the forms are
    probed from (``_probed_matrix``). For any other caller it is the matrix rows this process
    plans from, read under the caller's own ``snapshot`` (``_snapshot``), not under the
    settings of a later moment."""
    if _pending() is not None:
        base = {name: value for name, value in key.items() if name != "owners"}
        held = getattr(_HELD, "matrix", None)
        if held is None or held[0] != _cache_path(snapshot[0], "matrix", arch, base):
            return None
        return held[2], _decode(json.loads(held[1])["rows"])
    try:
        rows = _matrix(arch, snapshot=snapshot)
        return _payload_digest(_encode(rows)), rows
    except (CoverageError, TypeError):
        return None


def _answered(rows, variant_list):
    """Whether ``variant_list`` holds a verdict for every form ``variants`` probes for the
    matrix ``rows``, that is each form of each layout a type is served in (``_forms_of``)."""
    have = {(row["type"], row["variant"]): row["layouts"] for row in variant_list}
    return all(
        layout in have.get((row["type"], form.name), ())
        for row in rows
        for layout, listed in _forms_of(row).items()
        for form in listed
    )


def _prepared(path, kind, key, bound=None):
    """The rows of the entry at ``path`` as a process that only reads the cache takes them, and
    as ``prepare`` keeps them.

    They are those of ``_cache_load``, from a regular file, with the mark of a prepare step
    (``prepared``, the digest of the rows in the order they were probed, which the rows in the
    file still have) and without a tool failure. Form rows are taken only with the matrix they
    were probed from, and only as a full answer for it. Their record names its mark, which
    must be that of ``bound``, the mark and the rows of the matrix the caller plans from
    (``_bound``), and they hold a verdict for every form the probe asks of those rows
    (``_answered``). None otherwise."""
    found = _marked(path, kind, key, bound)
    return None if found is None else found[0]


_ANY = object()  # for ``_marked``, form rows of whatever matrix their record names


def _marked(path, kind, key, bound=None):
    """``(rows, mark, text)`` of the entry at ``path`` where ``_prepared`` takes it, from
    one read of the file; None otherwise. ``bound`` may be ``_ANY``, for an entry a prepare
    step published beside whatever matrix."""
    data = _entry(path)
    if data is None:
        return None
    try:
        record = json.loads(data)
        mark = record.get("prepared")
        if not isinstance(mark, str) or mark != _payload_digest(record["rows"]):
            return None
        if kind == "variants" and bound is not _ANY:
            if bound is None or record.get("matrix") != bound[0]:
                return None
        rows = _record_rows(record, kind, key)
        if rows is None or _tool_failure(kind, rows):
            return None
        if kind == "variants" and bound is not _ANY and not _answered(bound[1], rows):
            return None  # an empty or a short list has no verdict for a form that matrix asks
        return rows, mark, data
    except (ValueError, TypeError, LookupError, AttributeError):
        return None


def _publish(path, data):
    """Write the entry ``path`` whole, if its directory is the cache that is set and the cache
    may be written. Returns whether it did. Raises OSError if the entry cannot be written."""
    from ...schema import atomic_write

    with _CACHE_LOCK:
        if CACHE_READ_ONLY or path.parent != _cache_dir():
            return False
        if _PREPARER not in (None, threading.get_ident()):
            return False  # a prepare step runs, and it alone publishes
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, data, overwrite=True)
    return True


def _cache_store(path, kind, key, rows):
    """Publish ``rows`` atomically; skip (never fail the caller) when they do not round-trip,
    and always in a cache that is only read. An entry that a prepare step published there
    meanwhile stays, because a build's own in its place would stop every process that only
    reads the cache. For a thread that prepares the cache the record is kept instead, with the
    mark of a prepared entry, and ``prepare`` publishes it once the probes have ended."""
    pending = _pending()
    if pending is None and not cache_writable():
        return
    try:
        encoded = _encode(rows)
        if _decode(json.loads(json.dumps(encoded))) != rows:
            return
        record = {
            "schema": CACHE_SCHEMA,
            "kind": kind,
            "key": key,
            "rows_sha256": _payload_digest(encoded),
            "rows": encoded,
        }
        if pending is not None:
            record["prepared"] = _payload_digest(encoded)
            if kind == "variants":  # with the matrix they were probed from, or not at all
                bound = _bound(key["arch"], (path.parent, False, _LATER), key)
                if bound is None or bound[0] != _HELD.probed_from:
                    return
                record["matrix"] = bound[0]
            data = (json.dumps(record) + "\n").encode()
            pending[path] = (data, record["prepared"])
            if kind == "matrix":
                _hold_matrix(path, data, record["prepared"])
            return
        with _CACHE_LOCK:  # looked at and written in one hold
            if _marked(path, kind, key, _ANY) is None:
                _publish(path, (json.dumps(record) + "\n").encode())
    except (OSError, TypeError, ValueError):
        pass


def _tool_failure(kind, rows):
    """Whether ``rows`` of ``kind`` hold the failure of a tool, which says nothing of the
    target. That is a layout verdict ``error`` of the matrix, or a form left ``unresolved``
    because the assembler could not run (``_variant``) or the probe process died
    (``_isolated``)."""
    if kind == "matrix":
        return any(v["status"] == "error" for row in rows for v in row["layouts"].values())
    failed = ("toolchain: ", _DIED)
    return any(
        isinstance(reason, str) and reason.startswith(failed)
        for row in rows
        for reason in (row.get("reasons") or {}).values()
    )


@stages_module.producer
def _cached(kind, arch, compute, extra=None, snapshot=None, complete=None):
    """``compute()``, or its rows from the cache directory under the key of ``arch`` with
    ``extra`` (what else the rows depend on).

    Form rows that hold a tool failure are not stored. A process that only reads the cache
    computes nothing, and without an entry it can use it raises CoverageError
    (``unprepared``). ``snapshot`` is the settings and the key of the request (``_snapshot``),
    else those of this moment. ``complete`` is as for ``_cache_load``, for a process that may
    probe. Rows it refuses are computed and stored again (a process that only reads the cache,
    and a prepare step, take form rows by ``_marked``, which asks the same of the matrix they
    are bound to)."""
    directory, read_only, key = snapshot = snapshot or _snapshot(arch)
    if key is _LATER:
        key = _cache_key(arch) if directory is not None else None
    what = {"matrix": "problem-type matrix", "variants": "form rows"}.get(kind, kind)
    if key is None:
        if read_only:
            raise CoverageError(
                f"no cache key for {arch} (the generator, the Kintsugi sources or the scorer "
                f"module cannot be read): the {what} cannot be read from the coverage cache "
                f"{directory}, which is read only, and nothing is probed"
            )
        return compute()
    key = dict(key, **(extra or {}))
    path = _cache_path(directory, kind, arch, key)
    if read_only or _PREPARER is not None:
        bound = _bound(arch, snapshot, key) if kind == "variants" else None
        found = _marked(path, kind, key, bound)
        rows = None if found is None else found[0]
        if found is not None:  # a step that prepares the cache holds what it read from here on
            _keep(path, found[1], found[2] if kind == "matrix" else None)
    else:
        rows = _cache_load(path, kind, key, complete)
    if rows is None:
        if read_only:
            raise unprepared(arch, what)
        rows = compute()
        # Stored, a form's tool failure reads as a search that found no kernel and withholds
        # the form from every later build. Left out, the next process probes again, as for the
        # MX cases.
        if not (kind == "variants" and _tool_failure(kind, rows)):
            _cache_store(path, kind, key, rows)
    return rows


def _compute_matrix(arch, progress, workers=1):
    preflight(arch)
    if workers and workers > 1:
        from . import discovery

        return discovery.matrix_rows(arch, workers, _SCORER.get(arch), progress)
    rows = []
    for label in candidates():
        if progress:
            progress(f"checking TensileLite support for {label} on {arch}")
        nn = probe(arch, label, "NN")
        verdicts = {"NN": nn}
        for layout in layouts(label)[1:]:
            verdicts[layout] = (
                dict(nn, layout=layout)
                if nn.get("layout_independent")
                else _other_layout(_inherited(label), probe, arch, label, layout, nn)
            )
        rows.append(_row(label, verdicts))
    return rows


def _shared(kind, memo, arch, compute, progress, extra=None, snapshot=None, complete=None):
    """``memo[arch]``, enumerated once for all callers that ask meanwhile (``discovery.once``)
    and read from or written to the on-disk cache under the key of ``arch`` with ``extra``.
    ``snapshot`` is the settings and the key the request began under (``_snapshot``), else
    those of this moment. ``complete`` is as for ``_cached``.

    A CoverageError is every waiting caller's answer too. An enumeration during which the
    file-read guard refused a read ends in one (``discovery.unrefused``), because a probe
    turns the refusal into a verdict, and such rows are neither kept nor cached."""
    from . import discovery

    # Read once, because the rows are held under what they are read under, key included.
    snapshot = snapshot or _snapshot(arch)

    def produce():
        clean = lambda: discovery.unrefused(compute, f"{kind} of {arch}")  # noqa: E731
        return _cached(kind, arch, clean, extra, snapshot, complete)

    held = _held_as(arch, extra, snapshot)
    return discovery.once(kind, memo, held, produce, progress, CoverageError)


def matrix(arch, progress=None, workers=1):
    """The problem-type matrix of ``arch``, every candidate with its verdicts, in table order.

    ``workers`` above 1 probes in that many processes; the rows are the same for any count.
    It may be a function instead (``discovery.held``), called only if probes have to run."""
    return _matrix(arch, progress, workers)


def _matrix(arch, progress=None, workers=1, snapshot=None):
    """``matrix``, for a request that began under ``snapshot`` (``_snapshot``). The form
    rows of a process that only reads the cache are bound to the matrix it reads under the
    very settings and key they are read under."""

    def compute():
        from . import discovery

        with discovery.held(workers) as count:
            return _compute_matrix(arch, progress, count)

    return _shared("matrix", _MATRIX, arch, compute, progress, snapshot=snapshot)


def mx_matrix(arch, progress=None, workers=None):
    """The MX cases of ``arch`` with their staged verdicts (``mx.matrix``), probed once. A
    process that only reads the cache keeps nothing of them here. ``mx.matrix`` holds what
    it read under the directory and the key it read it with, and answers from that."""
    mx = mx_module()
    if _settings()[1]:
        return mx.matrix(arch, progress=progress, workers=workers)
    if arch not in _MX:
        _MX[arch] = mx.matrix(arch, progress=progress, workers=workers)
    return _MX[arch]


def _probed_matrix(arch, rows):
    """The matrix rows the forms of ``arch`` are probed from.

    They are ``rows``, the process's own or, for a thread that prepares the cache, a copy that
    no other caller holds, of the one record its step holds of the matrix (``_hold_matrix``,
    kept when it was probed or read from the cache). What another caller does to the rows in
    the process's memory, or to what the key is computed from, meanwhile does not reach the
    form probes, and the record of the form rows names that very record (``probed_from``,
    ``_cache_store``)."""
    if _pending() is None:
        return rows
    held = getattr(_HELD, "matrix", None)
    _HELD.probed_from = held[2] if held else None
    if held is None:
        return rows  # not the step's rows, so no form rows of them are kept or published
    return _decode(json.loads(held[1])["rows"])


def variant_rows(arch, progress=None, workers=1):
    """The form rows of ``arch`` (``variants`` of its matrix), computed once for the registered
    owners. ``workers`` is as for ``matrix``."""
    owners = axes.providers()
    if _VARIANT_OWNERS.get(arch, owners) != owners:
        _VARIANTS.pop(arch, None)  # listed for other owners

    def compute():
        from . import discovery

        if progress:
            progress(f"checking the problem-type variants of every supported data type on {arch}")
        rows = _probed_matrix(arch, matrix(arch, progress, workers))
        with discovery.held(workers) as count:
            if count and count > 1:
                return variants(arch, rows, count, progress)
            return variants(arch, rows)

    def answered(rows):
        """Whether cached ``rows`` answer for the matrix a probe here would ask them of."""
        return _answered(matrix(arch, progress, workers), rows)

    extra = {"owners": owners}
    rows = _shared("variants", _VARIANTS, arch, compute, progress, extra, complete=answered)
    _VARIANT_OWNERS[arch] = owners
    return rows


# --- a prepared cache ------------------------------------------------------------------------


def _read_back(probed, read):
    """Whether ``read``, an entry as a later process reads it, is ``probed``, that is equal in
    the cache's own encoding, where a tuple is no list, with every object's keys in one order."""
    try:
        return read is not None and json.dumps(_encode(read)) == json.dumps(_encode(probed))
    except TypeError:
        return False


def _stamp(arch, fresh=False):
    """What the entries of ``arch`` are stored under, that is the cache key, the form owners
    and the key of the MX entries. With ``fresh`` every part of the key is computed again, not
    taken from what the process kept (``_fresh_key``). Raises CoverageError without a key."""
    if fresh:
        _fresh_key()
    key = _cache_key(arch)
    if key is None:
        raise CoverageError(
            f"no cache key for {arch}: the generator, the Kintsugi sources or the scorer "
            "module cannot be read"
        )
    mx = mx_module()
    labels = mx.labels()
    return key, axes.providers(), mx._cache_file(arch, labels[0])[1] if labels else None


def _places(arch, labels, fresh=False):
    """``(stamp, {name: (path, key)})``, with ``_stamp`` of the moment (``fresh`` as there) and
    where the entries of ``arch`` lie in the cache directory that is set. The names are
    ``matrix``, ``variants`` (the form rows) and ``mx <label>`` of each of ``labels``."""
    directory = _cache_dir()
    key, owners, _ = stamp = _stamp(arch, fresh)
    full = dict(key, owners=owners)
    mx = mx_module()
    places = {
        "matrix": (_cache_path(directory, "matrix", arch, key), key),
        "variants": (_cache_path(directory, "variants", arch, full), full),
    }
    places.update((f"mx {label}", mx._cache_file(arch, label)) for label in labels)
    return stamp, places


def lacking(arch):
    """What the cache directory lacks of ``arch`` for a process that only reads it.

    These are the names of the entries that have no file under this process's key (the
    problem-type matrix, the form rows, the MX cases of a type). No entry is opened. One that
    is there and is no prepare step's stops the reader that meets it (``unprepared``). Raises
    CoverageError without a cache key."""
    _, places = _places(arch, mx_module().labels())
    words = {"matrix": "the problem-type matrix", "variants": "the form rows"}
    return [
        words.get(name) or f"the MX cases of {name[3:]}"
        for name, (path, _) in places.items()
        if path is None or not path.is_file()
    ]


_PREPARING = threading.Lock()  # one ``prepare`` at a time in a process
_SPENT = set()  # architectures this process prepared, or tried to (once in a process)


def prepare(arch, workers=1, progress=None, mx_workers=None):
    """Probe ``arch`` and publish what the cache directory does not hold yet as a prepare step
    publishes it, for the processes that will only read it. That is the matrix, the form rows
    and the MX cases of every type.

    The step starts from nothing this process kept of ``arch`` (``_forget``), so it probes
    with the toolchain, and under the key, of that moment. The cache settings are pinned while
    it runs (``pinned``). Nothing is written while the target is probed, by any thread of the
    process. The step holds each record in memory, taken at the point where a build would
    have stored the rows or where they were read from the cache, before they can be reached
    through the process's memory, and a thread other than the step's own stores nothing. The
    form rows are probed from the step's own copy of the matrix record, and their record
    names that matrix by its mark.

    The records are published once the probes have ended and three checks pass, in this
    order. The cache settings, the key and the form owners are those the probes started under
    (the key computed again from the files, not from what the process kept). The rows this
    process holds are still the ones of the step's records. The guard active here has refused
    no read. Nothing is read between the key's computation and the first write, and the checks
    that follow it compare what the step holds in memory. Each entry is written whole, under
    its final name, marked as a prepare step's (``prepared``), and the form rows only with
    their matrix, published in this step or read. Nothing is ever removed. Each entry is then
    read back as a process that only reads the cache takes it. Returns ``{"arch",
    "directory", "entries", "complete"}``. An entry is ``{"name", "file", "rows", "state"}``
    with one of these states.

    - ``kept`` means the cache held it as a prepare step published it (not probed again).
    - ``written`` means published in this step, also in place of an entry that is no prepare
      step's.
    - ``failed`` means not published. Its rows hold a tool failure, which is no fact about the
      target, or they are form rows probed from a matrix that holds one (they are probed in
      the layouts it serves).
    - ``missing`` means not published or not readable. That covers rows that do not survive
      the encoding, a directory that cannot be written, form rows without their matrix, and
      rows that are not the step's own (another thread of the process probed them meanwhile).
    - ``differs`` means it reads back, but not as the rows this process holds.

    ``complete`` means every entry is kept or written, so a process that only reads this cache
    finds each of them. ``workers`` is the number of processes that probe the types and the
    forms at one time. ``mx_workers`` is that of the MX cases. Omitted, it is as many as a
    build starts for them (``mx.matrix``) and no more than ``workers``. When one of its probe
    processes fails, what the others checked is still counted in the guard's record
    (``mx.matrix``).

    Raises CoverageError, and publishes nothing, in these cases. A compiler launcher is set
    (``shares.LAUNCHERS``; the key does not hold it, and no share is built with one). There is
    no cache directory this process may write, or no key for ``arch``. Another ``prepare``
    runs in this process. The process has prepared ``arch`` before, or tried to (prepare in a
    new process). The guard refused a read, or the key, the form owners, the cache settings or
    the rows in this process's memory changed, while it probed.

    Raises CoverageError after the entries were published, which stay as they were probed,
    when the guard refused a read while they were written and read back, and when the key is
    another one once they are there (the cache lies inside what the key is computed from).
    What this process keeps of ``arch`` is forgotten after a refused read.
    """
    global _PREPARER
    from .shares import LAUNCHERS

    launchers = [name for name in LAUNCHERS if os.environ.get(name, "").strip()]
    if launchers:
        raise CoverageError(
            f"{', '.join(launchers)} is set: the cache is prepared without a compiler "
            "launcher, a program of the host that the cache key does not hold. What it "
            "answers in the assembler's place would be planned from by every build that "
            "reads the cache"
        )
    if not _PREPARING.acquire(blocking=False):
        raise CoverageError(
            "another prepare step runs in this process: one at a time, each in a new process"
        )
    try:
        with contextlib.ExitStack() as held:
            # In one hold, so an entry that is being written is written first, and no call
            # changes the settings between the step's start and their pin.
            why = f"a prepare step probes {arch} into the cache that was set when it began"
            with _CACHE_LOCK:
                _PREPARER = threading.get_ident()
                held.enter_context(pinned(why))
            return _prepare(arch, workers, progress, mx_workers)
    finally:
        with _CACHE_LOCK:
            _PREPARER = None
        _PREPARING.release()


def _prepare(arch, workers, progress, mx_workers):
    from . import guard as guard_module

    mx = mx_module()
    directory, read_only = _settings()
    if directory is None or read_only:
        raise CoverageError("prepare needs a cache directory that this process may write")
    if arch in _SPENT:
        raise CoverageError(
            f"this process has prepared {arch} before, or tried to: prepare in a new "
            "process, so that what is published is what one process probed"
        )
    _SPENT.add(arch)
    active = guard_module.active()
    clean = len(active.violations) if active is not None else 0

    def refused():
        return active.violations[clean:] if active is not None else []

    def unpublished(why):
        return CoverageError(f"{why}: nothing is published")

    _forget(arch)  # what the process kept of it may be another environment's
    # Nothing is written while the target is probed. The step holds what it probes and reads.
    _HELD.pending, _HELD.kept = pending, kept = {}, {}
    _HELD.matrix = _HELD.probed_from = None
    try:
        stamp = _stamp(arch)
        probed = {"matrix": matrix(arch, progress, workers)}
        probed["variants"] = variant_rows(arch, progress, workers)
        # The MX cases run in as many processes as a build starts for them, within ``workers``.
        usual = int(os.environ.get(mx.WORKERS_ENV) or (os.cpu_count() or 2) // 3)
        scaled_workers = mx_workers or max(1, min(workers or 1, usual))
        for label, found in mx_matrix(arch, progress, scaled_workers).items():
            probed[f"mx {label}"] = found
        scaled = [name for name in probed if name.startswith("mx ")]
        again, places = _places(arch, [name[3:] for name in scaled], fresh=True)

        def own(name):
            """``(bytes or None, mark)`` of the record of ``name`` the step holds, or None."""
            return pending.get(places[name][0]) or kept.get(places[name][0])

        def held(name):
            """Whether the rows this process holds of ``name`` are still those of the record
            the step holds of them. Rows that are not the step's (no record) are not
            published, whatever they are."""
            record = own(name)
            if record is None:
                return True
            try:
                rows = probed[name]
                mark = mx._digest(*rows) if name in scaled else _payload_digest(_encode(rows))
            except (TypeError, ValueError):
                return False
            return mark == record[1]

        def failing(name):
            """Whether the record the step holds of ``name`` holds a tool failure. An entry
            it read holds none (``_marked``, ``mx._read``). Rows without a record are never
            published, and for the report the rows in the process's memory say."""
            record, rows = own(name), probed[name][0] if name in scaled else probed[name]
            if record is not None:
                if record[0] is None:
                    return False
                document = json.loads(record[0])
                rows = mx._unpack(document)[0] if name in scaled else _decode(document["rows"])
            if name in scaled:
                return any(row["status"] == "error" for row in rows)
            return _tool_failure(name, rows)

        def taken(name):
            """The entry of ``name`` as the cache holds it for a reader, or None."""
            path, key = places[name]
            if name in scaled:
                return mx._read(path, key, name[3:], True)
            held = own("matrix")
            bound = (held[1], _decode(json.loads(held[0])["rows"])) if held else None
            return _prepared(path, name, key, bound)

        with _CACHE_LOCK:  # the settings stay as they are checked here until the last entry
            if _settings() != (directory, False):
                raise unpublished(f"the cache settings changed while {arch} was probed")
            if (
                again != stamp
                or any(places[name][1] != stamp[2] for name in scaled)
                or not set(pending) | set(kept) <= {path for path, _ in places.values()}
            ):
                raise unpublished(
                    f"the cache key or the form owners of {arch} changed while it was probed"
                )
            changed = [name for name in probed if not held(name)]
            if changed:
                raise unpublished(
                    f"rows of {arch} were changed in this process while it was probed "
                    f"({', '.join(changed[:3])})"
                )
            # A tool failure is no fact about the target, so neither such rows are published
            # nor the form rows that were probed from a matrix with one. It is looked for
            # in the step's own records, which no other caller holds. The rows in the
            # process's memory were compared above, and can be changed after that.
            failed = {name for name in probed if failing(name)}
            if "matrix" in failed and places["variants"][0] in pending:
                failed.add("variants")
            for name in failed:
                pending.pop(places[name][0], None)
            # The guard is asked last. Every check above compared what the step holds in
            # memory, and the key was computed again before them. Nothing is read from
            # here to the first write.
            if refused():
                raise unpublished(
                    f"the file-read guard refused a read while {arch} was probed "
                    f"({refused()[0].get('path')})"
                )
            unwritten = set()
            for path, (data, _) in pending.items():  # the matrix first, then the form rows
                if path == places["variants"][0] and places["matrix"][0] in unwritten:
                    continue  # no form rows without their matrix
                try:
                    if not _publish(path, data):
                        unwritten.add(path)  # the settings are others, so it reads back as missing
                except OSError:
                    unwritten.add(path)  # it reads back as missing
        entries = []
        for name, rows in probed.items():
            path, read = places[name][0], taken(name)
            if name in failed:
                state = "failed"
            elif read is None:
                state = "missing"
            elif not _read_back(rows, read):
                state = "differs"
            else:
                state = "written" if path in pending else "kept"
            count = len(rows[0] if name in scaled else rows)
            entries.append({"name": name, "file": path.name, "rows": count, "state": state})
        after = _stamp(arch, fresh=True)  # read before the guard is asked again
        if refused():
            raise CoverageError(
                f"the file-read guard refused a read while the entries of {arch} were "
                f"published and read back ({refused()[0].get('path')}): they stay as they "
                "were probed, and the session that prepared them is not a clean one"
            )
        if after != stamp:
            raise CoverageError(
                f"the cache key of {arch} is another one now that its entries are published "
                f"in {directory}: the directory lies inside what the key is computed from "
                "(the Kintsugi sources, the generator), and no reader will find them there. "
                "Prepare a cache that lies elsewhere"
            )
        return {
            "arch": arch,
            "directory": str(directory),
            "entries": entries,
            "complete": all(entry["state"] in ("kept", "written") for entry in entries),
        }
    finally:
        _HELD.pending = _HELD.kept = _HELD.matrix = _HELD.probed_from = None
        if refused():  # a probe may have turned the refusal into a verdict
            _forget(arch)


# --- jobs ----------------------------------------------------------------------------------


def _job(record):
    """The job record in ``record``, which is one or the answer of an MCP job that holds one
    (``result``), under the current names (``names.current``)."""
    return names.current("job", record.get("result", record) if isinstance(record, dict) else None)


def load_job(record, job_dir=None):
    """``(libraries, scope, out_dir, notes)`` of a zero-shot job record; JobError if malformed.

    ``scope`` is None for an architecture-wide job, else its requested labels. Schema 1 labels
    are translated to problem types (``LEGACY_LABELS``); schema 1 has no scope, so it is gated
    against the whole architecture. The job's MX libraries (``mx_libraries``, rows that name
    their ``mx`` case) follow the base ones.
    """
    job = _job(record)
    if not isinstance(job, dict) or job.get("source") != "zero-shot":
        raise JobError("not a zero-shot job record")
    schema = job.get("schema")
    if schema not in JOB_SCHEMAS:
        raise JobError(f"unknown job schema {schema!r}; expected one of {JOB_SCHEMAS}")
    libraries = job.get("libraries")
    extra = job.get("mx_libraries") or []
    if not isinstance(libraries, list) or not all(
        isinstance(r, dict) and isinstance(r.get("type"), str) and isinstance(r.get("layout"), str)
        for r in [*libraries, *(extra if isinstance(extra, list) else [None])]
    ):
        raise JobError("'libraries' must be a list of {type, layout, outcome, logic_file} records")
    if not all(isinstance(r.get("mx"), str) for r in extra) or any(r.get("mx") for r in libraries):
        raise JobError("'mx_libraries' rows name their MX case; 'libraries' rows name none")
    notes = []
    if schema == JOB_SCHEMAS[0]:
        unknown = sorted({r["type"] for r in libraries} - set(LEGACY_LABELS))
        if unknown:
            raise JobError(f"schema 1 labels without a translation: {unknown}")
        libraries = [dict(r, type=LEGACY_LABELS[r["type"]]) for r in libraries]
        extra = []
        notes.append(
            "schema 1 job: labels translated by LEGACY_LABELS; no scope recorded, so it is gated against the whole architecture"
        )
        scope = None
        audit = (job.get("file_read_audit") or {}).get("audit_dir")
        out_dir = str(Path(audit).parent) if audit else None
    else:
        recorded = job.get("scope")
        if (
            not isinstance(recorded, dict)
            or not recorded.get("types")
            or not all(isinstance(t, str) for t in recorded["types"])
        ):
            raise JobError("the job records no scope (scope.types): cannot tell what it must cover")
        scope = None if recorded.get("all_types") else set(recorded["types"])
        out_dir = job.get("out_dir")
    if not out_dir:
        raise JobError("the job records no output directory")
    out_dir = Path(out_dir).resolve()
    if job_dir is not None and not out_dir.is_relative_to(Path(job_dir).resolve()):
        raise JobError(f"the job's output directory {out_dir} is outside {job_dir}")
    return libraries + list(extra), scope, out_dir, notes


def job_forms(record):
    """The ``form_selection`` a job record's scope names, or None."""
    job = _job(record)
    scope = job.get("scope") if isinstance(job, dict) else None
    return form_selection(scope.get("variants")) if isinstance(scope, dict) else None


def job_mx_cases(record):
    """The MX restriction a job record's scope names (``mx.scope_cases``), or None; JobError
    if it is not two lists of case ids, or not the one its effective request records."""
    absent = object()  # a key that is there and null is not a key that is not there
    job = _job(record)
    scope = job.get("scope") if isinstance(job, dict) else None
    found = scope.get("mx_cases", absent) if isinstance(scope, dict) else absent
    stated = isinstance(job, dict) and "effective_request" in job
    effective = job["effective_request"] if stated else None
    if stated and not isinstance(effective, dict):
        raise JobError("effective_request must be an object")
    # A job built from a request records the restriction in both, or in neither.
    if stated and effective.get("mx_cases", absent) != found:
        raise JobError("scope.mx_cases is not the effective request's mx_cases")
    if found is absent:
        return None
    if (
        not isinstance(found, dict)
        or set(found) != {"required", "excluded"}
        or not all(isinstance(names, list) for names in found.values())
        or not all(isinstance(name, str) for names in found.values() for name in names)
    ):
        raise JobError("scope.mx_cases must be {required: [case ids], excluded: [case ids]}")
    return found


def _header(path):
    """``(ArchitectureName, ProblemType)`` of a logic YAML, reading only its header."""
    import yaml

    lines = []
    with open(path) as handle:
        for line in handle:
            if line.startswith(("DefaultSolution:", "Solutions:")):
                break
            lines.append(line)
    head = yaml.safe_load("".join(lines)) or {}
    return head.get("ArchitectureName"), head.get("ProblemType") or {}


def _attached(arch, label, layout, attached, requested):
    """``(fields, why)``, the fields of required epilogue features a library record claims,
    each of a feature the job required and with the value the target's shipped evidence gives
    that feature for the library's types; ``why`` names the first that is not."""
    from . import always_on
    from . import oracle as oracle_module

    if not attached:
        return {}, None
    try:
        request = axes.state(oracle_module.problem_type(label, layout, False))
    except (KeyError, ValueError) as error:
        return {}, f"unknown problem type {label}: {error}"
    requested = [name for name in always_on.PATTERNS if name in (requested or ())]
    planned = always_on.plan(arch, always_on.type_key(request), requested)
    allowed = {f: v for fields in planned["fields"].values() for f, v in fields.items()}
    for name, value in attached.items():
        pattern = next((p for p, fields in always_on.PATTERNS.items() if name in fields), None)
        if pattern is None:
            return {}, f"{name} is not a field a required epilogue feature sets"
        if pattern not in requested:
            return {}, f"{name} attached but not requested by the job's required settings"
        if name not in allowed or allowed[name] != value:
            why = planned["refused"].get(pattern) or f"shipped evidence sets {planned['fields']}"
            return {}, f"{name}={value!r} attached against the evidence: {why}"
    return dict(attached), None


def artifact_problem(arch, label, layout, path, out_dir, attached=None, requested=()):
    """None if ``path`` is a logic file in ``out_dir`` of (arch, label, layout), else why not.

    The header must read, to TensileLite, as the problem type of the label and layout in
    every key (``axes.header_problem``); ``label`` may name a form. ``attached`` is the
    ProblemType fields that attaching the required epilogue features wrote on the library.
    Each must be a field of a feature the job ``requested``, with the value the shipped evidence
    carries for the library's types (``_attached``); scaling there is then the type's
    epilogue, not a scaled form."""
    if not path:
        return "no logic file"
    path = Path(path).resolve()
    if not path.is_relative_to(out_dir):
        return f"logic file outside the job's directory: {path}"
    if not path.is_file():
        return f"logic file missing: {path}"
    try:
        found_arch, ptype = _header(path)
    except Exception as error:  # noqa: BLE001 - an unreadable file is not a library
        return f"unreadable logic file {path}: {error}"[:300]
    try:
        fields, why = _attached(arch, label, layout, attached, requested)
        if why:
            return f"logic file {path.name}: {why}"[:300]
        wrong = axes.header_problem(label, layout, ptype, fields)
    except axes.Unclassified as error:
        return str(error)[:300]
    if found_arch != arch or wrong:
        return f"logic file {path.name} is not {arch} {label} {layout}: arch {found_arch}, {wrong}"[
            :300
        ]
    return None


# --- parses made beside a loop -------------------------------------------------------------
#
# The gate and the freeze of a job spend nearly all their time parsing the libraries' logic
# files, one after the other. Each of those loops reads a file and parses what it read. In
# a build of the driver's command line (``beside``, ``checking``) such a loop reads up to a
# bounded number of items ahead of the item it judges (``window``), and what it read for
# each is parsed meanwhile by a check process. Every file is read by the loop itself, as
# often and in the same order as without check processes. Every item is judged in its turn,
# with the parse of what was read for it. An error of a read is raised at its item's turn
# and nothing is read after it. Anywhere else the loops read and parse item by item.

# What a loop reads itself before check processes are asked of a budget. They take about
# as long to start as that much parsing takes (a logic file of a real library is larger).
POOLED_BYTES = 1 << 18
# The first Python whose process pool cannot wait for ever on what it was sending a process
# that died; on an older one no check process is started.
POOLED_PYTHON = (3, 12)
# Frames of recursion kept back from a check process. Its parse has no more depth than the
# loop has left where its body would parse the same data itself, a few frames from where
# the data is handed out and the parse taken.
RESERVE = 32
# What a pipe usually holds. A pool is started only where a new pipe holds that much and
# what a new process is sent at its start (the interpreter's path and arguments) takes less
# than half of it, because that is written to a pipe before the process can be known to read it.
PIPE_BYTES = 1 << 16
# What a process's last message to its pool takes in the pool's pipe, at most. A pool has no
# more processes than the smallest pipe (one page) holds such messages, so none waits to send
# its own while the pool waits for it to exit.
EXIT_BYTES = 32
MOST = 4096 // EXIT_BYTES
_STATED = threading.local()  # ``beside``, ``checking`` and an open ``window`` of this thread


@contextlib.contextmanager
def beside():
    """Within the block, on this thread, a build may have the logic files of its gate and
    its freeze parsed beside those loops (``checking``). The driver's command line says so
    for its build; a build an MCP server runs does not, and parses in place."""
    before = getattr(_STATED, "beside", False)
    _STATED.beside = True
    try:
        yield
    finally:
        _STATED.beside = before


@contextlib.contextmanager
def checking(workers, cancelled=None):
    """State the check processes of a loop that reads ahead (``window``), within the block, on
    this thread and where ``beside`` allows it.

    ``workers`` is how many (used at once), or a budget's ``slots`` (any ``claim(most)`` that
    returns such a claim), which gives processes on the slots it grants, asked for once the
    loop has read ``POOLED_BYTES`` bytes or characters. None means none. ``cancelled`` is the
    job's flag, read at each item; once it is true the processes are let go and every parse
    is made in place."""
    before = getattr(_STATED, "stated", None)
    allowed = workers is not None and getattr(_STATED, "beside", False)
    _STATED.stated = (workers, cancelled) if allowed else None
    try:
        yield
    finally:
        _STATED.stated = before


def stated():
    """Whether check processes are stated on this thread (``beside`` and ``checking``)."""
    return getattr(_STATED, "stated", None) is not None


@contextlib.contextmanager
def window(parse, most):
    """Within the block, the ``_Window`` of a loop that reads ahead of the item it judges,
    for the generator that does the loop's reading. ``parse`` is what the loop makes of the
    data it reads, a function of that data alone. ``most`` is how many items it may read.

    The generator reads an item with the loop's own statements, tells the window what it
    read (``reading``, ``add``, or ``hold`` for an error of the read, after which it reads no
    more), yields ``next()`` while the window is ``full``, and at the end what is left. An
    item is ``(state, made)``. ``made`` is ``()``, and the loop's body parses the data
    itself, or ``(parse(data),)`` as a check process made it. The window holds one item
    without check processes, so the loop reads and judges item by item; with them (stated
    on this thread by ``checking``) one item per process, so the reading runs that far
    ahead, in the items' order.

    A check process (spawned, CPU only) is guarded with the rules of the guard active here
    while it parses, and what its guard checked comes back with the parse and is counted
    here; it opens no file of the job. Check processes run only while this process parses
    as a new process does (``_fingerprint``, asked of the first one). A parse is used only
    if it is the one this process would make. It is not used if it raised, is not plain
    (``_plain``), was made with more recursion depth than is left here, if its guard refused
    anything, if its process died or was interrupted, or the job is cancelled. Leaving the
    block asks nothing more of the processes and waits for the parses being made; none is
    ended. A pool that fails while a parse it was handed has not reported, and one that ends
    after a parse ended in its process without its report (an interrupt outside the
    parse), leave a refusal for each of its processes in the session's audit
    (``UNREPORTED``).
    """
    found = _Window(parse, most)
    try:
        yield found
    finally:
        found.close()


def _depth():
    """The number of frames on this thread's stack."""
    frame, depth = sys._getframe(), 0
    while frame is not None:
        frame, depth = frame.f_back, depth + 1
    return depth


def _pipe_bytes():
    """The bytes a new pipe of this process holds (4096 where that cannot be asked, 0 where
    there is no pipe to ask)."""
    try:
        import fcntl

        reader, writer = os.pipe()
    except (ImportError, OSError):
        return 0
    try:
        return fcntl.fcntl(writer, fcntl.F_GETPIPE_SZ)
    except (AttributeError, OSError):
        return 4096
    finally:
        os.close(reader)
        os.close(writer)


def _sent_at_start():
    """An estimate of what every new process is sent when it starts, the bytes of the
    interpreter's path and arguments. As much as a pipe if they cannot be measured."""
    try:
        return sum(len(os.fsencode(os.fspath(item))) for item in (*sys.path, *sys.argv))
    except Exception:  # noqa: BLE001 - something that is no path
        return PIPE_BYTES


def poolable():
    """Whether this process may start check processes at all. That depends on its Python, its
    pipes and what a new process is sent at its start, and it may not where it has the signal
    a pool ends its processes with ignored or blocked, which a new process inherits."""
    import signal

    try:
        blocked = signal.SIGTERM in signal.pthread_sigmask(signal.SIG_BLOCK, ())
        ignored = signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
    except (AttributeError, OSError, ValueError):
        return False
    fits = _pipe_bytes() >= PIPE_BYTES and _sent_at_start() < PIPE_BYTES // 2
    return sys.version_info >= POOLED_PYTHON and fits and not blocked and not ignored


class _Unverifiable(Exception):
    """Something of a YAML loader is not PyYAML's own, so no parse is compared with it."""


_CODES = {}  # the id of a code object -> (the code object, the digest of what it does)


def _described(value, seen=(), native=False):
    """``value``, a part of a YAML loader, as text that is the same in every process that
    has the same part, in its order.

    Raises ``_Unverifiable`` for what cannot be told apart that way. That is a function that
    is not a function of a PyYAML module (with that module's names, and with what it closes
    over), a class that is not PyYAML's or a builtin, a container of another type than the
    builtin ones, or an object of another kind. With ``native``, ``value`` is held by a class
    itself, where what the interpreter or libyaml provides is told by its name."""
    import types

    kind = type(value)
    if value is None or kind in (str, bytes, int, float, bool):
        return repr(value)
    if id(value) in seen:
        raise _Unverifiable(kind.__name__)
    seen = (*seen, id(value))
    if kind in (staticmethod, classmethod):
        return f"{kind.__name__} {_described(value.__func__, seen)}"
    if kind is types.FunctionType:
        module = sys.modules.get(value.__module__ or "")
        own = str(value.__module__).split(".")[0] == "yaml"
        if not own or module is None or value.__globals__ is not vars(module):
            raise _Unverifiable(value.__qualname__)
        code = value.__code__
        if id(code) not in _CODES:
            _CODES[id(code)] = code, hashlib.sha256(_coded(code).encode()).hexdigest()
        cells = tuple(cell.cell_contents for cell in value.__closure__ or ())
        bound = _described((value.__defaults__, value.__kwdefaults__, cells), seen)
        return f"function {value.__module__}.{value.__qualname__} {_CODES[id(code)][1]} {bound}"
    if kind in (list, tuple):
        return f"{kind.__name__} [{', '.join(_described(item, seen) for item in value)}]"
    if kind is dict:
        items = ((_described(key, seen), _described(item, seen)) for key, item in value.items())
        return f"dict [{', '.join(f'{key}: {item}' for key, item in items)}]"
    if kind in (set, frozenset):
        return f"{kind.__name__} {sorted(_described(item, seen) for item in value)}"
    if kind is re.Pattern:
        return f"pattern {value.pattern!r} {value.flags}"
    if isinstance(value, type):
        # A class of PyYAML or a builtin one, as its module holds it under its name.
        found = sys.modules.get(str(value.__module__))
        for name in str(value.__qualname__).split("."):
            found = getattr(found, name, None)
        if found is not value or str(value.__module__).split(".")[0] not in ("yaml", "builtins"):
            raise _Unverifiable(f"{value.__module__}.{value.__qualname__}")
        return f"class {value.__module__}.{value.__qualname__}"
    if kind is property:
        return f"property {_described((value.fget, value.fset, value.fdel), seen)}"
    provided = (
        types.BuiltinFunctionType,
        types.MethodDescriptorType,
        types.WrapperDescriptorType,
        types.GetSetDescriptorType,
        types.MemberDescriptorType,
        types.ClassMethodDescriptorType,
    )
    if native and (kind in provided or kind.__name__ in ("cython_function_or_method", "PyCapsule")):
        return f"native {kind.__name__} {getattr(value, '__name__', '')}"
    raise _Unverifiable(kind.__name__)


def _coded(code):
    """What a code object does, as text of its instructions, names and constants, with the
    code it nests."""
    consts = [
        (
            _coded(const)
            if hasattr(const, "co_code")
            else str(sorted(map(repr, const))) if isinstance(const, frozenset) else repr(const)
        )
        for const in code.co_consts
    ]
    names = code.co_names, code.co_varnames, code.co_freevars, code.co_argcount
    return f"{code.co_code.hex()} {names} {consts}"


def _parser():
    """What a parse depends on besides its data.

    That is the interpreter, its limit on the digits of an integer and its text mode, PyYAML
    and libyaml, ``yaml.load`` and ``yaml.safe_load``, and the safe loaders, each as every
    class it is made of holds it (the code of each function and each table with its entries,
    in their order). Raises ``_Unverifiable`` for a loader that holds anything but PyYAML's
    own functions and classes and plain data, with the name of what it is. What a function of
    PyYAML finds under the names it uses is not told."""
    import locale

    import yaml

    parts = [_described(yaml.load), _described(yaml.safe_load)]
    for loader in (yaml.SafeLoader, getattr(yaml, "CSafeLoader", None)):
        for owner in loader.__mro__[:-1] if loader is not None else ():
            parts.append(_described(owner))
            for name, value in vars(owner).items():
                try:
                    parts.append(f"{name} {_described(value, native=True)}")
                except _Unverifiable as error:
                    raise _Unverifiable(f"{owner.__qualname__}.{name}: {error}") from None
        parts.append("-")
    native = getattr(sys.modules.get("yaml._yaml"), "get_version_string", None)
    digits = getattr(sys, "get_int_max_str_digits", None)
    return (
        sys.version,
        sys.flags.utf8_mode,
        locale.getpreferredencoding(False),
        digits() if digits else None,
        yaml.__version__,
        native() if native else None,
        hashlib.sha256("\n".join(parts).encode()).hexdigest(),
    )


def _fingerprint():
    """``_parser()``, or None where the parser cannot be told. A parse made under another
    fingerprint, or under none, is not used."""
    try:
        return _parser()
    except Exception:  # noqa: BLE001 - what cannot be inspected cannot be compared
        return None


def _plain(value):
    """Whether pickling gives ``value`` back as it is, to every reader. That holds for lists,
    tuples and dicts of text, bytes, integers, booleans, None and floats that are numbers,
    which pickle writes itself. A set comes back in another order, a NaN as another object,
    and anything else (a date) as whatever is registered to reduce it, so such a parse is
    made in place."""
    scalars = (str, bytes, int, bool, type(None))
    seen, left = set(), [value]
    while left:
        item = left.pop()
        kind = type(item)
        if kind is float:
            if item != item:
                return False
        elif kind in (list, tuple, dict):
            if id(item) not in seen:
                seen.add(id(item))
                left.extend(item)
                if kind is dict:
                    left.extend(item.values())
        elif kind not in scalars:
            return False
    return True


def _begin():
    """A check process's first call. It makes the process CPU only, with one thread for each
    math library, and tells its parser once (``_fingerprint``). That loads what telling it
    takes here, where no guard is on, which is PyYAML, which a new process has not loaded,
    and ``locale`` where the interpreter's own start has not. The guard of a parse then
    reports what the parse opens, and not PyYAML's files with the first parse of each
    process."""
    from . import budget

    os.environ.setdefault("HIP_VISIBLE_DEVICES", "-1")
    budget.limit_threads()
    _fingerprint()


def _answer(rules, parse, data, room):
    """In a check process, ``(answer, audit)`` of one parse.

    ``answer`` is ``(fingerprint, pickled parse)`` of ``data``, parsed with at most ``room``
    frames of recursion. It is None, and the loop parses in place, if this process's parser
    cannot be told or is another one after the parse than before it (``_fingerprint``), if
    the parse raised or is not plain (``_plain``), or if this process was interrupted
    meanwhile. ``audit`` is what this process's guard, on for the parse under ``rules``,
    checked meanwhile. It goes back whatever ended the parse."""
    import pickle

    from . import guard

    active = guard.LibraryFree.recorded(*rules) if rules else guard.LibraryFree()
    answer, limit = None, sys.getrecursionlimit()
    with active:
        try:
            before = _fingerprint()
            if before is not None:
                sys.setrecursionlimit(_depth() + room)
                try:
                    value = parse(data)
                finally:
                    sys.setrecursionlimit(limit)
                if _fingerprint() == before and _plain(value):
                    answer = before, pickle.dumps(value)
        except BaseException:  # noqa: BLE001 - an error is raised where the loop parses
            answer = None  # an interrupt of this process ends its parse, not its report
    audit = {
        "pid": os.getpid(),
        "events": active.events,
        "paths": sorted(active.accessed),
        "violations": list(active.violations),
    }
    return answer, audit


def _nothing():
    """Does nothing in a check process. Handing it out makes the pool look at its processes."""


def _unsent(future):
    """Whether the call of ``future`` never reached a check process, because it was cancelled
    or the pool could not send it (pickle cannot write its parse function or data). The
    error of that was raised in this process and has its traceback; an error a check
    process sent back, and the one a pool sets when a process died, have none here."""
    if future.cancelled():
        return True
    error = future.exception() if future.done() else None
    return error is not None and error.__traceback__ is not None


# What the session's audit holds for a process of a pool that failed while a parse it was
# handed had not reported. A guard checked that parse, and what it checked did not come back.
UNREPORTED = {
    "event": "check",
    "path": None,
    "reason": "a check process ended without reporting what it checked",
}


class _Window:
    """What a loop has read and not yet judged, in its order, and the check processes that
    parse it meanwhile on the slots stated on this thread (``window``)."""

    def __init__(self, parse, most):
        workers, cancelled = getattr(_STATED, "stated", None) or (None, None)
        self.parse, self.workers, self.cancelled = parse, workers, cancelled
        self.left = most  # items the loop may still read
        self.nested = getattr(_STATED, "running", False)
        _STATED.running = True
        self.items = collections.deque()  # (state, future, error) of the items read
        self.read = 0  # bytes or characters the loop has read so far
        # Processes are asked for once; never by a loop inside a loop, or with none stated.
        self.asked = workers is None or self.nested
        self.over = False  # the job is cancelled or a process died, so nothing more is taken
        self.pool, self.count = None, 0  # the processes, while parses are made beside
        self.stock = None  # how a new process tells its parser (``_fingerprint``)
        self.guard, self.rules = None, None  # the guard active here, and its rules
        self.held = contextlib.ExitStack()  # the budget's claim
        # future -> the room of its parse, None for a call with nothing to do, or "parser" for
        # the call that gives ``self.stock``
        self.pending = {}
        self.answers = {}  # future -> (room, the answer's fingerprint, pickled parse)
        self.started = {}  # pid -> process, of the processes that are in the session's audit
        self.counted = {}  # pid -> the paths of the process the session's audit has counted
        self.unreported = 0  # parses handed out whose guard has not reported what it checked

    def __len__(self):
        return len(self.items)

    def usable(self):
        """Whether a parse of a check process can be taken, that is processes run and this
        process's parser is the one a new process has."""
        return self.pool is not None and self.stock is not None and _fingerprint() == self.stock

    def pooled(self):
        """Whether what the loop reads is parsed beside it. The check processes are let go
        once this process's parser is not a new process's."""
        if self.stopped():
            return False
        if self.pool is not None and not self.usable():
            self.end()
        return self.pool is not None

    def full(self):
        """Whether the oldest item is to be judged before another is read."""
        return len(self.items) >= (self.count if self.pool is not None else 1)

    def reading(self, size):
        """The loop reads ``size`` bytes or characters for its next item. Check processes
        are asked for once it has read ``POOLED_BYTES`` (at once for a stated count)."""
        self.read += size
        if not callable(self.workers) or self.read >= POOLED_BYTES:
            self.ask()

    def ask(self):
        """Ask for the check processes, if they have not been asked for."""
        if not self.asked:
            self.asked = True
            if not self.stopped():
                self.start()

    def add(self, state, data=None):
        """Add an item the loop has read, with ``state`` for its judgement and ``data``, what
        a check process parses of it meanwhile (None for nothing)."""
        self.left -= 1
        self.items.append((state, self.hand(data), None))

    def hold(self, error):
        """Hold the ``error`` of a failed read, to be raised when its item's turn comes."""
        self.items.append((None, None, error))

    def next(self):
        """``(state, made)`` of the oldest item read; an error held for it is raised."""
        state, future, error = self.items.popleft()
        if error is not None:
            raise error
        return state, self.made(future)

    def start(self):
        """Claim slots, start the processes and ask one how a new process tells its
        parser. A claim that fails is raised; a host that cannot give what a pool needs
        leaves the loop without one."""
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        from . import guard

        most = self.left
        if most < 2 or not poolable():
            return
        workers = self.workers
        if callable(workers):
            workers = self.held.enter_context(workers(min(most, MOST)))
        count = min(int(workers or 0), most, MOST)
        if count > 1 and not self.stopped():  # the job may be cancelled while a claim waits
            active = guard.active()
            try:
                self.pool = ProcessPoolExecutor(
                    max_workers=count,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_begin,
                )
            except Exception:  # noqa: BLE001 - the host cannot give what a pool needs
                self.pool = None
            else:
                self.count, self.guard = count, active
                self.rules = (active.denied, active.allowed) if active is not None else None
                self.submit("parser", _fingerprint)
                while self.pool is not None and "parser" in self.pending.values():
                    self.wait()
                self.pooled()
        if self.pool is None:
            self.held.close()

    def stopped(self):
        """Whether nothing more is handed out or taken, because a process died or the job's
        flag is set, on which the processes are let go."""
        if not self.over and self.cancelled is not None and self.cancelled():
            self.over = True
            self.end()
        return self.over

    def submit(self, asked, function, *given):
        """Hand the pool a call; its future, or None if the pool failed on it. Every
        process the pool has started by then is in the session's audit, as not complete.
        The interpreter's pool queues a call before it starts a process for it. A call
        it holds although it then failed is kept, and what that call reports by the
        pool's end is counted like any other parse's (``fail``). A call the pool does not
        hold by then is not found, and stays unreported."""
        number = getattr(self.pool, "_queue_count", None)  # the pool's number of this call
        try:
            future = self.pool.submit(function, *given)
        except Exception as error:  # noqa: BLE001 - no process could start, or one died
            queued = getattr(self.pool, "_pending_work_items", None) or {}
            held = getattr(queued.get(number), "future", None)
            if held is not None:
                self.pending[held] = asked
            self.fail(error)
            return None
        self.pending[future] = asked
        self.note(self.pool)
        return future

    def hand(self, data):
        """Hand ``data`` to a check process. Returns the future of its parse, or None (the
        loop's body parses it in place)."""
        if data is None or not self.pooled():
            return None
        room = sys.getrecursionlimit() - _depth() - RESERVE
        if room < 1:
            return None
        self.unreported += 1  # before the call, because the pool may hold it although it fails
        return self.submit(room, _answer, self.rules, self.parse, data, room)

    def note(self, pool):
        """Have every process ``pool`` has started in the session's audit, as not complete
        until the pool has ended in order and the process with it."""
        for pid, process in dict(getattr(pool, "_processes", None) or {}).items():
            if pid not in self.started:
                self.started[pid] = process
                if self.guard is not None:
                    self.guard.absorb(pid, 0, [], [], complete=False)

    def audited(self, future):
        """Count what the guard of a parse that is done checked, each path once for its
        process; the parse's answer, or None."""
        answer, audit = future.result()
        if self.guard is not None:
            counted = self.counted.setdefault(audit["pid"], set())
            paths = [path for path in audit["paths"] if path not in counted]
            counted.update(paths)
            self.guard.absorb(audit["pid"], audit["events"], paths, audit["violations"])
        self.unreported -= 1  # once it is counted; an audit that could not be counted is missing
        return None if audit["violations"] else answer

    def collect(self):
        """Keep the answers of the parses that are done, each with its process's audit.
        A parse that ended in its process with an error in place of its answer (the
        process was interrupted outside the parse) stays unreported. The loop parses it
        in place, and the refusal is left when the pool ends (``end``, ``fail``)."""
        from concurrent.futures.process import BrokenProcessPool

        for future in [future for future in self.pending if future.done()]:
            if self.pool is None:
                return
            if not future.cancelled() and isinstance(future.exception(), BrokenProcessPool):
                self.fail(future.exception())
                return
            asked = self.pending.pop(future)
            if _unsent(future) and asked not in (None, "parser"):
                self.unreported -= 1  # it never reached a process
            if future.cancelled() or future.exception() is not None or asked is None:
                continue
            if asked == "parser":
                self.stock = future.result()
            else:
                answer = self.audited(future)
                if answer is not None:
                    self.answers[future] = (asked, *answer)

    def poke(self):
        """Hand the pool nothing to do, unless that is under way. It looks at its processes
        only when something reaches it, and may not be watching the one it started last."""
        if None not in self.pending.values():
            self.submit(None, _nothing)

    def wait(self):
        """Wait up to a second for a parse being made, and collect what is done."""
        from concurrent.futures import FIRST_COMPLETED, wait

        if not wait(self.pending, 1.0, FIRST_COMPLETED).done and self.pool is not None:
            self.poke()
        self.collect()

    def made(self, future):
        """``(parse,)`` where a check process made the parse of ``future`` and it is the
        one this process would make; else ``()``."""
        import pickle

        if future is None or self.stopped():
            return ()
        self.collect()
        while self.pool is not None and future in self.pending and not self.stopped():
            self.wait()
        answer = self.answers.pop(future, None)
        if answer is None or self.stopped():
            return ()
        room, fingerprint, pickled = answer
        # The parser is a new process's in the check process and, still, here; ``RESERVE``
        # covers the frames from here to where the body would parse.
        if fingerprint != self.stock or not self.usable():
            return ()
        if room > sys.getrecursionlimit() - _depth():
            return ()
        try:
            return (pickle.loads(pickled),)  # nosec B301 - made by a process of this loop
        except Exception:  # noqa: BLE001 - no parse here: it is made in place
            return ()

    def fail(self, error):
        """A process died, or none could start, so nothing more is asked or taken of the
        pool. What the parses that are done by the pool's end checked is still counted.
        If a parse that was handed out has not reported by then, a process of the pool
        may have checked it. Each process is then recorded in the session's audit with such
        a refusal, so that audit is not clean. What the pool's own end raises changes
        nothing for the loop."""
        pool, self.pool, self.over = self.pool, None, True
        waiting, self.pending = self.pending, {}
        self.answers.clear()
        self.note(pool)
        try:
            pool.shutdown(wait=True, cancel_futures=True)
        except Exception:  # noqa: BLE001 - the host is out of something
            pass
        for future, asked in waiting.items():
            if asked is None or asked == "parser":
                continue
            try:
                if _unsent(future):
                    self.unreported -= 1  # it never reached a process
                elif future.done() and future.exception() is None:
                    self.audited(future)
            except Exception:  # noqa: BLE001 - nothing of it can be counted
                pass
        if self.guard is not None and self.unreported > 0:
            for pid in self.started:
                self.guard.absorb(pid, 0, [], [dict(UNREPORTED)])
        self.forget()
        self.held.close()

    def forget(self):
        """Let go of the processes and close what they held open here."""
        for process in self.started.values():
            try:
                process.close()
            except Exception:  # noqa: BLE001 - not a process that can be closed
                pass
        self.started = {}

    def end(self):
        """Let the processes go. Ask nothing more of them, wait for the parses they are
        making, give the slots back. A process that has ended in order is then complete in
        the session's audit, unless a parse that was handed out ended without its report.
        In that case each process keeps the refusal ``fail`` leaves, and none is complete."""
        if self.pool is None:
            return
        for future in [future for future in self.pending if future.cancel()]:
            if self.pending.pop(future) not in (None, "parser"):
                self.unreported -= 1  # it never reached a process
        self.collect()
        while self.pool is not None and self.pending:
            self.wait()
        if self.over:  # a cancelled job takes nothing more
            self.answers.clear()
        if self.pool is None:  # a process died meanwhile and ``fail`` has ended the pool
            return
        pool, self.pool = self.pool, None
        try:
            pool.shutdown(wait=True)
            for pid, process in self.started.items():
                if self.guard is None:
                    continue
                if self.unreported > 0:
                    self.guard.absorb(pid, 0, [], [dict(UNREPORTED)])
                elif process.exitcode == 0:
                    self.guard.absorb(pid, 0, [], [], complete=True)
        finally:
            self.forget()
            self.held.close()

    def close(self):
        """Leave the loop, letting its processes go and giving its slots back."""
        _STATED.running = self.nested
        self.end()
        self.held.close()


# --- the report ----------------------------------------------------------------------------


def _count(rows, status):
    return sum(row["status"] == status for row in rows)


def _axes_report():
    """The classification of every ProblemType key, with counts and each key that is not
    enumerated with its reason and evidence."""
    try:
        table = axes.summary()
    except axes.Unclassified as error:
        return {"unclassified": str(error)}
    except ImportError as error:  # without the generator nothing can be gated either
        return {"unavailable": f"TensileLite is not importable: {error}"}
    return {
        "source": "TensileLite Problem._defaultProblemType, classified in zeroshot/axes.py",
        "counts": {kind: len(keys) for kind, keys in table.items()},
        "enumerated": {key: entry["group"] for key, entry in table["enumerated"].items()},
        **{kind: table[kind] for kind in ("fixed", "excluded", "delegated")},
    }


def _variant_counts(rows):
    """Pairs of ``rows`` per status, and per class and status."""
    counts = dict.fromkeys(VARIANT_STATUSES, 0)
    classes = {}
    for row in rows:
        for status, _ in variant_pairs(row).values():
            counts[status] = counts.get(status, 0) + 1
            per = classes.setdefault(row.get("class", "unclassified"), {})
            per[status] = per.get(status, 0) + 1
    return {"counts": counts, "classes": classes}


def _missing_forms(rows, variant_list):
    """The ``{type, variant, layout, class}`` of every expected form (``axes.forms`` of each
    served layout of ``rows``) that ``variant_list`` has no verdict for."""
    table = candidates()
    have = {(row["type"], row["variant"]): row["layouts"] for row in variant_list}
    return [
        {"type": row["type"], "variant": form.name, "layout": layout, "class": form.cls}
        for row in rows
        if row["type"] in table
        for layout, verdict in row["layouts"].items()
        if verdict["status"] == "served"
        for form in axes.forms(row["type"], layout)
        if layout not in have.get((row["type"], form.name), ())
    ]


def _admitted(accepted):
    """A function ``admitted(row, layout)`` that gives the label of a library the gate accepted
    (``{(type, layout): logic file}``), of the form's own type and layout, that admits the
    form under the runtime's predicates, or None."""
    from . import oracle as oracle_module

    headers = accepted_headers(
        {"type": label, "layout": layout, "outcome": "built", "logic_file": logic}
        for (label, layout), logic in accepted.items()
    )

    def admitted(row, layout):
        candidates_ = headers.get((row["type"], layout))
        if not candidates_ or "label" not in row:
            return None
        try:
            request = axes.state(oracle_module.problem_type(row["label"], layout, False))
        except (KeyError, ValueError):
            return None
        return next((k for k, v in candidates_.items() if axes.admits(v, request)), None)

    return admitted


# Why what a row leaves out is listed as unverified when the row states no verdict on its
# floor as a job writes one. Such a row has no verdict, or holds something else in the place
# of the verdict or of its reasons.
UNJUDGED_FLOOR = (
    "size domain: the row states no verdict on its floor as a job writes one (floor_verified "
    "true and no floor_failures, or floor_failures as a list of reasons): what the floor "
    "leaves out is not established"
)


def _floor_reasons(lib):
    """None for a row that states its floor verified exactly as ``driver._summary`` writes
    it, with ``floor_verified`` true and no ``floor_failures`` at all. Else why it is not,
    which is the row's failures where they are a list of reasons that is not empty, or that
    the row states no verdict."""
    if lib.get("floor_verified") is True and "floor_failures" not in lib:
        return None
    failures = lib.get("floor_failures")
    if type(failures) is list and failures and all(type(why) is str for why in failures):
        return failures
    return [UNJUDGED_FLOOR]


def no_kernel(libraries, verified=True):
    """Per accepted library of a job (its summary rows), the sizes the hipBLASLt API accepts
    and no kernel serves. That is what its size domain leaves out, each with the predicate
    every kernel TensileLite derives for the library fails there and the generator's reason.

    Only the libraries whose row states that the floor of the domain is verified are listed,
    in the one form ``driver._summary`` writes that (``_floor_reasons``), so what they leave
    out is established. ``verified`` false lists every other library with such sizes instead,
    each with its ``reasons``, which are the row's ``floor_failures`` (a kernel derived below
    the floor, a published type the floor was not asked of, a record that does not vouch for
    the floor), or that the row states no verdict. What such a domain leaves out may have a
    kernel."""
    listed = []
    for lib in libraries:
        if lib.get("outcome") != "built" or not lib.get("no_kernel"):
            continue
        reasons = _floor_reasons(lib)
        if (reasons is None) == verified:
            listed.append(
                {
                    "type": lib.get("type"),
                    "layout": lib.get("layout"),
                    **({"mx": lib["mx"]} if lib.get("mx") else {}),
                    "sizes": lib["no_kernel"],
                    **({} if verified else {"reasons": reasons}),
                }
            )
    return listed


def report(
    arch,
    rows=None,
    libraries=None,
    types=None,
    out_dir=None,
    notes=(),
    variant_list=None,
    always_on=None,
    forms=None,
    mx_rows=None,
    mx_cases=None,
):
    """The coverage report of ``arch``; with a job's ``libraries``, the gate verdict too.

    ``types`` narrows the scope to some labels. Its failing verdicts and required libraries
    are those of the scope, and ``architecture_complete`` still says whether the whole matrix
    is. With ``libraries``, ``out_dir`` is the job's directory, and every accepted logic file
    must be in it and record its (arch, type, layout). ``variant_list`` (``variant_rows``)
    adds the forms. Without it they are not probed and the architecture is not complete.
    ``forms`` (``form_selection``) are those the job's scope names, and each one with a
    kernel, of a type in scope, needs an accepted library that admits it. ``mx_rows``
    (``mx_matrix``) are the MX cases, which the report and the gate always include. They are
    probed here when omitted, as ``rows`` are. ``mx_cases`` is the MX restriction of the job's
    scope (``mx.scope_cases``). The cases it excludes are outside the gate, and the
    architecture is then not complete.
    """
    always_on = names.current("required_settings", always_on)
    mx_rows = mx_matrix(arch) if mx_rows is None else mx_rows
    rows = matrix(arch) if rows is None else rows
    if types is not None:
        types = set(types)
    pairs = [(row, layout, v) for row in rows for layout, v in row["layouts"].items()]
    scoped_pairs = [p for p in pairs if types is None or p[0]["type"] in types]

    def listed(status, source):
        return [
            {"type": row["type"], "layout": layout, "reason": v.get("reason", "")}
            for row, layout, v in source
            if v["status"] == status
        ]

    served = [row["type"] for row in rows if row["served"]]
    result = {
        "schema": SCHEMA,
        "arch": arch,
        "kind": "probe" if libraries is None else "gate",
        # A restriction that leaves MX cases out is a subset of the architecture too.
        "scope": (
            "architecture" if types is None and not (mx_cases or {}).get("excluded") else "subset"
        ),
        "source": "TensileLite Problem._validGEMMTypes x layouts, probed on the target",
        "candidates": len(rows),
        "pairs": len(pairs),
        "served": served,
        "gaps": listed("gap", pairs),
        "inconclusive": listed("inconclusive", pairs),
        "errors": listed("error", pairs),
        "excluded": [
            {
                "type": row["type"],
                "key": row["key"],
                "layouts": sorted(row["layouts"]),
                "reason": row["reason"],
            }
            for row in rows
            if row["status"] == "excluded"
        ],
        "axes": _axes_report(),
        "required": [
            [row["type"], layout] for row, layout, v in scoped_pairs if v["status"] == "served"
        ],
    }
    if types is not None:
        result["requested"] = sorted(types)
    failing = [p for p in pairs if p[2]["status"] in FAILING]
    reasons = [
        f"{v['status']}: {row['type']} {layout}: {v.get('reason', '')}"[:400]
        for row, layout, v in scoped_pairs
        if v["status"] in FAILING
    ]
    if types is not None:
        by_type = {row["type"]: row for row in rows}
        for label in sorted(types):
            row = by_type.get(label)
            if row is None or not row["served"]:
                why = row["reason"] if row else "not a candidate problem type"
                reasons.append(f"requested but not served: {label}: {why}"[:400])
    accepted, problems, outcomes = {}, {}, {}
    selection = form_selection(forms)
    if libraries is not None:
        for lib in libraries:
            if lib.get("outcome") != "built" or lib.get("mx"):
                continue
            pair = (lib.get("type"), lib.get("layout"))
            why = (
                artifact_problem(
                    arch,
                    pair[0],
                    pair[1],
                    lib.get("logic_file"),
                    out_dir,
                    (lib.get("required_settings") or {}).get("fields"),
                    (always_on or {}).get("epilogue") or (),
                )
                if out_dir is not None and known(pair[0])
                else (
                    "no job directory to check the logic file in"
                    if out_dir is None
                    else f"unknown problem type {pair[0]}"
                )
            )
            if why is None and lib.get("logic_file") in accepted.values():
                why = f"logic file shared with another library: {lib.get('logic_file')}"
            if why is None:
                accepted[pair] = lib.get("logic_file")
            else:
                problems[pair] = why
        outcomes.update(
            {
                (r.get("type"), r.get("layout")): r.get("outcome")
                for r in libraries
                if not r.get("mx")
            }
        )
        result["covered"] = [pair for pair in result["required"] if tuple(pair) in accepted]
        result["uncovered"] = [
            {
                "type": t,
                "layout": l,
                "outcome": outcomes.get((t, l), "not built"),
                **({"problem": problems[(t, l)]} if (t, l) in problems else {}),
            }
            for t, l in result["required"]
            if (t, l) not in accepted
        ]
        reasons += [
            f"uncovered: {u['type']} {u['layout']}"
            + (f": {u['problem']}" if "problem" in u else "")
            for u in result["uncovered"]
        ]
        if not result["required"]:
            reasons.append("the job's scope requires no library: nothing was gated")
        without = no_kernel(libraries)
        if without:  # information only, because a size TensileLite has no kernel for fails nothing
            result["no_kernel"] = without
        # Kept apart, because a floor that is not verified establishes nothing. Its failed
        # certificate fails the job's verdict, not the gate, since the pair has its library.
        unverified = no_kernel(libraries, verified=False)
        if unverified:
            result["no_kernel_unverified"] = unverified
    if "unclassified" in result["axes"]:
        reasons.append(result["axes"]["unclassified"])
    incomplete = [f"{v['status']}: {row['type']} {layout}" for row, layout, v in failing]
    incomplete += [
        result["axes"][k] for k in ("unclassified", "unavailable") if k in result["axes"]
    ]
    if variant_list is None:
        incomplete.append("forms not probed: ask for the variants")
        if selection:
            reasons.append("the job's scope names forms, and the forms were not probed")
    else:
        chosen = [v for v in variant_list if types is None or v["type"] in types]
        result["variants"] = {
            "scope": VARIANT_SCOPE,
            "combinations": axes.COMBINATIONS,
            "rows": chosen,
            **_variant_counts(chosen),
        }
        admitted = _admitted(accepted)
        if selection:
            wanted = [
                (row, layout)
                for row in chosen
                for layout, (status, _) in variant_pairs(row).items()
                if status == "scoped" and selected(selection, row)
            ]
            named = {row["class"] for row, _ in wanted} | {row["variant"] for row, _ in wanted}
            unsupported = [
                name for name in selection["classes"] + selection["forms"] if name not in named
            ]
            reasons += [
                f"requested form not supported by any type in scope: {name}" for name in unsupported
            ]
            result["forms"] = {"requested": selection, "required": len(wanted)}
            if libraries is not None:
                # The libraries that serve the forms, timed like the base ones.
                serving = {}
                for row, layout in wanted:
                    server = admitted(row, layout)
                    if server:
                        serving.setdefault((server, layout), []).append(row["label"])
                result["forms"]["libraries"] = [
                    {"type": label, "layout": layout, "serves": served}
                    for (label, layout), served in serving.items()
                ]
                result["covered"] += [
                    [label, layout]
                    for label, layout in serving
                    if [label, layout] not in result["covered"]
                ]
                missing = [
                    {
                        "type": row["label"],
                        "layout": layout,
                        "outcome": outcomes.get((row["label"], layout), "not built"),
                        **(
                            {"problem": problems[(row["label"], layout)]}
                            if (row["label"], layout) in problems
                            else {}
                        ),
                    }
                    for row, layout in wanted
                    if not admitted(row, layout)
                ]
                result["forms"].update(covered=len(wanted) - len(missing), uncovered=missing)
                reasons += [
                    f"uncovered form: {u['type']} {u['layout']}: "
                    + u.get("problem", f"{u['outcome']}; no built library admits it")
                    for u in missing
                ]
        unserved = [
            {"type": row["type"], "variant": row.get("variant", ""), "layout": layout}
            for row in variant_list
            for layout, (status, _) in variant_pairs(row).items()
            if status == "scoped" and not admitted(row, layout)
        ]
        result["variants"]["unserved"] = {
            "count": len(unserved),
            "examples": unserved[:20],
            "reason": (
                "a kernel assembles for the form, and no built library of the job admits it"
                if libraries is not None
                else "a kernel assembles for the form; a probe has no library to admit it"
            )
            + ("; a job builds the forms its variants name" if FORMS_BUILT else ""),
        }
        if unserved:
            incomplete.append(f"{len(unserved)} supported forms without a library")
        # The rows are evidence only if they are every expected form, each with a reason.
        triples = [
            ({"type": row["type"], "variant": row["variant"], "layout": layout}, *verdict)
            for row in variant_list
            for layout, verdict in variant_pairs(row).items()
        ]
        classes = {(row["type"], row["variant"]): row.get("class") for row in variant_list}
        try:
            missing = _missing_forms(rows, variant_list)
            for item in missing:
                classes[(item["type"], item["variant"])] = item.pop("class")
        except (ImportError, axes.Unclassified) as error:
            missing = []
            incomplete.append(f"forms not reconciled with the classification: {error}"[:300])
            if selection:
                reasons.append("the job's forms were not reconciled with the classification")
        for name, found, why in (
            ("missing", missing, "expected forms without a probe verdict"),
            (
                "unreasoned",
                [item for item, _, reason in triples if not reason],
                "form verdicts without a reason",
            ),
            (
                "unresolved",
                [item for item, status, _ in triples if status == "unresolved"],
                "forms unresolved: no kernel assembled in the probe's search and nothing "
                "refused them",
            ),
        ):
            result["variants"][name] = {"count": len(found), "examples": found[:20]}
            if found:
                incomplete.append(f"{len(found)} {why}")
            if selection:
                # The job's own forms. Without a verdict or a reason there is no evidence
                # that the job built what it could; an unresolved one is reported.
                mine = [
                    item
                    for item in found
                    if (types is None or item["type"] in types)
                    and (
                        selection["all"]
                        or item["variant"] in selection["forms"]
                        or classes.get((item["type"], item["variant"])) in selection["classes"]
                    )
                ]
                result["forms"][name] = len(mine)
                if mine and name != "unresolved":
                    shown = ", ".join(f"{i['type']}+{i['variant']} {i['layout']}" for i in mine[:3])
                    reasons.append(f"{len(mine)} selected {why}: {shown}"[:400])
    result["mx"] = mx_module().section(
        arch, mx_rows, libraries, types, out_dir, always_on, cases=mx_cases
    )
    reasons += result["mx"].pop("reasons")
    if mx_cases is not None:
        # A recorded restriction is the job's only if it is that of the cases gated here.
        try:
            mx_module().scope_cases(mx_rows, types, mx_cases)
        except ValueError as error:
            reasons.append(
                f"MX scope: the job's recorded MX cases are not those of the MX matrix: {error}"
            )
        excluded = mx_cases.get("excluded") if isinstance(mx_cases, dict) else None
        incomplete.append(
            f"the job's scope restricts its MX cases ({len(excluded or ())} excluded)"
        )
    if not result["mx"]["complete"]:
        failing = sum(result["mx"]["counts"][status] for status in FAILING)
        incomplete.append(f"{failing} MX cases are gaps, inconclusive or errors (see mx)")
    result["architecture_complete"] = not incomplete
    result["incomplete"] = incomplete
    result["notes"] = list(notes)
    result["passes"] = not reasons
    result["reasons"] = reasons
    result["counts"] = {
        "served": len(served),
        **{status: _count(rows, status) for status in ("gap", "inconclusive", "excluded", "error")},
        "required_libraries": len(result["required"]),
        **(
            {"covered": len(result["covered"]), "uncovered": len(result["uncovered"])}
            if libraries is not None
            else {}
        ),
    }
    if "forms" in result:
        result["counts"]["required_forms"] = result["forms"]["required"]
        if "uncovered" in result["forms"]:
            result["counts"]["covered_forms"] = result["forms"]["covered"]
            result["counts"]["uncovered_forms"] = len(result["forms"]["uncovered"])
    return result


def some(number, noun, plural=None):
    """A count with its noun in the number that fits (``1 library``, ``2 libraries``)."""
    return f"{number} {noun if number == 1 else plural or noun + 's'}"


def headline(arch, result):
    """The first line the command prints of a report.

    It says what was checked, the data types of the architecture by status, for the scope the
    libraries it requires with how many are built and missing, the same for the variants it
    names, counted per transpose, and whether the check passed. Every count of the report is
    in the line. One without words here is printed by its name, and one the report lacks is
    left out."""
    counts = dict(result["counts"])
    if result["kind"] == "probe":
        what = "support check (no job)"
    else:
        what = f"problem-type coverage check of the job ({result['scope']})"

    def worded(words):
        return ", ".join(
            f"{counts.pop(name)} {word}" for name, word in words.items() if name in counts
        )

    statuses = worded(STATUS_WORDS)
    parts = []
    if "required_libraries" in counts:
        required = counts.pop("required_libraries")
        text = f"{some(required, 'library', 'libraries')} required in scope"
        built = worded({"covered": "built", "uncovered": "missing"})
        # A library that only serves a variant of the scope is counted as built too.
        note = " (with the libraries of variants)" if "required_forms" in counts else ""
        parts.append(text + (f", {built}{note}" if built else ""))
    if "required_forms" in counts:
        required = counts.pop("required_forms")
        text = f"{some(required, 'variant and transpose pair')} required in scope"
        covered = worded({"covered_forms": "covered", "uncovered_forms": "missing"})
        parts.append(text + (f", {covered}" if covered else ""))
    parts += [f"{name} {count}" for name, count in counts.items()]
    return (
        f"{arch} {what}: {some(result['candidates'], 'data type')} of the architecture"
        + (f" ({statuses})" if statuses else "")
        + "".join(f"; {part}" for part in parts)
        + f": {'PASS' if result['passes'] else 'FAIL'}"
    )


# The label a reason or an incomplete item of a report starts with, as a printed line says it.
LABEL_WORDS = {
    **{status: STATUS_WORDS[status] for status in FAILING},
    "uncovered": "no built library",
    "uncovered form": "no built library for the variant",
    "requested but not served": "requested but not supported",
    "forms not probed": "variants not checked",
}


def said(text):
    """A reason or an incomplete item of a report as a line says it, with its leading label in the
    printed word. The report keeps its own text."""
    label, colon, rest = text.partition(": ")
    return f"{LABEL_WORDS[label]}: {rest}" if colon and label in LABEL_WORDS else text


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m kintsugi.advisor.zeroshot.coverage",
        description="List an architecture's GEMM problem types with what TensileLite supports "
        "(the support check), and with a job, check that the job built a library for each one "
        "in its scope (the problem-type coverage check). Exit 0 when the check passes, 1 when "
        "it fails (the lines after the first say why), 2 when the support check cannot run or "
        "the job is malformed.",
    )
    parser.add_argument("--arch", required=True)
    parser.add_argument("--job", help="zero-shot-job.json or build-result.json of a job to check")
    parser.add_argument("--output", help="write the report as JSON here")
    parser.add_argument(
        "--variants",
        action="store_true",
        help="also check the problem-type variants of every supported data type (slow)",
    )
    parser.add_argument("--workers", type=int, default=1, help="processes of the support check")
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="print the status of every problem type"
    )
    parser.add_argument(
        "--coverage-cache",
        metavar="DIR",
        help=f"keep the support check's results here (env {CACHE_ENV})",
    )
    args = parser.parse_args(argv)
    if args.coverage_cache:
        set_cache_dir(args.coverage_cache)
    libraries = scope = out_dir = forms = mx_cases = None
    notes = []
    try:
        if args.job:
            with open(args.job) as handle:
                record = json.load(handle)
            job = _job(record)
            if not isinstance(job, dict) or job.get("arch") != args.arch:
                raise JobError(
                    f"--job is for {job.get('arch') if isinstance(job, dict) else None}, not {args.arch}"
                )
            libraries, scope, out_dir, notes = load_job(record, Path(args.job).parent)
            forms = job_forms(record)
            mx_cases = job_mx_cases(record)
        probed = args.variants or forms
        matrix(args.arch, workers=args.workers)  # memoized for the report and the listing
        result = report(
            args.arch,
            libraries=libraries,
            types=scope,
            out_dir=out_dir,
            notes=notes,
            variant_list=variant_rows(args.arch, workers=args.workers) if probed else None,
            forms=forms,
            always_on=job.get("required_settings") if args.job else None,
            mx_cases=mx_cases,
        )
    except (CoverageError, OSError, ValueError) as error:
        print(f"coverage: {error}", file=sys.stderr)
        return 2
    text = json.dumps(result, indent=1)
    if args.output:
        with open(args.output, "w") as handle:
            handle.write(text + "\n")
    print(headline(args.arch, result))
    if "mx" in result:
        print("  " + mx_module().summary(result["mx"]))
    for note in result["notes"]:
        print(f"  note: {note}")
    if args.verbose:
        for row in matrix(args.arch):
            for layout, v in row["layouts"].items():
                word = STATUS_WORDS.get(v["status"], v["status"])
                print(f"  {word:14} {row['type']} {layout}: {v.get('reason', '')}"[:300])
        for v in (result.get("variants") or {}).get("rows", []):
            for layout, (status, reason) in variant_pairs(v).items():
                print(f"  variant {status:11} {v['type']}+{v['variant']} {layout}: {reason}"[:300])
    for item in result["incomplete"]:
        print(f"  architecture incomplete: {said(item)}")
    for reason in result["reasons"]:
        print(f"  {said(reason)}")
    return 0 if result["passes"] else 1


def _mx_forms(label, layout):
    """The forms the MX stage report hands to the generic form probe (``mx.forms``)."""
    return mx_module().forms(label, layout)


axes.register_owner("mx", _mx_forms)


if __name__ == "__main__":
    # Run the importable module, not this copy of it. Discovery and its probe processes use
    # that one, and its preflight answer and error types must be the ones they see.
    from kintsugi.advisor.zeroshot import coverage as importable

    sys.exit(importable.main())
