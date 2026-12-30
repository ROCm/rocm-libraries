# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Origami's ranking of a library's kernels at a size, as the hipBLASLt runtime computes it.

At run time an Origami (Prediction) library ranks its kernels with ``origami::rank_configs`` and
launches the first one in that order that its selection filter admits. ``RuntimeScorer`` asks
the scorer's native module (built with ``origami-score``) for the same latency, the same order
and the same pick, so a library chosen here is selected from in the same way at run time.

The scorer is Origami's ``edit_delta`` scorer (``shared/origami/edit_delta``). It is a
separate Origami change that Kintsugi depends on.

The ranking runs on a device and under a launch policy, both taken from the scorer:

- the device is a *profile*, Origami's hardware table for the architecture, built by Origami's
  own factory from a device record (``profile``). The scorer names the architectures
  (``architectures``) and says why one has no profile (``probe_native``);
- the policy is what hipBLASLt passes into ranking with the problem. That is the
  uniform-summation-order request (the device record states the handle's default), the CU
  target and the Stream-K scheduling mode.

A kernel reaches the scorer as the host loads it, through TensileLite's own conversion of the
stored solution (``loader_record``).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ...native import (
    ACCUMULATION,
    MODULE,
    extension,
    extension_file,
    is_type_field,
    module_directory,
)

# The binding generation the synthesis needs. It has device profiles with the launch policy,
# loader records, rank_picks, selection_refusals, TensileLite's type table, and MX block sizes
# that count the free extent of the scale tile.
RANK_PARITY = 6
# The entry points of the scorer module that this module calls.
ENTRY_POINTS = (
    "architectures",
    "data_types",
    "instructions",
    "profile",
    "rank_inputs",
    "rank_latency",
    "rank_order",
    "rank_picks",
    "selection_refusals",
)
# A JSON file of device records for the target (one record, a list, or {"devices": [...]}).
DEVICE_ENV = "KINTSUGI_DEVICE_PROPERTIES"
# What a caller of hipBLASLt sets per handle or per problem, and the scorer ranks under.
POLICY_FIELDS = ("uniform_summation_order", "num_cus", "stream_k_scheduling_mode")

# Refusals of the host's uniformSummationOrderLaunchObstacle that selection never gives, by the
# host's token, with the reason. Every other token is one the scorer's selection_refusals
# returns; a test holds both lists against the host's source.
ORDER_REFUSALS_NOT_AT_SELECTION = {
    "SynchronizerNull": "launch only: selection calls with requireSynchronizer false",
    "ResolvedStaggerU": "calculateAutoStaggerU sets StaggerU to 0 under the order",
    "HardwareNotAMDGPU": "the device is a HIP AMD GPU",
    "RocRollerStreamKBatch": "rocRoller kernels only",
    "RocRollerStreamKGrid": "rocRoller kernels only",
    "RocRollerStreamKSplit": "rocRoller kernels only",
    "CustomKernel": "handwritten custom kernels only",
    "CompiledInStaggerU": "handwritten custom kernels only",
}


def native_module(executable=None):
    """The ``_origami_edit_delta`` module beside the ``origami-score`` executable.

    Raises ValueError when the executable or a module with device profiles is missing.
    """
    name = executable or os.environ.get("KINTSUGI_SCORER", "origami-score")
    found = shutil.which(name)
    if not found:
        raise ValueError(f"{name} is not installed: build origami-score and set KINTSUGI_SCORER")
    path = extension_file(module_directory(found))
    if path is None:
        raise ValueError(f"no {MODULE} module beside {found}")
    return _load(str(path)), str(path)


def _load(path):
    """The module at ``path`` (one copy per process).

    Raises ValueError for a module of an older binding generation, and for one that lacks an
    entry point used here.
    """
    module = extension(path, MODULE)
    generation = getattr(module, "RANK_PARITY", 0)
    if generation < RANK_PARITY:
        raise ValueError(
            f"{path} is binding generation {generation} (RANK_PARITY) and synthesis needs "
            f"generation {RANK_PARITY}: rebuild origami-score from shared/origami"
        )
    missing = [name for name in ENTRY_POINTS if not hasattr(module, name)]
    if missing:
        raise ValueError(
            f"{path} does not define {', '.join(missing)}: rebuild origami-score from "
            "shared/origami"
        )
    return module


def architectures(executable=None):
    """Every architecture Origami's hardware table names, as the scorer module reports them."""
    module, _ = native_module(executable)
    return [str(name) for name in module.architectures()]


# --- data types ------------------------------------------------------------------------------

MX_BLOCKS = ("MXBlockA", "MXBlockB")
# The free extent of each block's scale tile. The runtime gives the ranking the block times
# this extent (setOrigamiMXBlockSizes of Tensile/UtilsOrigami.hpp).
MX_BLOCK_FREE = ("MXBlockFreeA", "MXBlockFreeB")
# MX fields Origami's problem has no input for, and what that means for a score.
MX_NOT_MODELLED = {
    "DataTypeMXSA": "the scale type of A is not an input of the model",
    "DataTypeMXSB": "the scale type of B is not an input of the model",
    "MXScaleFormat": "the scale layout (swizzle) is not costed",
}
# What ``capability`` says of a block size the ranking is given when no probe size shows a
# latency that differs with and without it.
MX_BLOCK_NOT_COSTED = "given to the ranking, but no probe size shows a latency that changes with it"
# The sizes ``capability`` measures a block size's effect at. They are square, deep in K,
# tall, and batched with a short K.
MX_PROBE_SHAPES = (
    {"m": 1024, "n": 1024, "k": 1024, "batch": 1},
    {"m": 64, "n": 64, "k": 65536, "batch": 1},
    {"m": 8192, "n": 16, "k": 8192, "batch": 1},
    {"m": 4096, "n": 4096, "k": 64, "batch": 4},
)


def data_types(executable=None):
    """TensileLite's type table as the scorer joins it to Origami's, one row per type id with
    ``name``, ``origami`` (None for a type Origami has no counterpart of), the operand types
    of a mixed type and ``bits``."""
    module, _ = native_module(executable)
    return [dict(row) for row in module.data_types()]


def problem_type_of(a, b=None, *, dest="Float", compute="Float", block_a=0, block_b=0, **fields):
    """A problem type for ``capability`` from TensileLite type names (rocisa's, such as ``Float4``).

    ``a`` and ``b`` are the MAC types; ``storage_a``/``storage_b`` (by default the MAC types),
    ``scale_a``/``scale_b`` (default ``E8``), ``block_free_a``/``block_free_b`` and ``tf32``
    can be given too. Any other problem-type key is passed through.
    """
    b = a if b is None else b
    out = {
        "DataType": a,
        "MacDataTypeA": a,
        "MacDataTypeB": b,
        "DataTypeA": fields.pop("storage_a", a),
        "DataTypeB": fields.pop("storage_b", b),
        "DestDataType": dest,
        "ComputeDataType": compute,
        "MXBlockA": block_a,
        "MXBlockB": block_b,
        "MXBlockFreeA": fields.pop("block_free_a", 1),
        "MXBlockFreeB": fields.pop("block_free_b", 1),
        "DataTypeMXSA": fields.pop("scale_a", "E8"),
        "DataTypeMXSB": fields.pop("scale_b", "E8"),
    }
    if fields.pop("tf32", False):
        out["F32XdlMathOp"] = "XFloat32"
    out.update(fields)
    return out


def ranking_blocks(problem_type):
    """The MX block size the runtime gives the ranking for each ``MX_BLOCKS`` field.

    It is the number of operand elements one scale covers, which is the block times the free
    extent of its scale tile. An operand without a block gets 0. ``problem_type`` holds each
    block and its free extent as integers, as a TensileLite problem type does. The list form
    of a config (``[free, k]``) raises TypeError.
    """
    sizes = {}
    for block, free in zip(MX_BLOCKS, MX_BLOCK_FREE):
        size = int(problem_type.get(block) or 0)
        sizes[block] = size * max(int(problem_type.get(free) or 0), 1)
    return sizes


def _blocks_read(module, native, scored, kernel):
    """For each MX block size of ``scored``, whether the ranking latency of ``kernel`` differs
    with and without it at any of ``MX_PROBE_SHAPES``."""
    out = {}
    for key in MX_BLOCKS:
        out[key] = False
        if not scored.get(key):
            continue
        without = dict(scored, **{key: 0})
        for shape in MX_PROBE_SHAPES:
            with_block = module.rank_latency(native, scored, kernel, shape)
            no_block = module.rank_latency(native, without, kernel, shape)
            # A result the scorer refused holds no latency, so it cannot show a change.
            both = with_block.get("status") == no_block.get("status") == "ok"
            if both and with_block["us"] != no_block["us"]:
                out[key] = True
                break
    return out


def capability(arch, problem_type, *, device=None, executable=None):
    """Whether this scorer build can score a problem type on ``arch``, by asking it.

    ``problem_type`` is a TensileLite problem type, with its type fields as ids or as TensileLite
    names, and its MX fields (``problem_type_of`` builds one). The answer is a probe, not a
    table. The scorer converts the types, lists the matrix instructions Origami has for the
    instruction type on the profile and ranks a one-wave kernel of each with the MX block
    sizes, largest tile first, until it ranks one whose instruction the profile knows.
    Returns ``status`` (``scoreable`` or ``unscoreable``), ``reason`` (the scorer's
    words), the Origami ``types``, the ``instructions``, and under ``mx`` the problem type's
    blocks, the block sizes the scorer gave the ranking for them (``ranking_inputs``, which
    the runtime computes as ``ranking_blocks`` does), whether the latency was measured to
    change with each block (``read_by_the_score``), and what is not modelled.
    """
    report = {"arch": arch, "status": "unscoreable", "types": None, "instructions": [], "mx": None}
    try:
        module, _ = native_module(executable)
        found = profile(module, arch, device)
        rows = [dict(row) for row in module.data_types()]
        scored = dict(problem_type)
        for side in "AB":
            if isinstance(scored.get("MXBlock" + side), (list, tuple)):
                from tensilelite.SolutionStructs.Problem import normalizeMXBlockTile

                normalizeMXBlockTile(scored, side)
    except Exception as error:  # noqa: BLE001 - reported, never raised
        return dict(report, reason=str(error))
    ids = {row["name"]: row["id"] for row in rows}
    for key, value in scored.items():
        if is_type_field(key) and isinstance(value, str):
            if value not in ids:
                return dict(report, reason=f"{key}: TensileLite's type table has no {value}")
            scored[key] = ids[value]
    scored.setdefault("DataType", scored.get("MacDataTypeA", 0))
    wave = int(found.hardware["wavefront_size"])
    shape = MX_PROBE_SHAPES[0]
    bare = dict(one_wave((1, 1, 1), wave), matrixInstruction=[], depthU=1)
    try:
        types = module.rank_inputs(found.native, scored, bare, shape)["problem"]
    except Exception as error:  # noqa: BLE001 - the scorer's refusal of a type, by name
        return dict(report, reason=str(error))
    report["types"] = {key: types[f"{key}_dtype"] for key in ("a", "b", "c", "d", "mi")}
    table = module.instructions(arch, found.device)
    report["instructions"] = largest_first(table.get(types["mi_dtype"]) or {})
    blocks = {key: int(scored.get(key) or 0) for key in MX_BLOCKS}
    report["mx"] = {
        "blocks": blocks,
        "ranking_inputs": {key: types[key] for key in ("a_mx_block_size", "b_mx_block_size")},
        "read_by_the_score": dict.fromkeys(MX_BLOCKS, False),
        "not_modelled": dict(MX_NOT_MODELLED) if any(blocks.values()) else {},
    }
    if not report["instructions"]:
        return dict(
            report,
            reason=f"Origami's {arch} table lists no matrix instruction for {types['mi_dtype']}",
        )
    refused = None
    for m, n, k, _ in report["instructions"]:
        kernel = one_wave((m, n, k), wave)
        result = module.rank_latency(found.native, scored, kernel, shape)
        report["probe"] = dict(result, matrix_instruction=[m, n, k, 1])
        if result.get("status") == "ok" and result.get("mi_known"):
            read = _blocks_read(module, found.native, scored, kernel)
            report["mx"]["read_by_the_score"] = read
            for key in MX_BLOCKS:
                if blocks[key] and not read[key]:
                    report["mx"]["not_modelled"][key] = MX_BLOCK_NOT_COSTED
            return dict(report, status="scoreable", reason="")
        refused = refused or result.get("detail") or f"rank_latency returned {result}"
    return dict(report, reason=refused)


# --- device profiles -------------------------------------------------------------------------


def device_record(arch, path=None):
    """The caller's device record for ``arch`` (``KINTSUGI_DEVICE_PROPERTIES``), or None.

    None selects the scorer's reference record. A file without a record of ``arch`` is an
    error, because a stated device must not be replaced by a reference one silently.
    """
    path = path or os.environ.get(DEVICE_ENV)
    if not path:
        return None
    try:
        document = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read the device records {path}: {error}") from None
    records = document.get("devices", [document]) if isinstance(document, dict) else document
    matching = [r for r in records if isinstance(r, dict) and r.get("arch") == arch]
    if len(matching) != 1:
        raise ValueError(
            f"{path} has {len(matching)} device records of {arch}; expected exactly one"
        )
    return dict(matching[0])


def _check_measured(arch, record):
    """Raise ValueError if a record of device properties lacks the PCI chip id on an
    architecture where the runtime needs it to build its hardware (HipHardware.cpp GetDevice).

    TensileLite's ``supportsChipIdPredicate`` says which architectures those are.
    """
    if record.get("kind") != "properties" or record.get("pciChipId") is not None:
        return
    from tensilelite.Common.Architectures import supportsChipIdPredicate

    if supportsChipIdPredicate(arch):
        raise ValueError(
            f"the device record of {arch} has no pciChipId: the runtime reads "
            "hipDeviceAttributePciChipId on this architecture and Origami picks its memory "
            "constants by it"
        )


@dataclass(frozen=True)
class Profile:
    """The device and launch policy one ranking runs on."""

    arch: str
    native: object = field(repr=False, compare=False)  # the scorer module's Profile
    device: dict
    hardware: dict
    policy: dict
    exact: bool  # built as the runtime builds it, from device properties
    reference: bool  # the scorer's reference record, not the caller's

    @property
    def compute_units(self):
        """Physical compute units, as Origami counts them (two per WGP on RDNA)."""
        return int(self.hardware["N_CU"])

    def snapshot(self):
        """The record and policy that rebuild this profile, which a job passes on and replays."""
        return {
            "device": self.device,
            "policy": {name: self.policy[name] for name in POLICY_FIELDS},
        }

    def digest(self):
        """sha256 of the snapshot."""
        return hashlib.sha256(json.dumps(self.snapshot(), sort_keys=True).encode()).hexdigest()


def profile(module, arch, device=None, policy=None):
    """The profile of ``arch`` on ``device`` (a record) or the caller's or reference record.

    ``policy`` overrides launch-policy fields (``POLICY_FIELDS``); the rest keep the runtime's
    defaults, which the scorer resolves. Raises ValueError with the scorer's own reason when
    the architecture has no profile.
    """
    reference = device is None
    if device is None:
        device = device_record(arch)
        reference = device is None
    if device is not None:
        _check_measured(arch, device)
    native = module.profile(arch, device, dict(policy) if policy else None)
    return Profile(
        arch=arch,
        native=native,
        device=dict(native.device),
        hardware=dict(native.hardware),
        policy={
            "uniform_summation_order": bool(native.uniform_summation_order),
            "num_cus": int(native.num_cus),
            "stream_k_scheduling_mode": int(native.stream_k_scheduling_mode),
            "contention_unknown": bool(native.contention_unknown),
        },
        exact=dict(native.device).get("kind") == "properties",
        reference=reference,
    )


def largest_first(entry):
    """A type's matrix instructions, the largest tile first (Origami's table is unordered)."""
    return sorted(entry.get("instructions", []), key=lambda row: (-row[0] * row[1], -row[2]))


def one_wave(instruction, wave):
    """The loader record of a kernel of one wave of ``instruction`` ([M, N, K])."""
    m, n, k = instruction
    return {
        "macroTile": [m, n, 1],
        "depthU": k * max(1, 32 // k),
        "matrixInstruction": [m, n, k, 1],
        "workGroup": [wave, 1, 1],
        "customMainLoopScheduling": 0,
        "CUOccupancy": 1,
        "workGroupMapping": 1,
        "workGroupMappingXCC": 1,
        "workGroupMappingXCCGroup": -1,
        "nonTemporalA": 0,
        "nonTemporalB": 0,
        "NonTemporalD": 0,
        "workspaceSizePerElemC": 0,
        "globalAccumulation": 0,
        "globalSplitU": 1,
        "grvwA": 1,
        "grvwB": 1,
        "gwvwD": 1,
        "VectorWidthA": 1,
        "VectorWidthB": 1,
        "LocalSplitU": 1,
        "DirectToVgprA": False,
        "DirectToVgprB": False,
        "DirectToLdsA": False,
        "DirectToLdsB": False,
        "WavefrontSize": wave,
        "WaveGroup": [1, 1],
        "PrefetchGlobalRead": 2,
    }


def _probe_kernel(module, found):
    """A one-wave kernel of the largest matrix instruction of the first type the profile lists
    one for, and its problem type."""
    for name, entry in module.instructions(found.arch, found.device).items():
        if entry.get("id") is None or not entry.get("instructions"):
            continue
        kernel = one_wave(largest_first(entry)[0][:3], int(found.hardware["wavefront_size"]))
        code = entry["id"]
        return name, {"DataType": code, "DestDataType": code, "ComputeDataType": code}, kernel
    return None


def probe_native(executable=None, *, arch):
    """Whether the scorer's native module can serve zero-shot synthesis on ``arch``, by calling it.

    Returns ``{"available", "module", "detail", "device_profile"}``. ``detail`` says why not,
    for this architecture. The reasons are no scorer, a module that predates device profiles,
    an architecture Origami does not name, no device record, a record Origami cannot build, or
    no matrix instruction to rank. ``device_profile`` is what the module reports about the
    profile.
    """
    unavailable = {
        "available": False,
        "module": None,
        "device_profile": {"status": "unknown", "detail": "no scorer module"},
    }
    try:
        module, path = native_module(executable)
    except Exception as error:  # noqa: BLE001 - reported, never raised
        return dict(unavailable, detail=str(error))
    reported = runtime_profile(module, arch)
    try:
        found = profile(module, arch)
    except Exception as error:  # noqa: BLE001 - the per-architecture reason
        return dict(unavailable, module=path, detail=f"{arch}: {error}", device_profile=reported)
    try:
        probe = _probe_kernel(module, found)
        if probe is None:
            raise ValueError("Origami's hardware table lists no matrix instruction")
        name, problem_type, kernel = probe
        result = module.rank_latency(
            found.native, problem_type, kernel, {"m": 1024, "n": 1024, "k": 1024, "batch": 1}
        )
    except Exception as error:  # noqa: BLE001 - reported, never raised
        return dict(unavailable, module=path, detail=f"{arch}: {error}", device_profile=reported)
    ok = result.get("status") == "ok" and result.get("mi_known") is True
    return {
        "available": bool(ok),
        "module": path,
        "detail": "" if ok else f"{arch}: rank_latency of a {name} kernel returned {result}",
        "device_profile": reported,
    }


def probe_all(executable=None):
    """``probe_native`` of every architecture Origami names (empty without a scorer module)."""
    try:
        names = architectures(executable)
    except Exception:  # noqa: BLE001 - probe_native reports the reason per architecture
        return {}
    return {arch: probe_native(executable, arch=arch) for arch in names}


def runtime_profile(module, arch):
    """What the module says about the profile it ranks ``arch`` with, as a job records it
    (``device_profile``).

    ``status`` is ``matches_runtime`` for a profile built as the runtime builds it, from
    device properties; ``nominal`` for a model of the architecture without them, which claims
    no runtime parity; ``unknown`` when the module does not say or has no profile (``detail``
    says why). From a module with the ``profile`` call, a ``matches_runtime`` or ``nominal``
    profile carries the device record, its hash, the derived hardware and the launch policy;
    a module without it gives ``status`` and ``source`` alone.
    """
    report = getattr(module, "runtime_profile_source", None)
    if report is None:
        return {"status": "unknown", "detail": "the scorer does not report its profile source"}
    if not hasattr(module, "profile"):
        try:
            return {"status": "matches_runtime", "source": str(report(arch))}
        except Exception as error:  # noqa: BLE001 - reported, never raised
            return {"status": "unknown", "detail": f"runtime_profile_source failed: {error}"}
    try:
        found = profile(module, arch)
        source = report(arch, found.device)
    except Exception as error:  # noqa: BLE001 - reported, never raised
        return {"status": "unknown", "detail": f"runtime_profile_source failed: {error}"}
    record = found.device
    origin = "the scorer's reference record" if found.reference else DEVICE_ENV
    return {
        "status": "matches_runtime" if found.exact else "nominal",
        "source": f"{source.get('constructor')} over {record.get('name') or 'a device record'} "
        f"({origin}): {record.get('source', 'no source stated')}",
        "kind": record.get("kind"),
        "reference": found.reference,
        "device": record,
        "device_sha256": hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest(),
        "hardware": {k: v for k, v in found.hardware.items() if k != "device"},
        "policy": found.policy,
        "profile_sha256": found.digest(),
    }


def admits(solutions, shapes, problem_type):
    """Boolean array (kernels x sizes) of whether the kernel's own size and request predicates
    admit the size (advisor models).

    This knows no device and no launch policy. The runtime's selection filter, which adds the
    refusals that depend on them, is ``RuntimeScorer.admits``.
    """
    from tensilelite.ExecutionPolicy import isStreamK

    from ..models import Types, not_applicable

    types = Types.of(problem_type)
    out = np.zeros((len(solutions), len(shapes)), dtype=bool)
    for row, solution in enumerate(solutions):
        try:
            stream = bool(isStreamK(solution))
        except (KeyError, TypeError, ValueError):
            stream = False
        for column, shape in enumerate(shapes):
            out[row, column] = (
                not_applicable(solution, shape, types, problem_type, stream_k=stream) is None
            )
    return out


# --- kernels as the host loads them ----------------------------------------------------------


def runtime_fields(solution):
    """A solution's fields with ``StreamK`` set to the mode its execution policy gives it, which
    is 0 (not Stream-K), 3 (static grid), 4 (dynamic work queue) or 5 (hybrid)."""
    from tensilelite.ExecutionPolicy import hasDynamicAssignment, hasHybridAssignment, isStreamK

    fields = dict(solution)
    try:
        stream = isStreamK(fields)
        fields["StreamK"] = (
            (4 if hasDynamicAssignment(fields) else 5 if hasHybridAssignment(fields) else 3)
            if stream
            else 0
        )
    except (KeyError, TypeError, ValueError):
        fields["StreamK"] = 0
    fields["_GlobalAccumulation"] = ACCUMULATION.get(fields.get("_GlobalAccumulation"), 0)
    support = fields.get("InternalSupportParams") or {}
    fields["_PerTileExtraIters"] = int(bool(support.get("SupportStreamKPerTileExtraIters", False)))
    return fields


def loader_record(solution):
    """A stored solution as the host library loads it, for the scorer's ranking entry points.

    The size mapping is TensileLite's own conversion (``Contractions.SizeMapping``, the record
    a logic file holds per solution), so a field the loader derives, such as a space-filling
    work-group mapping, is the loader's value. With it go the two values the loader takes from
    elsewhere in the solution (``perTileExtraIters``, ``mxScaleFormat``), the solution's
    position and the CU count its file names.
    """
    from tensilelite.Contractions import InternalArgsSupport, SizeMapping, mxScaleFormatId

    mapping = SizeMapping.FromOriginalState(solution)
    record = {}
    for key in SizeMapping.StateKeys:
        value = getattr(mapping, key)
        record[key] = getattr(value, "value", value)  # an execution-policy enum by its name
    record["perTileExtraIters"] = bool(
        InternalArgsSupport.FromOriginalState(solution).perTileExtraIters
    )
    record["mxScaleFormat"] = mxScaleFormatId(solution)
    record["index"] = solution.get("SolutionIndex") or 0
    record["CUCount"] = solution.get("CUCount")
    return record


class RuntimeScorer:
    """Rank kernels at sizes as the runtime does, on one profile."""

    def __init__(
        self, arch, problem_type, executable=None, *, device=None, policy=None, snapshot=None
    ):
        """``snapshot`` is a recorded ``Profile.snapshot`` to rank on, in place of ``device`` and
        ``policy``."""
        self.arch = arch
        self.problem_type = problem_type
        self.native, self.module_path = native_module(executable)
        if snapshot:
            device, policy = snapshot.get("device"), snapshot.get("policy")
        self.profile = profile(self.native, arch, device, policy)
        self.target = self.profile.native
        self.calls = 0
        # Selection clauses that need a host value the loader record lacks, as {token: count}.
        self.undecided = {}

    @property
    def compute_units(self):
        """The device's CU count, which the runtime's occupancy tie-break divides by."""
        return self.profile.compute_units

    @property
    def policy(self):
        return self.profile.policy

    def probe(self, solution, shape):
        """The native result, with ``status``, ``us``, ``detail`` and ``mi_known``."""
        self.calls += 1
        return self.native.rank_latency(
            self.target, self.problem_type, loader_record(solution), shape
        )

    def latency(self, solution, shape):
        """``(microseconds, None)`` or ``(None, reason)``."""
        result = self.probe(solution, shape)
        if result["status"] == "ok":
            return result["us"], None
        return None, result["detail"] or result["status"]

    def matrix(self, solutions, shapes, require_known=False):
        """Latency array (kernels x sizes), ``inf`` where the model rejects; and the reasons.

        Each kernel is scored on its own, without the non-temporal siblings a library gives
        it. With ``require_known`` a latency computed for a matrix instruction the hardware
        profile does not know (a placeholder cost) is treated as no score.
        """
        prepared = [loader_record(solution) for solution in solutions]
        out = np.full((len(prepared), len(shapes)), np.inf)
        reasons = {}
        for row, record in enumerate(prepared):
            for column, shape in enumerate(shapes):
                self.calls += 1
                result = self.native.rank_latency(self.target, self.problem_type, record, shape)
                if result["status"] != "ok":
                    why = result["detail"] or result["status"]
                elif require_known and not result.get("mi_known"):
                    why = "matrix instruction unknown to the hardware profile"
                else:
                    out[row, column] = result["us"]
                    continue
                reasons[why] = reasons.get(why, 0) + 1
        return out, reasons

    def native_order(self, solutions, shape):
        """origami::rank_configs' order of the library ``solutions`` at ``shape`` (indexes)."""
        records = [loader_record(solution) for solution in solutions]
        return [
            int(item[0])
            for item in self.native.rank_order(self.target, self.problem_type, records, shape)
        ]

    def inputs(self, solution, shape):
        """Every field of Origami's problem and config this scorer ranks ``solution`` with."""
        return self.native.rank_inputs(
            self.target, self.problem_type, loader_record(solution), shape
        )

    def admits(self, solutions, shapes, *, runs=False, undecided=None):
        """Boolean array (kernels x sizes) of whether the runtime's selection filter admits the
        size.

        The filter is that of TensileLite's Prediction library. It applies the kernel's problem
        predicates (advisor models), and under uniform summation order also its task predicates
        and the scorer's ``selection_refusals`` (a dynamic-queue kernel on a device it does not
        fit, and a launch that cannot keep the order). A clause that needs a host value the
        record lacks admits the size and is counted in ``undecided`` (the given dictionary, else
        this scorer's). Of the two task predicates (``launch.CLASSIFIED``) the workspace cap is
        applied here and the launch-grid limit by ``launch.apply``, on the result.

        With ``runs``, returns ``(admitted, runs)``. ``runs`` leaves out the pairs the host
        selects with the order off although the workspace cap fails, which then serve nothing.
        """
        from ..models import WORKSPACE_CAP, Types, not_applicable

        types = Types.of(self.problem_type)
        ordered = self.policy["uniform_summation_order"]
        records = [loader_record(solution) for solution in solutions]
        shapes = list(shapes)
        refusals = self.native.selection_refusals(self.target, self.problem_type, records, shapes)
        out = np.zeros((len(solutions), len(shapes)), dtype=bool)
        served = np.zeros_like(out)
        counts = self.undecided if undecided is None else undecided
        for row, solution in enumerate(solutions):
            stream = records[row]["tileProcessingStrategy"] == "StreamK"
            for column, shape in enumerate(shapes):
                why = not_applicable(solution, shape, types, self.problem_type, stream_k=stream)
                task = why == WORKSPACE_CAP
                if why is not None and (ordered or not task):
                    continue
                token = refusals[row][column]
                if token is not None and not token.startswith("?"):
                    continue
                if token is not None:
                    counts[token[1:]] = counts.get(token[1:], 0) + 1
                out[row, column] = True
                served[row, column] = not task
        return (out, served) if runs else out

    def picks(self, solutions, shapes, admitted, members=None):
        """For each size, the kernel the runtime launches from the library ``members`` of
        ``solutions`` (all by default), as an index into ``solutions``; -1 where it finds none.

        The order is ``origami::rank_configs`` over exactly those members, so its tie-breaks
        (buffer use, tile intensity, the device's CU count) and the non-temporal siblings of a
        tile are the runtime's. ``admitted`` is ``admits`` of ``solutions``.
        """
        members = list(range(len(solutions))) if members is None else list(members)
        shapes = list(shapes)
        if not members or not shapes:
            return np.full(len(shapes), -1, dtype=int)
        records = [loader_record(solutions[k]) for k in members]
        rows = [[bool(value) for value in admitted[k]] for k in members]
        self.calls += len(members) * len(shapes)
        found = self.native.rank_picks(self.target, self.problem_type, records, shapes, rows)
        return np.array([members[p] if p >= 0 else -1 for p in found], dtype=int)
