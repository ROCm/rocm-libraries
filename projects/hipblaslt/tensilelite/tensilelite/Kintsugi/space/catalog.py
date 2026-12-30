# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The vocabulary of TensileLite's configuration space, generated from the generator.

Every state key the generator knows is a field. The fields are the registered solution
parameters, the matrix-instruction keys its conversion writes, the problem type and internal
support defaults, the keys the derivation assigns, the values code generation passes
back, and the quantities a launch sets. Nothing here is a hand-kept list of
parameters. The lane table and ``structural_parameters.json`` only say how a field is
presented and probed; neither decides whether a field exists.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import re
import tokenize
from functools import cache
from itertools import product
from pathlib import Path

from ...Common import ValidParameters
from ...Common.Architectures import SUPPORTED_GFX, gfxToIsa, supportedSteppings
from ...Common.GlobalParameters import defaultInternalSupportParams, defaultSolution
from ...Common.RequiredParameters import getRequiredParametersMin
from ...SolutionStructs.Naming import getParameterNameAbbreviation
from ...SolutionStructs.Problem import _defaultProblemType
from ..parameters import tunable_parameters
from .rules import GENERATOR, rule_inventory, rule_modules
from .schema import SCHEMA, content_hash, identity, typed, value_key

ANNOTATIONS = Path(__file__).resolve().parents[1] / "structural_parameters.json"
# A list this long or shorter has one node per value; a longer one shows what is in use.
SMALL = 64
# Columns of one lane before its fields continue on the next row.
WIDTH = 10
# Suffixes that make one parameter per tensor or per tile dimension.
TENSORS = ("A", "B", "Metadata", "MXSA", "MXSB", "0", "1")
# Bookkeeping of a stored solution and what the loader copies from the file header.
RECORD = (
    "SolutionIndex",
    "SolutionUID",
    "SolutionNameMin",
    "KernelNameMin",
    "Valid",
    "AssignedDerivedParameters",
    "AssignedProblemIndependentDerivedParameters",
    "CUCount",
    "DeviceNames",
    "CodeObjectVersion",
)
# State that holds another namespace as one object.
CONTAINERS = {"ProblemType": "problem", "InternalSupportParams": "support"}
# Names the generator gives a solution's state where it assigns to it.
STATE_NAMES = frozenset(
    {"state", "self", "kernel", "solution", "solutionState", "result", "config"}
)
# Row sizes of a launch, in the order an exact row lists them.
SIZES = ("M", "N", "Batch", "K")
# Besides its sizes and its overrides, a launch of one exact row has the quantities the
# graph builder computes from the row and its kernel. ``builder`` is the key the
# builder emits, so a quantity it adds without a field here fails a test.
QUANTITIES = (
    ("Tiles", "tiles", "tiles", "Macro tiles along the two free dimensions."),
    ("TileGrid", "tile_grid", "tiles", "Macro tiles of the whole problem, batches included."),
    (
        "Workgroups",
        "workgroups",
        "workgroups",
        "Workgroups launched: the tile grid times the split.",
    ),
    ("GridOccupancy", "grid_occupancy", "ratio", "Workgroups per compute unit of the device."),
    ("SummationLoops", "summation_loops", "iterations", "Depth iterations of one workgroup."),
    ("DepthLoops", "depth_loops", "iterations", "Depth iterations of the whole summation."),
    ("PartialTiles", "partial_tiles", "flags", "Whether a dimension ends in a partial macro tile."),
    ("WorkspaceBytes", "workspace", "bytes", "Workspace a split above one needs for the row."),
)
# The maps of an ISA's probed capabilities.
CAPABILITIES = ("asmCaps", "archCaps", "regCaps", "asmBugs")

# The lanes are presentation only. The first rule that matches a field's name gives its
# lane. A field no rule matches is drawn in the ``unclassified`` lane.
LANES = (
    ("context", "Context", r"$^"),
    (
        "geometry",
        "MI and geometry",
        r"^(MatrixInst|MI[A-Z]|EnableMatrixInstruction|MFMA|UseMFMA|UseDot|UseDirect32X|UseF32X"
        r"|EnableF32X|ThreadTile|WorkGroup$|MacroTile|SubGroup|NumThreads|NumWaves|WavefrontSize|ISA$"
        r"|VectorWidth|InnerUnroll|KernelLanguage|CustomKernel|NumElementsPerThread|numSubTiles"
        r"|UseSubtile|Subtile|_?WaveTile|_ABTilePair|TileSwap|SourceSwap|ConvertAfterDS|ForceDisableShadowInit"
        r"|MIArchVgpr|MIOutputVectorWidth|MIRegPerOut|Kernel$|ClusterDim|ClusterAID|InterleaveAlpha"
        r"|UseDualFMAC|Sparse$|InitCIterWmma|NumDotElements|_subtileUnitScaleVgpr)",
    ),
    (
        "depth",
        "Depth and loop",
        r"^(_?DepthU|LoopIters|LoopUnroll|LoopDoWhile|LoopTail|NoTailLoop|tailLoop|TailLoop|NonDTLTailLoop"
        r"|AssertSummationElementMultiple|SuppressNoLoadLoop|ExpandPointerSwap|UnrollLoop|ForceUnrollSubIter"
        r"|ULSGRO|UnrollIncIsDepthU|MathClocks|NumWaveSplitK|StaggerU|_staggerStrideShift|PackSummationDims"
        r"|PackedC|WaveSplitK|TailloopInNll|ValidDepthU|_TailFolding"
        r"|UseLoopModel|_?LoopModel|LoopOrder|Wmma(Inner|Outer)Order|WmmaFactor|WmmaHiPrec)",
    ),
    (
        "global-read",
        "Global read",
        r"^(GlobalRead|PrefetchGlobalRead|_?PrefetchAcross|NumLoads|NumTotalPackedLoads|NumLoadsCoalesced"
        r"|LSC|LSP|LVC|LVP|FractionalLoad|WaveSeparateGlobalRead|BufferLoad|DirectToVgpr|DirectToLds"
        r"|UseSgprForGRO|_UseSgprForGRO|GuaranteeNoPartial|NonTemporal|ForceNonTemporal|_HasTemporalHint"
        r"|enableGLTr|enableTDM|TDM|_TDM|MXLoad|MXScale|_Scale|_DualPeriod|reorderGRInst|SwInstructionPrefetch"
        r"|PreloadKernArgs|UseInstOffsetForGRO|CheckDimOverflow|ShiftPtr|Use64bShadowLimit|LocalWrite"
        r"|NoLdsWriteCode|TransposeLDS|UnrollMajorLDS|GroupLoadStore|WaveSeparate|SwapGlobalReadOrder"
        r"|PrefetchGL2|DtlPlusLdsBuf|ReuseAcrossPersistent|MinGRIncPerMfma|TemporalHint|NonVolatile"
        r"|_inputVW)",
    ),
    (
        "lds",
        "LDS",
        r"^(1LDSBuffer|Lds|lds|LDS|MaxLDS|NumLdsBlk|ClusterLocalRead|enableLDSTr|LocalSplitU"
        r"|_SeparateEpilogueLds|_PersistentVectorEpilogueLds|UseGeneralizedNLCOne|_bWaveSplit)",
    ),
    (
        "local-read",
        "Local read",
        r"^(PrefetchLocalRead|LocalRead|_?HalfPLR|UsePLRPack|MfmaInitCVgprs|VgprGroup|VgprAlloc)",
    ),
    (
        "scheduling",
        "Scheduling",
        r"^(_?ScheduleIterAlg|Schedule|ExpertSchedulingMode|ESM|EnableESM|EnableStinkyTofu|StinkyTofu"
        r"|_StinkyTofu|DisableXdlArbStall|OptNoLoadLoop|OptPreLoopVmcnt|InitialInstRatio|ExtraLatencyForLR"
        r"|ExtraMiLatencyLeft|ClusterBarrier|Multicast"
        r"|UseCustomMainLoopSchedule)",
    ),
    (
        "store",
        "Store and epilogue",
        r"^(StoreRemapVectorWidth|StoreVectorWidth|StoreCInUnroll|StoreSyncOpt|StorePriorityOpt|Store"
        r"|_VectorStore|GlobalWriteVectorWidth|NumGlobalWriteVectorsPerThread|NumElementsPerBatchStore"
        r"|ActivationFuncCall|ActivationAlt|Activation|EdgeType|BiasDataType|LdsOffsetBias|_WorkspaceSizePerElem"
        r"|WorkspaceCheck|_GlobalAccumulation|GlobalAccumulation|AdaptiveStoreCompute|MagicDivAlg|MbskPrefetch"
        r"|BufferStore|CompactLoopStore|VectorStore|PostLoopStoreInNll|_BiasSumAfterLSU|UseScaleAlphaVec"
        r"|UseBias|NumMbskPrefetchElements|SynchronizerSizeCheck)",
    ),
    (
        "split",
        "Split and dispatch",
        r"^(GlobalSplitU|WorkGroupMapping|WorkGroupMappingXCC|WorkGroupReduction|SpaceFillingAlgo|SFCWGM"
        r"|InternalSupportParams|KernArgs|PersistentLoop|_PersistentLoop|UseUniversalArgs|ExecutionPolicy"
        r"|CUOccupancy|DebugPersistent|Persistent|A2A|MaxOccupancy|TileProcessingStrategy|WorkAssignment"
        r"|WorkQueueStealing|HybridAssignmentPolicy|AdaptiveGemm|_RAPNumResidentKTiles)",
    ),
    ("streamk", "Stream-K", r"^(StreamK|DebugStreamK|_StreamK)"),
    ("predicates", "Predicates", r"^(Assert|NoReject|Debug|BatchSizeEqual)"),
    ("launch", "Launch", r"$^"),
    ("identity", "Identity and bookkeeping", r"$^"),
    ("carried", "Carried from the file", r"$^"),
    ("unclassified", "Unclassified", r"$^"),
)
NAMESPACE_LANES = {
    "problem": "context",
    "support": "context",
    "target": "context",
    "launch": "launch",
    "record": "identity",
}


def supported_architectures() -> list[str]:
    """Every architecture TensileLite accepts as ArchitectureName, steppings included."""
    return [*SUPPORTED_GFX, *supportedSteppings()]


@cache
def generator_fingerprint() -> str:
    """A content hash of the generator's Python sources, which says what derived a context."""
    digest = hashlib.sha256()
    for path in sorted(GENERATOR.rglob("*.py")):
        relative = path.relative_to(GENERATOR)
        if relative.parts[0] in ("Kintsugi", "Tests"):
            continue
        digest.update(relative.as_posix().encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


# Source survey ------------------------------------------------------------------------


def _template(node: ast.AST) -> list | None:
    """A subscript's key as constant text and variable names, or None if it has neither."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.JoinedStr):
        parts = []
        for piece in node.values:
            if isinstance(piece, ast.Constant):
                parts.append(piece.value)
            elif isinstance(piece, ast.FormattedValue) and isinstance(piece.value, ast.Name):
                parts.append(("var", piece.value.id))
            else:
                return None
        return parts
    if (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Mod)
        and isinstance(node.left, ast.Constant)
        and isinstance(node.left.value, str)
    ):
        names = node.right.elts if isinstance(node.right, ast.Tuple) else [node.right]
        pieces = re.split(r"%[sdu]", node.left.value)
        if len(pieces) != len(names) + 1 or not all(isinstance(name, ast.Name) for name in names):
            return None
        parts = [pieces[0]]
        for name, text in zip(names, pieces[1:]):
            parts += [("var", name.id), text]
        return parts
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _template(node.left), _template(node.right)
        if isinstance(node.left, ast.Name):
            left = [("var", node.left.id)]
        if isinstance(node.right, ast.Name):
            right = [("var", node.right.id)]
        return left + right if left and right else None
    return None


def _receiver(node: ast.AST) -> str | None:
    """The name of the object a subscript writes to, ``state`` for ``solution._state[...]``."""
    if isinstance(node, ast.Attribute):
        return "state" if node.attr == "_state" else None
    return node.id if isinstance(node, ast.Name) else None


class _Writes(ast.NodeVisitor):
    """State keys a module assigns, in first-assignment order.

    A key built from a loop variable is expanded over the constants that loop names, and
    over the tensor suffixes when the variable is bound elsewhere.
    """

    def __init__(self):
        self.loops: list[tuple[str, list[str]]] = []
        self.found: dict[str, int] = {}

    def visit_For(self, node):
        bound = None
        if isinstance(node.target, ast.Name) and isinstance(node.iter, (ast.Tuple, ast.List)):
            items = [item.value for item in node.iter.elts if isinstance(item, ast.Constant)]
            if len(items) == len(node.iter.elts) and all(isinstance(item, str) for item in items):
                bound = (node.target.id, items)
        if bound:
            self.loops.append(bound)
        self.generic_visit(node)
        if bound:
            self.loops.pop()

    def _record(self, target: ast.AST, line: int) -> None:
        for part in ast.walk(target):
            if isinstance(part, ast.Subscript) and _receiver(part.value) in STATE_NAMES:
                self._key(part.slice, line)

    def _key(self, node: ast.AST, line: int) -> None:
        parts = _template(node)
        if not parts or sum(len(part) for part in parts if isinstance(part, str)) < 3:
            return  # too little constant text to name a key
        bound = dict(self.loops)
        choices = [
            [part] if isinstance(part, str) else bound.get(part[1], TENSORS) for part in parts
        ]
        for combination in product(*choices):
            name = "".join(combination)
            if name.isidentifier() or name[:1].isdigit():
                self.found.setdefault(name, line)

    def visit_Assign(self, node):
        for target in node.targets:
            self._record(target, node.lineno)
        self.generic_visit(node)

    def visit_AugAssign(self, node):
        self._record(node.target, node.lineno)
        self.generic_visit(node)

    visit_AnnAssign = visit_AugAssign

    def visit_Call(self, node):
        called = node.func
        if (
            isinstance(called, ast.Attribute)
            and called.attr == "setdefault"
            and node.args
            and _receiver(called.value) in STATE_NAMES
        ):
            self._key(node.args[0], node.lineno)
        self.generic_visit(node)


def _writes(path: Path, function: str | None = None) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    if function is not None:
        tree = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == function
        )
    survey = _Writes()
    survey.visit(tree)
    return sorted(survey.found, key=survey.found.get)


def derivation_modules() -> list[Path]:
    """Modules that write solution state while a logic file loads, in survey order."""
    structs = GENERATOR / "SolutionStructs"
    return [
        structs / "Solution.py",
        *sorted((structs / "Validators").glob("*.py")),
        *sorted(structs.glob("*.py")),
        GENERATOR / "ExecutionPolicy.py",
        GENERATOR / "LibraryIO.py",
        GENERATOR / "CustomKernels.py",
    ]


def _capability_group(node: ast.AST) -> str | None:
    """The capability map an expression names as ``asmCaps``, ``x.asmCaps`` or ``x["asmCaps"]``."""
    if isinstance(node, ast.Name):
        name = node.id
    elif isinstance(node, ast.Attribute):
        name = node.attr
    elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        name = node.slice.value
    else:
        return None
    return name if name in CAPABILITIES else None


@cache
def capability_reads() -> dict[str, dict]:
    """Every capability key the rule modules read, by subscript or by ``.get()``.

    A key read with ``.get()`` may be absent from the probed map. The generator then
    takes the default it names. ``assumed`` is that default, typed, when every read of
    the key names the same constant and none of them is a bare subscript.
    """
    reads: dict[str, dict] = {}
    for path in rule_modules():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Subscript):
                group, key, default = _capability_group(node.value), node.slice, None
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and node.args
            ):
                group, key = _capability_group(node.func.value), node.args[0]
                default = node.args[1] if len(node.args) > 1 else ast.Constant(None)
            else:
                continue
            if not group or not isinstance(key, ast.Constant) or not isinstance(key.value, str):
                continue
            read = reads.setdefault(f"{group}.{key.value}", {"defaults": [], "required": False})
            if default is None:
                read["required"] = True
            elif isinstance(default, ast.Constant):
                read["defaults"].append(value_key(typed(default.value)))
            else:
                read["required"] = True  # a computed default is not one value
    found = {}
    for name, read in sorted(reads.items()):
        found[name] = {}
        if not read["required"] and len(set(read["defaults"])) == 1:
            found[name]["assumed"] = json.loads(read["defaults"][0])
    return found


@cache
def _survey() -> dict:
    """State keys the generator writes in derivation, from code generation and in a problem type."""
    derived: dict[str, None] = {}
    for path in dict.fromkeys(derivation_modules()):
        if path.name != "Problem.py":
            derived.update(dict.fromkeys(_writes(path)))
    artifact = _writes(GENERATOR / "create_library" / "run.py", "passPostKernelInfoToSolution")
    problem = _writes(GENERATOR / "SolutionStructs" / "Problem.py")
    return {"derived": list(derived), "artifact": artifact, "problem": problem}


def _descriptions() -> dict[str, str]:
    """The comment above each key of the registry, as the generator's authors wrote it."""
    path = Path(ValidParameters.__file__)
    source = path.read_text(encoding="utf-8")
    comments = {}
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            comments[token.start[0]] = token.string.lstrip("#").strip()
    registry = next(
        node.value
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and any(getattr(target, "id", None) == "validParameters" for target in node.targets)
    )
    lines = source.splitlines()
    found = {}
    for key in registry.keys:
        if not isinstance(key, ast.Constant):
            continue
        text, line = [], key.lineno - 1
        while line in comments and lines[line - 1].lstrip().startswith("#"):
            text.append(comments[line])
            line -= 1
        if text:
            found[key.value] = "\n".join(reversed(text)).strip()
    return found


@cache
def annotations() -> dict:
    """Labels, descriptions and probe policies from ``structural_parameters.json``.

    The table annotates fields that exist. It is not a list of what may be edited.
    """
    document = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))
    groups = {entry["name"]: entry["label"] for entry in document.get("groups", [])}
    return {
        "parameters": {
            entry["name"]: {
                "label": entry["label"],
                "description": entry["description"],
                "group": groups.get(entry["group"], entry["group"]),
                "probe": entry["neighbors"],
            }
            for entry in document.get("parameters", [])
        },
        "quantities": {
            entry["key"]: {
                "label": entry["label"],
                "description": entry["description"],
                "unit": entry["unit"],
            }
            for entry in document.get("quantities", [])
        },
    }


# Domains ------------------------------------------------------------------------------


def _validators() -> dict[str, list[str]]:
    """The checks ``checkParametersAreValid`` runs for a parameter whose domain is open."""
    found = {
        name: ["checkAssertSizeMapIsValid"] for name in ValidParameters.ASSERT_DIM_MAP_PARAMETERS
    }
    for name in ValidParameters.ASSERT_DIM_MULTIPLE_PARAMETERS:
        found[name].append("checkAssertMultipleMapIsValid")
    found.update(
        AssertTensorBytesLessThan=["checkAssertTensorBytesLessThanIsValid"],
        AssertMXScalesPreSwizzled=["checkAssertMXScalesPreSwizzledIsValid"],
        AssertAnySizeLessThan=["checkAssertAnySizeLessThanIsValid"],
        SpaceFillingAlgo=["checkSpaceFillAlgoIsValid"],
        SFCWGM=["checkSpaceFillAlgoWGMIsValid"],
        StinkyTofuRegisterAllocation=["checkStinkyTofuRegisterAllocationIsValid"],
        MatrixInstruction=["makeValidMatrixInstructions"],
    )
    return found


def _descriptor(values: list) -> dict | None:
    """A presentation hint for a list that is an integer range. It expands to exactly the list."""
    if len(values) < 3 or not all(type(value) is int for value in values):
        return None
    step = values[1] - values[0]
    if step > 0 and values == list(range(values[0], values[-1] + 1, step)):
        return {"range": [values[0], values[-1], step]}
    return None


def expand(descriptor: dict) -> list:
    """The values of a ``{"range": [low, high, step]}`` descriptor, both ends included."""
    low, high, step = descriptor["range"]
    return list(range(low, high + 1, step))


def _listed(values: list) -> dict:
    encoded = [typed(value) for value in values]
    domain = {
        "kind": "enum" if len(values) <= SMALL else "large",
        "size": len(values),
        "values": encoded,
        "sha256": content_hash(encoded),
    }
    descriptor = _descriptor(list(values))
    if descriptor:
        domain["descriptor"] = descriptor
    return domain


def _open(validators: list[str] | None, *, kind: str = "open") -> dict:
    domain = {"kind": kind, "size": None}
    if validators:
        domain["validators"] = validators
    else:
        domain["opaque"] = True
    return domain


def _family(name: str, names: set[str]) -> str | None:
    """The stem a per-tensor parameter shares with a sibling, if it has one."""
    for suffix in sorted(TENSORS, key=len, reverse=True):
        stem = name[: -len(suffix)]
        if (
            name.endswith(suffix)
            and stem
            and any(stem + other in names for other in TENSORS if other != suffix)
        ):
            return stem
    return None


def _lane(namespace: str, name: str) -> str:
    if namespace in NAMESPACE_LANES:
        return NAMESPACE_LANES[namespace]
    if name.startswith("ProblemType."):
        return "context"
    for lane, _, pattern in LANES:
        if re.search(pattern, name):
            return lane
    return "unclassified"


# Catalog ------------------------------------------------------------------------------


def _field(namespace: str, name: str, block: str, facets: list[str], domain: dict) -> dict:
    return {
        "id": f"{namespace}/{name}",
        "namespace": namespace,
        "name": name,
        "label": getParameterNameAbbreviation(name) or name,
        "lane": _lane(namespace, name),
        "block": block,
        "facets": facets,
        "domain": domain,
    }


def _capabilities(arch: str) -> tuple[dict, dict | None]:
    """The probed capability facts of an architecture, or why the probe gave none."""
    from ..logic_loader import toolchain

    try:
        _, capabilities = toolchain(arch)
    except ValueError as error:
        return {}, {"state": "indeterminate", "cause": str(error)}
    return capability_facts(capabilities[gfxToIsa(arch)]), None


def capability_facts(info) -> dict:
    """One typed fact per capability key of an ISA's probed map."""
    facts = {}
    for group in ("asmCaps", "archCaps", "regCaps", "asmBugs"):
        for key, value in (getattr(info, group, None) or {}).items():
            facts[f"{group}.{key}"] = typed(value)
    return dict(sorted(facts.items()))


def build_catalog(arch: str | None, *, capabilities: dict | None = None) -> dict:
    """The catalog of one architecture, with fields, typed domains, lanes, positions and rules.

    ``capabilities`` is an already probed ``capability_facts`` map; without one the ROCm
    compiler is probed here. The result is the same bytes for the same generator and
    toolchain. Without ``arch`` the catalog is of the base registry, with no target and no
    capability.
    """
    if arch is not None and arch not in supported_architectures():
        raise ValueError(f"TensileLite does not support ArchitectureName {arch!r}")
    registry = (
        ValidParameters.validParametersForArch(arch) if arch else ValidParameters.validParameters
    )
    overlay = ValidParameters.newMIValidParameters
    tunable = tunable_parameters()
    survey = _survey()
    notes = annotations()
    described = _descriptions()
    validators = _validators()
    symbol = set(getRequiredParametersMin())
    written = set(survey["derived"])
    names = set(registry) | set(overlay) | written
    fields = []

    for name, values in registry.items():
        facets = ["registered"]
        if isinstance(values, (list, tuple)):
            domain = _listed(list(values))
            if any(type(value) is int and value == -1 for value in values):
                facets.append("automatic")
        else:
            facets.append("open")
            kind = "mi-language" if name == "MatrixInstruction" else "open"
            domain = _open(validators.get(name), kind=kind)
        if name in tunable:
            facets.append("launch")
        if name == "NoReject":
            facets.append("bypass")
        if name.startswith("Debug"):
            facets.append("diagnostic")
        if name in symbol:
            facets.append("symbol")
        if name in written:
            facets.append("derivation-writes")
        if name in survey["artifact"]:
            facets.append("artifact-writes")
        field = _field("solution", name, "input", facets, domain)
        if name in defaultSolution:
            field["default"] = typed(defaultSolution[name])
        fields.append(field)

    for name, values in overlay.items():
        if name in registry:
            continue  # the registry's domain stands; the overlay would make it a wildcard
        facets = ["mi"] + (["derivation-writes"] if name in written else [])
        if isinstance(values, (list, tuple)):
            domain = _listed(list(values))
        else:
            domain = _open(["matrixInstructionToMIParameters"], kind="mi-language")
        field = _field("mi", name, "input", facets, domain)
        if name in defaultSolution:
            field["default"] = typed(defaultSolution[name])
        fields.append(field)

    for name, default in _defaultProblemType.items():
        field = _field("problem", name, "input", ["registered"], _open(["ProblemType"]))
        field["default"] = typed(default)
        fields.append(field)
    for name, default in defaultInternalSupportParams.items():
        field = _field(
            "support", name, "input", ["registered"], _open(["validateInternalSupportParams"])
        )
        field["default"] = typed(default)
        fields.append(field)

    target = None
    if capabilities is None:
        capabilities, target = _capabilities(arch) if arch else ({}, None)
    for name in capabilities:
        fields.append(_field("target", name, "input", ["capability"], _open(None, kind="fact")))
    # A key the generator reads that the probe did not report is still a field, so a rule
    # that reads it has something to name. ``assumed`` is the default the read falls to.
    for name, read in capability_reads().items():
        if name not in capabilities:
            field = _field(
                "target", name, "input", ["capability", "unprobed"], _open(None, kind="fact")
            )
            field.update(read)
            fields.append(field)

    known = set(registry) | set(overlay) | set(RECORD) | set(CONTAINERS)
    for name in RECORD:
        fields.append(_field("record", name, "input", ["record"], _open(None, kind="record")))
    for name in survey["artifact"]:
        if name not in known and name not in written:
            fields.append(
                _field("artifact", name, "derived", ["artifact"], _open(None, kind="derived"))
            )
            known.add(name)
    for name in survey["derived"]:
        if name not in known:
            fields.append(
                _field("derived", name, "derived", ["derived"], _open(None, kind="derived"))
            )
    for name in survey["problem"]:
        if name not in _defaultProblemType:
            fields.append(
                _field(
                    "derived",
                    f"ProblemType.{name}",
                    "derived",
                    ["derived"],
                    _open(None, kind="derived"),
                )
            )

    for parameter in tunable.values():
        domain = {
            "kind": "range",
            "size": parameter.maximum - parameter.minimum + 1,
            "descriptor": {"range": [parameter.minimum, parameter.maximum, 1]},
        }
        field = _field("launch", parameter.name, "input", ["launch"], domain)
        field["label"] = parameter.label
        fields.append(field)
    for name in SIZES:
        fields.append(_field("launch", name, "input", ["launch", "row"], _open(None, kind="row")))
    for name, builder, unit, description in QUANTITIES:
        field = _field(
            "launch", name, "derived", ["launch", "row", "quantity"], _open(None, kind="derived")
        )
        field.update(builder=builder, unit=unit, description=description)
        fields.append(field)

    lanes = [{"id": lane, "label": label} for lane, label, _ in LANES]
    order = {lane["id"]: place for place, lane in enumerate(lanes)}
    cursor: dict[str, int] = {}
    for block in ("input", "derived"):
        for field in fields:
            if field["block"] != block:
                continue
            place = cursor.get(field["lane"], 0)
            cursor[field["lane"]] = place + 1
            field["at"] = [order[field["lane"]], place // WIDTH, place % WIDTH]
    for field in fields:
        name = field["name"]
        family = (
            _family(name, names) if field["namespace"] in ("solution", "mi", "derived") else None
        )
        if family:
            field["family"] = family
        note = notes["parameters"].get(name) if field["namespace"] in ("solution", "mi") else None
        quantity = notes["quantities"].get(name)
        if note:
            field.update(label=note["label"], description=note["description"], probe=note["probe"])
            field["group"] = note["group"]
        elif quantity and field["namespace"] in ("solution", "derived"):
            field.update(description=quantity["description"], unit=quantity["unit"])
            field["title"] = quantity["label"]
        elif field["namespace"] == "solution" and name in described:
            field["description"] = described[name]
    for lane in lanes:
        lane["fields"] = cursor.get(lane["id"], 0)

    rules = rule_inventory()
    content = {"arch": arch, "fields": fields, "rules": [rule["id"] for rule in rules]}
    catalog = {
        "id": identity("catalog", content),
        "schema": SCHEMA,
        "arch": arch,
        "isa": typed(gfxToIsa(arch)) if arch else None,
        "generator": generator_fingerprint(),
        "width": WIDTH,
        "small": SMALL,
        "lanes": lanes,
        "fields": fields,
        "rules": rules,
    }
    if target:
        catalog["target"] = target
    return catalog


class FieldIndex:
    """Map a state key of a loaded solution to the one field that holds it."""

    def __init__(self, catalog: dict):
        self.fields = {field["id"]: field for field in catalog["fields"]}
        self.order = sorted(self.fields, key=lambda name: self.fields[name]["at"])
        self._by_name: dict[str, str] = {}
        for namespace in ("derived", "artifact", "record", "mi", "solution"):
            for field in catalog["fields"]:
                if field["namespace"] == namespace:
                    self._by_name[field["name"]] = field["id"]

    def of(self, key: str, container: str | None = None) -> str:
        """The field of a state key. An unknown key maps to ``unclassified/*``."""
        if container == "ProblemType":
            for name in (f"problem/{key}", f"derived/ProblemType.{key}"):
                if name in self.fields:
                    return name
            return f"unclassified/ProblemType.{key}"
        if container == "InternalSupportParams":
            name = f"support/{key}"
            return name if name in self.fields else f"unclassified/InternalSupportParams.{key}"
        return self._by_name.get(key, f"unclassified/{key}")


def file_field(name: str, at: int) -> dict:
    """A field one logic file adds for a state key the generator's sources do not name.

    ``carried/*`` is a key the file stores and the loader passes through unchanged, as
    files written by an older generator have. ``unclassified/*`` is a key nothing
    explains, and tests fail when one appears.
    """
    namespace, _, key = name.partition("/")
    block = "input" if namespace == "carried" else "derived"
    field = _field(namespace, key, block, [namespace], _open(None, kind="record"))
    lanes = [lane for lane, _, _ in LANES]
    field["lane"] = namespace
    field["at"] = [lanes.index(namespace), at // WIDTH, at % WIDTH]
    return field


def catalog_bytes(catalog: dict) -> bytes:
    """The catalog's canonical file bytes, with sorted keys, a one-space indent and UTF-8."""
    return (json.dumps(catalog, sort_keys=True, indent=1, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )


__all__ = [
    "FieldIndex",
    "build_catalog",
    "capability_reads",
    "catalog_bytes",
    "expand",
    "generator_fingerprint",
    "supported_architectures",
    "value_key",
]
