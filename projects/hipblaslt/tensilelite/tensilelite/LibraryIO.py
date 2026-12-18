################################################################################
#
# Copyright (C) 2022-2026 Advanced Micro Devices, Inc. All rights reserved.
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
#
################################################################################

from .CustomKernels import getCustomKernelConfig, readCustomKernelConfig
from .ExecutionPolicy import normalize_execution_policy_with_defaults
from rocisa.enum import DataTypeEnum
from . import Contractions, SolutionLibrary
from .CustomYamlLoader import load_yaml_stream
from . import __version__
from .Common import printExit, printWarning, print2, \
                           versionIsCompatible, IsaInfo
from .Common.TimingInstrumentation import timing_context
from .Common.Architectures import gfxToIsa
from .SolutionStructs import Solution, ProblemSizes
from .SolutionStructs.CompactSolution import CompactSolution, compactLibrarySolutions
from .SolutionStructs.Solution import getTypeMismatchCollector, resetTypeMismatchCollector
from .SolutionStructs.Problem import ProblemType, problemTypeToEnum
from .Utilities import BinaryLibraryIO

from typing import IO, NamedTuple, List, Dict, Optional, Any, Union
from .Common.GlobalParameters import defaultSolution, globalParameters
from .SolutionStructs.Solution import BiasTypeArgs, ActivationArgs, GateTypeArgs
from copy import deepcopy
import io
import os
import sys
import subprocess
import re

try:
    import orjson as json
except ImportError:
    try:
        import ujson as json
        print2("orjson not installed. Fallback to ujson.")
    except ImportError:
        try:
            import simplejson as json
            print2("orjson, ujson not installed. Fallback to simplejson.")
        except ImportError:
            import json
            print2("orjson, ujson, simplejson not installed. Fallback to json.")

try:
    import yaml
except ImportError:
    printExit(
        "You must install PyYAML to use TensileLite (to parse config files). See http://pyyaml.org/wiki/PyYAML for installation instructions."
    )

try:
    from yaml import CSafeLoader as yamlLoader
except ImportError:
    from yaml import SafeLoader as yamlLoader
    printWarning("CSafeLoader not installed. Fallback to SafeLoader.")

try:
    from yaml import CSafeDumper as yamlDumper
except ImportError:
    from yaml import SafeDumper as yamlDumper
    printWarning("CSafeDumper not installed. Fallback to SafeDumper.")

# Custom YAML loader that preserves int type for 0 and 1 (doesn't auto-convert to bool)
# This allows type validation to catch int-vs-bool mismatches in YAML files.
# It derives from CSafeLoader/SafeLoader and so is safe, but bandit's B506 check only
# recognises those two names, hence the bare nosec marker at its call sites. Never spell
# that marker out with its leading hash here, or bandit parses this comment too (SEC-00404).
class StrictTypeLoader(yamlLoader):
    """YAML loader that does NOT auto-convert 0/1 to False/True.

    Standard YAML parsers treat 0 and 1 as booleans, but we want to preserve
    the actual type written in the YAML to catch type mismatches during validation.
    Accepts both YAML-standard (true/false) and Python-style (True/False) booleans.
    """
    pass

# Remove the implicit bool resolver for integers
# By default, YAML treats various forms as bool (yes/no, true/false, on/off, 0/1)
# We remove the rule that treats plain scalars matching bool patterns as booleans
# This forces explicit 'true'/'false' for booleans and preserves 0/1 as integers
StrictTypeLoader.yaml_implicit_resolvers = {
    k: [r for r in v if r[0] != 'tag:yaml.org,2002:bool']
    for k, v in yamlLoader.yaml_implicit_resolvers.items()
}

# Add back a custom bool resolver that matches true/false/True/False but NOT 0/1
# This regex matches: true, false, True, False (but not yes, no, on, off, 0, 1)
StrictTypeLoader.add_implicit_resolver(
    'tag:yaml.org,2002:bool',
    re.compile(r'^(?:true|false|True|False)$', re.X),
    list('tTfF')
)

###################
# Writing functions
###################

# YAML keywords that need quoting when used as string values
_YAML_BOOL_KEYWORDS = frozenset({
    'true', 'false', 'yes', 'no', 'on', 'off',
    'True', 'False', 'Yes', 'No', 'On', 'Off',
    'TRUE', 'FALSE', 'YES', 'NO', 'ON', 'OFF',
})
_YAML_NULL_KEYWORDS = frozenset({'null', 'Null', 'NULL', '~'})
_YAML_SPECIAL_STARTS = frozenset('-?:,[]{}#&*!|>\'"%%@`')

def _fast_yaml_scalar(v):
    """Format a Python value as an inline YAML scalar."""
    if v is None:
        return 'null'
    if isinstance(v, bool):
        return 'true' if v else 'false'
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, str):
        return _fast_yaml_str(v)
    if isinstance(v, list):
        return _fast_yaml_flow_list(v)
    return repr(v)

def _fast_yaml_str(s):
    """Format a Python string as a YAML scalar, quoting only when necessary."""
    if not s or s in _YAML_BOOL_KEYWORDS or s in _YAML_NULL_KEYWORDS:
        return f"'{s}'"
    escaped = s.replace("'", "''")
    if s[0] in _YAML_SPECIAL_STARTS or s[0] == ' ' or s[-1] == ' ':
        return f"'{escaped}'"
    if ': ' in s or ' #' in s or s.endswith(':') or '\n' in s:
        return f"'{escaped}'"
    # Check if it looks like a number
    c = s[0]
    if c.isdigit() or (c in '+-.' and len(s) > 1):
        try:
            float(s)
            return f"'{s}'"
        except ValueError:
            pass
    return s

def _fast_yaml_flow_list(lst):
    """Format a Python list as a YAML flow sequence: [a, b, c]."""
    if not lst:
        return '[]'
    return f"[{', '.join(_fast_yaml_scalar(item) for item in lst)}]"

def fast_yaml_dump(solutionStates, f):
    """
    Write a list of solution dicts as YAML, optimized for speed.

    Produces output compatible with yaml.load(f, CSafeLoader).
    Only handles the plain Python types found in solution state dicts:
    int, bool, str, float, None, list, and dict (one level of nesting).

    Limitations versus CSafeDumper:

    Structural:
      - Only one level of dict nesting. Sub-dicts whose values are themselves
        dicts fall through to repr() via _yamlScalar.
      - Lists of dicts are not supported. _yamlFlowList calls _yamlScalar on
        each item, which has no dict case and falls through to repr().
      - No block style for complex structures; everything is written
        inline/flow.
      - No YAML anchors/aliases. Shared references (e.g. the same ProblemType
        dict in multiple solutions) are duplicated in the output.

    Type handling:
      - Float special values (inf, -inf, nan) are written via repr(), which
        produces Python syntax rather than the YAML-spec forms (.inf, -.inf,
        .nan).
      - Tuples, sets, bytes, and datetime objects all fall through to repr(),
        producing Python-syntax output that is not valid YAML. CSafeDumper
        converts tuples to sequences, datetimes to timestamps, etc.

    String quoting:
      - Dict keys are never quoted. Keys that are YAML keywords (true, yes,
        null, etc.) or contain special characters are written bare.
      - No detection of YAML timestamp-like strings. Values such as
        "2024-01-01" or "12:30:00" are written unquoted and may be parsed
        back as dates or times by the loader.
      - Octal/hex-like strings (e.g. "0x1F", "0o17") may pass through
        unquoted and be misinterpreted as numbers by some YAML loaders.
      - Multiline strings (containing literal newlines) are single-quoted
        with the newline embedded directly, which can produce broken output.
        CSafeDumper uses block scalars (|) or double-quoted strings with
        escaped newlines.

    These limitations are acceptable because this writer targets the specific
    shape of solution state dicts (flat dicts with occasional one-level-deep
    sub-dicts of simple scalars). The validation in writeSolutions() catches
    any mismatch against yaml.dump output at runtime.
    """
    for sol in solutionStates:
        first = True
        for k in sorted(sol.keys()):
            v = sol[k]
            if first:
                prefix = '- '
                first = False
            else:
                prefix = '  '
            if isinstance(v, dict):
                f.write(f'{prefix}{k}:\n')
                for k2 in sorted(v.keys()):
                    f.write(f'    {k2}: {_fast_yaml_scalar(v[k2])}\n')
            else:
                f.write(f'{prefix}{k}: {_fast_yaml_scalar(v)}\n')

def write(filename_noExt, data, format="yaml"):
    """Writes data to file with specified format; extension is appended based on format."""
    if format == "yaml":
        writeYAML(filename_noExt + ".yaml", data)
    elif format == "json":
        writeJson(filename_noExt + ".json", data)
    elif format == "msgpack":
        writeMsgPack(filename_noExt + ".dat", data)
    elif format == "msgpack-indexed":
        writeMsgPackIndexed(filename_noExt + ".dat", data)
    else:
        printExit("Unrecognized write format {}".format(format))


def writeYAML(filename, data, **kwargs):
    """Writes data to file in YAML format."""
    # set default kwargs for yaml dump
    if "explicit_start" not in kwargs:
        kwargs["explicit_start"] = True
    if "explicit_end" not in kwargs:
        kwargs["explicit_end"] = True
    if "default_flow_style" not in kwargs:
        kwargs["default_flow_style"] = None

    with open(filename, "w") as f:
        yaml.dump(data, f, Dumper=yamlDumper, **kwargs)


def writeLogicYAML(filename: str, data: Union[Dict[str, Any], List[Any]]) -> None:
    """Write a library logic file in the layout of its format.

    Dict-format logic is written in the layout ``createLibraryLogic``
    produces (:func:`layoutLogicDict`). List-format logic keeps its legacy
    layout, with every mapping's keys sorted. Neither has YAML document
    markers.

    Args:
        filename: Output path.
        data: Dict- or list-format library logic. Not mutated.

    Returns:
        None.

    Raises:
        OSError: If *filename* cannot be written.
    """
    if isinstance(data, dict):
        writeYAML(filename, layoutLogicDict(data), explicit_start=False, explicit_end=False, sort_keys=False)
    else:
        writeYAML(filename, data, explicit_start=False, explicit_end=False)


def writeJson(filename, data):
    """Writes data to file in json format."""
    with open(filename, "w") as f:
        json_object = json.dumps(data, option=json.OPT_INDENT_2).decode("utf-8") if 'orjson' in sys.modules else json.dumps(data, indent=2)
        f.write(json_object)


def writeMsgPack(filename, data):
    """Writes data to file in compressed Message Pack format (.dat.zlib)."""
    BinaryLibraryIO.writeMessagePack(filename, data)

# Shared with the native reader in Serialization/SolutionLibrary.hpp.
INDEXED_FORMAT_VERSION = BinaryLibraryIO.INDEXED_FORMAT_VERSION

def writeMsgPackIndexed(filename, data):
    """Writes a MasterSolutionLibrary state dict in indexed Message Pack format.

    Same artifact contract as writeMsgPack -- zlib level 9, ".dat.zlib" on
    disk, stale uncompressed sibling removed -- but each solution is packed
    on its own into one concatenated BIN blob, described by a flat
    [index, offset, length, ...] side table. That lets the runtime hold the
    blob unparsed and deserialize only the solutions a query actually
    selects. The "library" decision tree and optional "version" are emitted
    unchanged.

    Only MasterSolutionLibrary payloads may be written this way. Flat
    dictionaries such as the per-arch lazy-loading mapping file have no
    "solutions" key and must keep using writeMsgPack.
    """
    if not isinstance(data, dict) or "solutions" not in data or "library" not in data:
        printExit("writeMsgPackIndexed requires a MasterSolutionLibrary state dict "
                  "with 'solutions' and 'library' keys")

    BinaryLibraryIO.writeMessagePack(filename, data, indexed=True)

def _writeSolutionsHeader(f: IO[str], problemSizes: Optional[ProblemSizes], biasTypeArgs: Optional[BiasTypeArgs], activationArgs: Optional[ActivationArgs], gateTypeArgs: Optional[GateTypeArgs] = None) -> None:
    """Write the YAML header (version, problem sizes, bias/activation/gate args)."""
    f.write("- MinimumRequiredVersion: {}\n".format(__version__))
    f.write("- ProblemSizes:\n")
    if problemSizes:
        for sizeRange in problemSizes.ranges:
            f.write("  - Range: {}\n".format(sizeRange))
        for problemExact in problemSizes.exacts:
            #FIXME-problem, this ignores strides:
            f.write("  - Exact: {}\n".format(problemExact))
    if biasTypeArgs:
        f.write("- BiasTypeArgs: {}\n".format([btype.value for btype in biasTypeArgs.biasTypes]))
    if activationArgs:
        f.write("- ActivationArgs:\n")
        for setting in activationArgs.settingList:
            f.write("  - [Enum: %s]\n"%(setting.activationEnum))
    if gateTypeArgs:
        f.write("- GateTypeArgs: {}\n".format([gtype.value for gtype in gateTypeArgs.gateTypes]))

def _findBodyOffset(filename: str, headerKeys: set[str]) -> int:
    """Find the character offset where solution entries begin, skipping the header."""
    with open(filename, "r") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                return pos
            if line.startswith("- "):
                key = line[2:].split(":")[0].strip()
                if key not in headerKeys:
                    return pos

def writeSolutions(filename: str, problemSizes: Optional[ProblemSizes], biasTypeArgs: Optional[BiasTypeArgs], activationArgs: Optional[ActivationArgs], solutions: list, gateTypeArgs: Optional[GateTypeArgs] = None, cache: bool = False) -> None:
    """Writes solution YAML file."""

    if cache:
        # Solutions unchanged; rewrite only the header in place
        with timing_context("python_wsol_prepare"):
            with timing_context("python_wsol_prepare_cache"):
                newHeader = io.StringIO()
                _writeSolutionsHeader(newHeader, problemSizes, biasTypeArgs, activationArgs, gateTypeArgs)
                newHeader = newHeader.getvalue()
                headerKeys = {line[2:].split(":")[0].strip()
                              for line in newHeader.splitlines() if line.startswith("- ")}
                oldBodyOffset = _findBodyOffset(filename, headerKeys)
        with timing_context("python_wsol_header"):
            if len(newHeader) == oldBodyOffset:
                # Same size header; overwrite in place, body untouched
                with open(filename, "r+") as f:
                    f.write(newHeader)
            else:
                # Header size changed; must shift the body
                with open(filename, "r+") as f:
                    f.seek(oldBodyOffset)
                    solutionsBody = f.read()
                    f.seek(0)
                    f.write(newHeader)
                    f.write(solutionsBody)
                    f.truncate()
        return

    with timing_context("python_wsol_prepare"):
        with timing_context("python_wsol_prepare_nocache"):
            solutionStates: list[dict] = []
            for solution in solutions:
                solutionState = solution.getAttributes()
                solutionState["ProblemType"] = solutionState["ProblemType"].state
                problemTypeToEnum(solutionState["ProblemType"])
                isa = solutionState["ISA"]
                solutionState["ISA"] = [isa[0], isa[1], isa[2]]
                solutionStates.append(solutionState)
    with open(filename, "w") as f:
        with timing_context("python_wsol_header"):
            _writeSolutionsHeader(f, problemSizes, biasTypeArgs, activationArgs, gateTypeArgs)
        with timing_context("python_wsol_dump"):
            fast_yaml_dump(solutionStates, f)


###############################
# Reading and parsing functions
###############################
def read(filename, customizedLoader=False):
    """Read YAML, JSON, or binary library data.

    Binary files retain their serialized schema: legacy files have a
    ``solutions`` list, while indexed files have ``solutions_index`` and
    ``solutions_blob``. Use ``Utilities.BinaryLibraryIO.iterSolutionRecords`` to
    iterate decoded solution records from either binary format.
    """
    name, extension = os.path.splitext(filename)
    if str(filename).endswith((".dat", ".dat.zlib")):
        return BinaryLibraryIO.readMessagePack(filename)
    elif extension == ".yaml":
        return load_yaml_stream(filename, StrictTypeLoader) if customizedLoader else readYAML(filename)
    if extension == ".json":
        return readJson(filename)
    else:
        printExit("Unrecognized read format {}".format(extension))


def readYAML(filename):
    """Reads and returns YAML data from file."""
    with open(filename, "r") as f:
        data = yaml.load(f, StrictTypeLoader)  # nosec B506
    return data


def readJson(filename):
    """Reads and returns JSON data from file."""
    with open(filename, "r") as f:
        data = json.loads(f.read())
    return data


def parseSolutionsFile(
        filename,
        assembler,
        splitGSU: bool,
        printSolutionRejectionReason: bool,
        printIndexAssignmentInfo: bool,
        isaInfoMap
    ):
    """Wrapper function to read and parse a solutions file."""
    return parseSolutionsData(
               read(filename),
               filename,
               assembler,
               splitGSU,
               printSolutionRejectionReason,
               printIndexAssignmentInfo,
               isaInfoMap
            )


def parseSolutionsData(
        data,
        srcFile,
        assembler,
        splitGSU: bool,
        printSolutionRejectionReason: bool,
        printIndexAssignmentInfo: bool,
        isaInfoMap
    ):
    """Parses problem sizes and solutions from the data of a solutions file."""
    if len(data) < 3:
        printExit("Solution file {} is missing required fields (len = {} < 3" \
                .format(srcFile, len(data)))

    versionString = data[0]["MinimumRequiredVersion"]
    if not versionIsCompatible(versionString):
        printWarning("Version = {} in solution file {} does not match TensileLite version = {}" \
                .format(srcFile, versionString, __version__) )

    if "ProblemSizes" not in data[1]:
        printExit("Solution file {} doesn't begin with ProblemSizes".format(srcFile))

    problemSizesConfig = data[1]["ProblemSizes"]
    solutionStartIdxInData = 2
    if (len(data) > solutionStartIdxInData) and "BiasTypeArgs" in data[solutionStartIdxInData]:
        solutionStartIdxInData += 1
    if (len(data) > solutionStartIdxInData) and "ActivationArgs" in data[solutionStartIdxInData]:
        solutionStartIdxInData += 1
    if (len(data) > solutionStartIdxInData) and "GateTypeArgs" in data[solutionStartIdxInData]:
        solutionStartIdxInData += 1
    solutions = []
    for i in range(solutionStartIdxInData, len(data)):
        solutionState = data[i]
        # force redo the deriving of parameters, make sure old version logic yamls can be validated
        solutionState["AssignedProblemIndependentDerivedParameters"] = False
        solutionState["AssignedDerivedParameters"] = False
        solutionObject = Solution(
                             solutionState,
                             splitGSU,
                             printSolutionRejectionReason,
                             printIndexAssignmentInfo,
                             assembler,
                             isaInfoMap,
                             srcFile,
                             raiseProblemTypeOnTypeMismatch=False,
                         )
        solutions.append(solutionObject)
    problemType = solutions[0]["ProblemType"]
    problemSizes = ProblemSizes(problemType, problemSizesConfig)
    return (problemSizes, solutions)

def getRealDataTypeA(dataType):
    if dataType == DataTypeEnum.Float8BFloat8.value:
        return DataTypeEnum.Float8.value
    elif dataType == DataTypeEnum.BFloat8Float8.value:
        return DataTypeEnum.BFloat8.value
    elif dataType == DataTypeEnum.Float8BFloat8_fnuz.value:
        return DataTypeEnum.Float8_fnuz.value
    elif dataType == DataTypeEnum.BFloat8Float8_fnuz.value:
        return DataTypeEnum.BFloat8_fnuz.value
    else:
        return dataType

def getRealDataTypeB(dataType):
    if dataType == DataTypeEnum.Float8BFloat8.value:
        return DataTypeEnum.BFloat8.value
    elif dataType == DataTypeEnum.BFloat8Float8.value:
        return DataTypeEnum.Float8.value
    elif dataType == DataTypeEnum.Float8BFloat8_fnuz.value:
        return DataTypeEnum.BFloat8_fnuz.value
    elif dataType == DataTypeEnum.BFloat8Float8_fnuz.value:
        return DataTypeEnum.Float8_fnuz.value
    else:
        return dataType


def normalizeLogicProblemType(problemType: Dict[str, Any]) -> None:
    """Split a library logic's mixed A/B data type into the per-operand fields (in place).

    A logic file may record only ``DataType`` for a mixed-precision problem, so
    the operand types ProblemType reads are filled in from it before it is built.
    """
    if 'MacDataTypeA' not in problemType: #it will either be set as d['MacDataType'] or a specified input
        problemType['MacDataTypeA'] = getRealDataTypeA(problemType['DataType'])

    if 'MacDataTypeB' not in problemType:
        problemType['MacDataTypeB'] = getRealDataTypeB(problemType['DataType'])

    if 'DataTypeA' not in problemType:
        problemType['DataTypeA'] = problemType['MacDataTypeA']
    else:
        problemType['DataTypeA'] = getRealDataTypeA(problemType['DataTypeA'])

    if 'DataTypeB' not in problemType:
        problemType['DataTypeB'] = problemType['MacDataTypeB']
    else:
        problemType['DataTypeB'] = getRealDataTypeB(problemType['DataTypeB'])


def fillSolutionDefaults(solutionState: Dict[str, Any], libDefaults: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return a logic solution with its missing keys filled: the file's DefaultSolution, then defaultSolution.

    The dict-format writer drops every key equal to the file's DefaultSolution, so
    a solution read back without this lacks those parameters. The execution
    policy is normalized before global defaults can look like explicit selectors.
    """
    solutionState = normalize_execution_policy_with_defaults(solutionState, libDefaults or {})
    for key, val in defaultSolution.items():
        if key not in solutionState:
            solutionState[key] = val
    return solutionState
    
class LibraryLogic(NamedTuple):
    """Return tuple for parseLibraryLogicData()"""
    schedule: str
    architecture: str
    problemType: ProblemType
    solutions: Optional[list]
    exactLogic: Optional[list]
    library: SolutionLibrary.MasterSolutionLibrary
    typeMismatches: dict = {}

def parseLibraryLogicFile(
        filename,
        assembler,
        splitGSU: bool,
        printSolutionRejectionReason: bool,
        printIndexAssignmentInfo: bool,
        isaInfoMap: Dict[str, IsaInfo],
        lazyLibraryLoading: bool
    ):
    """Wrapper function to read and parse a library logic file."""
    return parseLibraryLogicData(
               read(filename, True),
               filename,
               assembler,
               splitGSU,
               printSolutionRejectionReason,
               printIndexAssignmentInfo,
               isaInfoMap,
               lazyLibraryLoading
           )


def _companionCsvXzPath(yamlPath):
    p = yamlPath + ".csv.xz"
    return p if os.path.isfile(p) else None


def _loadMeshTableFromCsvXz(csvXzPath):
    import csv as _csv
    import lzma

    table = []
    with lzma.open(csvXzPath, "rt") as f:
        reader = _csv.reader(f)
        header = next(reader)
        numCols = len(header)
        if numCols == 6:
            if header != ["M", "N", "batch", "K", "solutionIdx", "speed"]:
                raise ValueError(
                    f"{csvXzPath}: unexpected 6-column header: {header}"
                )
            hasSpeed = True
        elif numCols == 5:
            if header != ["M", "N", "batch", "K", "solutionIdx"]:
                raise ValueError(
                    f"{csvXzPath}: unexpected 5-column header: {header}"
                )
            hasSpeed = False
        else:
            raise ValueError(
                f"{csvXzPath}: expected 5 or 6 columns, got {numCols}: {header}"
            )
        for lineNum, row in enumerate(reader, start=2):
            if len(row) != numCols:
                raise ValueError(
                    f"{csvXzPath}:{lineNum}: expected {numCols} columns, "
                    f"got {len(row)}"
                )
            key = [int(row[0]), int(row[1]), int(row[2]), int(row[3])]
            if hasSpeed:
                try:
                    speed = float(row[5])
                except (ValueError, IndexError) as e:
                    raise ValueError(
                        f"{csvXzPath}:{lineNum}: invalid speed value: {row[5]!r}"
                    ) from e
            else:
                speed = 0.0
            table.append([key, [int(row[4]), speed]])
    return table


def _validateTableSolutionIndices(table, solutions, sourcePath):
    validIndices = {s["SolutionIndex"] for s in solutions}
    if not validIndices:
        return
    csvIndices = {entry[1][0] for entry in table}
    invalid = csvIndices - validIndices
    if invalid:
        raise ValueError(
            f"{sourcePath}: references {len(invalid)} solution "
            f"index(es) not in YAML: {sorted(invalid)[:20]}"
        )


def prepareLibraryLogicDict(data: dict[str, Any]) -> None:
    """Attach runtime ``Library`` fields for dict-format library logic.

    Mirrors :func:`parseLibraryLogicList` (``FreeSize`` / ``Prediction`` vs
    ``Matching`` + ``Library`` for matching modes). Dict logic on disk uses
    top-level ``Equality``, ``GridBased``, or ``Range``; those are rewritten to
    ``LibraryType`` ``Matching`` with the original mode in ``Library["distance"]``
    (the in-memory shape ``MasterSolutionLibrary.FromOriginalState`` expects).
    ``FreeSize`` and ``Prediction`` keep their top-level type and get a reduced
    ``Library`` shape. Other ``LibraryType`` values (e.g. ``MLPClassification``)
    are left unchanged (mutates *data* in place).

    Args:
        data: Root mapping loaded from dict-format library logic.

    Returns:
        None.

    Raises:
        None.
    """
    libraryType = data["LibraryType"]
    if libraryType in ("FreeSize", "Prediction"):
        data["Library"] = {}
        data["Library"]["indexOrder"] = None
        data["Library"]["table"] = [0, len(data["Solutions"])]
        data["Library"]["distance"] = None
    elif libraryType in ("Equality", "GridBased", "MeshBased", "Range"):
        data["LibraryType"] = "Matching"
        data["Library"] = {}
        data["Library"]["indexOrder"] = data["IndexOrder"]
        data["Library"]["table"] = data["ExactLogic"]
        data["Library"]["distance"] = libraryType
        if data.get("UseKdTree", False):
            data["Library"]["useKdTree"] = True


def reorderSolutionsParams(data: Dict[str, Any]) -> None:
    """Reorder solution dict keys after list-to-dict conversion.

    Moves ``SolutionIndex``, ``SolutionUID``, ``KernelNameMin``, and
    ``SolutionNameMin`` to the top of each entry in ``data["Solutions"]``.
    ``SolutionUID`` is dropped from that lead list when the solution has no
    such field. Used when migrating legacy list-format logic to dict format
    and after :func:`reorderSolutionDictForDictMerge`.

    Args:
        data: Dict-format library logic data (mutated in place). Must contain
            a ``"Solutions"`` list of per-kernel mappings.

    Returns:
        None.

    Raises:
        None.
    """
    sols = data.get("Solutions")
    if not sols:
        return
    for solIdx in range(len(sols)):
        sol = sols[solIdx]
        keys = ["SolutionIndex", "SolutionUID", "KernelNameMin", "SolutionNameMin"]
        if "SolutionUID" not in sol:
            keys.remove("SolutionUID")
        vals: Dict[str, Any] = {}
        for key in keys:
            if key in sol:
                vals[key] = sol.pop(key)
        sols[solIdx] = {**vals, **sol}


def reorderSolutionDictForDictMerge(state: Dict[str, Any]) -> Dict[str, Any]:
    """Lay out one solution dict for dict-format library logic YAML.

    Sorts top-level keys (and sorts ``InternalSupportParams`` when it is a
    dict), then applies :func:`reorderSolutionsParams` so the three naming
    fields lead each solution block, matching merge output.

    Args:
        state: One solution entry after library-logic serialization.

    Returns:
        New mapping with reordered keys (does not mutate *state*).

    Raises:
        None.
    """
    out: Dict[str, Any] = {}
    for key in sorted(state.keys()):
        value = state[key]
        if key == "InternalSupportParams" and isinstance(value, dict):
            out[key] = dict(sorted(value.items()))
        else:
            out[key] = value
    bundle = {"Solutions": [out]}
    reorderSolutionsParams(bundle)
    return bundle["Solutions"][0]


def dropKernArgsVersion(state: Dict[str, Any]) -> Dict[str, Any]:
    """Drop ``InternalSupportParams.KernArgsVersion`` from one solution dict.

    ``InternalSupportParams.KernArgsVersion`` is dropped: it is bound to the
    generator version rather than being a tuning result, so logic files follow
    ``defaultInternalSupportParams`` instead of pinning a layout that goes
    stale. The ``.s`` metadata and benchmark solution files still carry it.

    Args:
        state: One solution entry after library-logic serialization.

    Returns:
        New mapping without ``KernArgsVersion`` (does not mutate *state*).

    Raises:
        None.
    """
    out: Dict[str, Any] = {}
    for key, value in state.items():
        if key == "InternalSupportParams" and isinstance(value, dict):
            out[key] = {k: v for k, v in sorted(value.items())
                        if k != "KernArgsVersion"}
        else:
            out[key] = value
    return out


#: Root key order ``createLibraryLogic`` writes; other keys follow in their own order.
LOGIC_ROOT_KEY_ORDER = (
    "MinimumRequiredVersion",
    "ScheduleName",
    "ArchitectureName",
    "CUCount",
    "DeviceNames",
    "ProblemType",
    "DefaultSolution",
    "Solutions",
    "IndexOrder",
    "ExactLogic",
    "RangeLogic",
    "TileSelectionIndices",
    "PerfMetric",
    "LibraryType",
)


def layoutLogicDict(data: Dict[str, Any]) -> Dict[str, Any]:
    """Lay out dict-format library logic the way ``createLibraryLogic`` writes it.

    Root keys follow ``LOGIC_ROOT_KEY_ORDER``; keys not in it follow, in
    their existing order. ``ProblemType`` and ``DefaultSolution`` keys are
    sorted and each solution goes through
    ``reorderSolutionDictForDictMerge``. No key is added or removed, so a
    file missing an optional root key stays without it.

    Args:
        data: Dict-format library logic.

    Returns:
        New mapping with reordered keys (does not mutate *data*).

    Raises:
        None.
    """
    out: Dict[str, Any] = {k: data[k] for k in LOGIC_ROOT_KEY_ORDER if k in data}
    out.update((k, v) for k, v in data.items() if k not in out)
    for key in ("ProblemType", "DefaultSolution"):
        if isinstance(out.get(key), dict):
            out[key] = dict(sorted(out[key].items()))
    if isinstance(out.get("Solutions"), list):
        out["Solutions"] = [
            reorderSolutionDictForDictMerge(s) if isinstance(s, dict) else s for s in out["Solutions"]
        ]
    return out


def _warnReplacedPredicates(customKernelName, customConfig, declared, srcFile):
    """Warn when custom.config replaces a predicate value the logic file itself declares.

    custom.config wins for every key it declares, so a logic file that narrows or widens
    a predicate differently would otherwise change meaning without notice.
    """
    for key, value in customConfig.items():
        if key.startswith("Assert") and key in declared and declared[key] != value:
            printWarning(f"custom kernel '{customKernelName}': custom.config {key} = {value!r} "
                         f"replaces {declared[key]!r} from {srcFile}")


def _problemTypeForCustomKernel(problemType, features, printIndexAssignmentInfo, srcFile):
    """Return the ProblemType one custom-kernel solution is built from.

    The logic file's ProblemType is shared (UseBias and hipblaslt_all stay on for
    every other solution). A handwritten kernel whose custom.config Features declare
    SupportsBias, SupportsActivation or SupportsScaleAlpha false has no such kernargs,
    so that one solution must reject those problems and fall through. A config
    without Features, or with the flag absent or true, is never restricted. The
    config ProblemType flags are deliberately not consulted, so kernels that predate
    Features keep their behaviour.

    Returns the shared problemType itself when Features apply no restriction or the
    restriction changes nothing (the logic file already has bias, activation and
    scale-alpha-vector off), otherwise a new ProblemType built from a copy of its
    state with the restriction applied. Neither argument is modified.
    """
    if not isinstance(features, dict):
        return problemType
    restrictBias = features.get("SupportsBias", True) is False
    restrictScaleAlphaVec = features.get("SupportsScaleAlpha", True) is False
    restrictActivation = features.get("SupportsActivation", True) is False
    if not (restrictBias or restrictActivation or restrictScaleAlphaVec):
        return problemType
    state = dict(problemType.state)
    if restrictScaleAlphaVec:
        state["UseScaleAlphaVec"] = 0
    if restrictBias:
        state["UseBias"] = 0
    if restrictActivation:
        # ProblemType treats a present Activation key as enabled even when the
        # value is false, unless ActivationType is outside all/hipblaslt_all.
        state.pop("Activation", None)
        state["ActivationType"] = "none"
    restricted = ProblemType(state, printIndexAssignmentInfo, srcFile=srcFile, raiseOnTypeMismatch=False)
    return problemType if restricted.state == problemType.state else restricted


class _BuildSolution:
    """Build runtime records from generators owned by a create-library worker."""

    @staticmethod
    def FromSolutionStruct(solution, splitGSU, printSolutionRejectionReason,
                           printIndexAssignmentInfo, assembler, isaInfoMap):
        return Contractions.Solution.FromOriginalState(
            solution._state, splitGSU, printSolutionRejectionReason,
            printIndexAssignmentInfo, assembler, isaInfoMap, solution.srcName,
            raiseProblemTypeOnTypeMismatch=False, _ownedSolution=solution,
        )


LOGIC_SOLUTION_SHARD_THRESHOLD = 512
LOGIC_SOLUTION_SHARD_SIZE = 256


class _LogicSolutionContext(NamedTuple):
    archName: str
    cuCount: Optional[int]
    deviceNames: Optional[list]
    problemType: ProblemType
    libDefaults: dict
    splitGSU: bool
    printSolutionRejectionReason: bool
    printIndexAssignmentInfo: bool
    assembler: Any
    isaInfoMap: Dict[str, IsaInfo]
    srcFile: str
    compactWith: Any
    forceRebuild: bool


class _PreparedLogicHeader(NamedTuple):
    data: dict
    context: _LogicSolutionContext
    lazyLibraryLoading: bool


class LogicSolutionBatches(NamedTuple):
    header: _PreparedLogicHeader
    slices: list


def mergeTypeMismatchSnapshot(aggregate, snapshot):
    """Add a parser's detached mismatch counts without touching its collector."""
    for key, entry in snapshot.items():
        target = aggregate.setdefault(key, {"count": 0, "values": set(), "files": set()})
        target["count"] += entry["count"]
        target["values"].update(entry["values"])
        target["files"].update(entry["files"])


def _prepareLibraryLogicData(data, srcFile, printIndexAssignmentInfo):
    resetTypeMismatchCollector()
    if isinstance(data, list):
        data = parseLibraryLogicList(data, srcFile)
    elif isinstance(data, dict):
        prepareLibraryLogicDict(data)

    if data.get("Library", {}).get("distance") == "MeshBased" and srcFile:
        companion = _companionCsvXzPath(srcFile)
        if data.get("Library", {}).get("table"):
            if companion:
                printWarning(f"Companion CSV {companion} ignored — "
                             f"table already present in YAML")
        else:
            if not companion:
                printExit(f"No companion CSV found for {srcFile} and "
                          f"ExactLogic is empty")
            else:
                data["Library"]["table"] = _loadMeshTableFromCsvXz(companion)
                data["ExactLogic"] = data["Library"]["table"]
                _validateTableSolutionIndices(
                    data["Library"]["table"], data.get("Solutions", []), companion
                )

    if "CUCount" not in data:
        data["CUCount"] = None
    normalizeLogicProblemType(data["ProblemType"])

    if not versionIsCompatible(data["MinimumRequiredVersion"]):
        printWarning("Version = {} in library logic file {} does not match TensileLite version = {}" \
                .format(srcFile, data["MinimumRequiredVersion"], __version__) )

    # unpack problemType
    problemType = ProblemType(
        data["ProblemType"],
        printIndexAssignmentInfo,
        srcFile=srcFile,
        raiseOnTypeMismatch=False,
    )
    return data, problemType, getTypeMismatchCollector()


def _parseLogicSolutions(rawSolutions, context):
    problemType = context.problemType
    srcFile = context.srcFile
    printIndexAssignmentInfo = context.printIndexAssignmentInfo

    def solutionStateToSolution(solutionState) -> Optional[Solution]:
        declared = dict(solutionState)
        solutionState = fillSolutionDefaults(solutionState, context.libDefaults)

        if "KernelLanguage" not in solutionState.keys():
            solutionState["KernelLanguage"] = defaultSolution["KernelLanguage"]
        if "CustomKernelName" not in solutionState.keys():
            solutionState["CustomKernelName"] = defaultSolution.get("CustomKernelName", "")

        if solutionState["KernelLanguage"] == "Assembly":
            solutionState["ISA"] = gfxToIsa(context.archName)
        solutionState["CUCount"] = context.cuCount
        solutionState["DeviceNames"] = context.deviceNames
        # force redo the deriving of parameters, make sure old version logic yamls can be validated
        solutionState["AssignedProblemIndependentDerivedParameters"] = False
        solutionState["AssignedDerivedParameters"] = False
        customKernelName = None
        ck = solutionState.get("CustomKernel")
        if isinstance(ck, dict) and ck.get("name") and not ck.get("generated", False):
            customKernelName = ck["name"]
        elif solutionState.get("CustomKernelName", ""):
            customKernelName = solutionState["CustomKernelName"]

        features = None
        if customKernelName:
            isp = {}
            if "InternalSupportParams" in solutionState:
                isp = solutionState["InternalSupportParams"]
            try:
                rawConfig = readCustomKernelConfig(customKernelName)
                # getCustomKernelConfig drops Features, so keep the declaration.
                features = rawConfig.get("Features")
                customConfig = getCustomKernelConfig(
                    customKernelName, isp, kernelConfig=rawConfig, problemType=problemType
                )
            except (RuntimeError, KeyError, TypeError) as e:
                printWarning(f"Skipping custom kernel '{customKernelName}': "
                             f"missing or invalid custom.config ({e})")
                return None
            _warnReplacedPredicates(customKernelName, customConfig, declared, srcFile)
            solutionState = normalize_execution_policy_with_defaults(customConfig, solutionState)

            if "MatrixInstruction" in customConfig and len(customConfig["MatrixInstruction"]) != 4:
                raise ValueError(f"Custom kernel MatrixInstruction can only be of length 4, found {customConfig['MatrixInstruction']}")
        if len(problemType.get("ScaleBlockSizesA", [])) > 1:
            args = solutionState.get("CustomKernel", {}).get("args", [])
            if not any(a.get("semantic") == "ScaleBlockSizeA" for a in args):
                raise ValueError("ScaleBlockSizesA requires a custom runtime group-size argument")
        # A restricting custom.config must not leak into the library ProblemType
        # that every other solution shares.
        solutionState["ProblemType"] = _problemTypeForCustomKernel(
            problemType, features, printIndexAssignmentInfo, srcFile)
        if 'MacDataTypeA' not in solutionState["ProblemType"]: #it will either be set as d['MacDataType'] or a specified input
            solutionState["ProblemType"]['MacDataTypeA'] = getRealDataTypeA(solutionState["ProblemType"]['DataType'])

        if 'MacDataTypeB' not in solutionState["ProblemType"]:
            solutionState["ProblemType"]['MacDataTypeB'] = getRealDataTypeB(solutionState["ProblemType"]['DataType'])

        if 'DataTypeA' not in solutionState["ProblemType"]:
            solutionState["ProblemType"]['DataTypeA'] = solutionState["ProblemType"]['MacDataTypeA']
        else:
            solutionState["ProblemType"]['DataTypeA'] = getRealDataTypeA(solutionState["ProblemType"]['DataTypeA'])

        if 'DataTypeB' not in solutionState["ProblemType"]:
            solutionState["ProblemType"]['DataTypeB'] = solutionState["ProblemType"]['MacDataTypeB']
        else:
            solutionState["ProblemType"]['DataTypeB'] = getRealDataTypeB(solutionState["ProblemType"]['DataTypeB'])

        return Solution(
            solutionState,
            context.splitGSU,
            context.printSolutionRejectionReason,
            printIndexAssignmentInfo,
            context.assembler,
            context.isaInfoMap,
            srcFile,
            raiseProblemTypeOnTypeMismatch=False,
        )

    resetTypeMismatchCollector()
    solutions = []
    skipped = 0
    for rawSolution in rawSolutions:
        solution = solutionStateToSolution(rawSolution)
        if solution is None:
            skipped += 1
        else:
            solutions.append(solution)
    return solutions, skipped, getTypeMismatchCollector()


def _logicSolutionClass(context, mismatches):
    if (context.compactWith is not None and not context.forceRebuild
            and not mismatches and not context.printIndexAssignmentInfo
            and not globalParameters["PrintLDSLayout"]):
        return _BuildSolution
    return Contractions.Solution


def _warnSkippedSolutions(skipped):
    if skipped:
        printWarning(f"Skipped {skipped} solution(s) due to missing or invalid custom.config")


def parseLibraryLogicData(
        data,
        srcFile,
        assembler,
        splitGSU: bool,
        printSolutionRejectionReason: bool,
        printIndexAssignmentInfo: bool,
        isaInfoMap: Dict[str, IsaInfo],
        lazyLibraryLoading: bool,
        *,
        compactWith=None,
        shardThreshold=None,
        shardSize=LOGIC_SOLUTION_SHARD_SIZE,
    ):
    """Parse a logic document, or prepare batches when compacting a large file.

    Without compactWith, retain the editable generators and raw matching rows
    in the LibraryLogic result. Compact callers can opt into batching by
    supplying a shardThreshold.
    """
    data, problemType, headerTypeMismatches = _prepareLibraryLogicData(
        data, srcFile, printIndexAssignmentInfo
    )
    # Per-file defaults: fill missing solution keys from this first, then defaultSolution.
    libDefaults: dict[str, Any] = (
        dict(data["DefaultSolution"])
        if isinstance(data.get("DefaultSolution"), dict)
        else {}
    )

    rawSolutions = data["Solutions"]
    batchSolutions = (
        compactWith is not None and shardThreshold is not None and len(rawSolutions) > shardThreshold
    )
    context = _LogicSolutionContext(
        data["ArchitectureName"], data["CUCount"], data.get("DeviceNames"),
        problemType, libDefaults, splitGSU, printSolutionRejectionReason,
        printIndexAssignmentInfo, assembler, isaInfoMap, srcFile, compactWith,
        batchSolutions and bool(headerTypeMismatches),
    )
    if batchSolutions:
        # Keep only the fields needed to build the runtime hierarchy. In
        # particular ExactLogic aliases Library["table"] in matching YAML.
        headerData = {
            key: data[key] for key in (
                "ScheduleName", "ArchitectureName", "CUCount", "DeviceNames",
                "ProblemType", "PerfMetric", "LibraryType", "Library",
            ) if key in data
        }
        if data["LibraryType"] == "Matching":
            headerData["Library"] = SolutionLibrary.MatchingLibrary.PackOriginalState(
                data["Library"], data["ProblemType"]
            )
        header = _PreparedLogicHeader(headerData, context, lazyLibraryLoading)
        slices = [
            rawSolutions[i:i + shardSize] for i in range(0, len(rawSolutions), shardSize)
        ]
        return LogicSolutionBatches(header, slices)

    # Historically the parser resets the collector after constructing the file
    # ProblemType. Report the mismatches from the first pass over solutions.
    # Each solution checks its own ProblemType, including any custom overrides.
    solutions, skipped, typeMismatches = _parseLogicSolutions(rawSolutions, context)
    _warnSkippedSolutions(skipped)
    solutionClass = _logicSolutionClass(context, typeMismatches)
    newLibrary, _ = SolutionLibrary.MasterSolutionLibrary.FromOriginalState(
        data,
        solutions,
        splitGSU,
        printSolutionRejectionReason,
        printIndexAssignmentInfo,
        assembler,
        isaInfoMap,
        lazyLibraryLoading,
        logicFile=srcFile,
        solutionClass=solutionClass,
    )

    exactLogic = data.get("ExactLogic")
    if compactWith is not None:
        # Runtime records can borrow lists from transferred generators.
        # Compact now so edits after hydration cannot change a runtime record.
        compactLibrarySolutions(newLibrary, splitGSU, compactWith)
        solutions = exactLogic = None
    return LibraryLogic(data["ScheduleName"], data["ArchitectureName"], problemType,
                        solutions, exactLogic, newLibrary, typeMismatches)


def parseLogicSolutionShard(shardIdx, rawSlice, context):
    """Build and compact one ordered slice of a logic file's solutions."""
    solutions, skipped, mismatches = _parseLogicSolutions(rawSlice, context)
    solutionClass = _logicSolutionClass(context, mismatches)
    ptStrCache = {}
    records = []
    for solution in solutions:
        record = solutionClass.FromSolutionStruct(
            solution, context.splitGSU, context.printSolutionRejectionReason,
            context.printIndexAssignmentInfo, context.assembler, context.isaInfoMap,
        )
        record.originalSolution = CompactSolution.fromSolution(
            record.originalSolution, context.splitGSU, context.compactWith,
            _ptStrCache=ptStrCache,
        )
        records.append(record)
    return shardIdx, records, skipped, mismatches


def assembleLogicSolutionShards(header, shards):
    """Bind a file's completed shards to its matching table in YAML order."""
    records = []
    skipped = 0
    # The legacy parser resets its collector after building the file's
    # ProblemType. Each shard reports its first pass over the solutions.
    mismatches = {}
    for shardIdx in range(len(shards)):
        _, shardRecords, shardSkipped, shardMismatches = shards[shardIdx]
        records.extend(shardRecords)
        skipped += shardSkipped
        mergeTypeMismatchSnapshot(mismatches, shardMismatches)
    _warnSkippedSolutions(skipped)
    data, context = header.data, header.context
    library, _ = SolutionLibrary.MasterSolutionLibrary.FromSolutionRecords(
        data, records, header.lazyLibraryLoading, logicFile=context.srcFile
    )
    return LibraryLogic(
        data["ScheduleName"], context.archName, context.problemType,
        None, None, library, mismatches,
    )


def parseLibraryLogicList(data, srcFile="?"):
    """Parses the data of a matching table style library logic file."""
    if len(data) < 9:
        printExit("Library logic file {} is missing required fields (len = {} < 9)" \
                .format(srcFile, len(data)))

    rv = {}
    rv["MinimumRequiredVersion"] = data[0]["MinimumRequiredVersion"]
    rv["ScheduleName"] = data[1]

    if isinstance(data[2], dict):
        rv["ArchitectureName"] = data[2]["Architecture"]
        rv["CUCount"] = data[2].get("CUCount")
        # Optional, and carried only when declared, so a file written before this
        # key existed parses to exactly the dict it did before.
        if data[2].get("UseKdTree", False):
            rv["UseKdTree"] = True
    else:
        rv["ArchitectureName"] = data[2]
        rv["CUCount"] = None

    rv["DeviceNames"] = data[3]
    rv["ProblemType"] = data[4]

    if len(data) > 12 and data[12]:
        rv["DefaultSolution"] = data[12]
    else:
        rv["DefaultSolution"] = dict(sorted(defaultSolution.items()))

    rv["Solutions"] = data[5]
    rv["IndexOrder"] = data[6]
    rv["ExactLogic"] = data[7]
    rv["RangeLogic"] = data[8]
    # Tile-selection logic (list index 9); usually None in matching-table files.
    rv["TileSelectionIndices"] = data[9] if len(data) > 9 else None

    # optional fields
    if len(data) > 10 and data[10]:
        rv["PerfMetric"] = data[10]

    # library logic fields
    libraryType = None
    if len(data) > 11 and data[11]:
        libraryType = data[11]
    else:
        printExit("Library logic file {} is missing required field matching property." \
                .format(srcFile))
    if libraryType in ("FreeSize", "Prediction"):
        rv["LibraryType"] = libraryType
        rv["Library"] = {}
        rv["Library"]["indexOrder"] = None
        rv["Library"]["table"] = [0, len(data[5])]
        rv["Library"]["distance"] = None
    else:
        rv["LibraryType"] = "Matching"
        rv["Library"] = {}
        rv["Library"]["indexOrder"] = data[6]
        rv["Library"]["table"] = data[7]
        rv["Library"]["distance"] = libraryType
        if rv.get("UseKdTree"):
            rv["Library"]["useKdTree"] = True

    return rv


def rawLibraryLogic(data):
    """Returns a tuple of the data in a library logic file."""
    if isinstance(data, dict):
        versionString = {"MinimumRequiredVersion": data.get("MinimumRequiredVersion")}
        scheduleName = data.get("ScheduleName")

        architectureName = data.get("ArchitectureName")
        cuCount = data.get("CUCount")
        useKdTree = data.get("UseKdTree", False)
        if cuCount is not None or useKdTree:
            architectureName = {"Architecture": architectureName}
            # Each key is emitted only when set, so unaffected files round-trip
            # byte-identically and a table that is not CU-scoped can still
            # declare UseKdTree without inventing a null CUCount.
            if cuCount is not None:
                architectureName["CUCount"] = cuCount
            if useKdTree:
                architectureName["UseKdTree"] = True

        deviceNames = data.get("DeviceNames")
        problemTypeState = data.get("ProblemType")
        solutionStates = data.get("Solutions")
        indexOrder = data.get("IndexOrder")
        exactLogic = data.get("ExactLogic")
        rangeLogic = data.get("RangeLogic")

        # Preserve legacy optional-field ordering (list format indexes 9..12).
        otherFields = [
            data.get("TileSelectionIndices"),
            data.get("PerfMetric"),
            data.get("LibraryType"),
            data.get("DefaultSolution"),
        ]
    else:
        versionString = data[0]
        scheduleName = data[1]
        architectureName = data[2]
        deviceNames = data[3]
        problemTypeState = data[4]
        solutionStates = data[5]
        indexOrder = data[6]
        exactLogic = data[7]
        rangeLogic = data[8]
        otherFields = []

        dataLength = len(data)
        if dataLength > 9:
            for idx in range(9, dataLength):
                otherFields.append(data[idx])

    return (versionString, scheduleName, architectureName, deviceNames,\
            problemTypeState, solutionStates, indexOrder, exactLogic, rangeLogic, otherFields)


#################
# Other functions
#################
def getCUCount() -> int:
    """Return the number of CU Count in current Hardware."""
    CU = os.environ.get("CU", None)
    if CU is None:
        try:
            res = subprocess.run("rocminfo | grep Compute", stdout=subprocess.PIPE, shell=True, env={**os.environ, "ROCR_VISIBLE_DEVICES": "0"})
            CU_RE = r"Compute Unit:(?P<COMPUTE_UNIT>[\w ]+)"
            lines = res.stdout.decode("utf-8").strip().split('\n')
            if lines:
                match = re.search(CU_RE, lines[-1])
                if match:
                    CU = int(match.group('COMPUTE_UNIT').strip())
        except Exception:
            pass

    if CU is None:
        printExit("Failed to get Compute Unit count from rocminfo or env variable 'CU'")

    return int(CU)

def createLibraryLogic(
    schedulePrefix: str,
    architectureName: str,
    deviceNames: list[str],
    libraryType: str,
    logicTuple: tuple[Any, ...],
) -> dict[str, Any]:
    """Build dict-format library logic data for YAML output.

    Emits the root mapping written for YAML (``ProblemType``, ``Solutions``,
    ``ExactLogic``, etc.) including sorted ``ProblemType`` keys and merge-aligned
    solution key layout (``SolutionIndex``, ``SolutionUID``,
    ``KernelNameMin``, ``SolutionNameMin``, then remaining keys).
    ``DefaultSolution`` is a sorted snapshot of
    ``defaultSolution`` at write time; any solution field equal to that snapshot
    is omitted from per-solution dicts so defaults live only under
    ``DefaultSolution``.

    Args:
        schedulePrefix: Schedule name string (e.g. ``"tensilelite"``).
        architectureName: Lowercase GPU architecture tag (e.g. ``"gfx950"``).
        deviceNames: ROCm / TensileLite device name strings for this logic file.
        libraryType: Library tuning mode (e.g. ``"GridBased"``, ``"Equality"``).
        logicTuple: ``(problemType, solutions, indexOrder, exactLogic, rangeLogic,
            optional tileSelectionSolutions, optional tileSelectionIndices,
            perfMetric, ...)`` as produced by the analysis pipeline.

    Returns:
        Root dict suitable for :func:`writeYAML`.

    Raises:
        None.
    """
    problemType = logicTuple[0]
    solutions   = logicTuple[1]
    indexOrder  = logicTuple[2]
    exactLogic  = logicTuple[3]
    rangeLogic  = logicTuple[4]

    tileSelectionSolutions = logicTuple[5] if len(logicTuple) > 5 else None
    tileSelectionIndices = logicTuple[6] if len(logicTuple) > 6 else None
    tileSelection = tileSelectionIndices is not None
    tileSelectionLogic = (
        {"TileSelectionIndices": tileSelectionIndices} if tileSelection else None
    )
    CUCount = getCUCount()

    fileDefaultSolution = dict(sorted(defaultSolution.items()))

    # Avoid mutating the caller-owned ProblemType object while serializing.
    problemTypeState = deepcopy(problemType.state)
    for field in ("DataType", "MacDataTypeA", "MacDataTypeB", "DataTypeA", "DataTypeB",
                  "DataTypeE", "DataTypeAmaxD", "DestDataType", "ComputeDataType",
                  "ActivationComputeDataType", "ActivationType", "F32XdlMathOp"):
        problemTypeState[field] = problemTypeState[field].value
    problemTypeState["BiasDataTypeList"] = [b.value for b in problemTypeState["BiasDataTypeList"]]
    if "GateResidualDataTypeList" in problemTypeState:
        problemTypeState["GateResidualDataTypeList"] = [
            b.value for b in problemTypeState["GateResidualDataTypeList"]
        ]
    for opt in ("DataTypeMetadata", "DataTypeMXSA", "DataTypeMXSB"):
        if opt in problemTypeState:
            problemTypeState[opt] = problemTypeState[opt].value

    def _removeDefaultVals(params: Dict[str, Any]) -> None:
        for k in list(params.keys()):
            if k in fileDefaultSolution and params[k] == fileDefaultSolution[k]:
                del params[k]

    solutionList: list[Dict[str, Any]] = []
    for solution in solutions:
        solutionState = solution.getAttributes()
        _removeDefaultVals(solutionState)
        isa = solutionState["ISA"]
        solutionState["ISA"] = [isa[0], isa[1], isa[2]]
        if "ProblemType" in solutionState:
            del solutionState["ProblemType"]
        solutionList.append(solutionState)

    if tileSelectionSolutions:
        for solution in tileSelectionSolutions:
            solutionState = solution.getAttributes()
            _removeDefaultVals(solutionState)
            if "ProblemType" in solutionState:
                del solutionState["ProblemType"]
            solutionList.append(solutionState)

    exactLogicList = [[list(k), v] for k, v in exactLogic.items()] if exactLogic else None
    perfMetric = logicTuple[7]

    problemTypeForDict = dict(sorted(problemTypeState.items()))
    solutionsForDict = [
        reorderSolutionDictForDictMerge(dropKernArgsVersion(dict(s))) for s in solutionList
    ]
    cuCount = CUCount if architectureName == "gfx942" and CUCount and CUCount != 304 else None
    data: dict[str, Any] = {
        "MinimumRequiredVersion": __version__,
        "ScheduleName": schedulePrefix,
        "ArchitectureName": architectureName,
        "CUCount": cuCount,
        "DeviceNames": deviceNames,
        "ProblemType": problemTypeForDict,
        "DefaultSolution": fileDefaultSolution,
        "Solutions": solutionsForDict,
        "IndexOrder": indexOrder,
        "ExactLogic": exactLogicList,
        "RangeLogic": rangeLogic,
        "TileSelectionIndices": tileSelectionLogic,
        "PerfMetric": perfMetric,
        "LibraryType": libraryType,
    }
    return data
