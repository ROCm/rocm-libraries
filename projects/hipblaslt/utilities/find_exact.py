################################################################################
#
# Copyright (C) 2023 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell cop-
# ies of the Software, and to permit persons to whom the Software is furnished
# to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IM-
# PLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNE-
# CTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
################################################################################

import argparse
from collections import defaultdict
import copy
import glob
import importlib.util
import itertools
import multiprocessing as mp
import os
import re
import subprocess
import sys
from pathlib import Path
try:
    import yaml
except ImportError:
    assert 0 and \
        "You must install PyYAML to use TensileLite (to parse config files). See http://pyyaml.org/wiki/PyYAML for installation instructions."

from dataclasses import dataclass, field
try:
    from tqdm import tqdm
except ImportError:
    assert 0 and \
            "You must install tqdm."
from typing import List, Optional
try:
    from yaml import CSafeLoader as SafeLoader
except ImportError:
    from yaml import SafeLoader
    assert 0 and "CSafeLoader not installed. Fallback to SafeLoader."

from fix_yaml_types import fix_content

#####################################################
# Parameters
#####################################################
globalParameters = {}
globalParameters["BuildDir"] = ""
globalParameters["WorkingDir"] = {}
globalParameters["WorkingDir"]["Bench"] = "0_Bench"
globalParameters["WorkingDir"]["LogicYaml"] = "1_LogicYaml"
globalParameters["WorkingDir"]["GridYaml"] = "2_GridYaml"
globalParameters["MatchTablePath"] = "/device-library/MatchTable.yaml"

SOLUTION_UID_RE = re.compile(r"0[uU][0-9A-Za-z]+")


def _load_solution_id_gen():
    """Import ``tensilelite.SolutionIdGen``, from this checkout when not installed.

    find_exact runs from ``projects/hipblaslt/utilities``, next to the
    ``tensilelite`` package. An installed TensileLite older than SolutionUIDs
    lacks the module, and once Python has imported that package, adding the
    checkout to ``sys.path`` does not replace it, so the checkout's file is
    loaded by path. It imports only the standard library.

    Args:
        None.

    Returns:
        The ``tensilelite.SolutionIdGen`` module.

    Raises:
        ImportError: If the module is neither installed nor in this checkout.
    """
    try:
        from tensilelite import SolutionIdGen
        return SolutionIdGen
    except ImportError:
        pass
    path = Path(__file__).resolve().parent.parent / "tensilelite" / "tensilelite" / "SolutionIdGen.py"
    if not path.is_file():
        raise ImportError(
            "tensilelite.SolutionIdGen is not installed and not in this checkout "
            f"({path}); install a TensileLite with SolutionUID support"
        )
    spec = importlib.util.spec_from_file_location("_find_exact_solution_id_gen", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SolutionIdGen = _load_solution_id_gen()
encode_solution_uid = SolutionIdGen.encode_solution_uid
decode_solution_uid = SolutionIdGen.decode_solution_uid


def extract_solution_uid(text: str) -> int:
    """Extract and decode one SolutionUID token from benchmark text.

    Args:
        text: Benchmark output line containing a SolutionUID.

    Returns:
        Decoded unsigned 64-bit SolutionUID.

    Raises:
        ValueError: If no canonical SolutionUID token is present.
    """
    match = SOLUTION_UID_RE.search(text)
    if match is None:
        raise ValueError(f"No SolutionUID found in line: {text.rstrip()}")
    return decode_solution_uid(match.group())


def load_match_table(table_file: str) -> dict:
    """Load a UID-keyed MatchTable.yaml.

    Args:
        table_file: Path to the generated MatchTable.yaml.

    Returns:
        Mapping from SolutionUID to ``[logic YAML path, local SolutionIndex]``.

    Raises:
        ValueError: If the file is not a mapping, or a key is not a canonical
            SolutionUID, as in a MatchTable keyed by solution index.
    """
    data = readYaml(table_file)
    if not isinstance(data, dict):
        raise ValueError("MatchTable must contain a mapping: %s" % table_file)
    table = {}
    for uid, location in data.items():
        try:
            table[decode_solution_uid(uid)] = location
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"MatchTable key {uid!r} is not a SolutionUID ({error}); regenerate "
                f"{table_file} with a TensileCreateLibrary that keys it by SolutionUID"
            ) from error
    return table


def read_winner_block(lines: list) -> tuple:
    """Read the winner header, values, and SolutionUID from one bench output.

    ``hipblaslt-bench --print_kernel_info`` prints, for each candidate, a CSV
    header, a CSV value row, then ``--Solution index:``, ``--Solution UID:``, and
    the name lines. With more than one candidate it then prints ``Winner:`` and
    the winner's block. A single candidate gets no ``Winner:`` block, so its one
    measurement is the result.

    Args:
        lines: Lines of one bench output file.

    Returns:
        Tuple ``(header, values, solution_uid)`` for the last ``Winner:`` block,
        or for the only measurement when there is none. ``header`` and
        ``values`` are the CSV lines and ``solution_uid`` is the decoded UID.

    Raises:
        ValueError: If the ``Winner:`` block has no ``--Solution UID:`` line, or
            there is no ``Winner:`` block and not exactly one measurement with a UID.
    """
    for num in range(len(lines) - 1, -1, -1):
        if "Winner:" not in lines[num]:
            continue
        block = lines[num + 1 : num + 5]
        if len(block) < 4 or "--Solution UID:" not in block[3]:
            raise ValueError("Winner block has no '--Solution UID:' line")
        return block[0], block[1], extract_solution_uid(block[3])
    starts = [num for num, line in enumerate(lines) if "--Solution index:" in line]
    if len(starts) != 1:
        raise ValueError(
            "Winner block not found, and the output has %d measurements, not one" % len(starts)
        )
    num = starts[0]
    if num < 2 or num + 1 >= len(lines) or "--Solution UID:" not in lines[num + 1]:
        raise ValueError("Winner block not found, and the measurement has no '--Solution UID:' line")
    return lines[num - 2], lines[num - 1], extract_solution_uid(lines[num + 1])


_SELECTOR_OPTIONS = ("--algo_method", "--solution_uid", "--solution_index", "--requested_solution")


def replay_command(command: list, method: str, option: str, value: str) -> list:
    """Rebuild a recorded bench command with one explicit solution selector.

    The recorded command can carry any of ``--algo_method``, ``--solution_uid``,
    ``--solution_index`` and ``--requested_solution``. They are all removed, so
    the replay selects only what is appended here.

    Args:
        command: The recorded command, split into arguments.
        method: Value for ``--algo_method``, such as ``heuristic`` or ``uid``.
        option: The selector option to add, such as ``--solution_uid``.
        value: The value of ``option``.

    Returns:
        A new argument list ending in ``--algo_method method option value``.

    Raises:
        ValueError: If a selector option in ``command`` has no value after it.
    """
    replay = []
    args = iter(command)
    for arg in args:
        if arg in _SELECTOR_OPTIONS:
            if next(args, None) is None:
                raise ValueError("%s has no value in the recorded command" % arg)
            continue
        replay.append(arg)
    return replay + ["--algo_method", method, option, value]


def read_heuristic_selection(lines: list) -> tuple:
    """Read the grid point the heuristic matched and the SolutionUID it selected there.

    TensileLite prints both on one line, ``Solution UID selected: <uid> at <m>,
    <n>, <b>, <k>``, on the distance-table and ``GridBased`` lookups, so the point
    is the one the UID was selected at. The ``Equality`` and ``Range`` lookups
    print none.

    Args:
        lines: Lines of a bench output run with ``TENSILE_DB=0x16``.

    Returns:
        Tuple ``(grid_point, solution_uid)`` from the first such line, or
        ``([], 0)`` when there is none or its point has fewer than four numbers.

    Raises:
        ValueError: If the UID is not a decimal integer or a coordinate is not an integer.
    """
    marker = "Solution UID selected:"
    for line in lines:
        if marker not in line:
            continue
        uid_text, _, point_text = line.split(marker, 1)[1].partition(" at ")
        numbers = [x.strip() for x in point_text.split(",") if x.strip()]
        if len(numbers) < 4:
            return [], 0
        return [int(x) for x in numbers[:4]], int(uid_text.strip())
    return [], 0


defaultBenchOptions = {"ProblemType": {
    "TransposeA": False,
    "TransposeB": False,
    "ComputeInputDataType": "s",
    "ComputeDataType": "s",
    "DataTypeC": "s",
    "DataTypeD": "s",
    "UseBias": 0
}, "TestConfig": {
    "ColdIter": 20,
    "Iter": 100,
    "AlgoMethod": "all",
    "RequestedSolutions": 2, # Only works in AlgoMethod heuristic
    "SolutionUid": 0, # Only works in AlgoMethod uid; 0 runs the first supported solution, so tune with AlgoMethod all
    "ApiMethod": "cpp",
    "RotatingBuffer": 512,
    "Device": 0,
}, "TuningParameters": {
    "SplitK": [0]
}, "ProblemSizes": []}
defaultCreateLogicOptions = {}  # Currently unused

#####################################################
# Functions
#####################################################
#########
# Need to find a way to call these functions from the TensileLite package.
def ensurePath(path):
  try:
    os.makedirs(path)
  except FileExistsError:
    pass
  except OSError:
    str1 = "Failed to create directory \"%s\" " % (path)
    assert 0 and str1
  return path

def readYaml(filename):
    try:
        with open(filename, "r") as f:
            data = yaml.load(f, SafeLoader)
            return data
    except:
        str1 = "Failed to read yaml file %s"%filename
        assert 0 and str1

def writeYAML(filename, data, **kwargs):
    """Writes data to file in YAML format."""
    # set default kwags for yaml dump
    if "explicit_start" not in kwargs:
        kwargs["explicit_start"] = True
    if "explicit_end" not in kwargs:
        kwargs["explicit_end"] = True
    if "default_flow_style" not in kwargs:
        kwargs["default_flow_style"] = None

    with open(filename, "w") as f:
        f.write(fix_content(yaml.dump(data, **kwargs)))
#########

def dataType2Bench(dataType):
    if dataType == "H":
        return "f16_r"
    elif dataType == "B":
        return "bf16_r"
    elif dataType == "S":
        return "f32_r"
    elif dataType == "FP8N":
        return "f8_fnuz_r"
    elif dataType == "FP8":
        return "f8_r"
    else:
        assert 0

def computeType2Bench(dataTypeA, dataTypeB, computeInputDataType, computeDataType):
    needCvt = False
    if (dataTypeA != computeInputDataType) or (dataTypeB != computeInputDataType):
        needCvt = True
    if computeDataType == "S":
        if needCvt:
            if computeInputDataType == "B":
                return "f32_bf16_r"
            else:
                return "f32_f16_r"
        else:
            return "f32_r"
    else:
        assert 0

def run_bench(command: list, output_path: str, env: Optional[dict] = None) -> bool:
    """Run hipblaslt-bench with its output in a file, and report a failed run.

    A failed run's output is renamed to ``<output_path>.failed``, so the
    ``result_*.txt`` scans of the later steps do not read it.

    Args:
        command: The bench command.
        output_path: File for the bench's standard output.
        env: Environment of the run, or None for this process's.

    Returns:
        True if the bench exited with 0.

    Raises:
        OSError: If the bench cannot be started or the file cannot be written.
    """
    with open(output_path, "w") as f:
        returncode = subprocess.run(command, stdout=f, env=env).returncode
    if returncode == 0:
        return True
    failed_path = output_path + ".failed"
    os.replace(output_path, failed_path)
    print(
        "  --hipblaslt-bench failed with exit code %d: %s\n    output: %s"
        % (returncode, " ".join(command), failed_path)
    )
    return False


def findExact(config: dict) -> bool:
    """Benchmark every problem size of a Bench config, one bench run each.

    A size whose run fails is reported and skipped; the others are kept.

    Args:
        config: The ``Bench`` section of the find_exact config.

    Returns:
        False when sizes were requested and none was benchmarked.

    Raises:
        ValueError: If the config names an unsupported method or a ``0u0`` UID.
        OSError: If the bench cannot be started or its output cannot be written.
    """
    print("Running benchmarks")
    # Write default values
    for keyOuter in defaultBenchOptions:
        if keyOuter not in config:
            config[keyOuter] = defaultBenchOptions[keyOuter]
        else:
            for key in defaultBenchOptions[keyOuter]:
                if config[keyOuter] == None:
                    config[keyOuter] = {}
                if key not in config[keyOuter]:
                    config[keyOuter][key] = defaultBenchOptions[keyOuter][key]
    # Sort and remove duplicated
    config["ProblemSizes"].sort()
    config["ProblemSizes"] = [i for i, _ in itertools.groupby(config["ProblemSizes"])]
    # Fix format
    if "DataTypeA" not in config["ProblemType"]:
        config["ProblemType"]["DataTypeA"] = config["ProblemType"]["ComputeInputDataType"]
    if "DataTypeB" not in config["ProblemType"]:
        config["ProblemType"]["DataTypeB"] = config["ProblemType"]["ComputeInputDataType"]
    assert config["ProblemType"]["DataTypeC"] == config["ProblemType"]["DataTypeD"]
    config["ProblemType"]["TransposeA"] = "T" if config["ProblemType"]["TransposeA"] else "N"
    config["ProblemType"]["TransposeB"] = "T" if config["ProblemType"]["TransposeB"] else "N"
    config["ProblemType"]["DataTypeA"] = config["ProblemType"]["DataTypeA"].upper()
    config["ProblemType"]["DataTypeB"] = config["ProblemType"]["DataTypeB"].upper()
    config["ProblemType"]["DataTypeC"] = config["ProblemType"]["DataTypeC"].upper()
    config["ProblemType"]["DataTypeD"] = config["ProblemType"]["DataTypeD"].upper()
    config["ProblemType"]["ComputeInputDataType"] = config["ProblemType"]["ComputeInputDataType"].upper()
    config["ProblemType"]["ComputeDataType"] = config["ProblemType"]["ComputeDataType"].upper()
    config["TestConfig"]["AlgoMethod"] = config["TestConfig"]["AlgoMethod"].lower()
    config["TestConfig"]["ApiMethod"] = config["TestConfig"]["ApiMethod"].lower()
    if config["TestConfig"]["AlgoMethod"] == "heuristic":
        if config["TestConfig"]["RequestedSolutions"] < 2:
            assert 0 and "RequestedSolutions must > 2 if Algomethod == heuristic"
    elif config["TestConfig"]["AlgoMethod"] == "uid":
        if config["TestConfig"]["SolutionUid"] is None:
            assert 0 and "SolutionUid cannot be None if Algomethod == uid"
        solution_uid = config["TestConfig"]["SolutionUid"]
        if solution_uid in (0, "0"):
            config["TestConfig"]["SolutionUid"] = "0"
        else:
            decoded_uid = decode_solution_uid(solution_uid)
            if decoded_uid == 0:
                raise ValueError(
                    "SolutionUid 0u0 names no solution; use 0 to search the solutions that have a UID"
                )
            config["TestConfig"]["SolutionUid"] = encode_solution_uid(decoded_uid)
    elif config["TestConfig"]["AlgoMethod"] == "index":
        raise ValueError("AlgoMethod index is not supported: use AlgoMethod uid")
    else:
        config["TestConfig"]["SolutionUid"] = 0

    # Convert to TL format. ex. F8H_HHS
    aType = dataType2Bench(config["ProblemType"]["DataTypeA"])
    bType = dataType2Bench(config["ProblemType"]["DataTypeB"])
    cType = dataType2Bench(config["ProblemType"]["DataTypeC"])
    dType = dataType2Bench(config["ProblemType"]["DataTypeD"])
    computeType = computeType2Bench(config["ProblemType"]["DataTypeA"],
                                    config["ProblemType"]["DataTypeB"],
                                    config["ProblemType"]["ComputeInputDataType"],
                                    config["ProblemType"]["ComputeDataType"])
    if config["ProblemType"]["DataTypeA"] != config["ProblemType"]["DataTypeB"] or \
        config["ProblemType"]["DataTypeA"] != config["ProblemType"]["ComputeInputDataType"]:
        gemm_type = "%s%s_%s%s%s"%(config["ProblemType"]["DataTypeA"],
                                   config["ProblemType"]["DataTypeB"],
                                   config["ProblemType"]["ComputeInputDataType"],
                                   config["ProblemType"]["DataTypeD"],
                                   config["ProblemType"]["ComputeDataType"])
    else:
        gemm_type = "%s%s%s"%(config["ProblemType"]["ComputeInputDataType"],
                              config["ProblemType"]["DataTypeD"],
                              config["ProblemType"]["ComputeDataType"])
    if config["ProblemType"]["UseBias"]:
        gemm_type += "_Bias"

    execBenchPath = globalParameters["BuildDir"] + "/clients/hipblaslt-bench"

    failed = []
    for size in config["ProblemSizes"]:
        filename = "result_%s%s_%s_%dx%dx%dx%d.txt"%(config["ProblemType"]["TransposeA"],
                                                     config["ProblemType"]["TransposeB"],
                                                     gemm_type,
                                                     size[0],
                                                     size[1],
                                                     size[2],
                                                     size[3])
        print("--Running size: %s"%(filename))
        command = [execBenchPath,
                "--print_kernel_info",
                "--device", str(config["TestConfig"]["Device"]),
                "--transA", config["ProblemType"]["TransposeA"],
                "--transB", config["ProblemType"]["TransposeB"],
                "--a_type", aType,
                "--b_type", bType,
                "--c_type", cType,
                "--d_type", dType,
                "--compute_type", computeType,
                "--algo_method", config["TestConfig"]["AlgoMethod"],
                "--api_method", config["TestConfig"]["ApiMethod"],
                "--requested_solution", str(config["TestConfig"]["RequestedSolutions"]),
                "-j", str(config["TestConfig"]["ColdIter"]), "-i", str(config["TestConfig"]["Iter"]),
                "-m", str(size[0]), "-n", str(size[1]), "-k", str(size[3]), "--batch_count", str(size[2])]

        # The bench warns about a --solution_uid given with any other method.
        if config["TestConfig"]["AlgoMethod"] == "uid":
            command += ["--solution_uid", str(config["TestConfig"]["SolutionUid"])]

        if config["ProblemType"]["UseBias"]:
            command.append("--bias_vector")

        if config["TestConfig"]["RotatingBuffer"] > 0:
            command.append("--rotating")
            command.append(str(config["TestConfig"]["RotatingBuffer"]))

        if "SplitK" in config["TuningParameters"]:
            for splitk in config["TuningParameters"]["SplitK"]:
                if splitk < 0 or splitk > 255:
                    assert 0 and "splitk's range is 0~255"
                command.append("--splitk")
                command.append(str(splitk))

        filePath = os.path.abspath(globalParameters["WorkingDir"]["Bench"] + "/" + filename)
        env = os.environ.copy()
        env["HIPBLASLT_BENCH_PRINT_COMMAND"] = "1"
        if not run_bench(command, filePath, env):
            failed.append(filename)

    if failed:
        print(
            "--%d of %d benchmarks failed: %s"
            % (len(failed), len(config["ProblemSizes"]), ", ".join(failed))
        )
    return not config["ProblemSizes"] or len(failed) < len(config["ProblemSizes"])

@dataclass
class yamlListInfo:
    problemSizes: List[int] = field(init=False)
    localSolutionIndex: int = -1
    solutionUid: int = 0
    tflops: float = 0.0
    splitK: int   = 0

    def __post_init__(self):
        self.problemSizes = []


def solution_at(solutionsByIndex: dict, info: yamlListInfo, yamlFilePath: str) -> dict:
    """Find the solution a MatchTable entry names, by its declared SolutionIndex.

    MatchTable.yaml stores each solution's ``SolutionIndex``, which need not be
    its position in the file's solution list.

    Args:
        solutionsByIndex: The file's solutions keyed by their ``SolutionIndex``.
        info: The entry, with the local index and the UID the table maps to it.
        yamlFilePath: The logic file, for messages.

    Returns:
        The solution dict.

    Raises:
        ValueError: If no solution declares the index, or the one that does
            stores another SolutionUID than the table maps to it.
    """
    solution = solutionsByIndex.get(info.localSolutionIndex)
    if solution is None:
        raise ValueError(
            "%s has no solution with SolutionIndex %d; regenerate MatchTable.yaml"
            % (yamlFilePath, info.localSolutionIndex)
        )
    stored = solution.get("SolutionUID")
    if stored is not None and info.solutionUid and decode_solution_uid(stored) != info.solutionUid:
        raise ValueError(
            "%s: SolutionIndex %d stores SolutionUID %s, but MatchTable.yaml maps %s to it; "
            "regenerate MatchTable.yaml"
            % (yamlFilePath, info.localSolutionIndex, stored, encode_solution_uid(info.solutionUid))
        )
    return solution


def _is_dict_logic(data):
    return isinstance(data, dict)


def _get_library_type(data):
    if _is_dict_logic(data):
        return data.get("LibraryType")
    if len(data) > 11 and data[11]:
        return data[11]
    return None


def _get_solution_list(data):
    if _is_dict_logic(data):
        return data["Solutions"]
    return data[5]


def _set_solution_list(data, solutions):
    if _is_dict_logic(data):
        data["Solutions"] = solutions
    else:
        data[5] = solutions


def _set_exact_logic(data, exact_logic):
    if _is_dict_logic(data):
        data["ExactLogic"] = exact_logic
        data["RangeLogic"] = None
    else:
        data[7] = exact_logic
        data[8] = None


def _set_logic_type(data, logic_type):
    if _is_dict_logic(data):
        data["LibraryType"] = logic_type
    else:
        data[11] = logic_type

def fetchDataFromLogic(yamlFilePath, folderPath, infoList, logicType="Equality"):
    data = readYaml(yamlFilePath)
    # Skip exact yaml files
    libraryType = _get_library_type(data)
    if not libraryType:
        str1 = "Library logic file {} is missing required field matching property." \
                .format(yamlFilePath)
        assert 0 and str1

    str1 = ""
    # index 5: solution
    # index 7: exactLogic
    # index 8: rangeLogic
    solutionList = _get_solution_list(data)
    # A stub names a solution of another file, so nothing is copied out of a
    # file with stubs.
    stubs = [s.get("SolutionIndex") for s in solutionList if isinstance(s, dict) and "ExternalUID" in s]
    if stubs:
        raise ValueError(
            f"{yamlFilePath}: find_exact cannot copy solutions out of a file with ExternalUID "
            f"stubs, and this file has them at SolutionIndex {', '.join(map(str, stubs))}"
        )
    solutionsByIndex = {int(s["SolutionIndex"]): s for s in solutionList}
    newSolutionList = []
    local2NewLocalTable = {}
    for info in infoList:
        solution = solution_at(solutionsByIndex, info, yamlFilePath)
        if logicType == "GridBased":
            if solution["AssertFree0ElementMultiple"] != 1 or \
               solution["AssertFree1ElementMultiple"] != 1 or \
               solution["AssertSummationElementMultiple"] != 1:
                str1 += "Skipping solution %s due to non-unit element multiples.\n"%solution["SolutionNameMin"]
                continue
        gsu = solution["GlobalSplitU"] if info.splitK == 0 else info.splitK
        key = (info.localSolutionIndex, gsu)
        if key not in local2NewLocalTable:
            # A copy: the same solution can be written again with another GSU.
            newSolutionList.append(copy.deepcopy(solution))
            local2NewLocalTable[key] = len(newSolutionList) - 1
            newSolutionList[-1]["SolutionIndex"] = local2NewLocalTable[key]
            if newSolutionList[-1]["GlobalSplitU"] != gsu:
                oldStr = "_GSU" + str(newSolutionList[-1]["GlobalSplitU"])
                newStr = "_GSU" + str(gsu)
                if oldStr in newSolutionList[-1]["SolutionNameMin"]:
                    newSolutionList[-1]["SolutionNameMin"] = newSolutionList[-1]["SolutionNameMin"].replace(oldStr, newStr)
                newSolutionList[-1]["GlobalSplitU"] = gsu
    # The copy is built next to its source, and a GSU override makes it another
    # solution, so neither may keep the source's UID.
    seenUids = set()
    for solution in newSolutionList:
        solution.pop("SolutionUID", None)
        SolutionIdGen.claim_solution_uid(solution, seenUids)
    _set_solution_list(data, newSolutionList)
    exactLogicList = []
    for info in infoList:
        solution = solution_at(solutionsByIndex, info, yamlFilePath)
        gsu = solution["GlobalSplitU"] if info.splitK == 0 else info.splitK
        key = (info.localSolutionIndex, gsu)
        if key in local2NewLocalTable:
            exactLogicList.append([info.problemSizes, [local2NewLocalTable[key], info.tflops]])
    _set_exact_logic(data, exactLogicList)
    _set_logic_type(data, logicType)

    yamlFileName = os.path.abspath(folderPath + "/" + os.path.basename(yamlFilePath))
    writeYAML(yamlFileName, data, explicit_start=False, explicit_end=False)
    return str1

def redraw_colliding_uids(folderPath: str, yamlFilePaths) -> int:
    """Redraw the UIDs that repeat across the logic files one run wrote.

    Each worker draws the UIDs of its own file, so two files can draw the same
    one. The first file in name order keeps it.

    Args:
        folderPath: Directory the logic files were written to.
        yamlFilePaths: Source logic paths; each output has the same base name.

    Returns:
        Number of UIDs redrawn.

    Raises:
        RuntimeError: If a unique UID cannot be drawn.
        OSError: If a written file cannot be read or rewritten.
    """
    written = sorted(
        {Path(os.path.abspath(folderPath + "/" + os.path.basename(p))) for p in yamlFilePaths}
    )
    return SolutionIdGen.rewrite_colliding_solution_uids(written)

def CreateExact(config):
    print("Creating exact logic")
    tableFile = globalParameters["BuildDir"] + globalParameters["MatchTablePath"]
    print("--Reading matching table: %s"%tableFile)
    tableData = load_match_table(tableFile)
    print("--Reading bench files")
    benchList = glob.glob(globalParameters["WorkingDir"]["Bench"] + "/result_*_*_*x*x*x*.txt")
    yamlList = defaultdict(list)
    for benchFile in benchList:
        print(" --Found file %s"%benchFile)
        with open(benchFile, "r") as f:
            try:
                header, value_line, solutionUid = read_winner_block(f.readlines())
            except ValueError as e:
                raise RuntimeError("%s in file %s" % (e, benchFile)) from e
        headers = header.split(',')
        values  = value_line.split(',')
        # Get values
        m   = int(values[headers.index('m')])
        n   = int(values[headers.index('n')])
        b   = int(values[headers.index('batch_count')])
        k   = int(values[headers.index('k')])
        lda = int(values[headers.index('lda')])
        ldb = int(values[headers.index('ldb')])
        ldc = int(values[headers.index('ldc')])
        ldd = int(values[headers.index('ldd')])
        tflops = float( values[headers.index('hipblaslt-Gflops')] )
        splitK = int(values[headers.index('splitK')]) if 'splitK' in headers else 0

        data = tableData[solutionUid]
        yamlFilePath           = data[0]
        yamlLocalSolutionIndex = data[1]
        yli = yamlListInfo()
        yli.problemSizes = [m, n, b, k, lda, ldb, ldc, ldd]
        yli.localSolutionIndex = yamlLocalSolutionIndex
        yli.solutionUid = solutionUid
        yli.tflops = tflops
        yli.splitK = splitK
        yamlList[yamlFilePath].append(yli)

    pool = mp.Pool(8)
    jobs = []
    for yamlFilePath, infoList in yamlList.items():
        job = pool.apply_async(fetchDataFromLogic, (yamlFilePath, globalParameters["WorkingDir"]["LogicYaml"], infoList, ))
        jobs.append(job)

    logInfo = []
    for job in tqdm(jobs, "Writing logic yaml files"):
        str1 = job.get()
        if str1:
            logInfo.append(str1)
    for infoStr in logInfo:
        print("[Info] " + infoStr)

    pool.close()
    pool.join()
    redraw_colliding_uids(globalParameters["WorkingDir"]["LogicYaml"], yamlList.keys())

def UpdateGrid(config):
    # 1. Run heuristic with requested solutions 2 (in case there is one exact).
    # 2. Find the heuristic 0 solution.
    # 3. Get the size from the logic yaml.
    # 4. Run the size with the exact solution index again to see if the perf is higher.
    # 5. Replace the point if the perf is higher.
    print("Updating grid logic")
    tableFile = globalParameters["BuildDir"] + globalParameters["MatchTablePath"]
    print("--Reading matching table: %s"%tableFile)
    tableData = load_match_table(tableFile)
    print("--Reading bench files")
    benchList = glob.glob(globalParameters["WorkingDir"]["Bench"] + "/result_*_*_*x*x*x*.txt")
    yamlList = defaultdict(list)
    for benchFile in benchList:
        print(" --Found file %s"%benchFile)
        with open(benchFile, "r") as f:
            fList = f.readlines()
        # Get command
        for line in fList:
            if "hipblaslt-bench" in line:
                benchCommand = line.split()
                break
        # Get the winner's SolutionUID
        try:
            _, _, solutionUid = read_winner_block(fList)
        except ValueError as e:
            raise RuntimeError("%s in file %s" % (e, benchFile)) from e

        # replace hipblaslt-bench with execBenchPath
        execBenchPath = globalParameters["BuildDir"] + "/clients/hipblaslt-bench"
        benchCommand[0] = execBenchPath
        benchCommand.append("--print_kernel_info")

        # Create another command with heuristic method
        heuristicCommand = replay_command(benchCommand, "heuristic", "--requested_solution", "2")

        print("  --Running heuristic.")
        # Create heuristic filename by inserting "_heuristic" before ".txt"
        heuristicFile = os.path.basename(benchFile).replace(".txt", "_heuristic.txt")
        # run heuristic command
        filePath = os.path.abspath(globalParameters["WorkingDir"]["GridYaml"] + "/" + heuristicFile)
        env = os.environ.copy()
        env["TENSILE_DB"] = "0x16"
        if not run_bench(heuristicCommand, filePath, env):
            print(" --Heuristic run failed for file %s, skipping." % benchFile)
            continue

        m = int(benchCommand[benchCommand.index("-m") + 1])
        n = int(benchCommand[benchCommand.index("-n") + 1])
        b = int(benchCommand[benchCommand.index("--batch_count") + 1] if "--batch_count" in benchCommand else "1")
        k = int(benchCommand[benchCommand.index("-k") + 1])

        with open(filePath, "r") as f:
            gridPoint, heuristicUid = read_heuristic_selection(f.readlines())

        print(
            "  --Grid point: %s" % gridPoint,
            "Heuristic solution uid: %s" % encode_solution_uid(heuristicUid),
            "Exact solution uid: %s" % encode_solution_uid(solutionUid),
        )

        # skip if gridPoint is empty
        if not gridPoint:
            print(" --No grid point found for file %s, skipping."%benchFile)
            continue
        if heuristicUid == 0:
            print(" --No heuristic solution UID found for file %s, skipping."%benchFile)
            continue
        if heuristicUid == solutionUid:
            print(" --Heuristic solution UID is the same as exact solution UID, skipping.")
            continue

        # gridPoint may be [m, n, b, k]
        # Remove lda, ldb, ldc, ldd from heuristicCommand if they exist
        heuristicCommand = benchCommand.copy()
        params_to_remove = ["--lda", "--ldb", "--ldc", "--ldd"]
        for param in params_to_remove:
            if param in heuristicCommand:
                idx = heuristicCommand.index(param)
                # Remove the parameter and its value
                heuristicCommand.pop(idx)  # Remove parameter
                heuristicCommand.pop(idx)  # Remove value

        # gridPoint is [m, n, b, k]
        heuristicCommand[heuristicCommand.index("-m") + 1] = str(gridPoint[0])
        heuristicCommand[heuristicCommand.index("-n") + 1] = str(gridPoint[1])
        heuristicCommand[heuristicCommand.index("--batch_count") + 1] = str(gridPoint[2])
        heuristicCommand[heuristicCommand.index("-k") + 1] = str(gridPoint[3])

        gridCommand = heuristicCommand
        heuristicCommand = replay_command(
            gridCommand, "uid", "--solution_uid", encode_solution_uid(solutionUid)
        )
        gridHeuristicFile = os.path.basename(benchFile).replace(".txt", "_grid_heuristic_exact.txt")
        gridFilePath = os.path.abspath(globalParameters["WorkingDir"]["GridYaml"] + "/" + gridHeuristicFile)
        if not run_bench(heuristicCommand, gridFilePath):
            print(" --Exact solution run at the grid point failed for file %s, skipping." % benchFile)
            continue
        # Read the new heuristic results
        perfData = []
        with open(gridFilePath, "r") as f:
            fList = f.readlines()
            for num, line in enumerate(fList):
                if "transA" in line:
                    perfData = fList[num:num+3]
                    break

        # Run heuristic command again with grid point
        heuristicCommand = replay_command(
            gridCommand, "uid", "--solution_uid", encode_solution_uid(heuristicUid)
        )
        gridHeuristicFile = os.path.basename(benchFile).replace(".txt", "_grid_heuristic.txt")
        gridFilePath = os.path.abspath(globalParameters["WorkingDir"]["GridYaml"] + "/" + gridHeuristicFile)
        if not run_bench(heuristicCommand, gridFilePath):
            print(" --Heuristic solution run at the grid point failed for file %s, skipping." % benchFile)
            continue

        # Read the new heuristic results
        heuristicPerfData = []
        with open(gridFilePath, "r") as f:
            fList = f.readlines()
            for num, line in enumerate(fList):
                if "transA" in line:
                    heuristicPerfData = fList[num:num+3]
                    break

        # A UID whose solution does not support the grid point prints
        # "NO solution found!" and no result, with exit code 0.
        if len(perfData) < 2 or len(heuristicPerfData) < 2:
            print(" --No result at the grid point for file %s, skipping." % benchFile)
            continue
        headers         = perfData[0].split(',')
        values          = perfData[1].split(',')
        heuristicValues = heuristicPerfData[1].split(',')
        # Get heuristic perf results
        heuristicTflops = float( heuristicValues[headers.index('hipblaslt-Gflops')] )
        # Get exact perf results
        tflops = float( values[headers.index('hipblaslt-Gflops')] )

        improvement = (tflops - heuristicTflops) / heuristicTflops * 100.0
        if improvement < 5:  # 5% improvement:
            print(" --Exact solution is worse than heuristic solution, skipping. %s <= %s (%.2f%%)"%(tflops, heuristicTflops, improvement))
            continue

        print(" --Exact solution is better than heuristic solution, updating grid yaml. %s > %s (%.2f%%)"%(tflops, heuristicTflops, improvement))

        # Get values
        m   = int(values[headers.index('m')])
        n   = int(values[headers.index('n')])
        b   = int(values[headers.index('batch_count')])
        k   = int(values[headers.index('k')])
        lda = int(values[headers.index('lda')])
        ldb = int(values[headers.index('ldb')])
        ldc = int(values[headers.index('ldc')])
        ldd = int(values[headers.index('ldd')])
        splitK = int(values[headers.index('splitK')]) if 'splitK' in headers else 0

        data = tableData[solutionUid]
        yamlFilePath           = data[0]
        yamlLocalSolutionIndex = data[1]
        yli = yamlListInfo()
        yli.problemSizes = [m, n, b, k, lda, ldb, ldc, ldd]
        yli.localSolutionIndex = yamlLocalSolutionIndex
        yli.solutionUid = solutionUid
        yli.tflops = tflops
        yli.splitK = splitK
        yamlList[yamlFilePath].append(yli)

    if yamlList:
        pool = mp.Pool(8)
        jobs = []
        for yamlFilePath, infoList in yamlList.items():
            job = pool.apply_async(fetchDataFromLogic, (yamlFilePath, globalParameters["WorkingDir"]["GridYaml"], infoList, "GridBased", ))
            jobs.append(job)

        logInfo = []
        for job in tqdm(jobs, "Writing logic yaml files"):
            str1 = job.get()
            if str1:
                logInfo.append(str1)
        for infoStr in logInfo:
            print("[Info] " + infoStr)

        pool.close()
        pool.join()
        redraw_colliding_uids(globalParameters["WorkingDir"]["GridYaml"], yamlList.keys())
    else:
        print("No grid logic yaml files to update.")

def main(argv: Optional[List[str]] = None) -> int:
    """Run the steps of a find_exact config.

    Args:
        argv: Command-line arguments, or None for ``sys.argv[1:]``.

    Returns:
        1 when the Bench step requested sizes and none was benchmarked, so a
        caller that checks the exit status sees the failure; 0 otherwise,
        including when only some benchmarks failed (each is reported).

    Raises:
        SystemExit: On invalid arguments.
        ValueError: If the config or MatchTable.yaml is invalid.
        OSError: If a file cannot be read or written.
    """
    argParser = argparse.ArgumentParser()
    argParser.add_argument("config_file", type=os.path.realpath, nargs="+",
            help="Benchmark config.yaml file")
    argParser.add_argument("build_path", type=os.path.realpath, \
            help="Path to hipblaslt build_path (build/release)")
    argParser.add_argument("output_path", type=os.path.realpath, \
            help="Path to conduct benchmark and write output files")
    args = argParser.parse_args(argv)

    # Update global parameters
    globalParameters["BuildDir"] = args.build_path
    globalParameters["WorkingDir"]["RootDir"] = ensurePath(args.output_path)
    globalParameters["WorkingDir"]["Bench"] = ensurePath(os.path.abspath(globalParameters["WorkingDir"]["RootDir"] + "/" + globalParameters["WorkingDir"]["Bench"]))
    globalParameters["WorkingDir"]["LogicYaml"] = ensurePath(os.path.abspath(globalParameters["WorkingDir"]["RootDir"] + "/" + globalParameters["WorkingDir"]["LogicYaml"]))
    globalParameters["WorkingDir"]["GridYaml"] = ensurePath(os.path.abspath(globalParameters["WorkingDir"]["RootDir"] + "/" + globalParameters["WorkingDir"]["GridYaml"]))

    configPaths = args.config_file
    config = readYaml(configPaths[0])

    if "Bench" in config and not findExact(config["Bench"]):
        print("No benchmark succeeded; see the .failed outputs in %s" % globalParameters["WorkingDir"]["Bench"])
        return 1
    if "CreateLogic" in config:
        CreateExact(config["CreateLogic"])
    if "UpdateGrid" in config:
        UpdateGrid(config["UpdateGrid"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
