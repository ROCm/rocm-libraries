# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tune custom kernels from their correctness-test YAMLs.

The YAMLs under Tests/custom build each custom kernel, run it once per problem size and check the
result. They time nothing and write no library logic. This runner reuses them for tuning: it writes
one tuning config from the given YAMLs that times every solution, exports the winners to the
results CSVs and runs LibraryLogic, and then runs Tensile on it. The logic lands in
OUTPUT_PATH/3_LibraryLogic, one file per ProblemType, so the kernels of YAMLs that share a
ProblemType compete for each size in the same file.

Usage:
    python -m tensilelite.TuneCustomKernels CONFIG [CONFIG ...] OUTPUT_PATH --architecture ARCH
        [--schedule-name NAME] [--device-names NAME [NAME ...]] [--library-type TYPE]
        [--problem-sizes FILE | --problem-sizes-from-logic FILE] [--config-only]
        [-- TENSILE_ARGUMENTS ...]

Arguments after ``--`` go to Tensile. Its ``--global-parameters`` override the config, so
``-- --global-parameters SyncsPerBenchmark=5`` times each solution five times as long.
"""

import argparse
import copy
import os
import sys

from . import LibraryIO
from . import run
from .Common.Architectures import architectureMap

# The settings the test YAMLs leave out. The timing ones are those of the hipBLASLt tuning template,
# Utilities/tensile_generator/tuning_template.yaml; a single cold launch per size measures skinny
# kernels at about half their speed. The CSV ones export the winner columns LibraryLogic reads.
# UseEffLike is off because, when it is on, LibraryLogic compares a later group's GFLOP/s with the
# GFLOP/s per MHz stored for an earlier one, so the last YAML would win every size the YAMLs share.
TUNING_GLOBAL_PARAMETERS = {
    "SyncsPerBenchmark": 1,
    "NumWarmups": 20,
    "EnqueuesPerSync": 20,
    "RotatingBufferSize": 512,
    "CSVExportWinner": True,
    "CSVMergeSameProblemID": True,
    "UseEffLike": False,
}

LIBRARY_TYPES = ("GridBased", "Equality", "Range", "MeshBased", "FreeSize", "Prediction")

# Logic files name a plain architecture, not a target ID such as gfx950:xnack-.
ARCHITECTURES = sorted(a for a in architectureMap if ":" not in a and a not in ("all", "gfx000"))

TUNING_CONFIG_NAME = "tuning_config.yaml"


def libraryLogicSection(architecture, scheduleName=None, deviceNames=None, libraryType="GridBased"):
    """The LibraryLogic section of the tuning config.

    Args:
        architecture: ArchitectureName of the logic, one of ARCHITECTURES.
        scheduleName: ScheduleName of the logic. None names it after the architecture's logic
            directory, for example aquavanjaram for gfx942.
        deviceNames: DeviceNames of the logic, for example ["Device 75a0"]. None or empty leaves
            LibraryLogic's default.
        libraryType: LibraryType of the logic, one of LIBRARY_TYPES.

    Raises:
        ValueError: architecture or libraryType is not one of the accepted names.
    """
    if architecture not in ARCHITECTURES:
        raise ValueError(f"unknown architecture {architecture!r}")
    if libraryType not in LIBRARY_TYPES:
        raise ValueError(f"unknown library type {libraryType!r}")
    section = {
        "ScheduleName": scheduleName or architectureMap[architecture],
        "ArchitectureName": architecture,
        "LibraryType": libraryType,
    }
    if deviceNames:
        section["DeviceNames"] = list(deviceNames)
    return section


def readProblemSizes(path):
    """The ProblemSizes entries in a YAML file that holds a list of them."""
    sizes = LibraryIO.readYAML(path)
    if not isinstance(sizes, list) or not sizes:
        raise ValueError(f"{path} must hold a list of ProblemSizes entries, such as - Exact: [M, N, B, K]")
    return sizes


def problemSizesFromLogic(path):
    """The sizes of a library logic file's ExactLogic, as Exact ProblemSizes entries."""
    try:
        exactLogic = LibraryIO.rawLibraryLogic(LibraryIO.readYAML(path))[7]
    except (IndexError, KeyError, TypeError):
        exactLogic = None
    if not exactLogic:
        raise ValueError(f"{path} is not a library logic file with ExactLogic sizes")
    return [{"Exact": list(size)} for size, _ in exactLogic]


def _replaceProblemSizes(name, group, problemSizes):
    entries = [
        entry
        for entry in group.get("BenchmarkFinalParameters") or []
        if isinstance(entry, dict) and "ProblemSizes" in entry
    ]
    if not entries:
        raise ValueError(f"{name}: a problem size group has no ProblemSizes to replace")
    for entry in entries:
        # A copy per group, so the written YAML repeats the sizes instead of using an alias.
        entry["ProblemSizes"] = copy.deepcopy(problemSizes)


def tuningConfig(configs, libraryLogic, problemSizes=None):
    """The tuning config for parsed test configs.

    Args:
        configs: (name, config) pairs, each a parsed TensileLite config.
        libraryLogic: The LibraryLogic section, from libraryLogicSection.
        problemSizes: ProblemSizes entries that replace the sizes of every problem size group, or
            None to keep each config's own.

    Returns:
        The first config's GlobalParameters with TUNING_GLOBAL_PARAMETERS on top, the
        BenchmarkProblems of every config in order, and libraryLogic. TestParameters and any
        other section are left out.

    Raises:
        ValueError: A config has no BenchmarkProblems, the configs set different
            GlobalParameters, or problemSizes is given and a group has no ProblemSizes.
    """
    for name, config in configs:
        if not isinstance(config, dict) or not config.get("BenchmarkProblems"):
            raise ValueError(f"{name} is not a TensileLite config with BenchmarkProblems")
    (firstName, first), *rest = configs
    globalParameters = first.get("GlobalParameters") or {}
    missing = object()
    for name, config in rest:
        other = config.get("GlobalParameters") or {}
        differing = sorted(
            key
            for key in set(globalParameters) | set(other)
            if globalParameters.get(key, missing) != other.get(key, missing)
        )
        if differing:
            raise ValueError(
                f"{name} and {firstName} set different GlobalParameters "
                f"({', '.join(differing)}); tune them separately"
            )

    benchmarkProblems = []
    for name, config in configs:
        problems = copy.deepcopy(config["BenchmarkProblems"])
        if problemSizes is not None:
            for problem in problems:
                for group in problem[1:]:
                    _replaceProblemSizes(name, group, problemSizes)
        benchmarkProblems += problems

    return {
        "GlobalParameters": {**copy.deepcopy(globalParameters), **TUNING_GLOBAL_PARAMETERS},
        "BenchmarkProblems": benchmarkProblems,
        "LibraryLogic": copy.deepcopy(libraryLogic),
    }


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    tensileArgs = []
    if "--" in argv:
        split = argv.index("--")
        argv, tensileArgs = argv[:split], argv[split + 1 :]

    parser = argparse.ArgumentParser(
        prog="python -m tensilelite.TuneCustomKernels",
        description="Time the kernels of Tests/custom YAMLs and write their library logic.",
        epilog="Arguments after -- go to Tensile, for example "
        "-- --global-parameters SyncsPerBenchmark=5.",
    )
    parser.add_argument("configs", nargs="+", metavar="CONFIG",
                        help="test YAML, for example tensilelite/Tests/custom/custom_ck.yaml")
    parser.add_argument("outputPath", metavar="OUTPUT_PATH",
                        help="directory for the tuning config and Tensile's output")
    parser.add_argument("--architecture", required=True, choices=ARCHITECTURES, metavar="ARCH",
                        help="ArchitectureName of the logic, for example gfx950; tune on this "
                             "architecture")
    parser.add_argument("--schedule-name",
                        help="ScheduleName of the logic (default: the architecture's logic "
                             "directory name, for example aquavanjaram for gfx942)")
    parser.add_argument("--device-names", nargs="+", metavar="NAME",
                        help='DeviceNames of the logic, for example "Device 75a0" '
                             "(default: LibraryLogic's fallback)")
    parser.add_argument("--library-type", choices=LIBRARY_TYPES, default="GridBased",
                        help="LibraryType of the logic (default: GridBased)")
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument("--problem-sizes", metavar="FILE",
                       help="YAML list of ProblemSizes entries that replace every config's sizes")
    sizes.add_argument("--problem-sizes-from-logic", metavar="FILE",
                       help="tune the ExactLogic sizes of this library logic file instead")
    parser.add_argument("--config-only", action="store_true",
                        help="write the tuning config and stop")
    args = parser.parse_args(argv)

    try:
        configs = [(path, LibraryIO.readYAML(path)) for path in args.configs]
        problemSizes = None
        if args.problem_sizes:
            problemSizes = readProblemSizes(args.problem_sizes)
        elif args.problem_sizes_from_logic:
            problemSizes = problemSizesFromLogic(args.problem_sizes_from_logic)
        libraryLogic = libraryLogicSection(
            args.architecture, args.schedule_name, args.device_names, args.library_type
        )
        config = tuningConfig(configs, libraryLogic, problemSizes)
    except (OSError, ValueError) as e:
        parser.error(str(e))

    os.makedirs(args.outputPath, exist_ok=True)
    configPath = os.path.join(args.outputPath, TUNING_CONFIG_NAME)
    LibraryIO.writeYAML(configPath, config)
    print(f"Wrote {configPath}")
    if args.config_only:
        return 0
    return run.main([configPath, args.outputPath, *tensileArgs])


if __name__ == "__main__":
    sys.exit(main())
