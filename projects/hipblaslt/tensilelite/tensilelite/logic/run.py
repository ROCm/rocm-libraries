################################################################################
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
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


import contextlib
import functools
import io
import sys
import threading
import time
import warnings

from pathlib import Path
from typing import Dict, FrozenSet, List, NamedTuple, Tuple

import rocisa

from ..Common import CPUThreadCount, IsaInfo, IsaVersion, ParallelMap2, print1, print2, setVerbosity
from ..Common.Architectures import SUPPORTED_ISA
from ..Common.Capabilities import makeIsaInfoMap
from ..Common.GlobalParameters import assignGlobalParameters, defaultSolution
from ..CustomYamlLoader import archMatch, load_logic_gfx_arch, load_logic_solutions_section
from ..LibraryIO import StrictTypeLoader
from ..Toolchain.Validators import validateToolchain

from .handle_custom_kernel import handleCustomKernel, hasCustomKernel
from .known_bugs import (
    KnownBugKey,
    is_known_bug,
    load_bundled_known_bugs,
    load_known_bugs,
    normalize_logic_relative_path,
)
from .parse_arguments import BUNDLED_KNOWN_BUGS, parseArguments
from .valid_chip_id import _validateChipId
from .valid_corpus_consistency import check_corpus_invariants, report_corpus_invariant_violations
from .valid_matrix_instruction import _validateMatrixInstruction
from .valid_work_group import _validateWorkGroup
from .valid_work_group_mapping_xcc import _validateWorkGroupMappingXCC, reset_reported_failures


class Check(NamedTuple):
    OnlyCustomKernels: bool
    All: bool


def _validateParsedSolutions(
    file: Path,
    rel: Path,
    problemType,
    fileDefaults,
    all_solutions: list,
    isaInfoMap: Dict[IsaVersion, IsaInfo],
    check: Check,
    known_bugs: FrozenSet[KnownBugKey],
    *,
    copy_solutions: bool = False,
) -> Tuple[int, int, int, int]:
    """Validate parsed solutions for one logic file.

    Returns ``(keep, total, known_bug_skips, stale_known_bugs)``. When
    ``copy_solutions`` is True, each solution dict is shallow-copied before
    applying defaults or custom-kernel normalization so callers reusing the
    parsed YAML data (such as ``create-library``) see the unmodified dicts.
    """
    if check.OnlyCustomKernels and hasCustomKernel(file):
        print2(f">> {rel}")
        solutions = all_solutions
    elif check.All:
        print2(f">> {rel}")
        solutions = all_solutions
    else:
        solutions = []

    keep, total, known_bug_skips, stale_known_bugs = 0, 0, 0, 0
    for raw_s in solutions:
        s = dict(raw_s) if copy_solutions else raw_s
        if fileDefaults is not None:
            for key, val in fileDefaults.items():
                if key not in s:
                    s[key] = val
            for key, val in defaultSolution.items():
                if key not in s:
                    s[key] = val

        s, isCustom = handleCustomKernel(s, isaInfoMap)
        if check.OnlyCustomKernels and not isCustom:
            continue

        s["ProblemType"] = problemType
        sol_name = s.get("SolutionNameMin")

        if known_bugs and is_known_bug(known_bugs, rel, sol_name):
            # Re-validate documented known bugs so a landed fix is detected
            # rather than silently skipped forever. A still-failing known bug
            # is expected, so suppress the validators' own error output; only
            # a now-passing solution is worth surfacing. XCC gets report=False
            # so this expected re-failure does not bump its per-file dedup
            # counter and swallow a later *real* XCC failure's message.
            with contextlib.redirect_stdout(io.StringIO()):
                now_valid = all(
                    [
                        _validateMatrixInstruction(s, isaInfoMap, rel),
                        _validateWorkGroup(s, rel),
                        _validateWorkGroupMappingXCC(s, rel, report=False),
                    ]
                )
            keep += 1
            total += 1
            if now_valid:
                stale_known_bugs += 1
                print(
                    "WARNING: known-bugs entry no longer fails validation: "
                    f"{normalize_logic_relative_path(rel)} :: {sol_name} "
                    "-- fix confirmed; remove this entry from the known-bugs YAML."
                )
            else:
                known_bug_skips += 1
            continue
        if all(
            [
                _validateMatrixInstruction(s, isaInfoMap, rel),
                _validateWorkGroup(s, rel),
                _validateWorkGroupMappingXCC(s, rel),
            ]
        ):
            keep += 1
        total += 1

    return keep, total, known_bug_skips, stale_known_bugs


def validateLogicFileData(
    file: Path,
    logicPath: Path,
    raw_data,
    isaInfoMap: Dict[IsaVersion, IsaInfo],
    known_bugs: FrozenSet[KnownBugKey],
    *,
    rocIsaData=None,
) -> Tuple[int, int, int, int, int]:
    """Validate one already-parsed logic YAML file without re-reading disk.

    Returns ``(keep, total, known_bug_skips, chip_id_failures, stale_known_bugs)``.
    """
    if "Experimental" in file.parts:
        return 0, 0, 0, 0, 0

    if rocIsaData is not None:
        rocisa.rocIsa.getInstance().setData(rocIsaData)

    rel = file.relative_to(logicPath)
    chip_id_path = file if rel == Path(".") else rel
    if not _validateChipId(
        file,
        logic_relative_path=chip_id_path,
        report_path=chip_id_path,
    ):
        return 0, 0, 0, 1, 0

    if isinstance(raw_data, dict):
        problemType = raw_data.get("ProblemType")
        fileDefaults = raw_data.get("DefaultSolution") or {}
        all_solutions = raw_data.get("Solutions") or []
    else:
        problemType = raw_data[4]
        fileDefaults = None
        all_solutions = raw_data[5] or []

    keep, total, known_bug_skips, stale_known_bugs = _validateParsedSolutions(
        file,
        rel,
        problemType,
        fileDefaults,
        all_solutions,
        isaInfoMap,
        Check(OnlyCustomKernels=False, All=True),
        known_bugs,
        copy_solutions=True,
    )
    return keep, total, known_bug_skips, 0, stale_known_bugs


def _runChecks(
    logicPath: Path,
    isaInfoMap: Dict[IsaVersion, IsaInfo],
    check: Check,
    known_bugs: FrozenSet[KnownBugKey],
    files: List[Path],
    rocIsaData=None,
) -> Tuple[int, int, int, int, int]:
    """
    Run checks on the given logic files.

    Args:
        logicPath: Path to a directory containing logic files or to an individual logic file.
        isaInfoMap: Map of IsaVersion to IsaInfo.
        check: Object containing flags for checking.
        files: List of logic files to check.
        rocIsaData: Capabilities snapshot from the parent's rocIsa singleton, or
            None to leave this process's singleton as it is.

    Returns:
        Tuple of (keep, total, known_bug_skips, chip_id_failures, stale_known_bugs)
        where keep is the number of unrejected solutions, total is the total
        number of solutions parsed, known_bug_skips counts solutions accepted via
        the known-bugs list that still fail validation, chip_id_failures is the
        number of files that failed chip-ID validation (independent of
        per-solution accounting), and stale_known_bugs counts known-bugs entries
        whose solution now passes validation (a landed fix; the entry can be
        removed).
    """
    # ParallelMap2 hands a worker globalParameters and nothing else, so the rocIsa
    # singleton in this process has never been init'd and every capability lookup
    # would read a default. Validators that ask the assembly backend what a solution
    # emits need the parent's capabilities to answer the same way the emitter will.
    if rocIsaData is not None:
        rocisa.rocIsa.getInstance().setData(rocIsaData)

    keep, total, known_bug_skips, chip_id_failures = 0, 0, 0, 0
    stale_known_bugs = 0
    for file in files:
        if "Experimental" in file.parts:
            continue

        rel = file.relative_to(logicPath)

        # --- File level validation ---
        # Chip-ID validation is a property of the logic file's location and
        # YAML header, not of any individual solution.
        chip_id_path = file if rel == Path(".") else rel
        chip_id_valid = _validateChipId(
            file,
            logic_relative_path=chip_id_path,
            report_path=chip_id_path,
        )
        if not chip_id_valid:
            chip_id_failures += 1
            # The whole file is invalid; skip per-solution validators and let
            # the file-level failure stand.
            continue

        # --- Solution level validation ---
        problemType, fileDefaults, all_solutions = load_logic_solutions_section(
            file, StrictTypeLoader
        )
        f_keep, f_total, f_kb, f_stale = _validateParsedSolutions(
            file,
            rel,
            problemType,
            fileDefaults,
            all_solutions,
            isaInfoMap,
            check,
            known_bugs,
            copy_solutions=False,
        )
        keep += f_keep
        total += f_total
        known_bug_skips += f_kb
        stale_known_bugs += f_stale

    return keep, total, known_bug_skips, chip_id_failures, stale_known_bugs


def _setup(argv=None):
    args = parseArguments() if argv is None else parseArguments(argv)

    setVerbosity(args.Verbose)
    jobs = int(args.Jobs)
    cxxCompiler = validateToolchain(args.CxxCompiler)
    logicPath = Path(args.LogicPath)

    if not any([args.CheckAll, args.CheckOnlyCustomKernels]):
        print1("No checks specified. Exiting.")
        exit(0)
    check = Check(
        OnlyCustomKernels=args.CheckOnlyCustomKernels,
        All=args.CheckAll,
    )

    if logicPath.is_file() and logicPath.suffix == ".yaml":
        files = [logicPath]
    else:
        files = list(logicPath.glob(args.LogicFilter))
    if len(files) == 0:
        print1(f"No files found in {logicPath}")
        exit(1)

    archs = args.Architecture.split(";")
    if "all" not in archs:
        files = [f for f in files if archMatch(load_logic_gfx_arch(f), archs)]
        if len(files) == 0:
            print1(f"No files found in {logicPath} for architectures: {', '.join(archs)}")
            exit(1)
    print2(f"Found {len(files)} files")

    isaInfoMap = makeIsaInfoMap(SUPPORTED_ISA, str(cxxCompiler))
    # Suppress capability table unless -v 2 or higher (keep default output short)
    if args.Verbose < 2:
        setVerbosity(0)
    # Only set PrintSolutionRejectionReason when verbose to avoid "unrecognised" warning in quiet mode
    gp_config = {"PrintSolutionRejectionReason": True} if args.Verbose >= 2 else {}
    assignGlobalParameters(gp_config, isaInfoMap)
    if args.Verbose < 2:
        setVerbosity(args.Verbose)

    # 0 (the default) or a negative value means every CPU in the budget.
    if jobs < 1:
        jobs = CPUThreadCount()

    return jobs, isaInfoMap, logicPath, files, check, args


def _progress_loop(stop_event: threading.Event, interval: float = 5.0) -> None:
    """Print a periodic 'Validating... Ns elapsed' line so the user knows the run is active."""
    start = time.time()
    while not stop_event.wait(timeout=interval):
        elapsed = int(time.time() - start)
        sys.stdout.write(f"\rValidating library logic... {elapsed}s elapsed    ")
        sys.stdout.flush()
    # Clear the progress line so the following Total/Keep/Reject output is clean
    sys.stdout.write("\r" + " " * 50 + "\r")
    sys.stdout.flush()


def main(argv=None):
    # Suppress noisy joblib warnings (serial fallback, timeout) before any imports that pull in joblib
    warnings.filterwarnings("ignore", message=".*will operate in serial mode.*")
    warnings.filterwarnings("ignore", message=".*timeout.*will not be used.*")

    reset_reported_failures()
    jobs, isaInfoMap, logicPath, files, check, args = (
        _setup() if argv is None else _setup(argv)
    )

    # Cross-file invariants (sibling DeviceNames, Range files matching their
    # Equality sibling's placeholder) run only when --check-all is
    # given, and only over the already --architecture-filtered `files` -- the
    # same scope the per-solution validators below use -- so a build for one
    # architecture can't be failed by unrelated data in another. `files`
    # excludes Experimental logic the same way _runChecks()'s own per-file
    # loop does.
    corpus_files = [f for f in files if "Experimental" not in f.parts]
    corpus_violations = (
        check_corpus_invariants(logicPath, corpus_files) if check.All else []
    )
    report_corpus_invariant_violations(corpus_violations)
    if corpus_violations:
        # These are unconditional hard failures with no known-bugs escape
        # hatch (see module docstring), so fail fast here rather than
        # spending the (expensive) per-solution loop's time first.
        print(f"Error: Corpus invariants: {len(corpus_violations)} violations", file=sys.stderr)
        exit(1)

    try:
        known_bugs = (
            load_bundled_known_bugs()
            if args.KnownBugs is BUNDLED_KNOWN_BUGS
            else load_known_bugs(args.KnownBugs)
        )
    except (ValueError, RuntimeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        raise SystemExit(1)

    # Use more, smaller batches for better load balancing (workers stay busy as tasks complete)
    num_batches_target = min(len(files), jobs * 8)
    batchSize = max(1, len(files) // num_batches_target)
    batches = list(
        files[i : i + batchSize] for i in range(0, len(files), batchSize)
    )

    fn = functools.partial(
        _runChecks, logicPath, isaInfoMap, check, known_bugs,
        rocIsaData=rocisa.rocIsa.getInstance().getData(),
    )
    keep, total = 0, 0
    known_bug_skips = 0
    chip_id_failures = 0
    stale_known_bugs = 0

    # Show periodic progress when in quiet mode (no per-file output)
    progress_stop = threading.Event()
    progress_thread = None
    if args.Verbose < 2:
        progress_thread = threading.Thread(
            target=_progress_loop, args=(progress_stop,), daemon=True
        )
        progress_thread.start()

    try:
        results = ParallelMap2(fn, batches, multiArg=False, procs=jobs, return_as="list")

        for _keep, _total, _kb, _cid, _stale in results:
            keep += _keep
            total += _total
            known_bug_skips += _kb
            chip_id_failures += _cid
            stale_known_bugs += _stale
    finally:
        progress_stop.set()
        if progress_thread is not None:
            progress_thread.join(timeout=1.5)

    rejects = total - keep
    print(f"Total  {total} solutions")
    print(f"Keep   {keep} solutions")
    print(f"Reject {rejects} solutions")
    if known_bug_skips > 0:
        print(f"Known-bugs skip  {known_bug_skips} solutions (see --known-bugs YAML)")
    if chip_id_failures > 0:
        print(f"Chip-ID failures  {chip_id_failures} files")
    if stale_known_bugs > 0:
        print(
            f"Stale known-bugs  {stale_known_bugs} entries now pass validation "
            "(remove them from the known-bugs YAML)"
        )
    strict_stale = getattr(args, "StrictKnownBugs", False) and stale_known_bugs > 0
    if rejects > 0 or chip_id_failures > 0 or strict_stale:
        raise SystemExit(1)
    return 0
