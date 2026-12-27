# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Stock emission, refusal and helper-order goldens from develop before bespoke-kernel support.

The even-trip loop and SIMD allocation fixes must be bespoke-only. Restoring
those gates makes the stock goldens pass; widening either gate breaks them.
Stock-only libraries must collect helpers from the deduplicated solutions,
not all library solutions. Removing that distinction breaks the helper golden.
Canonical source/ABI goldens retain sha256 and text only up to 50,000 UTF-8 bytes.
"""
import copy
import importlib
import sys
from pathlib import Path

import pytest
import yaml
from rocisa.enum import RegisterType
from rocisa.register import RegisterPool

from codegen_harness import (
    _isolated_globals, emit_kernels_from_logic, get_assembler,
    solutions_from_logic,
)
from stock_source_common import source_snapshot
from tensilelite.Common.GlobalParameters import defaultSolution
from tensilelite.Common.Types import DebugConfig
from tensilelite.ExecutionPolicy import isPersistent, isStreamK
from tensilelite.KernelWriterAssembly import KernelWriterAssembly

pytestmark = pytest.mark.unit
_DATA = Path(__file__).resolve().parent / "data/test_data/_logic/stock_codegen"
_DEFAULT = copy.deepcopy(defaultSolution)
_LOOP = {"PrefetchGlobalRead": 2, "AssertSummationElementMultiple": 256,
         "ExpandPointerSwap": False, "UnrollLoopSwapGlobalReadOrder": 1}
_ASSEMBLY = {
    "pgr2": ("gfx950_loop.yaml", {**_LOOP, "StreamK": 0, "GlobalSplitU": 1}),
    "streamk": ("gfx950_loop.yaml", {**_LOOP, "StreamK": 3}),
    "gsu2": ("gfx950_loop.yaml", {**_LOOP, "StreamK": 0, "GlobalSplitU": 2}),
    "runtime_gsu": ("gfx950_loop.yaml", {
        **_LOOP, "StreamK": 0, "GlobalSplitU": 1,
        "InternalSupportParams": {"SupportUserGSU": True, "SupportCustomWGM": True,
                                  "SupportCustomStaggerU": False,
                                  "UseUniversalArgs": True, "UseSFC": False}}),
    "cms_persistent": ("gfx950_cms.yaml", {"AssertSummationElementMultiple": 128}),
    "cms_streamk": ("gfx950_cms.yaml", {"AssertSummationElementMultiple": 128,
                                        "StreamK": 3, "StreamKForceDPOnly": 0}),
}


@pytest.fixture(autouse=True)
def restore_solution_defaults():
    saved = copy.deepcopy(defaultSolution)
    defaultSolution.clear()
    defaultSolution.update(copy.deepcopy(_DEFAULT))
    yield
    defaultSolution.clear()
    defaultSolution.update(saved)


def _variant(tmp_path, name, recipe, solution=None, problem=None):
    document = yaml.safe_load((_DATA / recipe).read_text())
    document["ProblemType"].update(problem or {})
    for state in document["Solutions"]:
        state.pop("SolutionUID", None)  # a changed copy is a new solution
        state.update(solution or {})
        if "ProblemType" in state:
            state["ProblemType"].update(problem or {})
        assert not state.get("BespokeNarrowing", False)
    path = tmp_path / (name + ".yaml")
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return path


def assembly_outcome(name, tmp_path):
    recipe, overrides = _ASSEMBLY[name]
    path = _variant(tmp_path, name, recipe, overrides)
    (solution,) = solutions_from_logic(path)
    assert solution["Valid"]
    assert solution["PrefetchGlobalRead"] == 2
    assert solution["AssertSummationElementMultiple"] == overrides["AssertSummationElementMultiple"]
    assert solution["AssertSummationElementMultiple"] % (2 * solution["DepthU"]) == 0
    if name.startswith("cms_"):
        assert solution["UseCustomMainLoopSchedule"]
    if name in ("streamk", "cms_streamk"):
        assert isStreamK(solution)
    if name == "cms_persistent":
        assert isPersistent(solution)
    if name == "gsu2":
        assert solution["GlobalSplitU"] == 2
    if name == "runtime_gsu":
        assert solution["InternalSupportParams"]["SupportUserGSU"]
    try:
        (result,) = emit_kernels_from_logic(path)
    except AssertionError as error:
        return {"error_type": type(error).__name__}
    basename, source, error = result
    assert error == 0
    return {"basename": basename, "assembly": source_snapshot(source), "error": error}


@pytest.mark.parametrize("names", [("pgr2", "gsu2", "runtime_gsu"), ("streamk",),
                                  ("cms_persistent", "cms_streamk")], ids=lambda names: names[0])
def test_stock_even_trip_emission(names, tmp_path, snapshot):
    observations = [assembly_outcome(name, tmp_path) for name in names]
    assert all(source == observations[0] for source in observations)
    assert observations[0] == snapshot


def solution_outcome(name, tmp_path):
    # Normalization must precede the bespoke single-activation refusal, while
    # keyless beta-off Stream-K retains its develop derivation outcome.
    problem = ({"Activation": True, "ActivationType": "relu"}
               if name == "single_activation" else {"UseBeta": False})
    path = _variant(tmp_path, name, "gfx950_loop.yaml", problem=problem)
    (solution,) = solutions_from_logic(path)
    return {"valid": solution["Valid"], "problem_name": str(solution["ProblemType"]),
            "activation": str(solution["ProblemType"]["ActivationType"]),
            "use_beta": solution["ProblemType"]["UseBeta"]}


@pytest.mark.parametrize("name", ["single_activation", "beta_off_streamk"])
def test_stock_solution_derivation(name, tmp_path, snapshot):
    assert solution_outcome(name, tmp_path) == snapshot


def dispatch_outcome(num_code_paths):
    # Use the real writer and real allocator. Only s[4:6] is free in an
    # eight-SGPR stock pool; there is no aligned three-register block after
    # HW_ID takes s4. A roomy pool is the positive control for this dispatch.
    kernel = {"AdaptiveGemmNTAB": 0, "ProblemType": {"IndicesSummation": [2]}}
    writer = KernelWriterAssembly(get_assembler(), DebugConfig())
    writer.states.indexChars = "IJK"
    writer.states.unrollIdx = 0
    writer.states.regCaps = {"MaxSgpr": 102}
    writer.sgprPool = RegisterPool(16, RegisterType.Sgpr,
                                  defaultPreventOverflow=True, printRP=False)
    writer.sgprPool.add(0, 16, "free")
    control = writer.simdSpecDispatch(kernel, num_code_paths)
    assert str(control).count("MAINLOOP") == num_code_paths
    assert writer.sgprPool.available() == 16
    pool = RegisterPool(0, RegisterType.Sgpr, defaultPreventOverflow=True, printRP=False)
    pool.checkOutAligned(4, 1, "used0", False)
    hole = pool.checkOutAligned(3, 1, "hole", False)
    pool.checkOutAligned(1, 1, "used7", False)
    pool.checkIn(hole)
    writer.sgprPool = pool
    try:
        writer.simdSpecDispatch(kernel, num_code_paths)
    except RuntimeError as error:
        return {"error_type": type(error).__name__}
    return {"error_type": None}


def test_stock_simd_dispatch_refusal(snapshot):
    observations = [dispatch_outcome(num_code_paths) for num_code_paths in (2, 4)]
    assert observations[0] == observations[1]
    assert observations[0] == snapshot


class _HelpersWritten(Exception):
    pass


def stock_helpers(tmp_path, monkeypatch, lazy):
    run = importlib.import_module("tensilelite.create_library.run")
    logic = tmp_path / "logic"
    logic.mkdir()
    _variant(logic, "0_bias_s", "gfx950_custom.yaml",
             problem={"UseBias": 1, "BiasDataTypeList": [0]})
    _variant(logic, "1_bias_sb", "gfx950_custom.yaml",
             problem={"UseBias": 1, "BiasDataTypeList": [0, 7]})
    output = tmp_path / "output"
    requested_helpers = []

    def write_helpers_only(output_path, asm, src, solutions, kernels, helpers, *args, **kwargs):
        # Parsing, library merging, solution/kernel dedup and helper generation
        # are real. Stop only at the assembler/compiler boundary after writing
        # the actual consumer files, as in the Run characterization suite.
        assert len(solutions) == len(kernels) == 1
        run.writeHelpers(output_path, helpers, "Kernels.cpp", "Kernels.h")
        requested_helpers.extend(helper.getKernelName() for helper in helpers)
        raise _HelpersWritten

    monkeypatch.setattr(run, "writeSolutionsAndKernelsTCL", write_helpers_only)
    monkeypatch.setattr(sys, "argv", [
        "TensileCreateLibrary", "--architecture=gfx950", "--jobs=1",
        "--no-generate-solution-table", *([] if lazy else ["--no-lazy-library-loading"]),
        str(logic), str(output), "HIP"])
    with _isolated_globals(), pytest.raises(_HelpersWritten):
        run.main()
    assert (output / "Kernels.cpp").is_file() and (output / "Kernels.h").is_file()
    return requested_helpers


def test_stock_library_helper_order(tmp_path, monkeypatch, snapshot):
    observations = []
    for lazy in (True, False):
        case = tmp_path / ("lazy" if lazy else "master")
        case.mkdir()
        observations.append(stock_helpers(case, monkeypatch, lazy))
    assert observations[0] == observations[1]
    assert observations[0] == snapshot
