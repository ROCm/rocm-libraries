# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Helper kernels of every solution in one library.

A handwritten CustomKernel is named by CustomKernel.name alone, so a beta-on
solution and its bespoke (BespokeNarrowing) UseBeta:false twin share one kernel
(correctly: the assembly is the same file). Their helper kernels are not
shared: the bespoke UseBeta:false twin selects the `_Beta0` conversion
helpers. TensileCreateLibrary must build the helpers of every solution it
writes into the library, not only those of the solution that represents the
shared kernel.

A beta-kept bespoke solution and its stock twin in one library keep separately
named conversion helpers: the stock helpers' machine code equals a stock-only
build of the same run, and the bespoke helpers are present.
"""
import os
import re
import shutil
import subprocess
import sys

import pytest

from conversion_helper_common import DATA, beta_variant
from bespoke_codegen_common import disassemble, variant, workspace_waterfalls
from toolchain_test_helpers import cxx_compiler

pytestmark = pytest.mark.unit
RECIPE = "gfx950_TN_wvSpltK_m1.yaml"


def built_helpers(tmp_path, label, logic_files, loading=()):
    """Run TensileCreateLibrary on logic_files; return the helper kernels it built."""
    logic = tmp_path / label / "logic"
    out = tmp_path / label / "out"
    logic.mkdir(parents=True)
    for i, path in enumerate(logic_files):
        shutil.copy(path, logic / f"{i:03d}_{path.name}")
    cxx = cxx_compiler()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path),
               TENSILE_HELPER_CACHE_DIR=str(tmp_path / label / "helper_cache"))
    res = subprocess.run(
        [sys.executable, "-m", "tensilelite.create_library", "--architecture=gfx950",
         f"--cxx-compiler={cxx}", "--keep-build-tmp", "--no-compress", "--jobs=1", *loading,
         str(logic), str(out), "HIP"],
        capture_output=True, text=True, env=env)
    assert res.returncode == 0, res.stdout[-4000:] + res.stderr[-4000:]
    (kernels_cpp,) = out.glob("build_tmp/*/Kernels.cpp")
    return set(re.findall(r"__global__\s+void\s+(\w+)\s*\(", kernels_cpp.read_text()))


# The combined build runs with lazy loading (the default; solutions sit in the
# lazy libraries) and with --no-lazy-library-loading (solutions sit in the
# master library). The single builds are the default-mode reference.
@pytest.fixture(scope="module")
def handwritten(tmp_path_factory):
    """The general and beta-off logic files, and the helpers each builds alone."""
    root = tmp_path_factory.mktemp("handwritten")
    general = DATA / RECIPE
    beta_off = beta_variant(general, root / "beta_off.yaml", False, bespoke=True)
    return general, beta_off, built_helpers(root, "general", [general]), built_helpers(root, "beta_off", [beta_off])


@pytest.mark.parametrize("loading", [(), ("--no-lazy-library-loading",)], ids=["lazy", "no-lazy"])
def test_shared_handwritten_kernel_keeps_each_solutions_helpers(tmp_path, handwritten, loading):
    general, beta_off, alone_general, alone_beta_off = handwritten
    assert alone_beta_off and alone_beta_off.isdisjoint(alone_general), \
        "fixture no longer exercises distinct beta-on/off helpers"

    together = built_helpers(tmp_path, "together", [general, beta_off], loading)
    assert not (alone_general - together), \
        f"beta-on helpers missing: {sorted(alone_general - together)}"
    assert not (alone_beta_off - together), \
        f"UseBeta:false helpers missing: {sorted(alone_beta_off - together)}"


def conversion_code(tmp_path, label, inputs, loading=()):
    """Disassembled post-GSU helpers (address, instruction) of a library built from inputs."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TENSILE_DISABLE_HELPER_CACHE", "1")
        built_helpers(tmp_path, label, inputs, loading)
    (obj,) = (tmp_path / label / "out/library/gfx950").glob("Kernels.so-*.hsaco")
    return {name: code for name, code in disassemble(obj).items()
            if name.startswith("Cijk_") and "_PostGSU" in name}


def instructions(code):
    # The disassembly runs to the next symbol; drop the trailing s_nop alignment padding.
    texts = [text for _, text in code]
    while texts and texts[-1].startswith("s_nop"):
        texts.pop()
    return texts


@pytest.fixture(scope="module")
def beta_kept(tmp_path_factory):
    """Stock and bespoke logic files that keep beta, and the stock helpers built alone."""
    root = tmp_path_factory.mktemp("beta_kept")
    problem = {"UseBeta": True, "ActivationType": "none", "UseBias": 0,
               "BiasDataTypeList": [], "UseScaleAlphaVec": 0}
    stock, bespoke = (variant("bf16_streamk.yaml", root / f"{name}.yaml", problem=problem,
                              solution={"BespokeNarrowing": name == "bespoke"}) for name in ("stock", "bespoke"))
    return stock, bespoke, conversion_code(root, "stock", [stock])


@pytest.mark.parametrize("loading", [(), ("--no-lazy-library-loading",)], ids=["lazy", "no-lazy"])
@pytest.mark.parametrize("bespoke_first", [False, True], ids=["stock-first", "bespoke-first"])
def test_mixed_beta_kept_library_preserves_stock_and_isolates_bespoke_helpers(
        tmp_path, beta_kept, bespoke_first, loading):
    # Feature: give beta-kept bespoke helpers their own name before name-based
    # dedup. Keeping the shared name either loses the bespoke body (stock first)
    # or replaces the stock helper code (bespoke first).
    stock, bespoke, alone = beta_kept
    mixed = conversion_code(tmp_path, "mixed", [bespoke, stock] if bespoke_first else [stock, bespoke], loading)
    assert {name: instructions(mixed[name]) for name in alone if name in mixed} == \
        {name: instructions(code) for name, code in alone.items()}, \
        "mixed library lost or replaced stock conversion helper code"
    # No grouped (_GG) copies: BespokeNarrowing is refused with GroupedGemm.
    expected = {f"Cijk_SB_Bespoke_PostGSU{gsu}_VW{vw}" for gsu in (2, 4, 8, 16) for vw in (1, 2, 4)}
    assert set(mixed) == set(alone) | expected, \
        "mixed library did not retain separately named stock and bespoke conversion bodies"
    for name in sorted(expected):
        gsu = int(re.search(r"_PostGSU(\d+)_", name)[1])
        loads = {2: 2, 4: 4, 8: 8, 16: 152}[gsu]
        assert sum(text.startswith("buffer_load_") for _, text in mixed[name]) == loads, \
            f"{name}: mixed library lost W reduction loads"
        assert not workspace_waterfalls(mixed[name]), f"{name}: mixed bespoke helper waterfalls W loads"
