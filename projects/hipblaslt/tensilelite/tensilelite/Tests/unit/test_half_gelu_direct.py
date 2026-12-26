# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import rocisa

from config_harness import assert_assembles, emit_kernels_from_config
from tensilelite.Common.Architectures import gfxToIsa
from tensilelite.Common.GlobalParameters import globalParameters
from toolchain_test_helpers import shared_isa_info_map_or_skip

pytestmark = pytest.mark.unit

_GELU_CONFIG = (Path(__file__).resolve().parents[1]
                / "common/gemm/gfx12/fp16_tn_gelu_f4cov.yaml")


def _emit_direct_kernel(arch, output):
    globalParameters["StinkyTofuModuleOptions"] = {"LowerViaLogicalIR": False}
    [(name, source, error)] = emit_kernels_from_config(
        _GELU_CONFIG, arch=arch, canonical=False, expected_fork_count=1)
    assert error == 0, (arch, name, error)
    Path(output).write_text(source, encoding="utf-8")


@pytest.mark.parametrize("arch", ["gfx1250", "gfx1251"])
def test_half_gelu_direct_kernel_assembles(arch, tmp_path):
    if not rocisa.isSupportedByStinkyTofu(gfxToIsa(arch)):
        pytest.skip(f"{arch} backend not built in StinkyTofu")
    shared_isa_info_map_or_skip(arch)

    # A missing native mapping can crash the converter. Isolate that failure
    # from the rest of the CPU test suite.
    output = tmp_path / "gelu.s"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(os.path.abspath, sys.path))}
    env.pop("TENSILELITE_LOGICALIR_TRIAL", None)
    result = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c",
         "import sys; from test_half_gelu_direct import _emit_direct_kernel; "
         "_emit_direct_kernel(*sys.argv[1:])", arch, str(output)],
        env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr

    source = output.read_text(encoding="utf-8")
    _, gelu_label, tail = source.partition("label_Activation_Gelu:")
    assert gelu_label, arch
    gelu = tail.split("\nlabel_Activation_", 1)[0]
    for op, hi in (("add", "0,1,1"), ("mul", "0,1,1"), ("fma", "0,1,0,1")):
        assert re.search(rf"^v_pk_{op}_f16 [^\n]*op_sel_hi:\[{hi}\]", gelu, re.M), (arch, op)
    for op in ("exp", "rcp"):
        for half in ("l", "h"):
            assert re.search(rf"^v_{op}_f16 \S+\.{half}, \S+\.{half}\b", gelu, re.M), (arch, op, half)

    # hipblaslt_all also emits the packed ReLU branch in the same code object.
    assert re.search(r"^v_pk_max_f16 ", source, re.M), arch
    # The beta path consumes packed FP16 C in a mixed-precision FMA.
    assert re.search(r"^v_fma_mix_f32 [^\n]*op_sel_hi:\[0,1,0\]", source, re.M), arch
    assert_assembles(source, f"{arch}/direct/half-gelu")
