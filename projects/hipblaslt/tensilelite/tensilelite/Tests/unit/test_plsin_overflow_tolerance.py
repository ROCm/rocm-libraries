# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A PostLoopStoreInNll register overflow exits in library builds but only drops the candidate
(RuntimeError, getSourceFileString error -2) when the writer is error tolerant (tuning)."""

import inspect
from types import SimpleNamespace

import pytest

from tensilelite.KernelWriterAssembly import KernelWriterAssembly

from test_overflowed_resources_fail_fast import MAX_SGPR, MAX_VGPR, _writer

pytestmark = pytest.mark.unit

VGPR_MSG = "PostLoopStoreInNll kernel KernelUnderTest needs 257 VGPRs against a cap of 256"
SGPR_MSG = "PostLoopStoreInNll kernel KernelUnderTest needs 103 SGPRs against a cap of 102"
OVERFLOWS = [
    pytest.param(MAX_VGPR + 1, MAX_SGPR, VGPR_MSG, id="vgpr"),
    pytest.param(MAX_VGPR, MAX_SGPR + 1, SGPR_MSG, id="sgpr"),
]


def _plsinWriter(errorTolerant, vgprs=128, sgprs=80, postLoopStoreInNll=True):
    kw = _writer(vgprs=vgprs)
    kw.states.postLoopStoreInNll = postLoopStoreInNll
    kw.sgprPool = SimpleNamespace(size=lambda: sgprs)
    kw.errorTolerant = errorTolerant
    return kw


def test_constructor_defaults_to_strict():
    param = inspect.signature(KernelWriterAssembly.__init__).parameters["errorTolerant"]
    assert param.default is False
    assert KernelWriterAssembly.errorTolerant is False


@pytest.mark.parametrize("vgprs, sgprs, msg", OVERFLOWS)
def test_strict_exits(capsys, vgprs, sgprs, msg):
    kw = _plsinWriter(False)
    with pytest.raises(SystemExit):
        kw.exitOnPostLoopStoreInNllRegisterOverflow(vgprs, sgprs)
    assert "Tensile::FATAL: " + msg in capsys.readouterr().out


@pytest.mark.parametrize("vgprs, sgprs, msg", OVERFLOWS)
def test_tolerant_raises_runtime_error(vgprs, sgprs, msg):
    kw = _plsinWriter(True)
    with pytest.raises(RuntimeError, match=msg):
        kw.exitOnPostLoopStoreInNllRegisterOverflow(vgprs, sgprs)


@pytest.mark.parametrize("errorTolerant", [False, True])
def test_within_caps_and_non_plsin_do_not_raise(errorTolerant):
    _plsinWriter(errorTolerant).exitOnPostLoopStoreInNllRegisterOverflow(MAX_VGPR, MAX_SGPR)
    kw = _plsinWriter(errorTolerant, postLoopStoreInNll=False)
    kw.exitOnPostLoopStoreInNllRegisterOverflow(MAX_VGPR + 1, MAX_SGPR + 1)


@pytest.mark.parametrize("vgprs, sgprs, msg", OVERFLOWS)
def test_get_source_file_string(vgprs, sgprs, msg):
    def initKernel(kw):
        return lambda kernel, tPA, tPB: kw.exitOnPostLoopStoreInNllRegisterOverflow(vgprs, sgprs)

    kw = _plsinWriter(True)
    kw._initKernel = initKernel(kw)
    assert kw.getSourceFileString({"KernelLanguage": "Assembly"}) == (-2, "")

    kw = _plsinWriter(False)
    kw._initKernel = initKernel(kw)
    with pytest.raises(SystemExit):
        kw.getSourceFileString({"KernelLanguage": "Assembly"})


@pytest.mark.parametrize("errorTolerant, exc", [(False, SystemExit), (True, RuntimeError)])
def test_judge_register_budget(errorTolerant, exc):
    kw = _plsinWriter(errorTolerant)
    mkb = SimpleNamespace(setGprs=lambda **counts: None)
    with pytest.raises(exc):
        kw.judgeRegisterBudget({}, mkb, MAX_VGPR + 1, 0, 80)


@pytest.mark.parametrize("errorTolerant, exc", [(False, SystemExit), (True, RuntimeError)])
def test_stop_on_overflowed_resources(errorTolerant, exc):
    kw = _plsinWriter(errorTolerant, vgprs=MAX_VGPR + 1)
    kw.states.overflowedResources = 1
    with pytest.raises(exc):
        kw.stopOnOverflowedResources({})
