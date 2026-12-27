# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""TDMSplit on a sparse GEMM: the data operands split, the metadata and the scales never do.

`split_of` once answered "unsplit" for every tensor of a sparse kernel.  The scaffold's emitter
splits a sparse kernel's A and B (and leaves the metadata whole), so the blanket answer silently
dropped the split from kernels that asked for it while the loop model, which reads the factors
straight from `TDMSplitA/B`, still modelled the regions and then failed at generation.
"""
import pytest

from tensilelite.Components import TDMSplit as _tdm_split
from tensilelite.KernelWriterAssembly import KernelWriterAssembly

pytestmark = pytest.mark.unit


def _kernel(sparse, **over):
    kernel = {"ProblemType": {"Sparse": sparse}, "TDMSplitA": 1, "TDMSplitB": 1}
    kernel.update(over)
    return kernel


@pytest.mark.parametrize("sparse", [0, 1, 2])
def test_data_operands_split_the_same_with_or_without_sparsity(sparse):
    kernel = _kernel(sparse, TDMSplitA=1, TDMSplitB=2)
    assert _tdm_split.split_of(kernel, "A") == (2, _tdm_split.AXIS_MT)
    assert _tdm_split.split_of(kernel, "B") == (2, _tdm_split.AXIS_DU)


@pytest.mark.parametrize("sparse", [1, 2])
@pytest.mark.parametrize("tc", ["Metadata", "MXSA", "MXSB"])
def test_metadata_and_scales_are_never_split(sparse, tc):
    assert _tdm_split.split_of(_kernel(sparse), tc) == (1, None)


@pytest.mark.parametrize("sparse", [1, 2])
def test_the_shorthand_splits_a_sparse_kernel_too(sparse):
    kernel = {"ProblemType": {"Sparse": sparse}, "TDMSplit": True}
    assert _tdm_split.split_of(kernel, "A")[0] == 2
    assert _tdm_split.split_of(kernel, "B")[0] == 2
    assert _tdm_split.split_of(kernel, "Metadata")[0] == 1


@pytest.mark.parametrize("sparse", [1, 2])
def test_split_of_agrees_with_split_factors(sparse):
    """The loop model reads `split_factors`; the emitter reads `split_of`.  They may not drift."""
    kernel = _kernel(sparse)
    a_mt, b_mt, a_du, b_du = _tdm_split.split_factors(kernel)
    assert (a_mt, b_mt, a_du, b_du) == (2, 2, 1, 1)
    assert _tdm_split.split_of(kernel, "A")[0] == a_mt
    assert _tdm_split.split_of(kernel, "B")[0] == b_mt


def _geometry(sparse, tc, depth=128):
    kernel = {"ProblemType": {"Sparse": sparse}, "TDMSplitA": 1, "TDMSplitB": 1, "DepthU": depth,
              "MacroTile0": 64, "MacroTile1": 64,
              "LdsBlockSizePerPadA": 0, "LdsBlockSizePerPadB": 0, "LdsPadA": 0, "LdsPadB": 0}
    tP = {"tensorChar": tc, "idx": 0 if tc == "A" else 1, "bpeGR": 2, "isM": False,
          "isA": tc == "A", "isB": tc == "B", "tlu": False}
    # `tdmSplitGeometry` reads nothing from the writer.
    return KernelWriterAssembly.tdmSplitGeometry(None, kernel, tP)


def test_the_compressed_operand_steps_over_half_the_dense_footprint():
    """Sparse A stores K/2, so a region is half as many LDS bytes as the dense operand's."""
    dense = _geometry(0, "A")
    sparse = _geometry(1, "A")
    assert dense.isSplit and sparse.isSplit
    assert sparse.ldsStepBytes * 2 == dense.ldsStepBytes
    # The cut is along MT, which compression does not touch.
    assert sparse.globalConstBytes == dense.globalConstBytes


def test_the_dense_operand_of_a_sparse_kernel_keeps_the_full_footprint():
    assert _geometry(1, "B").ldsStepBytes == _geometry(0, "B").ldsStepBytes
    assert _geometry(2, "A").ldsStepBytes == _geometry(0, "A").ldsStepBytes
    assert _geometry(2, "B").ldsStepBytes * 2 == _geometry(0, "B").ldsStepBytes
