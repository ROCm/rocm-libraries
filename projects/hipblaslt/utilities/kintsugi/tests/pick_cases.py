# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Kernels as TensileLite stores them and the scorer that ranks them, for the tests that hold
the dispatch replay to ``RuntimeScorer`` itself instead of a pick written in the test.

A kernel here is the stored state of a real derivation, so it reaches the scorer through the
loader conversion (``scoring.loader_record``). A test sets on that state the fields its case
is about, such as the macro tile, the occupancy or a read width.
"""

import functools

import pytest
from kintsugi.advisor.zeroshot import scoring

# The devices the scorer's order and picks are tested on.
DEVICES = ("gfx1201", "gfx942", "gfx950")
FP16 = ("f16->f16/f32", "NN")


def _native():
    try:
        return scoring.native_module()[0]
    except (ValueError, ImportError, OSError):
        return None


NATIVE = _native()
needs_scorer = pytest.mark.skipif(NATIVE is None, reason="requires the current origami-score")


def reference(arch):
    """The scorer's reference record of ``arch``, the first one it lists."""
    return next(dict(d) for d in NATIVE.reference_devices() if d["arch"] == arch)


@functools.cache
def synthesis(arch, label=FP16[0], layout=FP16[1]):
    """A synthesis with its mode chosen. It has the generator's oracle, the library's problem
    type and a ``RuntimeScorer`` on the scorer's reference device of ``arch``, whatever device
    record the environment names."""
    from kintsugi.advisor.zeroshot import synth

    snapshot = scoring.profile(NATIVE, arch, reference(arch)).snapshot()
    progress = lambda _message: None  # noqa: E731
    found = synth.Synthesis(arch, label, layout, progress=progress, profile=snapshot)
    found.choose_mode()
    return found


def derive(search, genomes):
    """The certificates of ``genomes`` under the mode of ``search``, each one legal."""
    instruction = search.instruction if search.mode == "mi" else None
    found = search.oracle.derive_many(search.params(genomes, instruction))
    for certificate in found:
        assert certificate.legal, certificate.reasons
    return found


@functools.cache
def _probe(arch):
    from kintsugi.advisor.zeroshot import synth

    search = synthesis(arch)
    assert search.mode == "mi", search.mode
    (certificate,) = derive(search, [synth.mi_probe_genome(search.instruction)])
    return search._stored(certificate)


def kernel(arch, index, tile, occupancy=1, **fields):
    """A stored FP16 kernel of ``arch``, which is the mode probe's derived state with the macro
    tile ``tile`` (M, N, depth), ``occupancy``, its position ``index`` and ``fields``."""
    return dict(
        _probe(arch),
        MacroTile0=tile[0],
        MacroTile1=tile[1],
        DepthU=tile[2],
        CUOccupancy=occupancy,
        SolutionIndex=index,
        **fields,
    )
