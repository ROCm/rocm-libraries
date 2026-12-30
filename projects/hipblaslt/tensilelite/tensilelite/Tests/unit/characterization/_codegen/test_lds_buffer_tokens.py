# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The memory token of an LDS access names the buffer its address points at.

The barrier planner and the waits know which accesses touch one buffer from the tokens alone, so
the writer has to move a token exactly where it moves the address."""

import itertools
import re

import pytest

from config_harness import emit_kernels_from_config

pytestmark = pytest.mark.unit

_TDM = "tensilelite/Tests/common/gemm/gfx12/tdm_gfx1250.yaml"
_ZGEMM = "tensilelite/Tests/common/gemm/gfx12/zgemm_gfx1250.yaml"

_SECTION = re.compile(r"^label_\w+:", re.M)
_LDS_ACCESS = re.compile(r"^ds_(load|store)_\w+ .*sync LDS(\d)", re.M)


def _emit(config, problem, limit):
    results = emit_kernels_from_config(config, limit=limit, arch="gfx1250", canonical=False,
                                       problem_index=problem)
    assert results and all(err == 0 for _base, _src, err in results)
    return [(base, src) for base, src, _err in results]


def _accesses(section):
    """`section`'s (load or store, token) pairs in order."""
    return _LDS_ACCESS.findall(section)


def _section(src, label):
    start = src.index("\n%s:" % label)
    return src[start:src.index("\nlabel_", start + 1)]


def test_every_read_ahead_names_the_buffer_the_read_address_moved_to():
    """A trip that prefetches two or three sub-iterations of the next one moves its read address
    once, so the reads of a trip name one buffer and then the other, never the first again."""
    # The loop model tells A from B and names four; its contract follows the address already.
    kernels = [(base, src) for base, src in _emit(_TDM, problem=7, limit=8)
               if "sync LDS3" not in src]
    assert len(kernels) == 4, "PrefetchLocalRead 2 and 3, for two tile sizes"
    for base, src in kernels:
        for section in _SECTION.split(src):
            reads = [token for kind, token in _accesses(section) if kind == "load"]
            runs = [token for token, _group in itertools.groupby(reads)]
            assert len(runs) <= 2, (base, runs)
        assert {token for _kind, token in _accesses(_section(src, "label_LoopEndL"))} == {"0", "1"}


def test_the_trip_after_an_expand_pointer_swap_loop_reads_the_buffer_it_filled():
    """The even exit of an ExpandPointerSwap loop moves the local-write address on by one buffer and
    the offset back by one. The write token must stay with them: the trip after the loop reads what
    it wrote, so its stores and its last reads name one buffer, and its first reads the other."""
    for base, src in _emit(_ZGEMM, problem=0, limit=2):
        assert "\nlabel_LoopBeginL:" in src and "sync LDS2" not in src, base
        trip = _accesses(_section(src, "label_LoopEndL"))
        kinds = [kind for kind, _token in trip]
        assert kinds[0] == kinds[-1] == "load" and "store" in kinds, base
        filled = {token for kind, token in trip if kind == "store"}
        assert filled == {trip[-1][1]} and trip[0][1] not in filled, base
