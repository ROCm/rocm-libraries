# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The three-mode helper says what the generator says, and its emit and assemble steps work on a real kernel."""

import pytest

import persistent_mode_helpers as modes
from test_tail_folding import _config

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("mode", list(modes.POLICIES))
def test_policy_table_matches_the_generator(mode):
    # both spellings of a mode resolve to the same execution policy, and only "non_persistent" is not persistent
    from tensilelite.ExecutionPolicy import isPersistent, normalize_execution_policy, resolve_policy
    canonical = resolve_policy(modes.POLICIES[mode])
    legacy = resolve_policy(normalize_execution_policy(dict(modes.LEGACY_POLICIES[mode])))
    assert canonical == legacy
    assert canonical.persistent == modes.is_persistent(mode) == isPersistent(modes.POLICIES[mode])


def test_with_mode_replaces_the_policy_and_keeps_the_rest():
    fork = [{"StreamK": [3]}, {"StreamKForceDPOnly": [1]}, {"GlobalSplitU": [4]}, {"DepthU": [128]}]
    got = modes.with_mode(fork, modes.STREAMK, [("ClusterDim", [1, 1])])
    assert got == [{"DepthU": [128]}, {"TileProcessingStrategy": ["StreamK"]}, {"WorkAssignment": ["StaticGrid"]},
                   {"GlobalSplitU": [0]}, {"ScheduleIterAlg": [4]}, {"ClusterDim": [[1, 1]]}]
    assert fork[0] == {"StreamK": [3]}   # the input is not changed


def test_extra_wins_over_the_required_settings():
    got = modes.with_mode([], modes.DATA_PARALLEL, [("ScheduleIterAlg", 3)])
    assert {"ScheduleIterAlg": [3]} in got and {"ScheduleIterAlg": [4]} not in got


def test_three_modes_emit_assemble_and_stay_within_the_sgpr_limit(tmp_path):
    asms = modes.emit_modes(tmp_path, _config(), "three", extra=[("ClusterDim", [1, 1])])
    assert list(asms) == list(modes.THREE_MODES)
    assert len({modes.kernel_name(asm) for asm in asms.values()}) == 3
    assert "PersistentLoop" not in asms[modes.NON_PERSISTENT]
    for mode in modes.PERSISTENT_MODES:
        assert "PersistentLoop" in asms[mode], mode
    assert "StreamKLocalStart" in asms[modes.STREAMK] and "StreamKLocalStart" not in asms[modes.DATA_PARALLEL]
    for mode, asm in asms.items():
        modes.assemble(asm, mode)
        assert modes.assert_sgpr_peak(asm) == modes.next_free_sgpr(asm)


def test_sgpr_peak_assertion_fails_over_a_bound(tmp_path):
    asm = modes.emit_one(tmp_path, modes.mode_config(_config(), modes.STREAMK, [("ClusterDim", [1, 1])]), "peak")
    peak = modes.next_free_sgpr(asm)
    assert peak <= modes.sgpr_limit()
    with pytest.raises(AssertionError, match="SGPR peak"):
        modes.assert_sgpr_peak(asm, at_most=peak - 1)
    assert modes.assert_sgpr_peak(asm, at_most=asm) == peak
