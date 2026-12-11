# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx950 MXFP8 subtile StreamK characterization: kernels without beta.

Drives ``data/_designed/gfx950/mxf8_subtile_beta_off.yaml`` through the config-driven
emit harness. The StreamK prologue aliases sgprSkPartialIdx on the beta kernel argument,
which the kernel names Betapad when UseBeta is False. Aliasing the nonexistent sgprBeta
makes the assembler reject the kernel ("expected absolute expression"), so the check is
on the emitted ``.set`` lines. ``err`` is the emitter return code; the assembler is not run.

CPU-only. No GPU, no compile, no hardware access.
"""

import functools
import os
import re

import pytest

from config_harness import emit_kernels_from_config

pytestmark = pytest.mark.unit

_ARCH = "gfx950"

_CONFIG = os.path.join(
    os.path.dirname(__file__),
    "data",
    "test_data",
    "_designed",
    "gfx950",
    "mxf8_subtile_beta_off.yaml",
)

_BETA_OFF, _BETA_ON = range(2)


@functools.lru_cache(maxsize=None)
def _emit(problem_index):
    """Emit one problem group. Cached: each call costs a full solution derivation."""
    return emit_kernels_from_config(
        _CONFIG, limit=8, arch=_ARCH,
        problem_index=problem_index, expected_fork_count=1,
    )


def _asm(problem_index):
    results = _emit(problem_index)
    assert len(results) == 1, f"expected 1 kernel, got {len(results)}"
    base, src, err = results[0]
    assert err == 0, f"kernel {base!r} failed to emit: {err}"
    return src


def _skPartialIdxAlias(asm):
    """Name of the register sgprSkPartialIdx is aliased on."""
    match = re.search(r"\.set\s+sgprSkPartialIdx,\s*(\w+)", asm)
    assert match, "sgprSkPartialIdx is never defined"
    return match.group(1)


@pytest.mark.parametrize("group", (_BETA_OFF, _BETA_ON), ids=("beta_off", "beta_on"))
def test_emits_assembly(group):
    asm = _asm(group)
    assert "sgprSkPartialIdx" in asm, "not a StreamK kernel"


def test_beta_off_aliases_skpartialidx_on_betapad():
    asm = _asm(_BETA_OFF)

    assert _skPartialIdxAlias(asm) == "sgprBetapad"
    assert re.search(r"\.set\s+sgprBetapad\b", asm), "sgprBetapad is not defined"
    assert not re.search(r"\.set\s+sgprBeta\b", asm), "sgprBeta is defined without beta"


def test_beta_on_aliases_skpartialidx_on_beta():
    asm = _asm(_BETA_ON)

    assert _skPartialIdxAlias(asm) == "sgprBeta"
    assert re.search(r"\.set\s+sgprBeta\b", asm), "sgprBeta is not defined"
    assert not re.search(r"\.set\s+sgprBetapad\b", asm), "sgprBetapad is defined with beta"
