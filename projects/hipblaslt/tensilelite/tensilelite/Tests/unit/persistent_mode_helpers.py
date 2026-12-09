# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""One kernel in three execution modes for unit tests: not persistent, DataParallel and StreamK on the static grid.

A persistent kernel is the non-persistent kernel wrapped in a per-tile loop, so a feature test wants the same
fork parameters three times and then asks what changed. This module holds what every such test needs: the mode
table, the settings a persistent kernel requires next to its mode, a way to put a mode on a config or on a
parameter dict, an emit and an assemble step, and the SGPR peak check (the persistent loop keeps more kernel
arguments and loop state in SGPRs than any other part of the kernel, so that is where a feature runs out).

CPU only: nothing here touches a GPU.
"""

import copy
import re

import pytest
import yaml

NON_PERSISTENT = "non_persistent"
DATA_PARALLEL = "data_parallel"
STREAMK = "streamk"
STREAMK_DYNAMIC = "streamk_dynamic"
STREAMK_HYBRID = "streamk_hybrid"

# Mode -> the two selectors of the execution policy (tensilelite.ExecutionPolicy).
POLICIES = {
    NON_PERSISTENT: {"TileProcessingStrategy": "None", "WorkAssignment": "StaticGrid"},
    DATA_PARALLEL: {"TileProcessingStrategy": "DataParallel", "WorkAssignment": "StaticGrid"},
    STREAMK: {"TileProcessingStrategy": "StreamK", "WorkAssignment": "StaticGrid"},
    STREAMK_DYNAMIC: {"TileProcessingStrategy": "StreamK", "WorkAssignment": "DynamicWorkQueue"},
    STREAMK_HYBRID: {"TileProcessingStrategy": "StreamK", "WorkAssignment": "Hybrid"},
}

# The modes a feature test covers by default: the two that ship in the gfx1250 logic, and their baseline.
PERSISTENT_MODES = (DATA_PARALLEL, STREAMK)
THREE_MODES = (NON_PERSISTENT,) + PERSISTENT_MODES

# What a persistent kernel needs next to its mode. Solution rejects a persistent kernel that splits K across
# workgroups (GlobalSplitU other than 0) or that does not schedule its iteration with ScheduleIterAlg 4.
PERSISTENT_REQUIRED = {"GlobalSplitU": 0, "ScheduleIterAlg": 4}
# The non-persistent kernel of the comparison keeps the iteration schedule and does not split K either.
NON_PERSISTENT_BASELINE = {"GlobalSplitU": 1, "ScheduleIterAlg": 4}

# The legacy spelling of the same modes, for tests whose parameter dict still uses it.
LEGACY_POLICIES = {
    NON_PERSISTENT: {"StreamK": 0, "StreamKForceDPOnly": 0},
    DATA_PARALLEL: {"StreamK": 3, "StreamKForceDPOnly": 1},
    STREAMK: {"StreamK": 3, "StreamKForceDPOnly": 0},
    STREAMK_DYNAMIC: {"StreamK": 4, "StreamKForceDPOnly": 0},
    STREAMK_HYBRID: {"StreamK": 5, "StreamKForceDPOnly": 0},
}

_SELECTORS = {"TileProcessingStrategy", "WorkAssignment", "StreamK", "StreamKForceDPOnly"}


def is_persistent(mode):
    return mode != NON_PERSISTENT


def mode_settings(mode, legacy=False, **extra):
    """The parameters that put a kernel in ``mode``: the policy, its required co-settings, then ``extra``."""
    settings = dict((LEGACY_POLICIES if legacy else POLICIES)[mode])
    settings.update(PERSISTENT_REQUIRED if is_persistent(mode) else NON_PERSISTENT_BASELINE)
    settings.update(extra)
    return settings


def with_mode(fork_parameters, mode, extra=()):
    """``fork_parameters`` (a list of ``{key: [values]}``) in ``mode``, each ``extra`` (key, value) pinned.

    Every selector already in the list is dropped, in either spelling, so a config written for one mode cannot
    leave half of its policy behind. ``extra`` wins over the mode's co-settings.
    """
    settings = mode_settings(mode)
    settings.update(dict(extra))
    kept = [p for p in fork_parameters if next(iter(p)) not in _SELECTORS and next(iter(p)) not in settings]
    return kept + [{key: [value]} for key, value in settings.items()]


def mode_config(config, mode, extra=()):
    """A copy of the config document ``config`` with every size group of every problem in ``mode``."""
    config = copy.deepcopy(config)
    for problem in config["BenchmarkProblems"]:
        for sizeGroup in problem[1:]:
            sizeGroup["ForkParameters"] = with_mode(sizeGroup.get("ForkParameters") or [], mode, extra)
    return config


def _write(tmp_path, config, name):
    path = tmp_path / (name if name.endswith(".yaml") else name + ".yaml")
    path.write_text(yaml.safe_dump(config))
    return path


def derive(tmp_path, config, name, arch="gfx1250", limit=8):
    """The Solution objects the config document derives (valid ones only), without emitting anything."""
    from config_harness import solutions_from_config
    return solutions_from_config(_write(tmp_path, config, name), arch=arch, limit_solutions=limit)


def emit(tmp_path, config, name, arch="gfx1250", limit=1):
    """``[(kernel name, assembly)]`` of the config document; fails the test on an emitter error."""
    from config_harness import emit_kernels_from_config
    results = emit_kernels_from_config(_write(tmp_path, config, name), limit=limit, arch=arch)
    for base, _, error in results:
        assert error == 0, "%s: emitter returned %s" % (base, error)
    return [(base, source) for base, source, _ in results]


def emit_one(tmp_path, config, name, arch="gfx1250"):
    """The assembly of the single kernel the config document describes."""
    results = emit(tmp_path, config, name, arch=arch)
    assert len(results) == 1, "%s: expected one kernel, got %d" % (name, len(results))
    return results[0][1]


def emit_modes(tmp_path, config, name, modes=THREE_MODES, extra=(), arch="gfx1250"):
    """``{mode: assembly}`` of the single kernel of ``config`` in each of ``modes``."""
    return {mode: emit_one(tmp_path, mode_config(config, mode, extra), "%s_%s" % (name, mode), arch=arch)
            for mode in modes}


def assemble(asm, name="kernel"):
    """Assert the ROCm assembler accepts ``asm``; skips the test when the toolchain has no assembler."""
    from config_harness import assert_assembles
    assert_assembles(asm, name)


def kernel_name(asm):
    return re.search(r"^\.amdhsa_kernel (\S+)", asm, re.M).group(1)


def next_free_sgpr(asm):
    """The kernel's SGPR peak: the count its descriptor declares (``.amdhsa_next_free_sgpr``)."""
    return int(re.search(r"\.amdhsa_next_free_sgpr (\d+)", asm).group(1))


def sgpr_limit(arch="gfx1250"):
    """The number of SGPRs a kernel of ``arch`` may define (rocisa's ``MaxSgpr``)."""
    from config_harness import toolchain_for
    _, isaInfoMap = toolchain_for(arch)
    limits = {info.regCaps["MaxSgpr"] for info in isaInfoMap.values()}
    assert len(limits) == 1, limits
    return limits.pop()


def assert_sgpr_peak(asm, at_most=None, arch="gfx1250"):
    """Assert the kernel's SGPR peak is within the architecture's limit and, when given, within ``at_most``.

    ``at_most`` is a count, or the assembly of a reference kernel whose peak this kernel must not exceed.
    Returns the peak.
    """
    peak = next_free_sgpr(asm)
    limit = sgpr_limit(arch)
    assert peak <= limit, "SGPR peak %d is over the %s limit of %d" % (peak, arch, limit)
    if at_most is not None:
        bound = next_free_sgpr(at_most) if isinstance(at_most, str) else at_most
        assert peak <= bound, "SGPR peak %d is over %d" % (peak, bound)
    return peak


def mode_params(modes=PERSISTENT_MODES):
    """``pytest.mark.parametrize`` arguments for a ``mode`` argument, ids being the mode names."""
    return pytest.mark.parametrize("mode", list(modes), ids=list(modes))
