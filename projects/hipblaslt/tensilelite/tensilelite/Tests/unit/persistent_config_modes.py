# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Which persistent modes a TensileLite config YAML can generate, read from the YAML alone.

"Persistent" means the DataParallel and StreamK tile processing strategies. Used by
``test_persistent_config_layout.py``, which checks that every config under
``Tests/common/persistent/gfx1250`` sits in the directory of the mode it generates.

How the mode of a problem is determined
---------------------------------------
An entry of ``BenchmarkProblems`` is a problem type followed by one or more problem
size groups, and each size group is read on its own. Four keys select the mode:
``TileProcessingStrategy`` and ``WorkAssignment``, and the legacy ``StreamK`` and
``StreamKForceDPOnly``. Within a size group they are read from the two places the
benchmark reads them:

 - a ``{key: [values]}`` item of ``BenchmarkCommonParameters`` or ``ForkParameters``,
   where each value is one candidate;
 - an entry of a ``ForkParameters`` ``Groups`` group, where the keys of one entry are
   set together and the entries of one group are alternatives.

Every combination one size group allows is passed to
``tensilelite.ExecutionPolicy.normalize_execution_policy``, which is what the
generator uses to turn the legacy keys into the canonical pair (``StreamK: 3`` with
``StreamKForceDPOnly: 1`` is DataParallel/StaticGrid; ``StreamK: 3``, ``4`` and ``5``
are StreamK with StaticGrid, DynamicWorkQueue and Hybrid). A combination it rejects
is dropped, as the generator would drop it. A size group with none of the keys is
not persistent. A selector key anywhere else in a size group raises instead of
being guessed at. The modes of a config are those of all its size groups.
"""

import itertools
from pathlib import Path

import pytest

from tensilelite.ExecutionPolicy import normalize_execution_policy

TESTS_DIR = Path(__file__).resolve().parent.parent

SELECTORS = ("TileProcessingStrategy", "WorkAssignment", "StreamK", "StreamKForceDPOnly")
PARAMETER_SECTIONS = ("BenchmarkCommonParameters", "ForkParameters")

NOT_PERSISTENT = ("None", "StaticGrid")
DATA_PARALLEL = ("DataParallel", "StaticGrid")
STREAMK_STATIC = ("StreamK", "StaticGrid")


def config_helpers():
    """Tests/common/config_helpers.py, which is importable by bare name only from Tests/common."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(TESTS_DIR / "common"))
        import config_helpers
    return config_helpers


def candidates(value):
    """The values a selector may take: a fork lists them, a scalar is one."""
    return list(value) if isinstance(value, (list, tuple)) else [value]


def selector_choices(sizeGroup):
    """The independent choices of selector values in one problem size group.

    Returns a list of choices. A choice is a list of alternatives, and an alternative
    maps selector keys to their candidate values. One alternative is taken from every
    choice.
    """
    choices = []
    understood = 0
    for name in PARAMETER_SECTIONS:
        for item in sizeGroup.get(name) or []:
            for key in SELECTORS:
                if key in item:
                    choices.append([{key: candidates(item[key])}])
                    understood += 1
            for group in item.get("Groups") or []:
                alternatives = []
                for entry in group:
                    found = {key: candidates(entry[key]) for key in SELECTORS if key in entry}
                    understood += len(found)
                    alternatives.append(found)
                if any(alternatives):
                    choices.append(alternatives)

    present = sum(1 for _, path in config_helpers().walkDict(sizeGroup) if path.split(".")[-1] in SELECTORS)
    if present != understood:
        raise AssertionError(
            "a mode selector (%s) sits somewhere other than a BenchmarkCommonParameters or "
            "ForkParameters item or a ForkParameters Groups entry; extend selector_choices "
            "in %s to read it" % (", ".join(SELECTORS), Path(__file__).name))
    return choices


def problem_modes(problem):
    """The (TileProcessingStrategy, WorkAssignment) pairs one problem can generate."""
    modes = set()
    for sizeGroup in problem[1:]:
        if not isinstance(sizeGroup, dict):
            continue
        for alternatives in itertools.product(*selector_choices(sizeGroup)):
            merged = {}
            for alternative in alternatives:
                merged.update(alternative)
            keys = sorted(merged)
            for values in itertools.product(*(merged[key] for key in keys)):
                try:
                    policy = normalize_execution_policy(dict(zip(keys, values)))
                except ValueError:
                    continue
                modes.add((policy["TileProcessingStrategy"], policy["WorkAssignment"]))
    return modes


def config_modes(doc):
    return set().union(*(problem_modes(problem) for problem in doc["BenchmarkProblems"]))


def persistent_strategies(doc):
    """The persistent tile processing strategies a config can generate, as a set of names."""
    return {strategy for strategy, _ in config_modes(doc) if strategy != "None"}
