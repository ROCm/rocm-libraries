# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A job whose directory is named like a chip of its architecture, built in shares and
merged.

A case of ``test_shares`` that takes minutes, in a file of its own, so that a runner that
gives a test file one process runs it beside the others.
"""

import json

import pytest

from .advisor_cases import needs_generator
from .share_cases import one_real_library as _one_real_library
from .test_zeroshot import needs_scorer


@pytest.mark.slow
@needs_generator
@needs_scorer
def test_a_job_named_like_a_chip_of_the_architecture_is_the_job_of_one_host(tmp_path, monkeypatch):
    """Where the generator tells the chips of an architecture apart, its build check takes
    the nearest directory named as the architecture with a chip for the chip a logic file
    is for, and refuses a name that is not in its form. A job directory of such a name is
    that directory for a build on one host, whose library the check then refuses, and so it
    is for a share of the job."""
    from tensilelite.Common.Architectures import GFX_CHIP_IDS, supportsChipIdPredicate

    arch = next(name for name in sorted(GFX_CHIP_IDS) if supportsChipIdPredicate(name))
    merged, single = _one_real_library(tmp_path, monkeypatch, f"{arch}_0f", arch)
    (record,) = (tmp_path / "alone" / f"{arch}_0f").rglob("record_*.json")
    assert json.loads(record.read_text())["build_check"]["chip_id_failures"] >= 1
    assert merged == single
