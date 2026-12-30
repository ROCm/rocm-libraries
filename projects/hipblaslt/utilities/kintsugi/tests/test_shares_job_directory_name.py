# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A job whose directory is named like one the generator's build check passes over, built
in shares and merged.

A case of ``test_shares`` that takes minutes, in a file of its own, so that a runner that
gives a test file one process runs it beside the others.
"""

import pytest

from .advisor_cases import needs_generator
from .share_cases import one_real_library as _one_real_library
from .test_zeroshot import needs_scorer


@pytest.mark.slow
@needs_generator
@needs_scorer
def test_a_job_named_like_a_directory_the_checker_skips_is_the_job_of_one_host(
    tmp_path, monkeypatch
):
    """The build check of the generator passes over every logic file under a directory
    named Experimental. A build on one host into a job of that name and a share of the
    same job check the same library, so the merged job has the outcome of the one host's."""
    merged, single = _one_real_library(tmp_path, monkeypatch, "Experimental")
    assert merged == single
