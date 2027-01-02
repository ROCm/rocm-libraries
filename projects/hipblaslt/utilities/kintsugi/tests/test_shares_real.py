# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Real libraries of the real generator, built in two shares and merged into one job.

A case of ``test_shares`` that takes minutes, in a file of its own so that it runs beside
the others.
"""

from concurrent.futures import ProcessPoolExecutor

import pytest
from kintsugi.advisor.zeroshot import coverage, driver, freeze

from . import share_cases as cases
from . import zeroshot_fakes as fakes
from .advisor_cases import needs_generator
from .test_zeroshot import needs_scorer


@pytest.mark.slow
@needs_generator
@needs_scorer
def test_real_libraries_built_in_two_shares_are_merged_into_one_job(tmp_path, monkeypatch):
    """As in ``test_budget_synthesis``, the driver's own worker runs with the real generator,
    scorer, selection, solver and build check; discovery, the gate and the provenance are
    the job fakes. Two libraries, one in each share, are built in this process and merged.
    This checks the transport of real records and files, not what a kernel computes."""
    from kintsugi.advisor.zeroshot import shares

    from .test_budget_synthesis import ARCH, LABEL, LAYOUTS

    fakes.install(monkeypatch, labels=(LABEL,))
    for layout, verdict in coverage._MATRIX[ARCH][0]["layouts"].items():
        verdict["ranked_by_origami"] = True
        if layout not in LAYOUTS:
            verdict["status"] = "excluded"
    monkeypatch.setattr(driver, "ProcessPoolExecutor", ProcessPoolExecutor)
    monkeypatch.setattr(shares, "fingerprint", lambda arch, job=None: dict(cases.FINGERPRINT))
    job = tmp_path / "job"
    build = {
        "workers": 1,
        "options": {"generations": 1, "offspring": 8},
        "progress": lambda _message: None,
        "attestation": lambda: {"status": "guarded", "violations": 0},
    }
    for number in (2, 1):
        share = shares.Share(job, number, 2)
        share.reserve()
        driver.build_all(ARCH, job, shares=share, **build)
        assert share.finish()["libraries"] == 1 and not job.exists()
    result = driver.build_all(ARCH, job, shares=shares.Merge(job, 2), **build)
    assert [(row["type"], row["layout"]) for row in result["libraries"]] == [
        (LABEL, layout) for layout in LAYOUTS
    ]
    assert [part["libraries"] for part in result["shards"]["parts"]] == [1, 1]
    assert result["verdict"]["status"] != "failed", result["verdict"]
    assert freeze.verify(job)["status"] == "verified"
