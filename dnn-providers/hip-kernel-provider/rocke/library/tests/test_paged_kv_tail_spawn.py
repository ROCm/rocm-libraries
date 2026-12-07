# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host checks of ``_paged_kv_tail.spawn_results``, the process runner of the paged K/V
guardrails: the cases ``process_of`` puts in one process run there in order, an exception
fails only its own case, and a process that dies fails the cases it had not reported. The case
function here touches no GPU, so these run in the CPU attention lane."""

from __future__ import annotations

import os

from ._paged_kv_tail import result, spawn_results


def report_process(case):
    """The case's process id, after its action: ``raise`` raises, ``exit`` ends the process."""
    if case["action"] == "raise":
        raise ValueError(f"case {case['id']} raised")
    if case["action"] == "exit":
        os._exit(3)
    return os.getpid()


def _outcomes(cases, process_of=None):
    jobs = {case["id"]: (report_process, case) for case in cases}
    outcomes = {}
    for futures in spawn_results(jobs, process_of):
        for key in jobs:
            try:
                outcomes[key] = ("ok", result(futures, key))
            except RuntimeError as error:
                outcomes[key] = ("error", str(error))
    return outcomes


def test_the_cases_of_one_process_run_there_and_fail_alone():
    cases = [
        {"id": "first", "action": "return", "process": "shared"},
        {"id": "raises", "action": "raise", "process": "shared"},
        {"id": "last", "action": "return", "process": "shared"},
        {"id": "apart", "action": "return", "process": "own"},
    ]
    outcomes = _outcomes(cases, process_of=lambda case: case["process"])
    assert outcomes["first"][0] == outcomes["last"][0] == outcomes["apart"][0] == "ok"
    assert outcomes["first"][1] == outcomes["last"][1] != outcomes["apart"][1]
    assert outcomes["raises"][0] == "error"
    assert "ValueError: case raises raised" in outcomes["raises"][1]


def test_a_process_that_dies_fails_the_cases_it_had_not_reported():
    cases = [
        {"id": "before", "action": "return"},
        {"id": "dies", "action": "exit"},
        {"id": "after", "action": "return"},
    ]
    outcomes = _outcomes(cases, process_of=lambda case: "one")
    assert outcomes["before"][0] == "ok"
    assert outcomes["dies"] == outcomes["after"] == ("error", "worker exited (3)")


def test_without_process_of_every_case_gets_its_own_process():
    cases = [{"id": str(index), "action": "return"} for index in range(2)]
    outcomes = _outcomes(cases)
    assert outcomes["0"][1] != outcomes["1"][1]
