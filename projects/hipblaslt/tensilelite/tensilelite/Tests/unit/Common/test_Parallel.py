# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import importlib
import multiprocessing

import pytest

from tensilelite.Common import GlobalParameters

# The package re-exports joblib's Parallel under the same name, so fetch the module explicitly.
parallel = importlib.import_module("tensilelite.Common.Parallel")

SENTINEL_KEY = "ParallelTestSentinel"
SENTINEL_VALUE = "propagated"


def read_sentinel():
    return GlobalParameters.globalParameters.get(SENTINEL_KEY)


@pytest.mark.parametrize("start_method", ["fork", "forkserver", "spawn"])
def test_processing_pool_propagates_global_parameters(monkeypatch, start_method):
    original_method = multiprocessing.get_start_method()
    monkeypatch.setattr(parallel, "CPUThreadCount", lambda enable=True: 2)
    monkeypatch.setitem(GlobalParameters.globalParameters, SENTINEL_KEY, SENTINEL_VALUE)
    multiprocessing.set_start_method(start_method, force=True)
    try:
        with parallel.ProcessingPool() as pool:
            assert pool.apply(read_sentinel) == SENTINEL_VALUE
    finally:
        multiprocessing.set_start_method(original_method, force=True)
