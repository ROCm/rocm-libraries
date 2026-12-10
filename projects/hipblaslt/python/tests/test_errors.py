# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Every hipblasStatus_t value becomes a HipblasLtError that names it.

The statuses are Python's Status, which is bound from the same table that names them in errors.
tests/test_enums.py checks that table against the header.
"""

import pytest

import hipblaslt

_ERRORS = [s for s in hipblaslt._core.Status if s != hipblaslt._core.Status.SUCCESS]


@pytest.mark.parametrize("status", _ERRORS, ids=lambda s: s.name)
def test_status_raises_with_its_name(status):
    with pytest.raises(hipblaslt.HipblasLtError) as excinfo:
        hipblaslt._core._raise_test_status(int(status))
    message = str(excinfo.value)
    assert f"HIPBLAS_STATUS_{status.name}" in message
    assert f"({int(status)})" in message
    assert "_raise_test_status" in message


def test_success_does_not_raise():
    hipblaslt._core._raise_test_status(0)


def test_unknown_status_still_raises():
    with pytest.raises(hipblaslt.HipblasLtError, match="unmapped"):
        hipblaslt._core._raise_test_status(9999)


def test_error_is_an_exception():
    assert issubclass(hipblaslt.HipblasLtError, Exception)
