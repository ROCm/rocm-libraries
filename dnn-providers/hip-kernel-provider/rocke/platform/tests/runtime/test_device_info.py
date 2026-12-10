# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from unittest import mock

import pytest
from rocke import runtime
from rocke.runtime import device_info, hip_module


def _props(target_id: str | None) -> hip_module.HipDevicePropR0600:
    props = hip_module.HipDevicePropR0600()
    props.name = b"Marketing Name"
    if target_id is not None:
        props.gcnArchName = target_id.encode("ascii")
    return props


@pytest.mark.parametrize(
    ("target_id", "base_arch"),
    [
        ("gfx90a", "gfx90a"),
        ("gfx11-generic", "gfx11-generic"),
        ("gfx1101", "gfx1101"),
        ("gfx1101-strict:unknown+", "gfx1101"),
        ("gfx1250-strict", "gfx1250"),
        ("gfx942:sramecc+:xnack-", "gfx942"),
        ("gfx950:sramecc+:xnack-", "gfx950"),
        (None, None),
    ],
)
def test_device_target_id_and_base_arch_are_separate(
    target_id: str | None, base_arch: str | None
) -> None:
    with mock.patch.object(hip_module, "_device_props", return_value=_props(target_id)):
        assert hip_module.get_device_target_id(3) == target_id
        assert hip_module.get_device_arch(3) == base_arch


@pytest.mark.parametrize(
    ("target_id", "base_arch", "compiler_target", "revision"),
    [
        ("gfx1250-strict", "gfx1250", "gfx1250", 0),
        ("gfx942:sramecc+:xnack-", "gfx942", "gfx942:sramecc+:xnack-", 1),
        ("gfx950:sramecc+:xnack-", "gfx950", "gfx950:sramecc+:xnack-", 1),
        ("gfx1101", "gfx1101", "gfx1101", 0),
        ("gfx1101-strict:unknown+", "gfx1101", "gfx1101:unknown+", 0),
        (None, None, None, 0),
    ],
)
def test_get_device_info(
    target_id: str | None,
    base_arch: str | None,
    compiler_target: str | None,
    revision: int,
) -> None:
    props = _props(target_id)
    props.asicRevision = revision
    with mock.patch.object(device_info, "_device_props", return_value=props) as query:
        info = device_info.get_device_info(4)

    query.assert_called_once_with(4)
    assert info == device_info.DeviceInfo(props)
    assert info.target_id == target_id
    assert info.asic_revision == revision
    assert info.base_arch == base_arch
    assert info.compiler_target == compiler_target


def test_runtime_exports_device_info_api() -> None:
    assert runtime.DeviceInfo is device_info.DeviceInfo
    assert runtime.get_device_info is device_info.get_device_info
    assert "DeviceInfo" in runtime.__all__
    assert "get_device_info" in runtime.__all__


def test_device_properties_require_matching_function_version() -> None:
    unavailable = mock.Mock(side_effect=AttributeError("R0600 unavailable"))
    with mock.patch.object(hip_module, "_b", return_value=unavailable) as bind:
        assert hip_module._device_props(0) is None
    assert bind.call_count == 1
    assert bind.call_args.args[0] == "hipGetDevicePropertiesR0600"


def test_target_id_is_read_from_its_field() -> None:
    props = _props("gfx90a:sramecc+:xnack-")
    props.name = b"gfx942"
    with mock.patch.object(hip_module, "_device_props", return_value=props):
        assert hip_module.get_device_target_id() == "gfx90a:sramecc+:xnack-"


@pytest.mark.parametrize(
    "result",
    [1, AttributeError("R0600 unavailable"), hip_module.HipError("HIP unavailable")],
)
def test_device_info_queries_again_after_failure_or_success(
    result: int | Exception,
) -> None:
    unavailable = (
        mock.Mock(return_value=result)
        if isinstance(result, int)
        else mock.Mock(side_effect=result)
    )

    revisions = iter((0, 1))

    def fill_properties(out, device):
        assert device == 4
        out._obj.gcnArchName = b"gfx90a:sramecc+:xnack-"
        out._obj.asicRevision = next(revisions)
        return 0

    available = mock.Mock(side_effect=fill_properties)
    with (
        mock.patch.object(
            hip_module, "_b", side_effect=[unavailable, available, available]
        ),
        mock.patch.object(
            hip_module,
            "_hipDeviceGetAttribute",
            side_effect=AssertionError("DeviceInfo must use only the properties query"),
        ),
    ):
        assert device_info.get_device_info(4) == device_info.DeviceInfo(None)
        expected = device_info.DeviceInfo(_props("gfx90a:sramecc+:xnack-"))
        first = device_info.get_device_info(4)
        second = device_info.get_device_info(4)
        assert first == expected
        assert second.target_id == first.target_id
        assert second.asic_revision == 1
        assert first.asic_revision == 0
    unavailable.assert_called_once()
    assert available.call_count == 2


def test_device_info_owns_snapshot_with_read_only_properties() -> None:
    props = _props("gfx90a:sramecc+:xnack-")
    props.asicRevision = 1
    info = device_info.DeviceInfo(props)
    props.gcnArchName = b"gfx942"
    props.asicRevision = 0
    assert info.target_id == "gfx90a:sramecc+:xnack-"
    assert info.asic_revision == 1
    for name in ("target_id", "asic_revision", "base_arch", "compiler_target"):
        with pytest.raises(AttributeError):
            setattr(info, name, None)


@pytest.mark.gpu
def test_gpu_total_memory_is_fixed_while_an_allocation_is_held() -> None:
    """hipMemGetInfo's total bytes stay the same while a 256 MiB buffer is held."""
    from rocke.runtime.launcher import DeviceMem
    from rocke.tests.gpu import current_device_arch

    current_device_arch()
    before = hip_module.get_device_total_memory()
    assert before is not None and before > 0
    held = DeviceMem(256 << 20)
    during = hip_module.get_device_total_memory()
    del held
    assert during == before


def _fake_occupancy(blocks: int, status: int = 0):
    calls = []

    def query(out, function, block_size, dynamic_smem_bytes):
        calls.append((function, block_size, dynamic_smem_bytes))
        out._obj.value = blocks
        return status

    return query, calls


def test_module_occupancy_passes_the_query_through() -> None:
    query, calls = _fake_occupancy(3)
    fn = object()
    with mock.patch.object(
        hip_module, "_hipModuleOccupancyMaxActiveBlocksPerMultiprocessor", query
    ):
        assert hip_module.module_occupancy_max_active_blocks(fn, 256, 1024) == 3
    assert calls == [(fn, 256, 1024)]


def test_module_occupancy_raises_when_the_runtime_refuses() -> None:
    query, _calls = _fake_occupancy(0, status=98)
    with (
        mock.patch.object(
            hip_module, "_hipModuleOccupancyMaxActiveBlocksPerMultiprocessor", query
        ),
        mock.patch.object(hip_module, "_hipGetErrorString", return_value=b"invalid"),
        pytest.raises(hip_module.HipError, match="hipModuleOccupancy"),
    ):
        hip_module.module_occupancy_max_active_blocks(object(), 256)


def test_launcher_occupancy_queries_its_live_kernel() -> None:
    from rocke.runtime.launcher import KernelLauncher

    launcher = KernelLauncher.__new__(KernelLauncher)
    fn = object()
    with (
        mock.patch.object(KernelLauncher, "_live_fn", return_value=fn),
        mock.patch.object(
            hip_module, "module_occupancy_max_active_blocks", return_value=2
        ) as query,
    ):
        assert launcher.max_active_blocks_per_cu(512, 64) == 2
    query.assert_called_once_with(fn, 512, 64)
