# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import json
import os
import subprocess
from threading import Event

import pytest

from .. import scheduler
from ..scheduler import Device, detect_devices, run_tasks


@pytest.fixture(autouse=True)
def isolated_devices(monkeypatch, tmp_path):
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(scheduler, "_KFD", tmp_path)
    monkeypatch.setattr(scheduler, "_LOCK_ROOT", tmp_path)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))


@pytest.fixture
def smi(monkeypatch):
    responses = {}

    def probe(command, **kwargs):
        key = tuple(command)
        if key not in responses:
            raise FileNotFoundError(command[0])
        data = responses[key]
        if isinstance(data, Exception):
            raise data
        raw = data if isinstance(data, bytes) else json.dumps(data).encode()
        return subprocess.CompletedProcess(command, 0, stdout=raw)

    monkeypatch.setattr(subprocess, "run", probe)
    return responses


def test_explicit_selection_can_include_busy_devices(smi, capsys):
    foreign = os.getpid() + 1
    smi["amd-smi", "static", "--asic", "--json"] = {
        "gpu_data": [{"gpu": index, "asic": {"market_name": "GPU"}} for index in range(3)]
    }
    smi["amd-smi", "metric", "--usage", "--json"] = {
        "gpu_data": [
            {"gpu": 2, "usage": {"gfx_activity": "N/A"}},
            {"gpu": 1, "usage": {"gfx_activity": {"value": 7, "unit": "%"}}},
            {"gpu": 0, "usage": {"gfx_activity": 0}},
        ]
    }
    # What amd-smi prints for no process is not a user of a GPU; the process after it still is.
    # A row that names no GPU is not a device.
    nobody = {"process_info": "No running processes detected"}
    smi["amd-smi", "process", "--json"] = [
        {"gpu": 0, "process_list": [{"process_info": {"pid": os.getpid()}}]},
        {"gpu": 1, "process_list": [nobody]},
        {"gpu": 2, "process_list": [nobody, {"process_info": {"pid": foreign}}]},
        {"gpu": "N/A", "process_list": [{"process_info": {"pid": foreign}}]},
    ]
    assert detect_devices() == [Device("0", "GPU")]
    messages = capsys.readouterr().err
    assert "GPU 1: 7%" in messages
    assert f"GPU 2: in use by process {foreign}" in messages
    assert detect_devices("2,1") == [Device("2", "GPU"), Device("1", "GPU")]
    assert [device.id for device in detect_devices("all")] == ["0", "1", "2"]
    assert not capsys.readouterr().err


def test_rocm_smi_fallback_and_visible_ids(smi, monkeypatch, capsys):
    smi["amd-smi", "static", "--asic", "--json"] = b"not JSON"
    smi["amd-smi", "metric", "--usage", "--json"] = subprocess.TimeoutExpired("amd-smi", 5)
    smi["rocm-smi", "--showuse", "--showproductname", "--json"] = {
        "card0": {"Card Series": "First", "GPU use (%)": "0"},
        "card2": {"Card Series": "Second", "GPU use (%)": "25%"},
        "card5": {"Card Series": "Third", "GPU use (%)": "0"},
        "system": {},
    }
    assert detect_devices() == [Device("0", "First"), Device("5", "Third")]
    assert "GPU 2: 25%" in capsys.readouterr().err
    assert [device.id for device in detect_devices("0,2,5")] == ["0", "2", "5"]
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "5,0")
    assert detect_devices("all") == [Device("5", "Third"), Device("0", "First")]
    with pytest.raises(ValueError, match="unknown GPU ID '2'.*5, 0"):
        detect_devices("0,2")
    with pytest.raises(ValueError, match="duplicate"):
        detect_devices("0,0")


def test_hip_selects_from_rocr_order(smi, monkeypatch):
    smi["amd-smi", "static", "--asic", "--json"] = [
        {"gpu": index, "asic": {"market_name": f"Physical {index}"}} for index in range(4)
    ]
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "3,1")
    assert detect_devices() == [Device("0", "Physical 3"), Device("1", "Physical 1")]
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    assert detect_devices("all") == [Device("0", "Physical 3")]
    with pytest.raises(ValueError, match="valid IDs: 0"):
        detect_devices("3")
    # An entry ROCr cannot use ends its list, here a missing device and a bad octal number.
    monkeypatch.delenv("HIP_VISIBLE_DEVICES")
    for mask in ("2,7,1", "2,08,1"):
        monkeypatch.setenv("ROCR_VISIBLE_DEVICES", mask)
        assert detect_devices() == [Device("0", "Physical 2")]


def test_cuda_mask_applies_after_rocr_only_when_hip_is_unset(smi, monkeypatch):
    smi["amd-smi", "static", "--asic", "--json"] = [
        {"gpu": index, "asic": {"market_name": f"Physical {index}"}} for index in range(3)
    ]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    assert detect_devices() == [Device("2", "Physical 2")]
    with pytest.raises(ValueError, match="valid IDs: 2"):
        detect_devices("0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert not detect_devices("all")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "2,0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert detect_devices("all") == [Device("1", "Physical 0")]
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    assert detect_devices() == [Device("0", "Physical 2")]


@pytest.mark.parametrize("variable", ["ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"])
def test_numeric_aliases_never_duplicate_devices(smi, monkeypatch, variable):
    monkeypatch.setenv(variable, "00,0")
    assert detect_devices("all") == [Device("0")]


def test_sysfs_skips_cpu_nodes_and_resolves_rocr_uuid(smi, monkeypatch, tmp_path):
    # Node 11 has no readable GPU ID, so it is not a device.
    for node, gpu_id, unique_id in [(0, 0, 0), (2, 42, 10), (10, 13, 11), (11, "unreadable", 12)]:
        path = tmp_path / "topology/nodes" / str(node)
        path.mkdir(parents=True)
        (path / "gpu_id").write_text(f"{gpu_id}\n")
        (path / "properties").write_text(f"cpu_cores_count 0\nunique_id {unique_id}\n")
    assert detect_devices() == [Device("0"), Device("1")]
    # Another process holds GPU 42. A queue of this process, or one that names no GPU, holds none.
    other = os.getpid() + 1
    for pid, queue, gpu_id in [(other, 0, "42"), (other, 1, "unreadable"), (os.getpid(), 0, "13")]:
        path = tmp_path / "proc" / str(pid) / "queues" / str(queue)
        path.mkdir(parents=True)
        (path / "gpuid").write_text(gpu_id)
    assert detect_devices() == [Device("1")]
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "GPU-000000000000000b")
    assert detect_devices() == [Device("0")]
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "GPU-0000")
    assert not detect_devices("all")
    # A node whose properties cannot be read has no UUID to be selected by.
    (tmp_path / "topology/nodes/10/properties").unlink()
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "GPU-000000000000000b")
    assert not detect_devices("all")


def test_no_inventory_does_not_override_an_empty_mask(smi, monkeypatch):
    assert detect_devices() == [Device("0")]
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "2")
    assert detect_devices() == [Device("2")]
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "-1")
    assert not detect_devices("all")
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    assert not detect_devices()


def test_fast_worker_drains_queue_while_first_task_is_running():
    last_started = Event()

    def run(task, device):
        if task == 0:
            assert last_started.wait(timeout=5)
        if task == 4:
            last_started.set()
        return task, device.id

    devices = [Device(str(index)) for index in range(3)]
    results = run_tasks(range(5), run, devices, max_workers=2)
    slow, fast = results[0][1], results[1][1]
    assert {slow, fast} == {"0", "1"}
    assert results == [(0, slow), (1, fast), (2, fast), (3, fast), (4, fast)]


def test_locked_device_does_not_count_towards_limit(tmp_path, capsys):
    devices = [Device("0"), Device("1")]

    def other_run(task, device):
        with pytest.raises(ValueError, match="no available GPUs"):
            run_tasks([task], other_run, [device], lock_dir=tmp_path)
        return run_tasks([task], lambda _, gpu: gpu.id, devices, max_workers=1, lock_dir=tmp_path)

    assert run_tasks([0], other_run, devices, lock_dir=tmp_path) == [["1"]]
    assert "GPU 0: locked" in capsys.readouterr().err
    assert run_tasks([0], lambda _, gpu: gpu.id, devices, lock_dir=tmp_path) == ["0"]


def test_same_physical_device_cannot_be_locked_through_a_different_mask(monkeypatch):
    def other_run(task, device):
        monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "2,1")
        with pytest.raises(ValueError, match="no available GPUs"):
            run_tasks([task], lambda *_: None, [Device("0")])
        return device.id

    assert run_tasks([1], other_run, [Device("2")]) == ["2"]


def test_default_lock_survives_changes_to_job_environment(monkeypatch, tmp_path):
    def other_run(task, device):
        monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "job"))
        monkeypatch.setenv("TMPDIR", str(tmp_path / "scratch"))
        monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "01")
        with pytest.raises(ValueError, match="no available GPUs"):
            run_tasks([task], lambda *_: None, [Device("0")])
        return device.id

    assert run_tasks([1], other_run, [Device("1")]) == ["1"]


def test_default_lock_directory_must_be_private(tmp_path):
    directory = tmp_path / f"hipblaslt-kintsugi-{os.getuid()}"
    directory.mkdir()
    directory.chmod(0o777)
    with pytest.raises(PermissionError, match="private GPU lock directory"):
        run_tasks([1], lambda *_: None, [Device("0")])


def test_interruption_before_pool_startup_does_not_launch_tasks(monkeypatch):
    submitted = Event()
    calls = []
    submit = scheduler.ThreadPoolExecutor.submit

    def interrupt(pool, worker, device):
        def first_worker():
            submitted.set()
            return worker(device)

        submit(pool, first_worker)
        assert submitted.wait(timeout=5)
        raise KeyboardInterrupt

    monkeypatch.setattr(scheduler.ThreadPoolExecutor, "submit", interrupt)
    with pytest.raises(KeyboardInterrupt):
        run_tasks(range(3), lambda task, _: calls.append(task), [Device("0"), Device("1")])
    assert not calls


def test_ctrl_c_stops_dispatch_before_draining_running_calls(monkeypatch):
    started, draining, finished = Event(), Event(), Event()
    calls = []

    def run(task, device):
        calls.append(task)
        started.set()
        if draining.wait(timeout=5):
            finished.set()

    def interrupt(futures):
        assert started.wait(timeout=5)
        raise KeyboardInterrupt

    shutdown = scheduler.ThreadPoolExecutor.shutdown

    def drain(pool, *args, **kwargs):
        draining.set()
        shutdown(pool, *args, **kwargs)

    monkeypatch.setattr(scheduler, "as_completed", interrupt)
    monkeypatch.setattr(scheduler.ThreadPoolExecutor, "shutdown", drain)
    with pytest.raises(KeyboardInterrupt):
        run_tasks([0, 1, 2], run, [Device("0")])
    assert calls == [0] and finished.is_set()


@pytest.mark.parametrize("failure", [KeyboardInterrupt(), LookupError("missing result")])
def test_worker_failure_stops_dispatch_and_releases_lock(failure):
    calls = []

    def run(task, device):
        calls.append(task)
        raise failure

    devices = [Device("0")]
    if isinstance(failure, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            run_tasks(["first", "second"], run, devices)
    else:
        with pytest.raises((LookupError, RuntimeError), match="task 0 .*first.*GPU 0") as caught:
            run_tasks(["first", "second"], run, devices)
        assert caught.value is failure or caught.value.__cause__ is failure
    assert calls == ["first"]
    assert run_tasks([2], lambda task, _: task, devices) == [2]


def test_invalid_worker_limit_and_empty_inputs():
    def unexpected(*args):
        pytest.fail("no task should start")

    with pytest.raises(ValueError, match="max-workers"):
        run_tasks([1], unexpected, [Device("0")], max_workers=0)
    with pytest.raises(ValueError, match="no available GPUs"):
        run_tasks([1], unexpected, [])
    with pytest.raises(ValueError, match="invalid GPU ID 'gpu0'"):
        run_tasks([1], unexpected, [Device("gpu0")])
    assert run_tasks([], unexpected, [Device("0")]) == []
