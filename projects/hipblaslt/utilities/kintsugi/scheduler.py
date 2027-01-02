# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Discover GPUs without loading HIP and share a measurement queue across them.

Each worker owns one GPU. The caller passes its Device.id to HIP_VISIBLE_DEVICES
in the benchmark subprocess, leaving ROCR_VISIBLE_DEVICES unchanged.
"""

import json
import os
import stat
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock

_KFD = Path("/sys/class/kfd/kfd")
_LOCK_ROOT = Path("/tmp")


@dataclass(frozen=True)
class Device:
    """HIP device ordinal and, when known, the GPU's marketing name."""

    id: str
    name: str | None = None


@dataclass(frozen=True)
class _GPU:
    name: str | None = None
    busy: str | None = None


def _probe(*command):
    try:
        output = subprocess.run([*command, "--json"], capture_output=True, check=True, timeout=5)
        return json.loads(output.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _busy_reason(activity, processes=()):
    if isinstance(activity, dict):
        activity = activity.get("value")
    try:
        usage = float(str(activity).rstrip(" %"))
    except ValueError:
        usage = 0
    if usage > 0:
        return f"{usage:g}% GPU utilization"
    if not isinstance(processes, list):
        return None
    for entry in processes:
        info = entry.get("process_info", entry) if isinstance(entry, dict) else None
        if isinstance(info, dict):
            pid = str(info.get("pid"))
            if pid.isdecimal() and pid != str(os.getpid()):
                return f"in use by process {pid}"
    return None


def _amd_smi():
    """Join static information, activity and process lists by GPU, not row order."""
    rows: dict[str, dict] = {}
    for args in (("static", "--asic"), ("metric", "--usage"), ("process",)):
        data = _probe("amd-smi", *args)
        if isinstance(data, dict):
            data = data.get("gpu_data", [data])
        if not isinstance(data, list):
            continue
        for row in data:
            if isinstance(row, dict) and str(row.get("gpu")).isdecimal():
                rows.setdefault(str(row["gpu"]), {}).update(row)

    devices = {}
    for index, row in rows.items():
        asic, usage = row.get("asic"), row.get("usage")
        name = asic.get("market_name") if isinstance(asic, dict) else None
        activity = usage.get("gfx_activity") if isinstance(usage, dict) else None
        busy = _busy_reason(activity, row.get("process_list"))
        devices[index] = _GPU(name if name != "N/A" else None, busy)
    return devices


def _rocm_smi():
    data = _probe("rocm-smi", "--showuse", "--showproductname")
    devices = {}
    if isinstance(data, dict):
        for key, row in data.items():
            index = key.removeprefix("card")
            if index.isdecimal() and isinstance(row, dict):
                name = row.get("Card Series") or row.get("Card Model")
                devices[index] = _GPU(name, _busy_reason(row.get("GPU use (%)")))
    return devices


def _kfd_nodes():
    """Return KFD GPU IDs and nodes in ROCr order, omitting CPU nodes."""
    devices = {}
    nodes = (node for node in (_KFD / "topology/nodes").glob("*") if node.name.isdecimal())
    for node in sorted(nodes, key=lambda path: int(path.name)):
        try:
            gpu_id = int((node / "gpu_id").read_text())
        except (OSError, ValueError):
            continue
        if gpu_id:
            devices[gpu_id] = node
    return devices


def _kfd_processes():
    """A compute queue can be idle at the instant the utilization probe runs."""
    busy = {}
    for path in (_KFD / "proc").glob("*/queues/*/gpuid"):
        pid = path.parents[2].name
        if pid != str(os.getpid()):
            try:
                busy[int(path.read_text())] = f"in use by process {pid}"
            except (OSError, ValueError):
                continue
    return busy


def _kfd_uuids():
    uuids = {}
    for index, node in enumerate(_kfd_nodes().values()):
        try:
            properties = (node / "properties").read_text().splitlines()
            for line in properties:
                if line.startswith("unique_id ") and (unique_id := int(line.split()[1])):
                    uuids[str(index)] = f"GPU-{unique_id:016X}"
        except (OSError, ValueError, IndexError):
            continue
    return uuids


def _mask(variable):
    """Invalid or duplicate entries terminate a visibility list, never widen it."""
    value = os.environ.get(variable)
    if value is None:
        return None
    value = value.upper()
    uuids = _kfd_uuids() if variable == "ROCR_VISIBLE_DEVICES" and "GPU-" in value else {}
    indices = []
    for token in value.split(","):
        token = token.strip()
        if token.startswith("GPU-") and len(token) > 4:
            matches = [key for key, uuid in uuids.items() if uuid.startswith(token)]
            if len(matches) != 1:
                break
            token = matches[0]
        if not token.isascii() or not token.isdecimal():
            break
        base = 8 if variable == "ROCR_VISIBLE_DEVICES" and token.startswith("0") else 10
        try:
            token = str(int(token, base))
        except ValueError:
            break
        if token in indices:
            break
        indices.append(token)
    return indices


def _visible_gpus():
    """ROCr renumbers the physical devices before HIP applies its own mask."""
    physical = _amd_smi() or _rocm_smi()
    nodes = _kfd_nodes()
    if not physical:
        physical = {str(index): _GPU() for index in range(len(nodes))}
    processes = _kfd_processes()
    for index, gpu_id in enumerate(nodes):
        gpu = physical.get(str(index))
        if gpu and not gpu.busy and gpu_id in processes:
            physical[str(index)] = _GPU(gpu.name, processes[gpu_id])
    rocr, hip = _mask("ROCR_VISIBLE_DEVICES"), _mask("HIP_VISIBLE_DEVICES")
    if hip is None:
        hip = _mask("CUDA_VISIBLE_DEVICES")
    if not physical:
        known = rocr if rocr is not None else hip
        physical = dict.fromkeys(known if known is not None else ["0"], _GPU())
    visible = {}
    for ordinal, index in enumerate(rocr if rocr is not None else sorted(physical, key=int)):
        if index not in physical:
            break
        visible[str(ordinal) if rocr is not None else index] = physical[index]
    if hip is None:
        return visible
    masked = {}
    for index in hip:
        if index not in visible:
            break
        masked[index] = visible[index]
    return masked


def detect_devices(requested: str | None = None) -> list[Device]:
    """Use idle visible GPUs by default. An explicit list or 'all' also permits busy GPUs."""
    visible = _visible_gpus()
    indices = list(visible)
    if requested is not None and requested != "all":
        indices = [token.strip() for token in requested.split(",")]
        for index in indices:
            if index not in visible:
                valid = ", ".join(visible) or "none"
                raise ValueError(f"unknown GPU ID {index!r}; valid IDs: {valid}")
        if len(set(indices)) != len(indices):
            raise ValueError("--devices contains duplicate GPU IDs")

    selected = []
    for index in indices:
        gpu = visible[index]
        if gpu.busy and requested is None:
            print(f"Skipping GPU {index}: {gpu.busy}", file=sys.stderr)
        else:
            selected.append(Device(index, gpu.name))
    return selected


def _default_lock_dir():
    """Use the same private directory across jobs with different runtime and temp paths."""
    directory = _LOCK_ROOT / f"hipblaslt-kintsugi-{os.getuid()}"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError(f"expected a private GPU lock directory: {directory}")
    return directory


@contextmanager
def reserve_devices(devices, limit, lock_dir):
    """Lock physical ordinals so distinct ROCr masks cannot reserve the same GPU."""
    import fcntl

    if lock_dir is None:
        directory = _default_lock_dir()
    else:
        directory = Path(lock_dir)
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    rocr = _mask("ROCR_VISIBLE_DEVICES")
    reserved = []
    with ExitStack() as locks:
        for device in devices:
            if not device.id.isdecimal():
                raise ValueError(f"invalid GPU ID {device.id!r}")
            index = int(device.id)
            physical = rocr[index] if rocr and index < len(rocr) else str(index)
            lock = locks.enter_context((directory / f"gpu-{physical}.lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f"Skipping GPU {device.id}: locked by another run", file=sys.stderr)
                continue
            reserved.append(device)
            if len(reserved) == limit:
                break
        if not reserved:
            raise ValueError("no available GPUs for measurement")
        yield reserved


_reserve_devices = reserve_devices  # deprecated alias


def run_tasks(tasks, run, devices, *, max_workers=None, lock_dir=None) -> list:
    """Run tasks in queue order on the next free GPU and return results in input order.

    On failure or Ctrl-C, stop dispatching before joining the other workers.
    Keep every reservation until all in-flight calls have returned.
    """
    if max_workers is not None and (
        not isinstance(max_workers, int) or isinstance(max_workers, bool) or max_workers < 1
    ):
        raise ValueError("--max-workers must be a positive integer")
    pending = deque(enumerate(tasks))
    if not pending:
        return []
    results = [None] * len(pending)
    dispatch = Lock()
    ready = Event()

    def stop():
        with dispatch:
            pending.clear()

    def worker(device):
        """Wait until the pool owns every thread, including during startup interruption."""
        ready.wait()
        while True:
            with dispatch:
                if not pending:
                    return
                index, task = pending.popleft()
            try:
                results[index] = run(task, device)
            except BaseException as error:
                stop()
                if isinstance(error, Exception):
                    identifier = task.get("id", index) if isinstance(task, dict) else task
                    context = f"task {index} ({identifier!r}) on GPU {device.id}"
                    if not hasattr(error, "add_note"):
                        raise RuntimeError(f"{context}: {error}") from error
                    error.add_note(context)
                raise

    limit = min(max_workers or len(pending), len(pending))
    with reserve_devices(devices, limit, lock_dir) as reserved:
        with ThreadPoolExecutor(max_workers=len(reserved)) as pool:
            try:
                futures = [pool.submit(worker, device) for device in reserved]
                ready.set()
                for future in as_completed(futures):
                    future.result()
            finally:
                stop()
                ready.set()
    return results
