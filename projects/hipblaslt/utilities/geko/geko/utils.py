# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from __future__ import annotations

import hashlib
import logging
import os
import shutil
import subprocess
import sys

from datetime import date
from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path
from typing import List

logger = logging.getLogger("GEKO")


def get_utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def compute_file_sha256(path: str | Path) -> str:
    """Return the SHA256 hex digest of a file (streamed; handles large files)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rocm_subprocess_env() -> dict[str, str]:
    """Return env with ROCm tools on PATH for invoke and TensileLite."""
    env = os.environ.copy()
    rocm = env.get("ROCM_PATH", "/opt/rocm")
    env["ROCM_PATH"] = rocm
    rocm_bins = [str(Path(rocm) / subdir) for subdir in ("bin", "hip/bin", "llvm/bin")]
    path = env.get("PATH", "").split(os.pathsep)
    env["PATH"] = os.pathsep.join([*rocm_bins, *(entry for entry in path if entry not in rocm_bins)])
    return env


def run_silent_command(
    cmd: List[str], cwd: str | Path = None, env: dict[str, str] | None = None
) -> None:
    """Execute a shell command with silent stdout and error handling.

    Args:
        cmd (List[str]): Shell command to execute as a list of strings.
        cwd (str | Path, optional): Current working directory override.

    Raises:
        ValueError: If command returns non-zero exit code, with stderr as message.
    """
    logger.debug(f"Running silent command: cmd={cmd} cwd={cwd}")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        cwd=cwd,
        text=True,
        env=env if env is not None else _rocm_subprocess_env(),
    )
    _, err = proc.communicate()
    logger.debug(f"Silent command completed: returncode={proc.returncode}")
    if proc.returncode != 0:
        if err:
            logger.debug(f"Silent command stderr (truncated): {err[:500]}")
        raise ValueError(err)


def build_tensilelite_client(
    hipblaslt_path: str | Path,
    build_dir: str | Path | None = None,
    gpu_targets: str | None = None,
) -> Path:
    """Install TensileLite, then build or reuse and bind its native client.

    Args:
        hipblaslt_path (str | Path): Path to hipBLASLt installation directory.
        build_dir (str | Path, optional): Target tensilelite client build directory name.
            Defaults to None.
        gpu_targets: Explicit compiler targets; otherwise invoke detects the GPU.

    Returns:
        Path: The bound client, including for the default build directory.

    Raises:
        FileNotFoundError: If hipblaslt_path does not exist.
    """

    def get_git_revision_hash(path: str | Path) -> str:
        try:
            git_dir = Path(path).resolve() / ".git"

            with (git_dir / "HEAD").open("r") as head:
                line = head.readline().strip()

            # Detached HEAD: the file holds the hash itself, not a ref.
            if not line.startswith("ref:"):
                return line

            ref = line.split(" ")[-1].strip()

            loose = git_dir / ref
            if loose.is_file():
                with loose.open("r") as git_hash:
                    return git_hash.readline().strip()

            # Packed refs: `git gc`/`git clone` moves refs out of .git/refs into
            # .git/packed-refs, where the loose file no longer exists. Reading
            # only loose refs made this fall back to today's date, which is then
            # used as the tensilelite client cache key -- so a same-day hipBLASLt
            # rebuild silently reused a stale client.
            packed = git_dir / "packed-refs"
            if packed.is_file():
                with packed.open("r") as f:
                    for entry in f:
                        entry = entry.strip()
                        if not entry or entry.startswith(("#", "^")):
                            continue
                        sha, _, name = entry.partition(" ")
                        if name.strip() == ref:
                            return sha

            raise FileNotFoundError(f"no loose or packed ref for '{ref}'")

        except OSError:
            logger.warning("Error while retrieving repository information, using current date instead of commit hash")

        return str(date.today())

    hipblaslt_path = Path(hipblaslt_path).resolve()

    if not hipblaslt_path.is_dir():
        raise FileNotFoundError(f"hipBLASLt path not found: '{hipblaslt_path}'")

    tensilelite_path = hipblaslt_path / "tensilelite"
    default_build_dir = tensilelite_path / "build_tmp"

    current_hash = get_git_revision_hash(hipblaslt_path.parent.parent)
    logger.debug(
        f"Client build context: hipblaslt_path={hipblaslt_path} tensilelite_path={tensilelite_path} "
        f"default_build_dir={default_build_dir}"
    )

    if build_dir is None:
        build_dir = default_build_dir

    build_dir = Path(build_dir).resolve()
    if not find_spec("invoke"):
        raise RuntimeError(
            "'invoke' package not found. It is required by tensilelite's "
            "build system. Install it via the tensilelite setup "
            "(hipBLASLt/tensilelite/requirements.txt) or: pip install invoke"
        )

    # build-client imports tensilelite.GpuArch, which needs installed metadata.
    # The editable install has no ROCm identity and uses the caller's environment.
    run_silent_command(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-build-isolation",
            "--no-deps",
            "--editable",
            str(tensilelite_path),
        ],
        env=os.environ.copy(),
    )
    invoke_command = [sys.executable, "-m", "invoke"]
    rocm_env = _rocm_subprocess_env()
    client_path = Path(
        subprocess.check_output(
            [*invoke_command, "client-path", "--build-dir", str(build_dir)],
            cwd=tensilelite_path,
            env=rocm_env,
            text=True,
        ).strip()
    )
    hash_file_path = build_dir / "hash.txt"

    build = True
    client_exists = client_path.is_file()
    hash_exists = hash_file_path.is_file()
    hash_matches = hash_exists and open(hash_file_path).read().strip() == current_hash
    logger.debug(
        f"Client cache state: build_dir={build_dir} client_exists={client_exists} "
        f"hash_exists={hash_exists} hash_matches={hash_matches}"
    )
    if client_exists and hash_exists and hash_matches:
        build = False

    if build:
        shutil.rmtree(build_dir, ignore_errors=True)

        logger.info(f"Building tensilelite client in '{build_dir}'")
        cmd = [*invoke_command, "build-client", "--build-dir", str(build_dir)]
        if gpu_targets:
            cmd.extend(["--gpu-targets", gpu_targets])
        run_silent_command(cmd, cwd=tensilelite_path, env=rocm_env)

        Path(hash_file_path).parent.mkdir(parents=True, exist_ok=True)
        with open(hash_file_path, "w") as f:
            f.write(current_hash)
    else:
        logger.debug(f"Skipping TensileLite client build, using cached binary at '{client_path}'")

    run_silent_command(
        [
            sys.executable,
            "-m",
            "tensilelite_configure_client",
            "--ensure-client",
            str(client_path),
        ],
        env=rocm_env,
    )
    return client_path


def parse_devices(devices: str | list[int]) -> List[int]:
    """Parse device specification into a list of device IDs.

    Args:
        devices (str | list[int]): Either a comma-separated string
            (e.g., "0,1,2,3") or list of device IDs.

    Returns:
        List[int]: List of unique device IDs as integers.

    Raises:
        ValueError: If devices string cannot be parsed, wrong type provided,
            or no devices specified.
    """
    if isinstance(devices, str):
        try:
            devices = list(set([int(d) for d in devices.split(",")]))
        except ValueError:
            raise ValueError(f"Error parsing devices {devices}")
    elif not isinstance(devices, (list, tuple)):
        raise ValueError(f"Type {type(devices)} not supported")

    if len(devices) == 0:
        raise ValueError(f"Need at least 1 device to run the optimization")

    return devices
