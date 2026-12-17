# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys

from datetime import datetime, timezone
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, List
from urllib.parse import urlparse
from urllib.request import url2pathname

if TYPE_CHECKING:
    from _tensilelite_client_binding import Installation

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
    if "ROCM_PATH" in env and rocm.strip():
        # Invoke runs from the TensileLite source directory, not the caller's cwd.
        rocm = str(Path(rocm).expanduser().absolute())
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


def require_tensilelite_checkout(hipblaslt_path: str | Path) -> Installation:
    """Verify that this interpreter uses TensileLite from the selected checkout."""
    root = Path(hipblaslt_path).resolve() / "tensilelite"
    hint = f"Install it before starting GEKO: {sys.executable} -m pip install -e \"{root}\""
    try:
        from _tensilelite_client_binding import ClientBindingError, current_installation
    except ImportError as exc:
        raise ImportError(f"TensileLite must be installed. {hint}") from exc

    try:
        installation = current_installation()
        if not installation.editable or installation.source_root != root:
            raise ImportError(
                f"GEKO is using TensileLite at {installation.package_dir}, "
                f"but the selected hipBLASLt checkout is {root.parent}. {hint}"
            )
        return installation
    except ClientBindingError as exc:
        raise ImportError(f"Cannot identify the active TensileLite installation. {exc} {hint}") from exc


def require_tuning_checkout(hipblaslt_path: str | Path) -> None:
    """Reject locally installed rocisa from another checkout before tuning."""
    require_tensilelite_checkout(hipblaslt_path)
    try:
        direct_url = metadata.distribution("rocisa").read_text("direct_url.json")
        origin = json.loads(direct_url) if direct_url is not None else {}
        url = urlparse(origin["url"]) if "dir_info" in origin else None
    except (metadata.PackageNotFoundError, OSError, UnicodeError, KeyError, TypeError, ValueError):
        # Older and published wheels may not identify a source directory.
        return
    if url is not None and url.scheme == "file":
        path = (f"//{url.netloc}" if url.netloc not in ("", "localhost") else "") + url.path
        actual = Path(url2pathname(path)).resolve()
        expected = (Path(hipblaslt_path) / "tensilelite" / "rocisa").resolve()
        if actual != expected:
            raise ImportError(
                f"GEKO is using rocisa installed from {actual}, not {expected}. "
                f'Reinstall it before starting GEKO: {sys.executable} -m pip install "{expected}"'
            )


def _client_build_key(
    tensilelite_path: Path, source_revision: str | None, gpu_targets: str | None, rocm_env: dict[str, str]
) -> str | None:
    if source_revision is None or not gpu_targets or not rocm_env["ROCM_PATH"].strip():
        # An unknown source or auto-detected GPU may change on the next run.
        return None
    root = Path(rocm_env["ROCM_PATH"]).resolve()
    result = subprocess.run(
        [sys.executable, str(tensilelite_path / "tensilelite" / "_build_rocm.py"), str(root)],
        capture_output=True,
        text=True,
        env=rocm_env,
    )
    identity = result.stdout.strip()
    if result.returncode or not identity.endswith((" full", " base")):
        return None
    return json.dumps([source_revision, str(root), identity, gpu_targets])


def build_tensilelite_client(
    hipblaslt_path: str | Path,
    build_dir: str | Path | None = None,
    gpu_targets: str | None = None,
) -> Path:
    """Build or reuse and validate the native client for the installed checkout.

    Args:
        hipblaslt_path (str | Path): Path to hipBLASLt installation directory.
        build_dir (str | Path, optional): Target tensilelite client build directory name.
            Defaults to None.
        gpu_targets: Explicit compiler targets; otherwise invoke detects the GPU.

    Returns:
        Path: The bound client, including for the default build directory.

    Raises:
        FileNotFoundError: If hipblaslt_path does not exist.
        ImportError: If the selected checkout is not installed in this interpreter.
    """
    hipblaslt_path = Path(hipblaslt_path).resolve()

    if not hipblaslt_path.is_dir():
        raise FileNotFoundError(f"hipBLASLt path not found: '{hipblaslt_path}'")

    tensilelite_path = hipblaslt_path / "tensilelite"
    default_build_dir = tensilelite_path / "build_tmp"

    if build_dir is None:
        build_dir = default_build_dir

    build_dir = Path(build_dir).resolve()
    if not find_spec("invoke"):
        raise RuntimeError(
            "'invoke' package not found. It is required by tensilelite's "
            "build system. Install it via the tensilelite setup "
            "(hipBLASLt/tensilelite/requirements.txt) or: pip install invoke"
        )

    installation = require_tensilelite_checkout(hipblaslt_path)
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
    key_path = build_dir / "hash.txt"
    build_key = _client_build_key(tensilelite_path, installation.source_revision, gpu_targets, rocm_env)
    validate = [
        sys.executable,
        "-m",
        "tensilelite_configure_client",
        "--check-client",
        str(client_path),
    ]
    try:
        cached_key = key_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        cached_key = None
    if build_key is not None and build_key == cached_key and client_path.is_file():
        try:
            run_silent_command(validate, env=rocm_env)
        except ValueError as exc:
            logger.warning("Cached TensileLite client failed validation; rebuilding: %s", exc)
        else:
            return client_path

    key_path.unlink(missing_ok=True)
    if build_dir.exists():
        # CMake may retain compiler and ROCm paths from a different cache key.
        shutil.rmtree(build_dir)
    logger.info("Building TensileLite client in '%s'", build_dir)
    cmd = [*invoke_command, "build-client", "--build-dir", str(build_dir)]
    if gpu_targets:
        cmd.extend(["--gpu-targets", gpu_targets])
    run_silent_command(cmd, cwd=tensilelite_path, env=rocm_env)
    run_silent_command(validate, env=rocm_env)
    if build_key is not None:
        key_path.write_text(build_key, encoding="utf-8")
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
