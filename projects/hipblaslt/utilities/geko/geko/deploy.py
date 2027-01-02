# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Deploy tuned kernels into a hipBLASLt local kernel library.

hipBLASLt built with HIPBLASLT_ENABLE_LOCAL_KERNELS=ON can use locally built
kernels on top of the shipped library (hipblaslt/hipblaslt-local-kernel.h).
This module takes Equality library logic, as geko writes to final_libs/ and
full_libs/, and makes each of its sizes select its tuned kernel:

Each library logic YAML is built and mapped independently:

    1. Build     TensileCreateLibrary turns one YAML into a .dat + .co payload
                 and a MatchTable.yaml that maps global indices to the YAML's
                 SolutionIndex values.
    2. Map       The MatchTable connects each ExactLogic size to a position in
                 the payload: size → SolutionIndex → global index → position.

Then all payloads are registered and mapped in one child process:

    3. Register  hipblasLtLocalKernelRegister loads each payload and returns
                 one kernel index per solution.
    4. Map       hipblasLtLocalKernelSetExactMatch maps each ExactLogic size
                 [M, N, batch, K] to the index of its solution.

Steps 3 and 4 run in a child process (geko/_deploy_worker.py) with
HIPBLASLT_LOCAL_KERNEL_LIBRARY set to deploy_dir, so hipBLASLt saves them
there. Any later process that sets the variable to the same directory, and
uses the same hipBLASLt build on the same kind of device, loads them at
startup.

Functions:
    deploy: Build, register and map; the entry point.
    preflight: The checks deploy makes before it builds, for callers that
        want them to fail before a long tuning run.
"""

from __future__ import annotations

import json
import logging
import mmap
import os
import shutil
import stat
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import yaml

from geko.library import Library, operations
from geko.utils import ensure_tensile_importable

logger = logging.getLogger("GEKO")

__all__ = [
    "LOCAL_KERNEL_LIBRARY_ENV",
    "DeployError",
    "DeployResult",
    "deploy",
    "preflight",
]

LOCAL_KERNEL_LIBRARY_ENV = "HIPBLASLT_LOCAL_KERNEL_LIBRARY"


def _require_linux() -> None:
    """Raise DeployError on non-Linux platforms.

    hipBLASLt's local kernel store uses POSIX ownership and permission checks
    that have no Windows equivalent.
    """
    if sys.platform == "win32":
        raise DeployError(
            "Local kernel deployment is supported on Linux only"
        )

BUILD_DIR_NAME = "geko_build"
# Marks a build directory as geko's, so only those are ever deleted.
_BUILD_MARKER = ".geko_deploy"
_LIBHIPBLASLT = Path("build/release/library/libhipblaslt.so")
_REGISTER_SYMBOL = b"hipblasLtLocalKernelRegister"
_WORKER = Path(__file__).with_name("_deploy_worker.py")

Shape = Tuple[int, int, int, int]


class DeployError(RuntimeError):
    """Deployment could not be completed; the message says what to fix."""


@dataclass
class _Payload:
    """One .dat + .co pair built from a single library logic YAML."""

    name: str
    dat: Path
    co: Path
    n_solutions: int
    mappings: List[Tuple[int, Shape]] = field(default_factory=list)


@dataclass
class DeployResult:
    """What a deployment registered and mapped."""

    deploy_dir: Path
    payloads: int
    kernels: int
    mappings: int


def check_local_kernel_support(hipblaslt_path: str | Path) -> Path:
    """Return libhipblaslt.so after checking it exports the local kernel API.

    Looks for the symbol name in the file rather than loading the library, so
    it needs no GPU and can run before a tuning job starts.

    Raises:
        DeployError: If the library is missing or was built without
            HIPBLASLT_ENABLE_LOCAL_KERNELS=ON.
    """
    lib = Path(hipblaslt_path) / _LIBHIPBLASLT
    if not lib.is_file():
        raise DeployError(f"'{lib}' not found. Build hipBLASLt before deploying.")
    with open(lib, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        found = data.find(_REGISTER_SYMBOL) != -1
    if not found:
        raise DeployError(
            f"'{lib}' was built without local kernel support. Configure hipBLASLt with "
            "-DHIPBLASLT_ENABLE_LOCAL_KERNELS=ON and rebuild."
        )
    return lib


def check_deploy_dir(deploy_dir: str | Path) -> Path:
    """Check that hipBLASLt will accept deploy_dir, if it exists yet.

    hipBLASLt refuses a local kernel library that another user owns or that
    is group- or world-writable, and then registers for the process only,
    saving nothing. Nothing is created or changed here.

    Returns:
        Path: deploy_dir as an absolute path, which the environment variable
            requires.

    Raises:
        DeployError: If the directory cannot be used.
    """
    path = Path(os.path.abspath(Path(deploy_dir).expanduser()))
    if path.exists() and not path.is_dir():
        raise DeployError(f"Deploy directory '{path}' is not a directory")

    # objects/ is hipBLASLt's own; one left group-writable by an earlier
    # attempt is refused the same way.
    for checked in (path, path / "objects"):
        if not checked.is_dir():
            continue
        st = checked.stat()
        if st.st_uid != os.geteuid():
            raise DeployError(
                f"'{checked}' is owned by another user; hipBLASLt only uses a local kernel "
                "library owned by the user running it."
            )
        if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise DeployError(
                f"'{checked}' is group- or world-writable, which hipBLASLt refuses for a "
                f"local kernel library. Run: chmod go-w '{checked}'"
            )
    return path


def prepare_deploy_dir(deploy_dir: str | Path) -> Path:
    """Check deploy_dir as check_deploy_dir does, creating it if it is missing.

    A directory created here gets mode 0755 whatever the umask; an existing
    one is checked, not changed.

    Returns:
        Path: deploy_dir as an absolute path.

    Raises:
        DeployError: If the directory cannot be used.
    """
    path = check_deploy_dir(deploy_dir)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.mkdir(mode=0o755)
        path.chmod(0o755)
    return path


def preflight(hipblaslt_path: str | Path, deploy_dir: str | Path) -> None:
    """Run the checks that do not depend on the kernels being deployed.

    For callers that deploy at the end of a long run and want to fail before
    it starts. Creates nothing.

    Raises:
        DeployError: If hipBLASLt has no local kernel support or deploy_dir
            cannot be used.
    """
    _require_linux()
    check_local_kernel_support(hipblaslt_path)
    check_deploy_dir(deploy_dir)


def load_logic(lib_logic: str | Path) -> List[Tuple[Path, Library]]:
    """Load every library logic YAML under lib_logic, with its path.

    The search is recursive because TensileCreateLibrary's is: every file
    found here is built.

    Raises:
        DeployError: If there is nothing to deploy, or a file is not Equality
            logic with sizes for one common architecture.
    """
    lib_logic = Path(lib_logic)
    if not lib_logic.is_dir():
        raise DeployError(f"Library logic directory not found: '{lib_logic}'")
    paths = sorted(lib_logic.glob("**/*.yaml"))
    if not paths:
        raise DeployError(f"No library logic YAML files found in '{lib_logic}'")

    logic = []
    for path in paths:
        try:
            lib = operations.load_library(path)
        except (ValueError, yaml.YAMLError) as e:
            raise DeployError(f"'{path}' is not a library logic file: {e}") from e
        if lib.type != "Equality":
            raise DeployError(
                f"'{path}' is {lib.type} logic; only Equality logic maps sizes to kernels exactly"
            )
        if not lib.sizes:
            raise DeployError(f"'{path}' has no ExactLogic sizes to map")
        if lib.problem.get("GroupedGemm"):
            logger.warning(
                f"'{path.name}' is grouped GEMM logic, which hipBLASLt does not select "
                "local kernels for yet; its kernels are registered but will not be used"
            )
        logic.append((path, lib))

    archs = sorted({str(lib.arch) for _, lib in logic})
    if len(archs) > 1:
        raise DeployError(
            f"'{lib_logic}' holds logic for several architectures ({', '.join(archs)}); "
            "deploy one architecture at a time"
        )
    return logic


def _prepare_build_root(deploy_dir: Path) -> Path:
    """Create or replace the geko_build directory under deploy_dir.

    Raises:
        DeployError: If the directory exists but was not created by geko.
    """
    build_root = deploy_dir / BUILD_DIR_NAME
    if build_root.exists():
        if not (build_root / _BUILD_MARKER).is_file():
            raise DeployError(
                f"'{build_root}' exists but was not created by geko; remove it or choose "
                "another deploy directory"
            )
        shutil.rmtree(build_root)
    build_root.mkdir()
    (build_root / _BUILD_MARKER).touch()
    return build_root


def _build_single(
    hipblaslt_path: str | Path, yaml_path: Path, build_dir: Path
) -> Path:
    """Build one library logic YAML into a payload under build_dir.

    Creates an input/ subdirectory with a copy of the YAML, runs
    TensileCreateLibrary on it, and writes MatchTable.yaml in build_dir.

    Returns:
        Path: build_dir.

    Raises:
        DeployError: If TensileCreateLibrary fails.
    """
    input_dir = build_dir / "input"
    input_dir.mkdir()
    shutil.copy2(yaml_path, input_dir)

    ensure_tensile_importable(hipblaslt_path)
    try:
        operations.create(hipblaslt_path, input_dir, build_dir / "library", cwd=build_dir)
    except ValueError as e:
        raise DeployError(
            f"TensileCreateLibrary failed for '{yaml_path.name}':\n{e}"
        ) from e
    return build_dir


def _find_payload(build_dir: Path) -> Tuple[Path, Path]:
    """Return the (dat, co) pair from a single-YAML build.

    Raises:
        DeployError: If the build produced no payload.
    """
    for co in sorted((build_dir / "library").glob("**/*.co")):
        dat = co.with_suffix(".dat")
        if dat.is_file() or Path(str(dat) + ".zlib").is_file():
            return dat, co
    raise DeployError(
        f"TensileCreateLibrary produced no .dat + .co payload under '{build_dir / 'library'}'"
    )


def _read_match_table(build_dir: Path) -> dict:
    """Read the MatchTable.yaml from a single-YAML build.

    Returns:
        dict: {global_index: [source_yaml_path, SolutionIndex], ...}

    Raises:
        DeployError: If the MatchTable is missing.
    """
    path = build_dir / "MatchTable.yaml"
    if not path.is_file():
        raise DeployError(f"TensileCreateLibrary did not write '{path}'")
    with open(path) as f:
        return yaml.load(f, Loader=operations.SafeLoader) or {}


def _build_mappings(
    path: Path, lib: Library, match_table: dict
) -> List[Tuple[int, Shape]]:
    """Map each ExactLogic size to a position in the payload.

    With a single-YAML build the MatchTable maps global_index →
    [source, SolutionIndex]. The global indices are also the shard positions
    (0 through N-1), and registration returns kernel indices in that order.
    So: ExactLogic position → SolutionIndex → global_index → shard position.

    Args:
        path: The YAML path, for error messages.
        lib: The loaded library.
        match_table: The build's MatchTable.

    Returns:
        List of (shard_position, (M, N, batch, K)).

    Raises:
        DeployError: If a size cannot be traced to a built solution.
    """
    # Reverse: SolutionIndex → global_index (= shard position)
    soln_to_pos = {
        int(soln_idx): int(global_idx)
        for global_idx, (_, soln_idx) in match_table.items()
    }
    if len(soln_to_pos) != len(match_table):
        raise DeployError(
            f"'{path}': the built library has duplicate SolutionIndex values; "
            "each solution must have a unique SolutionIndex"
        )

    mappings = []
    seen: set = set()
    for size in lib.sizes:
        try:
            yaml_position = int(size[1][0])
            shape = tuple(int(d) for d in size[0][:4])
        except (TypeError, ValueError, IndexError) as e:
            raise DeployError(f"'{path}': malformed ExactLogic entry {size}") from e
        if len(shape) != 4:
            raise DeployError(f"'{path}': ExactLogic size {size[0]} is not [M, N, batch, K]")
        if not 0 <= yaml_position < len(lib.solutions):
            raise DeployError(
                f"'{path}': size {size[0]} names solution {yaml_position}, which is not there"
            )
        soln_idx = int(lib.solutions[yaml_position].get("SolutionIndex", yaml_position))
        if soln_idx not in soln_to_pos:
            raise DeployError(
                f"'{path}': solution {soln_idx} for size {list(shape)} is not in the "
                "built library"
            )
        shard_pos = soln_to_pos[soln_idx]
        key = (shard_pos, shape)
        if key not in seen:
            seen.add(key)
            mappings.append(key)
    return mappings


def _register(
    libhipblaslt: Path,
    payloads: List[_Payload],
    deploy_dir: Path,
    build_root: Path,
    device: int,
) -> dict:
    """Register and map the payloads in a child process; return its result.

    The plan and the result are left in build_root as plan.json and
    result.json.

    Raises:
        DeployError: If the child could not register anything at all.
    """
    plan_path = build_root / "plan.json"
    result_path = build_root / "result.json"
    with open(plan_path, "w") as f:
        json.dump(
            {
                "library": str(libhipblaslt),
                "device": device,
                "payloads": [
                    {
                        "name": payload.name,
                        "dat": str(payload.dat),
                        "co": str(payload.co),
                        "n_solutions": payload.n_solutions,
                        "mappings": [
                            [position, *shape]
                            for position, shape in payload.mappings
                        ],
                    }
                    for payload in payloads
                ],
            },
            f,
            indent=2,
        )
    result_path.unlink(missing_ok=True)

    env = os.environ.copy()
    env[LOCAL_KERNEL_LIBRARY_ENV] = str(deploy_dir)
    proc = subprocess.run(
        [sys.executable, str(_WORKER), str(plan_path), str(result_path)],
        env=env,
        capture_output=True,
        text=True,
    )
    # hipBLASLt reports a refused directory and skipped kernels on stderr.
    for line in proc.stderr.splitlines():
        if line.strip():
            logger.warning(f"hipBLASLt: {line.strip()}")

    result = {}
    if result_path.is_file():
        try:
            with open(result_path) as f:
                result = json.load(f)
        except json.JSONDecodeError:
            pass  # Treat truncated output (e.g. OOM-killed worker) as missing.
    if "error" in result:
        raise DeployError(result["error"])
    if proc.returncode != 0 or "payloads" not in result:
        raise DeployError(
            f"Registration failed (exit status {proc.returncode}): "
            f"{proc.stderr.strip() or 'no error output'}"
        )
    return result


def deploy(
    hipblaslt_path: str | Path,
    lib_logic: str | Path,
    deploy_dir: str | Path,
    device: int = 0,
) -> DeployResult:
    """Build library logic and deploy it as local kernels in deploy_dir.

    Each library logic YAML is built independently with TensileCreateLibrary,
    then all payloads are registered and mapped in a single child process.

    Deploying the same logic again is harmless: hipBLASLt recognizes payloads
    and mappings it already has. A size deployed before with another kernel
    takes the new one.

    Args:
        hipblaslt_path: hipBLASLt checkout root, built with
            HIPBLASLT_ENABLE_LOCAL_KERNELS=ON.
        lib_logic: Directory of Equality library logic YAMLs (final_libs/ or
            full_libs/).
        deploy_dir: Local kernel library directory. Created if missing; must
            be owned by the current user and not group- or world-writable.
        device: HIP device index to register through. The kernels are saved
            for that kind of device (architecture, compute unit count and
            chip ID), so one device of each kind is enough.

    Returns:
        DeployResult: Counts of what was registered and mapped.

    Raises:
        DeployError: If anything could not be built, registered, mapped or
            saved. Registrations and mappings made before the failure stay
            in deploy_dir.
    """
    _require_linux()
    hipblaslt_path = Path(hipblaslt_path)
    if not hipblaslt_path.is_dir():
        raise DeployError(f"hipBLASLt path not found: '{hipblaslt_path}'")

    libhipblaslt = check_local_kernel_support(hipblaslt_path)
    deploy_dir = prepare_deploy_dir(deploy_dir)
    logic = load_logic(lib_logic)

    build_root = _prepare_build_root(deploy_dir)
    payloads: List[_Payload] = []

    for i, (path, lib) in enumerate(logic):
        logger.info(f"Building '{path.name}'")
        build_dir = build_root / f"{i}_{path.stem}"
        build_dir.mkdir()

        _build_single(hipblaslt_path, path, build_dir)
        dat, co = _find_payload(build_dir)
        match_table = _read_match_table(build_dir)
        mappings = _build_mappings(path, lib, match_table)

        payloads.append(_Payload(
            name=co.stem,
            dat=dat,
            co=co,
            n_solutions=len(match_table),
            mappings=mappings,
        ))

    requested = sum(len(p.mappings) for p in payloads)
    logger.info(
        f"Registering {len(payloads)} payloads and mapping {requested} sizes "
        f"on device {device}"
    )
    result = _register(libhipblaslt, payloads, deploy_dir, build_root, device)

    failures = []
    for payload in result["payloads"]:
        if payload["status"] == "COUNT_MISMATCH":
            failures.append(
                f"{payload['name']}: hipBLASLt registered {payload['registered']} kernels, "
                "not the number in the built library; none of its sizes were mapped"
            )
        elif payload["status"] != "SUCCESS":
            failures.append(f"{payload['name']}: registration failed with {payload['status']}")
        for failure in payload["failures"]:
            failures.append(f"{payload['name']}: size {failure['size']}: {failure['status']}")

    kernels = sum(p["registered"] for p in result["payloads"] if p["status"] == "SUCCESS")
    mapped = sum(p["mapped"] for p in result["payloads"])
    if failures:
        raise DeployError(
            f"Mapped {mapped} of {requested} sizes in '{deploy_dir}'; the rest failed:\n  "
            + "\n  ".join(failures)
        )

    # Without a journal hipBLASLt did not use the directory, and the calls
    # above lasted only as long as the child process.
    if not any(deploy_dir.glob("*/journal-*")):
        raise DeployError(
            f"hipBLASLt did not save the kernels to '{deploy_dir}'; see its warnings above"
        )

    logger.info(
        f"Deployed {mapped} sizes over {kernels} kernels from {len(payloads)} payloads "
        f"(hipBLASLt now has {result.get('registered')} local kernels registered and "
        f"{result.get('selectable')} sizes mapped)"
    )
    return DeployResult(deploy_dir, len(payloads), kernels, mapped)
