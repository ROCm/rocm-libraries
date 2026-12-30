#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Validate the files and build-time values of a TensileLite release wheel.

Declared metadata (dependencies, extras, console scripts) is copied from
pyproject.toml by setuptools and checked by the source tests; this validator
checks what the build itself produces.
"""

from __future__ import annotations

import argparse
import ast
from email.parser import Parser
from pathlib import Path
import sys
import zipfile

from packaging.utils import canonicalize_name
from packaging.version import Version


_HEADERS = {
    "KernelHeader.h",
    "ReductionTemplate.h",
    "TensileTypes.h",
    "memory_gfx.h",
    "tensile_bfloat16.h",
    "tensile_float8_bfloat8.h",
}
def _archive(wheel: Path):
    archive = zipfile.ZipFile(wheel)
    names = set(archive.namelist())
    metadata_names = [name for name in names if name.endswith(".dist-info/METADATA")]
    wheel_names = [name for name in names if name.endswith(".dist-info/WHEEL")]
    if len(metadata_names) != 1 or len(wheel_names) != 1:
        archive.close()
        raise ValueError(
            "expected exactly one METADATA and WHEEL file; "
            f"got {metadata_names}, {wheel_names}"
        )
    metadata = Parser().parsestr(archive.read(metadata_names[0]).decode())
    wheel_metadata = Parser().parsestr(archive.read(wheel_names[0]).decode())
    return archive, names, metadata, wheel_metadata


def _forbidden(names: set[str]) -> list[str]:
    return sorted(
        name
        for name in names
        if name.startswith(("Tensile/", "rocisa/", "tests/", "tensilelite/Kintsugi/tests/"))
        or "/Tests/" in name
        or "/__pycache__/" in name
        or "/bin/" in name
        or "/Utilities/archive/" in name
        or "/build/" in name
        or name.endswith(
            (".pyc", ".pyo", ".so", ".pyd", ".dll", ".dylib", "CMakeCache.txt")
        )
    )


_BUILD_INFO = "tensilelite/_build_info.py"


def _stamped_revision(archive: zipfile.ZipFile, names: set[str]):
    """Return (found, revision) for the wheel's tensilelite/_build_info.py."""
    if _BUILD_INFO not in names:
        return False, None
    tree = ast.parse(archive.read(_BUILD_INFO).decode())
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "SOURCE_REVISION"
        ):
            return True, ast.literal_eval(node.value)
    return True, ...


def _identity_problems(archive, names, metadata, expected_version, expected_source_revision):
    problems = []
    if canonicalize_name(metadata.get("Name", "")) != "tensilelite":
        problems.append(f"unexpected distribution name: {metadata['Name']}")
    if Version(metadata.get("Version", "")) != Version(expected_version):
        problems.append(f"unexpected version: {metadata['Version']}")
    found, stamped = _stamped_revision(archive, names)
    if not found:
        problems.append(f"missing {_BUILD_INFO}")
    elif stamped is ...:
        problems.append(f"{_BUILD_INFO} does not define SOURCE_REVISION")
    elif expected_source_revision is not None:
        expected = None if expected_source_revision == "none" else expected_source_revision
        if stamped != expected:
            problems.append(
                f"source revision must be {expected_source_revision}, got {stamped or 'none'}"
            )
    return problems


def validate_identity(
    wheel: Path, expected_version: str, expected_source_revision: str | None = None
) -> list[str]:
    """Check a supplied artifact's identity; package usability is tested by its producer."""
    try:
        with zipfile.ZipFile(wheel) as archive:
            names = set(archive.namelist())
            metadata_names = [name for name in names if name.endswith(".dist-info/METADATA")]
            if len(metadata_names) != 1:
                return [f"expected exactly one METADATA file, got {metadata_names}"]
            metadata = Parser().parsestr(archive.read(metadata_names[0]).decode())
            return _identity_problems(
                archive, names, metadata, expected_version, expected_source_revision
            )
    except (OSError, ValueError, SyntaxError, zipfile.BadZipFile) as exc:
        return [str(exc)]


def validate(
    wheel: Path,
    source_root: Path,
    expected_version: str,
    expected_source_revision: str | None = None,
) -> list[str]:
    """Return the problems with a tensilelite release wheel; empty when valid.

    ``expected_source_revision`` is the commit the wheel must carry in its
    ``_build_info.py``; ``"none"`` requires the wheel to record no commit, and
    ``None`` skips the check.
    """
    problems = []
    try:
        archive, names, metadata, wheel_metadata = _archive(wheel)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        return [str(exc)]
    with archive:
        problems.extend(
            _identity_problems(archive, names, metadata, expected_version, expected_source_revision)
        )
        expected_filename = f"tensilelite-{expected_version}-py3-none-any.whl"
        if wheel.name != expected_filename:
            problems.append(f"filename must be {expected_filename}, got {wheel.name}")
        tags = wheel_metadata.get_all("Tag", [])
        if tags != ["py3-none-any"]:
            problems.append(f"WHEEL tags must be exactly py3-none-any, got {tags}")
        forbidden = _forbidden(names)
        if forbidden:
            problems.append("forbidden entries:\n  " + "\n  ".join(forbidden))
        bound_clients = sorted(name for name in names if name.endswith("client.json"))
        if bound_clients:
            problems.append("wheel must not contain client bindings: " + ", ".join(bound_clients))

        for module in (
            "_tensilelite_client_binding.py",
            "tensilelite_configure_client.py",
            "tensilelite_verify_stinky_elf_text.py",
        ):
            if module not in names:
                problems.append(f"missing top-level module: {module}")
        expected_headers = {f"tensilelite/Source/{name}" for name in _HEADERS}
        if expected_headers - names:
            problems.append(f"missing headers: {sorted(expected_headers - names)}")
        for resource in (
            "tensilelite/Kintsugi/structural_parameters.json",
            "tensilelite/Kintsugi/tunable_parameters.json",
            "tensilelite/logic/known_bugs.yaml",
            "tensilelite/ductile/config/defaults.yaml",
        ):
            if resource not in names:
                problems.append(f"missing resource: {resource}")
        custom_kernel_root = source_root / "tensilelite/CustomKernels"
        source_kernels = {
            "tensilelite/CustomKernels/"
            + path.relative_to(custom_kernel_root).as_posix()
            for path in custom_kernel_root.rglob("*.s")
        }
        wheel_kernels = {
            name for name in names if name.startswith("tensilelite/CustomKernels/")
        }
        if source_kernels != wheel_kernels:
            problems.append("custom-kernel resource set does not match the source tree")
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--expected-version", required=True)
    parser.add_argument(
        "--expected-source-revision",
        help="commit the wheel's _build_info.py must record, or 'none'",
    )
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args(argv)
    problems = validate(
        args.wheel, args.source_root, args.expected_version, args.expected_source_revision
    )
    if problems:
        print("Invalid TensileLite release wheel:\n" + "\n".join(problems), file=sys.stderr)
        return 1
    print(f"Valid TensileLite release wheel: {args.wheel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
