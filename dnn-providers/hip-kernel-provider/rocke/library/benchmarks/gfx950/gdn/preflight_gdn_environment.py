#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Produce or validate the fail-closed AICK-2294 execution environment record."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

SCHEMA = "rocke.aick2294.environment/v1"
_REVISION = re.compile(r"^[0-9a-f]{40}$")
_EXPLICIT_PIN_KEYS = (
    "image_sha256",
    "compiler_version",
    "comgr_rocm_version",
    "llvm_flavor",
    "backend_mode",
)

_PINNED_KEYS = (
    "image",
    "image_sha256",
    "hip",
    "python",
    "comgr",
    "comgr_rocm_version",
    "gpu_arch",
    "gpu_name",
    "comgr_sha256",
    "offline_wheel_dir",
    "gpu_uuid",
    "source_revision",
    "source_root",
    "hostname",
    "python_executable",
    "host_driver",
    "partition_mode",
    "clocks_power",
    "torch",
    "pytest",
    "llvm_flavor",
    "compiler_version",
    "backend_mode",
    "pytest_target",
    "pytest_target_sha256",
    "environment",
    "offline_wheels",
)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run(command, *, cwd=None):
    return subprocess.run(command, cwd=cwd, check=True, text=True, capture_output=True)



def _resolve_image_provenance(expected_image: Path, provenance: Path | None) -> dict:
    expected = expected_image.absolute()
    if expected.is_file():
        return {
            "image": str(expected),
            "image_filename": expected.name,
            "image_sha256": _sha(expected),
            "provenance_file": None,
            "provenance_file_sha256": None,
        }
    if provenance is None:
        raise ValueError(f"expected image is not visible and no host provenance was supplied: {expected}")
    doc = json.loads(provenance.read_text())
    required = ("image_path", "image_filename", "sha256", "host_command", "timestamp")
    if any(not doc.get(field) for field in required):
        raise ValueError("image provenance is missing required fields")
    if Path(doc["image_path"]) != expected or doc["image_filename"] != expected.name:
        raise ValueError("image provenance path/filename mismatch")
    if not re.fullmatch(r"[0-9a-f]{64}", doc["sha256"]):
        raise ValueError("image provenance SHA-256 must be lowercase 64-hex")
    return {
        "image": str(expected),
        "image_filename": expected.name,
        "image_sha256": doc["sha256"],
        "provenance_file": str(provenance.resolve()),
        "provenance_file_sha256": _sha(provenance),
        "provenance_host_command": doc["host_command"],
        "provenance_timestamp": doc["timestamp"],
    }


def _git(source: Path, *args: str) -> str:
    return _run(["git", *args], cwd=source).stdout.strip()


def _tree_sha(root: Path) -> str:
    digest = hashlib.sha256()
    if not root.is_dir():
        return ""
    for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file()):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(_sha(path).encode())
    return digest.hexdigest()

def _pytest_version_from_target(target: Path) -> str | None:
    if not target.is_dir():
        return None
    command = [
        sys.executable,
        "-c",
        "import sys; sys.path.insert(0, sys.argv[1]); import pytest; print(pytest.__version__)",
        str(target),
    ]
    try:
        return _run(command).stdout.strip() or None
    except subprocess.CalledProcessError:
        return None


def _bootstrap_pytest(wheel_dir: Path, target: Path) -> dict:
    wheels = sorted(wheel_dir.glob("*.whl"))
    if not wheels:
        raise RuntimeError("offline wheel directory contains no wheels")
    if target.exists() and not target.is_dir():
        raise RuntimeError("pytest target must be a directory")
    version = _pytest_version_from_target(target)
    stdout = stderr = ""
    command = None
    if version is None:
        target.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-index",
            "--find-links",
            str(wheel_dir),
            "--target",
            str(target),
            "pytest",
        ]
        installed = _run(command)
        stdout, stderr = installed.stdout, installed.stderr
        version = _pytest_version_from_target(target)
    if not version:
        raise RuntimeError("pytest is not importable from explicit target")
    if str(target) not in sys.path:
        sys.path.insert(0, str(target))
    return {
        "target": str(target.resolve()),
        "version": version,
        "content_sha256": _tree_sha(target),
        "command": command,
        "stdout": stdout,
        "stderr": stderr,
        "wheels": [{"file": wheel.name, "sha256": _sha(wheel)} for wheel in wheels],
    }

def _hardware_facts(torch_module) -> dict:
    if torch_module.cuda.device_count() != 1:
        raise RuntimeError("preflight requires exactly one visible GPU")
    props = torch_module.cuda.get_device_properties(0)
    uuid = getattr(props, "uuid", None)
    if not uuid:
        raise RuntimeError("GPU UUID is unavailable")
    return {"gpu_name": str(props.name), "gpu_uuid": str(uuid)}


def _validate_revision(value: str) -> None:
    if not _REVISION.fullmatch(value):
        raise ValueError("expected source revision must be a lowercase full 40-hex SHA")


def _validate_explicit_pins(observed: dict, expected: dict) -> None:
    for key in _EXPLICIT_PIN_KEYS:
        if not expected.get(key):
            raise ValueError(f"missing expected explicit pin: {key}")
        if not observed.get(key):
            raise ValueError(f"missing observed explicit pin: {key}")
        if observed[key] != expected[key]:
            raise ValueError(f"explicit pin mismatch: {key}")



def _current_facts(source: Path) -> dict:
    import pytest
    import torch
    from rocke.runtime.comgr import resolved_lib_rocm_version
    from rocke.runtime.hip_module import get_device_arch

    revision = _git(source, "rev-parse", "HEAD")
    if _git(source, "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(f"source tree is not clean: {source}")
    hardware = _hardware_facts(torch)
    return {
        "hostname": os.uname().nodename,
        **hardware,
        "gpu_arch": get_device_arch(),
        "torch": str(torch.__version__),
        "hip": str(torch.version.hip),
        "python": ".".join(map(str, sys.version_info[:3])),
        "pytest": str(pytest.__version__),
        "python_executable": sys.executable,
        "host_driver": os.environ.get("AICK2294_HOST_DRIVER", ""),
        "partition_mode": os.environ.get("AICK2294_PARTITION_MODE", ""),
        "clocks_power": os.environ.get("AICK2294_CLOCKS_POWER", ""),
        "comgr_rocm_version": ".".join(
            map(str, resolved_lib_rocm_version() or ())
        ),
        "source_revision": revision,
        "source_root": str(source.resolve()),
        "compiler_version": os.environ.get("ROCKE_COMPILER_VERSION", ""),
        "backend_mode": os.environ.get("ROCKE_BACKEND", ""),

        "llvm_flavor": os.environ.get("ROCKE_LLVM_FLAVOR", ""),
        "environment": {
            name: os.environ.get(name, "")
            for name in (
                "ROCR_VISIBLE_DEVICES",
                "HIP_VISIBLE_DEVICES",
                "ROCKE_BACKEND",
                "ROCKE_CPP_STRICT",
                "ROCKE_LLVM_FLAVOR",
                "ROCKE_COMGR_LIB",
                "LD_LIBRARY_PATH",
            )
        },
    }


def validate(path: Path, expected_revision: str, *, image_sha256: str,
             compiler_version: str, comgr_rocm_version: str,
             llvm_flavor: str, backend_mode: str) -> dict:
    _validate_revision(expected_revision)
    doc = json.loads(path.read_text())
    recorded_sha = doc.pop("manifest_sha256", None)
    canonical = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != recorded_sha:
        raise ValueError("environment manifest SHA-256 mismatch")
    if doc.get("schema") != SCHEMA:
        raise ValueError("environment manifest schema mismatch")
    expected_pins = {
        "image_sha256": image_sha256,
        "compiler_version": compiler_version,
        "comgr_rocm_version": comgr_rocm_version,
        "llvm_flavor": llvm_flavor,
        "backend_mode": backend_mode,
    }
    _validate_explicit_pins(doc, expected_pins)

    missing = [key for key in _PINNED_KEYS if not doc.get(key)]
    required_env = ("ROCR_VISIBLE_DEVICES", "ROCKE_LLVM_FLAVOR", "ROCKE_COMGR_LIB", "LD_LIBRARY_PATH")
    missing.extend(
        f"environment.{key}" for key in required_env if not doc.get("environment", {}).get(key)
    )
    if missing:
        raise ValueError(f"environment manifest has empty fields: {missing}")
    target = Path(doc["pytest_target"])
    if _tree_sha(target) != doc["pytest_target_sha256"]:
        raise ValueError("pytest target content hash changed")
    version = _pytest_version_from_target(target)
    if not version or version != doc.get("pytest"):
        raise ValueError("pytest target missing or version changed")
    if str(target) not in sys.path:
        sys.path.insert(0, str(target))
    if doc["source_revision"] != expected_revision:
        raise ValueError("environment source revision mismatch")
    executing_source = Path(__file__).resolve().parents[4]
    if executing_source != Path(doc["source_root"]).resolve():
        raise ValueError("environment source root does not match executing module")
    current = _current_facts(executing_source)
    for key in ("hostname", "gpu_name", "gpu_arch", "gpu_uuid", "torch", "hip", "python", "python_executable", "pytest", "comgr_rocm_version", "source_revision", "source_root", "llvm_flavor", "compiler_version", "backend_mode", "host_driver", "partition_mode", "clocks_power", "environment"):
        if current[key] != doc[key]:
            raise ValueError(f"environment field changed: {key}")
    image = Path(doc["image"])
    provenance = doc.get("image_provenance")
    if image.is_file():
        if _sha(image) != doc["image_sha256"]:
            raise ValueError("image SHA-256 changed")
    elif provenance:
        provenance_path = Path(provenance["file"])
        if _sha(provenance_path) != provenance["file_sha256"]:
            raise ValueError("image provenance record changed")
        resolved = _resolve_image_provenance(image, provenance_path)
        expected_fields = {
            "image": doc["image"],
            "image_filename": doc["image_filename"],
            "image_sha256": doc["image_sha256"],
            "provenance_host_command": provenance["host_command"],
            "provenance_timestamp": provenance["timestamp"],
        }
        for field, expected in expected_fields.items():
            if resolved[field] != expected:
                raise ValueError(f"image provenance manifest mismatch: {field}")
    else:
        raise ValueError("image is absent and environment has no provenance")
    if _sha(Path(doc["comgr"])) != doc["comgr_sha256"]:
        raise ValueError("comgr SHA-256 changed")
    for wheel in doc["offline_wheels"]:
        wheel_path = Path(doc["offline_wheel_dir"]) / wheel["file"]
        if _sha(wheel_path) != wheel["sha256"]:
            raise ValueError(f"offline wheel hash changed: {wheel['file']}")
    if Path(os.environ.get("AICK2294_ENVIRONMENT_JSON", path)).resolve() != path.resolve():
        raise ValueError("AICK2294_ENVIRONMENT_JSON does not name validated manifest")
    return dict(doc, manifest_sha256=recorded_sha)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", type=Path)
    parser.add_argument("--expected-image", type=Path)
    parser.add_argument("--image-provenance", type=Path)
    parser.add_argument("--expected-image-sha256")
    parser.add_argument("--expected-compiler-version")
    parser.add_argument("--expected-comgr-rocm-version")
    parser.add_argument("--expected-llvm-flavor")
    parser.add_argument("--expected-backend-mode")

    parser.add_argument("--expected-hip")
    parser.add_argument("--expected-python")
    parser.add_argument("--expected-comgr", type=Path)
    parser.add_argument("--expected-arch")
    parser.add_argument("--expected-device")
    parser.add_argument("--expected-source-revision", required=True)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--offline-wheel-dir", type=Path)
    parser.add_argument("--pytest-target", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    missing_pins = [
        key
        for key, value in {
            "image_sha256": args.expected_image_sha256,
            "compiler_version": args.expected_compiler_version,
            "comgr_rocm_version": args.expected_comgr_rocm_version,
            "llvm_flavor": args.expected_llvm_flavor,
            "backend_mode": args.expected_backend_mode,
        }.items()
        if not value
    ]
    if missing_pins:
        parser.error(f"missing required explicit pins: {missing_pins}")
    _validate_revision(args.expected_source_revision)
    if args.validate:
        validate(
            args.validate.resolve(),
            args.expected_source_revision,
            image_sha256=args.expected_image_sha256,
            compiler_version=args.expected_compiler_version,
            comgr_rocm_version=args.expected_comgr_rocm_version,
            llvm_flavor=args.expected_llvm_flavor,
            backend_mode=args.expected_backend_mode,
        )
        return 0
    explicit_pins = {
        "image_sha256": args.expected_image_sha256,
        "compiler_version": args.expected_compiler_version,
        "comgr_rocm_version": args.expected_comgr_rocm_version,
        "llvm_flavor": args.expected_llvm_flavor,
        "backend_mode": args.expected_backend_mode,
    }
    required = (args.expected_image, args.expected_hip, args.expected_python, args.expected_comgr, args.expected_arch, args.expected_device, args.source_root, args.offline_wheel_dir, args.pytest_target, args.output, *explicit_pins.values())
    if any(value is None for value in required):
        parser.error("producer mode requires every --expected/--source/--offline/--pytest-target/--output argument")
    bootstrap = _bootstrap_pytest(args.offline_wheel_dir.resolve(), args.pytest_target.resolve())
    source = args.source_root.resolve()
    facts = _current_facts(source)
    if facts["source_revision"] != args.expected_source_revision:
        raise ValueError("staged source revision mismatch")
    if facts["hip"] != args.expected_hip or facts["python"] != args.expected_python or facts["gpu_arch"] != args.expected_arch or args.expected_device not in facts["gpu_name"]:
        raise ValueError("pinned runtime/GPU mismatch")
    if Path(os.environ.get("ROCKE_COMGR_LIB", "")).resolve() != args.expected_comgr.resolve() or not args.expected_comgr.is_file():
        raise ValueError("pinned comgr mismatch")

    image = _resolve_image_provenance(args.expected_image, args.image_provenance)
    observed_pins = {
        **{key: facts[key] for key in _EXPLICIT_PIN_KEYS if key != "image_sha256"},
        "image_sha256": image["image_sha256"],
    }
    _validate_explicit_pins(observed_pins, explicit_pins)
    doc = {
        "schema": SCHEMA,
        "image": image["image"],
        "image_filename": image["image_filename"],
        "image_sha256": image["image_sha256"],
        "image_provenance": (
            None
            if image["provenance_file"] is None
            else {
                "file": image["provenance_file"],
                "file_sha256": image["provenance_file_sha256"],
                "host_command": image["provenance_host_command"],
                "timestamp": image["provenance_timestamp"],
            }
        ),
        "comgr": str(args.expected_comgr.resolve()),
        "comgr_sha256": _sha(args.expected_comgr),
        "offline_wheel_dir": str(args.offline_wheel_dir.resolve()),
        "offline_wheels": bootstrap["wheels"],
        "pytest_target": bootstrap["target"],
        "pytest_target_sha256": bootstrap["content_sha256"],
        "pytest_install": {
            "command": bootstrap["command"],
            "stdout": bootstrap["stdout"],
            "stderr": bootstrap["stderr"],
        },
        **facts,
        "pytest": bootstrap["version"],
    }
    canonical = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
    doc["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.environ["AICK2294_ENVIRONMENT_JSON"] = str(args.output.resolve())
    validate(
        args.output.resolve(),
        args.expected_source_revision,
        image_sha256=args.expected_image_sha256,
        compiler_version=args.expected_compiler_version,
        comgr_rocm_version=args.expected_comgr_rocm_version,
        llvm_flavor=args.expected_llvm_flavor,
        backend_mode=args.expected_backend_mode,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
