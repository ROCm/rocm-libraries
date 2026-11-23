# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Concrete gfx1250 AOT environment, independent of the shipped 0.3.4 builds."""

from __future__ import annotations

import base64
import hashlib
from importlib.metadata import PackageNotFoundError, distribution
import json
import os
import sys
from pathlib import Path

FLYDSL_VERSION = "0.5.0"
AITER_KERNELS_COMMIT = "88f8a553860199ee1194e6d92a5fb547417ab861"
RDNA_SOURCE_COMMIT = "8253efc4059516f492df597b80ce5311e9fda8bd"
TARGET = "gfx1250"
GENERATORS_DIR = Path(__file__).resolve().parent
KERNELS_SRC_DIR = GENERATORS_DIR.parent / "kernels_src"
CONTENT_DIR = (
    GENERATORS_DIR.parent.parent
    / "src"
    / "engines"
    / "kernel_ingestor_engine"
    / "descriptors"
    / "FlyDSL"
)


class FlydslEnvError(RuntimeError):
    """A target-specific compiler or provenance prerequisite is missing."""


def assert_flydsl_version() -> str:
    try:
        import flydsl
    except ImportError as exc:
        raise FlydslEnvError(
            "gfx1250 generation requires an isolated flydsl==0.5.0 environment"
        ) from exc
    installed = getattr(flydsl, "__version__", None)
    if installed != FLYDSL_VERSION:
        raise FlydslEnvError(
            f"gfx1250 requires flydsl {FLYDSL_VERSION!r}, installed {installed!r}; "
            "do not change the 0.3.4 environment used by existing artifacts"
        )
    try:
        installed_distribution = distribution("flydsl")
    except PackageNotFoundError as exc:
        raise FlydslEnvError(
            "the imported compiler has no installed pinned wheel distribution"
        ) from exc
    imported_path = getattr(flydsl, "__file__", None)
    wheel_path = installed_distribution.locate_file("flydsl/__init__.py")
    if imported_path is None or Path(imported_path).resolve() != wheel_path.resolve():
        raise FlydslEnvError(
            "a compiler checkout shadows the pinned installed FlyDSL wheel"
        )
    return installed


def rocm_version() -> str:
    explicit = os.environ.get("ROCM_VERSION", "").strip()
    root = os.environ.get("ROCM_PATH")
    marker = Path(root) / ".info" / "version" if root else None
    detected = (
        marker.read_text(encoding="utf-8").strip()
        if marker and marker.is_file()
        else ""
    )
    if explicit and detected and explicit != detected:
        raise FlydslEnvError(
            f"ROCM_VERSION {explicit!r} disagrees with ROCM_PATH SDK {detected!r}"
        )
    version = detected or explicit
    if not version or version.lower() == "unknown":
        raise FlydslEnvError(
            "record the compilation SDK through ROCM_PATH/.info/version or ROCM_VERSION"
        )
    return version


def prepare(arch: str) -> None:
    if arch != TARGET:
        raise FlydslEnvError(f"this compiler cohort targets {TARGET}, not {arch!r}")
    assert_flydsl_version()
    rocm_version()
    if not KERNELS_SRC_DIR.is_dir():
        raise FlydslEnvError(f"vendored kernel sources missing: {KERNELS_SRC_DIR}")
    if "kernels" in sys.modules:
        raise FlydslEnvError(
            "kernels imported before gfx1250 prepare(); source provenance is ambiguous"
        )
    src = str(KERNELS_SRC_DIR)
    if src not in sys.path:
        sys.path.insert(0, src)
    os.environ.update(
        ARCH=TARGET, FLYDSL_GPU_ARCH=TARGET, COMPILE_ONLY="1", FLYDSL_DUMP_IR="1"
    )


def set_dump_dir(dump_dir: Path) -> None:
    dump_dir.mkdir(parents=True, exist_ok=True)
    os.environ["FLYDSL_DUMP_DIR"] = str(dump_dir)


def provenance(arch: str) -> dict:
    if arch != TARGET:
        raise FlydslEnvError(f"no gfx1250 provenance for {arch!r}")
    assert_flydsl_version()
    installed_distribution = distribution("flydsl")
    metadata = installed_distribution.read_text("METADATA")
    if installed_distribution.version != FLYDSL_VERSION or not metadata:
        raise FlydslEnvError(
            "installed FlyDSL distribution does not identify the pinned compiler"
        )
    compiler_inputs = hashlib.sha256()
    recorded_files = sorted(
        (path for path in installed_distribution.files or () if path.hash is not None),
        key=str,
    )
    if not recorded_files:
        raise FlydslEnvError("installed compiler has no wheel RECORD input hashes")
    for relative in recorded_files:
        if relative.hash.mode != "sha256":
            raise FlydslEnvError(
                f"compiler RECORD uses an unsupported hash for {relative}"
            )
        with installed_distribution.locate_file(relative).open("rb") as file:
            actual = hashlib.file_digest(file, "sha256").digest()
        if (
            base64.urlsafe_b64encode(actual).rstrip(b"=").decode("ascii")
            != relative.hash.value
        ):
            raise FlydslEnvError(
                f"installed compiler input {relative} differs from its wheel RECORD"
            )
        compiler_inputs.update(str(relative).encode("utf-8") + b"\0" + actual)
    record = {
        "flydsl_version": FLYDSL_VERSION,
        "flydsl_distribution_metadata_sha256": hashlib.sha256(
            metadata.encode("utf-8")
        ).hexdigest(),
        "flydsl_distribution_inputs_sha256": compiler_inputs.hexdigest(),
        "aiter_kernels_commit": AITER_KERNELS_COMMIT,
        "rdna_source_commit": RDNA_SOURCE_COMMIT,
        "rocm_version": rocm_version(),
        "compile_target": TARGET,
    }
    direct_url = installed_distribution.read_text("direct_url.json")
    if direct_url:
        record["flydsl_distribution_source"] = json.loads(direct_url)
    return record
