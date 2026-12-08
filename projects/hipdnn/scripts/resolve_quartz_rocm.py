#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Resolve the newest Quartz-selected ROCm nightly for a platform and GPU target.

Builds on the vendored Quartz consumer helper ``read_status_json.py`` (pinned to
``ROCm/quartz`` tag ``consumer/v1.4.0``, commit
``6883546ce69961cd0016e767d3455b79bcacdf88``) for fetching, ``latest.json``
symlink resolution, and schema-major gating.

Selects the newest nightly (starting from ``nightly/latest.json`` and walking
back up to ``--max-age-days``) where:

1. ``schema_version`` has a supported major version (enforced by
   ``read_status_json.load_status``).
2. ``summary.<platform>.rocm.build.status`` is ``"success"``.
3. For concrete targets / families (anything other than ``multiarch``), the
   Quartz architecture for ``--gpu-target`` appears in
   ``summary.<platform>.architectures``.
4. The requested artifact URL (``wheels`` or ``tarballs``) is an HTTPS URL on
   an allowlisted ROCm artifact host.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import datetime
import http.client
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.parse
from typing import Callable, Optional

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import read_status_json  # noqa: E402

QUARTZ_NIGHTLY_BASE_URL = "https://raw.githubusercontent.com/ROCm/quartz/main/nightly/"
DEFAULT_MAX_AGE_DAYS = 14
DEFAULT_TIMEOUT_SECS = 20
DEFAULT_FETCH_RETRIES = 2

_ALLOWED_ARTIFACT_HOSTS = frozenset(
    {
        "nightly.repo.amd.com",
        "rocm.nightlies.amd.com",
    }
)

_SAFE_VERSION_RE = re.compile(r"^[0-9A-Za-z._+-]+$")
_SAFE_COMMIT_RE = re.compile(r"^[0-9a-fA-F]{40}$")

# Concrete gfx targets that map to a Quartz family name in status.json
# (aligned with TheRock's cmake/therock_amdgpu_targets.cmake).
_TARGET_TO_QUARTZ_ARCH = {
    "gfx90a-dcgpu": "gfx90a",
    "gfx942": "gfx94X-dcgpu",
    "gfx94x": "gfx94X-dcgpu",
    "gfx950": "gfx950-dcgpu",
    "gfx1010": "gfx101X-dgpu",
    "gfx1011": "gfx101X-dgpu",
    "gfx1012": "gfx101X-dgpu",
    "gfx1030": "gfx103X-all",
    "gfx1031": "gfx103X-all",
    "gfx1032": "gfx103X-all",
    "gfx1033": "gfx103X-all",
    "gfx1034": "gfx103X-all",
    "gfx1035": "gfx103X-all",
    "gfx1036": "gfx103X-all",
    "gfx1100": "gfx110X-all",
    "gfx1101": "gfx110X-all",
    "gfx1102": "gfx110X-all",
    "gfx1103": "gfx110X-all",
    "gfx1170": "gfx117X-all",
    "gfx1171": "gfx117X-all",
    "gfx1200": "gfx120X-all",
    "gfx1201": "gfx120X-all",
    "gfx1250": "gfx125X-dcgpu",
}


class QuartzResolutionError(RuntimeError):
    """Raised when no usable ROCm nightly can be resolved from Quartz."""


@dataclass(frozen=True)
class QuartzSelection:
    rocm_version: str
    wheels_url: str
    tarballs_url: str
    build_date: str
    therock_commit: str
    quartz_arch: str
    test_status: str
    warnings: tuple[str, ...] = ()


def gpu_target_to_quartz_arch(gpu_target: str) -> str:
    """Map a GPU target (e.g. gfx942, gfx1100-all) or family name to Quartz's arch key."""
    cleaned = gpu_target.strip()
    if not cleaned:
        raise QuartzResolutionError("gpu_target must not be empty")
    lowered = cleaned.lower()
    if lowered in _TARGET_TO_QUARTZ_ARCH:
        return _TARGET_TO_QUARTZ_ARCH[lowered]
    if lowered.endswith("-all"):
        bare = lowered[:-4]
        if bare in _TARGET_TO_QUARTZ_ARCH:
            return _TARGET_TO_QUARTZ_ARCH[bare]
        if re.fullmatch(r"gfx[0-9a-f]+", bare):
            return bare
    return cleaned


def _validate_artifact_url(url: object) -> Optional[str]:
    if not isinstance(url, str):
        return None
    stripped = url.strip()
    if not stripped or any(ch in stripped for ch in ("\r", "\n", " ", "\t")):
        return None
    parsed = urllib.parse.urlparse(stripped)
    if parsed.scheme != "https":
        return None
    if (parsed.hostname or "").lower() not in _ALLOWED_ARTIFACT_HOSTS:
        return None
    return stripped


def _load_status_with_retries(
    url: str,
    timeout: int = DEFAULT_TIMEOUT_SECS,
    retries: int = DEFAULT_FETCH_RETRIES,
) -> Optional[read_status_json.StatusDocument]:
    """Load a Quartz StatusDocument with retries on transient errors; return None on 404."""
    last_exc: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            return read_status_json.load_status(url, timeout=timeout)
        except read_status_json.UnsupportedSchemaError:
            raise
        except json.JSONDecodeError as exc:
            raise QuartzResolutionError(f"Invalid JSON at {url}: {exc}") from exc
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            last_exc = exc
            if exc.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise QuartzResolutionError(f"HTTP {exc.code} fetching {url}") from exc
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
            UnicodeDecodeError,
        ) as exc:
            last_exc = exc
            if attempt == retries:
                raise QuartzResolutionError(f"Failed to fetch {url}: {exc}") from exc
        time.sleep(0.5 * (attempt + 1))
    raise QuartzResolutionError(f"Failed to fetch {url}: {last_exc}")


def _extract_test_status(
    doc: read_status_json.StatusDocument,
    platform_name: str,
    canonical_arch: str,
) -> str:
    """Return informational per-arch ROCm test status (not used for gating)."""
    rocm = doc.pipelines.get("rocm")
    if not isinstance(rocm, dict):
        return "untested"
    test = rocm.get("test")
    if not isinstance(test, dict):
        return "untested"
    plat_tests = test.get(platform_name)
    if not isinstance(plat_tests, dict):
        return "untested"
    entry = plat_tests.get(canonical_arch)
    if entry is None:
        return "untested"
    if isinstance(entry, dict):
        return str(entry.get("status") or "unknown")
    return "unknown"


def _evaluate_document(
    doc: read_status_json.StatusDocument,
    *,
    platform_name: str,
    requested_arch: str,
    artifact: str,
) -> tuple[Optional[QuartzSelection], str]:
    """Evaluate one Quartz StatusDocument against build-status and artifact gates."""
    rocm_version = doc.rocm_version
    if not isinstance(rocm_version, str) or not _SAFE_VERSION_RE.match(rocm_version):
        return None, f"invalid rocm_version={rocm_version!r}"

    build_date = str(doc.build_date or "").strip()
    if not re.match(r"^\d{8}$", build_date):
        return None, f"invalid build_date={build_date!r}"

    therock_commit = str(doc.therock_commit or "").strip()
    if therock_commit and not _SAFE_COMMIT_RE.match(therock_commit):
        return None, f"invalid therock_commit={therock_commit!r}"

    plat = doc.platform(platform_name)
    if plat is None:
        return None, f"missing summary.{platform_name}"

    build_status = plat.pipeline_build_status("rocm")
    if build_status != read_status_json.Status.success:
        return None, f"rocm.build.status={build_status!r}"

    wheels_url = _validate_artifact_url(plat.url("wheels")) or ""
    tarballs_url = _validate_artifact_url(plat.url("tarballs")) or ""
    if artifact == "wheels" and not wheels_url:
        return None, f"missing or disallowed summary.{platform_name}.urls.wheels"
    if artifact == "tarballs" and not tarballs_url:
        return None, f"missing or disallowed summary.{platform_name}.urls.tarballs"

    if requested_arch.lower() == "multiarch":
        return (
            QuartzSelection(
                rocm_version=rocm_version,
                wheels_url=wheels_url,
                tarballs_url=tarballs_url,
                build_date=build_date,
                therock_commit=therock_commit,
                quartz_arch="multiarch",
                test_status="multiarch",
            ),
            "multiarch",
        )

    archs = plat.architectures
    if not isinstance(archs, list):
        return None, f"missing summary.{platform_name}.architectures"
    arch_lookup = {a.lower(): a for a in archs if isinstance(a, str)}
    canonical_arch = arch_lookup.get(requested_arch.lower())
    if canonical_arch is None:
        return (
            None,
            f"arch {requested_arch!r} not in summary.{platform_name}.architectures",
        )

    test_status = _extract_test_status(doc, platform_name, canonical_arch)
    return (
        QuartzSelection(
            rocm_version=rocm_version,
            wheels_url=wheels_url,
            tarballs_url=tarballs_url,
            build_date=build_date,
            therock_commit=therock_commit,
            quartz_arch=canonical_arch,
            test_status=test_status,
        ),
        f"rocm.build=success (rocm.test={test_status})",
    )


def resolve_quartz_rocm(
    *,
    platform_name: str,
    gpu_target: str,
    artifact: str = "wheels",
    max_age_days: int = DEFAULT_MAX_AGE_DAYS,
    base_url: str = QUARTZ_NIGHTLY_BASE_URL,
    loader: Optional[Callable[[str], Optional[read_status_json.StatusDocument]]] = None,
) -> QuartzSelection:
    """Resolve the newest build-passing ROCm nightly from Quartz."""
    if platform_name not in ("linux", "windows"):
        raise QuartzResolutionError(
            f"Unsupported platform {platform_name!r}; expected 'linux' or 'windows'"
        )
    if artifact not in ("wheels", "tarballs"):
        raise QuartzResolutionError(
            f"Unsupported artifact {artifact!r}; expected 'wheels' or 'tarballs'"
        )
    if max_age_days < 1:
        raise QuartzResolutionError(f"max_age_days must be >= 1, got {max_age_days}")

    load_doc = loader or _load_status_with_retries
    base = base_url.rstrip("/") + "/"
    latest_url = urllib.parse.urljoin(base, "latest.json")
    try:
        latest_doc = load_doc(latest_url)
    except read_status_json.UnsupportedSchemaError as exc:
        raise QuartzResolutionError(str(exc)) from exc
    if latest_doc is None:
        raise QuartzResolutionError(f"Quartz pointer not found at {latest_url}")

    build_date_str = str(latest_doc.build_date or "").strip()
    try:
        latest_date = datetime.datetime.strptime(build_date_str, "%Y%m%d").date()
    except ValueError as exc:
        raise QuartzResolutionError(
            f"Invalid build_date {build_date_str!r} in {latest_url}"
        ) from exc

    requested_arch = gpu_target_to_quartz_arch(gpu_target)
    diagnostics: list[str] = []
    warnings: list[str] = []

    # Check the latest.json document first (offset 0), then walk back prior days.
    selection, reason = _evaluate_document(
        latest_doc,
        platform_name=platform_name,
        requested_arch=requested_arch,
        artifact=artifact,
    )
    if selection is not None:
        return selection
    diagnostics.append(f"{build_date_str}: {reason}")

    for offset in range(1, max_age_days):
        day = (latest_date - datetime.timedelta(days=offset)).strftime("%Y%m%d")
        status_url = urllib.parse.urljoin(base, f"{day}/status.json")
        try:
            doc = load_doc(status_url)
        except read_status_json.UnsupportedSchemaError as exc:
            raise QuartzResolutionError(str(exc)) from exc
        except QuartzResolutionError as exc:
            msg = (
                f"Failed to fetch Quartz status for {day} ({exc}); continuing lookback."
            )
            warnings.append(msg)
            diagnostics.append(f"{day}: fetch error ({exc})")
            continue
        if doc is None:
            diagnostics.append(f"{day}: missing status.json")
            continue

        selection, reason = _evaluate_document(
            doc,
            platform_name=platform_name,
            requested_arch=requested_arch,
            artifact=artifact,
        )
        if selection is not None:
            return QuartzSelection(
                rocm_version=selection.rocm_version,
                wheels_url=selection.wheels_url,
                tarballs_url=selection.tarballs_url,
                build_date=selection.build_date,
                therock_commit=selection.therock_commit,
                quartz_arch=selection.quartz_arch,
                test_status=selection.test_status,
                warnings=tuple(warnings),
            )
        diagnostics.append(f"{day}: {reason}")

    summary_lines = "; ".join(diagnostics[:6])
    if len(diagnostics) > 6:
        summary_lines += f"; ... ({len(diagnostics)} days checked)"
    raise QuartzResolutionError(
        f"No passing Quartz ROCm build found for {platform_name}/{requested_arch} "
        f"within {max_age_days} day(s) of {latest_date.isoformat()} ({summary_lines})"
    )


def _output_entries(selection: QuartzSelection, artifact: str) -> dict[str, str]:
    entries = {"ROCM_VERSION": selection.rocm_version}
    if artifact == "wheels" and selection.wheels_url:
        entries["ROCM_WHEELS_URL"] = selection.wheels_url
    elif artifact == "tarballs" and selection.tarballs_url:
        entries["ROCM_TARBALLS_URL"] = selection.tarballs_url
    return entries


def _write_github_env(
    env_path: Path, selection: QuartzSelection, artifact: str = "wheels"
) -> None:
    entries = _output_entries(selection, artifact)
    for key, value in entries.items():
        if "\n" in value or "\r" in value:
            raise QuartzResolutionError(f"Refusing to write multiline value for {key}")
    with env_path.open("a", encoding="utf-8") as fh:
        for key, value in entries.items():
            fh.write(f"{key}={value}\n")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--platform",
        required=True,
        choices=("linux", "windows"),
        help="Target OS platform in Quartz status.json",
    )
    parser.add_argument(
        "--gpu-target",
        required=True,
        help="GPU target, Quartz family, or 'multiarch' (e.g. gfx942, gfx1151, gfx94X-dcgpu)",
    )
    parser.add_argument(
        "--artifact",
        default="wheels",
        choices=("wheels", "tarballs"),
        help="Required published artifact URL in Quartz summary.<platform>.urls (default: wheels)",
    )
    parser.add_argument(
        "--max-age-days",
        type=int,
        default=DEFAULT_MAX_AGE_DAYS,
        help=f"Maximum lookback window in days from latest.json (default: {DEFAULT_MAX_AGE_DAYS})",
    )
    parser.add_argument(
        "--github-env",
        type=Path,
        help="Append ROCM_* variables to this GitHub Actions environment file",
    )
    parser.add_argument(
        "--version-only",
        action="store_true",
        help="Print only the resolved rocm_version to stdout",
    )
    args = parser.parse_args(argv)

    try:
        selection = resolve_quartz_rocm(
            platform_name=args.platform,
            gpu_target=args.gpu_target,
            artifact=args.artifact,
            max_age_days=args.max_age_days,
        )
    except QuartzResolutionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    for warn in selection.warnings:
        if os.environ.get("GITHUB_ACTIONS") == "true":
            print(f"::warning::{warn}", file=sys.stderr)
        else:
            print(f"WARNING: {warn}", file=sys.stderr)

    print(
        f"Quartz selected {selection.rocm_version} ({args.platform}/{selection.quartz_arch}, "
        f"rocm.build=success, rocm.test={selection.test_status}, "
        f"therock={selection.therock_commit[:12]})",
        file=sys.stderr,
    )

    if args.github_env:
        _write_github_env(args.github_env, selection, args.artifact)

    if args.version_only:
        print(selection.rocm_version)
    else:
        for key, value in _output_entries(selection, args.artifact).items():
            print(f"{key}={value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
