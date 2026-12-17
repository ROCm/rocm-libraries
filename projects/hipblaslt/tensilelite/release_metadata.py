# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Single source of truth for TensileLite release metadata.

The build backend never looks for a ROCm installation. PEP 517 frontends
(pip, tox, build) isolate the backend from the caller's environment, so a
version read from ``ROCM_PATH`` or ``/opt/rocm`` there depends on the frontend
rather than on the build. A build with no explicit ROCm identity is a
development build and is labelled with the source commit instead.

Only TheRock's CMake build passes an identity (``TENSILELITE_ROCM_VERSION``),
and only one TheRock actually published: release, rc and nightly identities
become ``+rocm<identity>``, development identities ``+devrocm<identity>``.

CMake runs this file to give the native client the same values:

    release_metadata.py version [--rocm-identity X]  # the distribution version
    release_metadata.py source-revision  # complete revision, including dirty suffix, or "none"
    release_metadata.py metadata [--rocm-identity X]  # JSON: distribution_version and source_revision

The metadata command resolves the source revision once for both fields.
Build ROCm is resolved separately by the native build's metadata generator.
"""

from __future__ import annotations

import json
from email.parser import Parser
from pathlib import Path
import re
import runpy
import sys
from typing import Optional

_COMPONENT_RELEASE_RE = re.compile(r"^[0-9]+(?:\.[0-9]+){2}$")
_SOURCE_ROOT = Path(__file__).resolve().parent
_is_therock_package_version = runpy.run_path(
    str(_SOURCE_ROOT / "tensilelite" / "_build_rocm.py")
)["is_therock_package_version"]
_source_revision = runpy.run_path(
    str(_SOURCE_ROOT / "tensilelite" / "_source_revision.py")
)


def canonical_rocm_identity(value: str) -> str:
    """Validate a TheRock package version and preserve its ``+`` separator."""
    value = value.strip().lower()
    if not _is_therock_package_version(value):
        raise RuntimeError(
            "A ROCm identity must look like '7.2.4', '7.12.0rc1', '7.12.0a20261110' or "
            f"'7.12.0.dev0+<commit>'; got {value!r}"
        )
    return value


def component_version() -> str:
    value = (_SOURCE_ROOT / "VERSION").read_text(encoding="utf-8").strip()
    if not _COMPONENT_RELEASE_RE.fullmatch(value):
        raise RuntimeError(
            "TensileLite VERSION must contain an X.Y.Z release; " f"got {value!r}"
        )
    return value


def source_revision(root: Path = _SOURCE_ROOT) -> Optional[str]:
    return _source_revision["resolve"](root)


def render_build_info(revision: Optional[str]) -> str:
    return _source_revision["render_build_info"](revision)


def distribution_version(
    revision: Optional[str], rocm_identity: Optional[str] = None
) -> str:
    """Return the distribution version.

    With a ROCm identity: ``<component>+rocm<identity>`` or, for a development
    identity, ``<component>+devrocm<identity>``; the commit is then recorded only
    in ``_build_info.py``. Without one: ``<component>+g<sha>[.dirty]``, or the bare
    component when there is no revision either.
    """
    if rocm_identity:
        identity = canonical_rocm_identity(rocm_identity)
        tag = "devrocm" if ".dev" in identity.partition("+")[0] else "rocm"
        # A PEP 440 version can contain only one '+'; keep the original
        # separator in the metadata passed to the wheel backend.
        version = f"{component_version()}+{tag}{identity.replace('+', '.')}"
    else:
        version = _source_revision["distribution_version"](
            component_version(), revision
        )
    # A saved sdist owns both its source stamp and published distribution version.
    # Keep the backend and native/canonical metadata query on the same authority.
    pkg_info = _SOURCE_ROOT / "PKG-INFO"
    if not pkg_info.is_file():
        return version
    recorded = Parser().parsestr(pkg_info.read_text(encoding="utf-8"))["Version"]
    if not recorded:
        raise RuntimeError("The saved sdist PKG-INFO contains no Version")
    if rocm_identity and recorded != version:
        raise RuntimeError(
            f"TENSILELITE_ROCM_VERSION={rocm_identity} gives {version}, but this sdist was made "
            f"as {recorded}"
        )
    return recorded


def main(argv: list[str]) -> int:
    usage = (
        f"usage: {Path(sys.argv[0]).name} "
        "{version [--rocm-identity IDENTITY] | metadata [--rocm-identity IDENTITY] | source-revision}"
    )
    identity = None
    if (
        argv[:1] in (["version"], ["metadata"])
        and len(argv) == 3
        and argv[1] == "--rocm-identity"
    ):
        identity = argv[2] or None
        argv = argv[:1]
    if len(argv) != 1 or argv[0] not in ("version", "source-revision", "metadata"):
        print(usage, file=sys.stderr)
        return 2
    revision = source_revision()
    if argv[0] == "version":
        print(distribution_version(revision, identity))
    elif argv[0] == "metadata":
        metadata = {
            "distribution_version": distribution_version(revision, identity),
            "source_revision": revision or "none",
        }
        if identity:
            metadata["rocm_identity"] = canonical_rocm_identity(identity)
        print(json.dumps(metadata))
    else:
        print(revision or "none")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
