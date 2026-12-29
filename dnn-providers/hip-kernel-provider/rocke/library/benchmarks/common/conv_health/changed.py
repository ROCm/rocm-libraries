# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The instances a change touches: those whose COMGR input (IR, options) differs.

Each revision's rocKE tree is exported from git into a temporary folder under
the system temp dir (``git archive`` of the rocKE subtree: nothing is added to
the repository, not even a worktree record, and the folder is removed
afterwards), and the collector of *this* tree (:mod:`.collect`, run as a
script by path) hashes the IR of every instance with that tree's packages on
the path. So an older revision needs no ``conv_health`` of its own. The
working tree, uncommitted edits included, stands for "head" unless a head
revision is named.
"""

from __future__ import annotations

import contextlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from . import collect as _collect
from .collect import read_report

#: The rocKE tree this file belongs to.
ROCKE_ROOT = Path(__file__).resolve().parents[4]


def _git(*args: str, cwd: Path, binary: bool = False):
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed: {out.stderr.decode(errors='replace').strip()}"
        )
    return out.stdout if binary else out.stdout.decode().strip()


def _extract_tree(tar: tarfile.TarFile, into: Path) -> None:
    """Extract the files and folders of ``tar`` under ``into`` and nothing
    else: a member that would land outside it raises ``ValueError``; a link or
    a device is skipped (never created), as the collector reads only files. The
    archive is this repository's own ``git archive``; the check costs nothing
    and holds whatever the archive contains."""
    root = into.resolve()
    for member in tar.getmembers():
        target = (root / member.name).resolve()
        if target != root and root not in target.parents:
            raise ValueError(f"archive member leaves the export folder: {member.name}")
        if member.isdir():
            target.mkdir(parents=True, exist_ok=True)
        elif member.isfile():
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            assert source is not None
            with source, target.open("wb") as out:
                shutil.copyfileobj(source, out)
        # Links and special files are not part of what the collector reads.


@contextlib.contextmanager
def exported_tree(ref: str | None, *, rocke_root: Path = ROCKE_ROOT) -> Iterator[Path]:
    """The rocKE tree of ``ref`` in a temporary folder (removed on exit), or
    the working tree itself for ``ref=None``."""
    if ref is None:
        yield rocke_root
        return
    top = Path(_git("rev-parse", "--show-toplevel", cwd=rocke_root))
    rel = rocke_root.resolve().relative_to(top.resolve()).as_posix()
    commit = _git("rev-parse", "--verify", f"{ref}^{{commit}}", cwd=rocke_root)
    data = _git("archive", "--format=tar", commit, "--", rel, cwd=top, binary=True)
    with tempfile.TemporaryDirectory(prefix="conv_health_tree_") as tmp:
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            _extract_tree(tar, Path(tmp))
        yield Path(tmp) / rel


def collect_tree(
    root: Path,
    *,
    ir_only: bool,
    ids: Sequence[str] | None = None,
    jobs: int | None = None,
    output: Path,
) -> dict:
    """The report of the tree at ``root``, made by this tree's collector in a
    child process with ``root``'s packages on the path."""
    script = Path(_collect.__file__).resolve()
    cmd = [sys.executable]
    if sys.version_info >= (3, 11):
        cmd.append("-P")  # do not put the collector's own folder on the path
    cmd += [str(script), "--root", str(root), "-o", str(output)]
    if ir_only:
        cmd.append("--ir-only")
    if jobs:
        cmd += ["-j", str(jobs)]
    if ids is not None:
        id_file = output.with_suffix(".ids")
        id_file.write_text("".join(f"{i}\n" for i in ids), encoding="utf-8")
        cmd += ["--ids", str(id_file)]
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.setdefault("ROCKE_CPP_QUIET_FALLBACK", "1")
    child = subprocess.Popen(cmd, cwd=output.parent, env=env)
    try:
        returncode = child.wait()
    except BaseException:
        # Interrupted (Ctrl-C, or SIGTERM through collect.exit_on_sigterm):
        # the collector would go on writing into a folder about to be removed.
        child.terminate()
        try:
            child.wait(timeout=60)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        raise
    if returncode:
        raise subprocess.CalledProcessError(returncode, cmd)
    return read_report(output)


@dataclass(frozen=True)
class ChangedInstances:
    """Ids by how their IR moved between base and head."""

    changed: tuple[str, ...]
    added: tuple[str, ...]
    removed: tuple[str, ...]
    unchanged: int

    @property
    def touched(self) -> tuple[str, ...]:
        """What head must re-check: changed and added, sorted."""
        return tuple(sorted(self.changed + self.added))


def compare_ir(base: Mapping, head: Mapping) -> ChangedInstances:
    bi, hi = base["instances"], head["instances"]
    changed = tuple(
        sorted(
            i
            for i in set(bi) & set(hi)
            if bi[i].get("ir_sha256") != hi[i].get("ir_sha256")
            or bi[i].get("comgr_options") != hi[i].get("comgr_options")
            or bi[i]["status"] != hi[i]["status"]
        )
    )
    return ChangedInstances(
        changed=changed,
        added=tuple(sorted(set(hi) - set(bi))),
        removed=tuple(sorted(set(bi) - set(hi))),
        unchanged=len(set(bi) & set(hi)) - len(changed),
    )


def ir_reports(base: str, head: str | None, *, work: Path, jobs: int | None = None):
    """The IR-only reports of ``base`` and ``head``."""
    reports = []
    for side, ref in (("base", base), ("head", head)):
        with exported_tree(ref) as root:
            reports.append(
                collect_tree(
                    root, ir_only=True, jobs=jobs, output=work / f"{side}_ir.json"
                )
            )
    return reports[0], reports[1]


def full_reports(
    base: str,
    head: str | None,
    *,
    work: Path,
    base_ids: Sequence[str] | None,
    head_ids: Sequence[str] | None,
    jobs: int | None = None,
):
    """The full (compiled) reports of ``base`` and ``head``, of the given ids."""
    reports = []
    for side, ref, ids in (("base", base, base_ids), ("head", head, head_ids)):
        with exported_tree(ref) as root:
            reports.append(
                collect_tree(
                    root,
                    ir_only=False,
                    ids=ids,
                    jobs=jobs,
                    output=work / f"{side}_full.json",
                )
            )
    return reports[0], reports[1]
