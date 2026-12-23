# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Build and compile the block kernels of one rocKE tree, without a device.

``export_arms`` runs in the tree whose ``rocke`` and ``kernels`` the process
imports and writes one code object and one LLVM IR file per kernel, with a
manifest. :func:`export_from_tree` does the same for another checkout (the
base of a comparison) in a subprocess that imports that checkout's ``rocke``
and ``kernels`` but this package's block builders, so both arms are built by
the same block code and differ only in the helpers under it.
:func:`base_worktree` gives such a checkout for a git revision, in a
temporary directory outside the repository.

Nothing here asks a device: an export is host work (builder, lowering, the
compiler library), so the timing process never compiles.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "MANIFEST",
    "base_worktree",
    "export_arms",
    "export_from_tree",
    "load_manifest",
    "rocke_root_of",
    "tree_identity",
]

MANIFEST = "manifest.json"
ROLES = ("block", "ceiling")

_PACKAGE_DIR = Path(__file__).resolve().parent
_PACKAGE = "benchmarks.common.conv_blocks"

# Run in a subprocess as ``python -c``: argv = rocke root of the tree to
# build from, this package's directory, then the export arguments. The tree's
# ``rocke`` and ``kernels`` come first on the path; this package is bound to
# its own directory by name, whether or not the tree has a copy of it.
_BOOTSTRAP = """
import importlib.util, sys
rocke_root, package_dir, package = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path[:0] = [rocke_root + "/platform/python", rocke_root + "/library"]
spec = importlib.util.spec_from_file_location(
    package, package_dir + "/__init__.py", submodule_search_locations=[package_dir]
)
module = importlib.util.module_from_spec(spec)
sys.modules[package] = module
spec.loader.exec_module(module)
from importlib import import_module
sys.exit(import_module(package + ".export").main(sys.argv[4:]))
"""


def rocke_root_of(path: Path | None = None) -> Path:
    """The ``rocke`` directory holding ``path`` (default: this package)."""
    here = (path or _PACKAGE_DIR).resolve()
    for parent in (here, *here.parents):
        if (parent / "platform" / "python" / "rocke").is_dir() and (
            parent / "library" / "kernels"
        ).is_dir():
            return parent
    raise FileNotFoundError(f"no rocke tree (platform/ and library/) above {here}")


def _git(root: Path, *args: str) -> str | None:
    git = shutil.which("git")
    if git is None:
        return None
    proc = subprocess.run(
        [git, "-C", str(root), *args], capture_output=True, text=True, check=False
    )
    return proc.stdout.strip() if proc.returncode == 0 else None


def _git_to_the_end(root: Path, *args: str) -> bool:
    """Run git and wait for it to finish even when the wait is interrupted
    (the interrupt is raised once git is done). Whether git succeeded.

    Killing ``git worktree add`` midway leaves its checkout process writing
    into the directory the cleanup is about to delete."""
    git = shutil.which("git")
    if git is None:
        return False
    proc = subprocess.Popen(
        [git, "-C", str(root), *args],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    pending: BaseException | None = None
    while True:
        try:
            proc.wait()
            break
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            pending = pending or exc
    if pending is not None:
        raise pending
    return proc.returncode == 0


def tree_identity(rocke_root: Path) -> dict[str, Any]:
    """The commit of the checkout holding ``rocke_root`` and whether the
    rocke tree has uncommitted changes (``None`` where git cannot tell)."""
    status = _git(rocke_root, "status", "--porcelain", "--", ".")
    return {
        "head": _git(rocke_root, "rev-parse", "HEAD"),
        "dirty": None if status is None else bool(status),
    }


def _imported_rocke_root() -> Path:
    """The rocke tree this process imports ``kernels`` from."""
    import kernels

    return rocke_root_of(Path(kernels.__file__).resolve().parent)


def export_arms(
    configs: Sequence[Any],
    blocks: Sequence[str],
    arch: str,
    out_dir: Path,
    roles: Sequence[str] = ROLES,
) -> dict[str, Any]:
    """Build and compile ``blocks`` for ``configs`` in the imported tree.

    Writes ``<label>/<kind>.hsaco`` and ``.ll`` under ``out_dir`` and a
    manifest listing every kernel with its status. A kernel the tree cannot
    build is recorded with the reason (``unsupported`` for a geometry a
    ceiling does not model, ``error`` otherwise); the export still succeeds.
    Kernels the C++ engine could not lower are said in one line on stderr
    and counted in the manifest, not warned about one by one.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    root = _imported_rocke_root()
    entries: list[dict[str, Any]] = []
    with _one_fallback_note() as fallbacks:
        _export_all(configs, blocks, arch, out_dir, roles, entries)
    manifest = {
        "arch": arch,
        "rocke_root": str(root),
        "tree": tree_identity(root),
        "entries": entries,
    }
    if fallbacks:
        manifest["cpp_fallbacks"] = {"count": len(fallbacks), "first": fallbacks[0]}
        reason = " ".join(fallbacks[0][1].split())
        reason = reason if len(reason) <= 240 else reason[:240] + " ..."
        print(
            f"conv_blocks: {len(fallbacks)} of the {len(entries)} kernels were "
            f"lowered by the Python engine, as the C++ engine could not (said "
            f"once for the export; the first reason: {reason})",
            file=sys.stderr,
            flush=True,
        )
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


@contextlib.contextmanager
def _one_fallback_note() -> Iterator[list[tuple[str, str]]]:
    """Silence the C++ engine's per-kernel fallback warning (one long line
    per kernel, dozens per run) inside the block; the list it gives is then
    filled with the ``(kernel, reason)`` fallbacks recorded inside, for one
    note. A tree whose ``rocke`` records none gives an empty list."""
    found: list[tuple[str, str]] = []
    try:
        from rocke.core.backend import cpp_fallbacks
    except ImportError:
        cpp_fallbacks = list
    before = len(cpp_fallbacks())
    previous = os.environ.get(_QUIET_FALLBACK)
    os.environ[_QUIET_FALLBACK] = "1"
    try:
        yield found
    finally:
        if previous is None:
            os.environ.pop(_QUIET_FALLBACK, None)
        else:
            os.environ[_QUIET_FALLBACK] = previous
        found.extend(cpp_fallbacks()[before:])


#: Silences ``rocke.core.backend``'s per-kernel fallback warning.
_QUIET_FALLBACK = "ROCKE_CPP_QUIET_FALLBACK"


def _export_all(
    configs: Sequence[Any],
    blocks: Sequence[str],
    arch: str,
    out_dir: Path,
    roles: Sequence[str],
    entries: list[dict[str, Any]],
) -> None:
    """The kernels of :func:`export_arms`, each exported into ``entries``."""
    from .block_kernels import BLOCKS
    from .config import geometry

    for config in configs:
        for block in blocks:
            for role in roles:
                definition = BLOCKS[block]
                kind = block if role == "block" else definition.ceiling_name
                # A ceiling with variants (the LDS floor's lane strides) is
                # exported once per variant; the run keeps the fastest.
                variants: dict[str, Any] = {"": None}
                if role == "ceiling" and definition.ceiling_variants is not None:
                    with contextlib.suppress(Exception):
                        variants = (
                            definition.ceiling_variants(geometry(config, arch))
                            or variants
                        )
                for tag, variant in variants.items():
                    entries.append(
                        _export_one(
                            definition, config, arch, role, kind, tag, variant, out_dir
                        )
                    )


def _export_one(
    definition: Any,
    config: Any,
    arch: str,
    role: str,
    kind: str,
    tag: str,
    variant: Any,
    out_dir: Path,
) -> dict[str, Any]:
    """Build and compile one kernel of :func:`export_arms`; its manifest entry."""
    from rocke import compile_kernel

    from .config import geometry

    entry: dict[str, Any] = {
        "block": definition.name,
        "label": config.label,
        "config": config.to_json(),
        "role": role,
        "kind": kind,
    }
    if tag:
        entry["variant"] = tag
    stem = f"{kind}_{tag}" if tag else kind
    try:
        geo = geometry(config, arch)
        if role == "block":
            kernel = definition.build(geo)
        elif variant is None:
            kernel = definition.build_ceiling(geo)
        else:
            kernel = definition.build_ceiling(geo, variant)
        artifact = compile_kernel(kernel, arch=arch)
    except NotImplementedError as exc:
        entry.update(status="unsupported", reason=str(exc))
    except Exception as exc:  # noqa: BLE001 - recorded per kernel
        entry.update(status="error", reason=f"{type(exc).__name__}: {exc}")
    else:
        sub = out_dir / config.label
        sub.mkdir(exist_ok=True)
        (sub / f"{stem}.hsaco").write_bytes(artifact.hsaco)
        (sub / f"{stem}.ll").write_text(artifact.llvm_text)
        entry.update(
            status="ok",
            kernel_name=artifact.kernel_name,
            signature=[{"name": p.name, "type": p.type.name} for p in kernel.params],
            ir_sha256=hashlib.sha256(artifact.llvm_text.encode()).hexdigest(),
            hsaco=f"{config.label}/{stem}.hsaco",
            llvm=f"{config.label}/{stem}.ll",
        )
    return entry


def load_manifest(out_dir: Path) -> dict[str, Any]:
    """Read back the manifest :func:`export_arms` wrote to ``out_dir``."""
    return json.loads((out_dir / MANIFEST).read_text())


def export_from_tree(
    rocke_root: Path,
    configs: Sequence[Any],
    blocks: Sequence[str],
    arch: str,
    out_dir: Path,
    roles: Sequence[str] = ("block",),
) -> dict[str, Any]:
    """:func:`export_arms` against the ``rocke`` and ``kernels`` of another
    checkout, in a subprocess (see the module docstring)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # No bytecode is written into the exported tree.
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    cmd = [
        sys.executable,
        "-c",
        _BOOTSTRAP,
        str(rocke_root),
        str(_PACKAGE_DIR),
        _PACKAGE,
        "--arch",
        arch,
        "--out",
        str(out_dir),
        "--roles",
        ",".join(roles),
        "--blocks",
        ",".join(blocks),
        "--configs",
        json.dumps([c.to_json() for c in configs]),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"block export from {rocke_root} failed (exit {proc.returncode}):\n"
            f"{proc.stderr[-4000:]}"
        )
    return load_manifest(out_dir)


@contextlib.contextmanager
def _terminate_raises() -> Iterator[None]:
    """SIGTERM raises ``SystemExit`` inside the block, so cleanup code runs.

    Python's default answer to SIGTERM ends the process at once, skipping
    every ``finally``. Only the main thread can install a handler; elsewhere
    the block runs unchanged."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def _raise(signum, _frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, _raise)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL if previous is None else previous)


@contextlib.contextmanager
def base_worktree(ref: str) -> Iterator[Path]:
    """A detached worktree of ``ref`` in a temporary directory outside the
    repository; yields its ``rocke`` directory and removes it afterwards,
    also when the process is interrupted or terminated (SIGTERM)."""
    here = rocke_root_of()
    top = _git(here, "rev-parse", "--show-toplevel")
    sha = _git(here, "rev-parse", "--verify", f"{ref}^{{commit}}")
    if top is None or sha is None:
        raise ValueError(f"cannot resolve git revision {ref!r} from {here}")
    rel = here.relative_to(Path(top).resolve())
    with _terminate_raises():
        tmp = Path(tempfile.mkdtemp(prefix="conv_blocks_base_"))
        tree = tmp / "tree"
        try:
            added = _git_to_the_end(
                Path(top), "worktree", "add", "--detach", str(tree), sha
            )
            if not added:
                raise RuntimeError(f"git worktree add failed for {ref!r} ({sha})")
            yield tree / rel
        finally:
            # Twice forced: a worktree whose ``add`` was interrupted is still
            # locked ("initializing"), and a single --force leaves it registered.
            _git(Path(top), "worktree", "remove", "--force", "--force", str(tree))
            shutil.rmtree(tmp, ignore_errors=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the export subprocess (and of the ``export`` command)."""
    from .config import config_from_record

    parser = argparse.ArgumentParser(prog="conv_blocks export")
    parser.add_argument("--arch", default="gfx950")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--roles", default=",".join(ROLES))
    parser.add_argument("--blocks", required=True)
    parser.add_argument("--configs", required=True, help="JSON list of records")
    args = parser.parse_args(argv)
    configs = [config_from_record(r) for r in json.loads(args.configs)]
    export_arms(
        configs, args.blocks.split(","), args.arch, args.out, args.roles.split(",")
    )
    return 0
