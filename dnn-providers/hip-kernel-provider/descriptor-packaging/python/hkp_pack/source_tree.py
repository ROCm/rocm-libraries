# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The source root a pack reads, plus the extra roots mounted into it.

A pack reads one authored root. A build may also generate descriptor trees outside
it (the jitkc AOT catalogs) and mount each one at a folder of the root, as
`--extra-root <folder>=<dir>` says. A mounted tree packs exactly as if it were
copied to `<root>/<folder>`: its descriptors take `<folder>/...` as their `rel_dir`,
so the staged and installed trees place them there, and every file a descriptor
names resolves inside the tree that holds the descriptor.

Nothing is copied or linked: `locate` maps a `rel_dir` back to the directory on
disk, and `identity` maps a resolved file back to its root-relative spelling.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from .errors import HkpPackError

# Mirrors descriptors.KPACK_DIR_NAME, which imports from modules this one must not.
_KPACK_DIR_NAME = "kpack"
_ROOT = PurePosixPath(".")


def _contains(folder: PurePosixPath, rel: PurePosixPath) -> bool:
    return rel == folder or folder in rel.parents


@dataclass(frozen=True)
class SourceTree:
    """The authored root and its mounts, `((folder, directory), ...)`.

    Frozen and built from paths only, so it pickles into a compile worker.
    """

    root: Path
    mounts: tuple = ()

    @classmethod
    def of(cls, value) -> "SourceTree":
        """`value` itself when it is a SourceTree, else a tree with no mounts."""
        return value if isinstance(value, SourceTree) else cls(Path(value))

    @classmethod
    def mount(cls, root, extra_roots=()) -> "SourceTree":
        """The tree of `root` with each `(folder, directory)` of `extra_roots` mounted.

        `extra_roots` is a mapping or an iterable of pairs. A folder is a relative
        '/'-separated path with no '.', '..' or hidden segment, outside the reserved
        `kpack/` folder, naming no path the root already has and not nested in or
        around another mount. A directory must exist and lie outside the root, which
        the walk would otherwise read twice.
        """
        root = Path(root)
        pairs = extra_roots.items() if isinstance(extra_roots, dict) else extra_roots
        mounts = []
        for folder_text, directory in pairs:
            folder = _validated_folder(folder_text)
            directory = Path(directory)
            if not directory.is_dir():
                raise HkpPackError(f"extra root '{folder}' does not exist: {directory}")
            if directory.resolve().is_relative_to(root.resolve()):
                raise HkpPackError(
                    f"extra root '{folder}' ({directory}) lies inside the source root "
                    f"{root}, which already walks it"
                )
            for other, _ in mounts:
                if _contains(other, folder) or _contains(folder, other):
                    raise HkpPackError(
                        f"extra roots '{other}' and '{folder}' overlap; mount each "
                        "tree at its own folder"
                    )
            if (root / folder).exists():
                raise HkpPackError(
                    f"extra root '{folder}' collides with {root / folder}: the source "
                    "root already has that path, and a mount would hide it"
                )
            mounts.append((folder, directory))
        return cls(root, tuple(mounts))

    def __str__(self) -> str:
        return str(self.root)

    def bases(self):
        """`(folder, directory)` for the root (folder '.') and then each mount."""
        yield _ROOT, self.root
        yield from self.mounts

    def locate(self, rel_dir) -> tuple[Path, Path]:
        """`(directory, local rel_dir)`: the tree holding `rel_dir` and the path in it."""
        rel = PurePosixPath(Path(rel_dir).as_posix())
        for folder, directory in self.mounts:
            if _contains(folder, rel):
                return directory, Path(rel.relative_to(folder))
        return self.root, Path(rel)

    def identity(self, path: Path) -> str:
        """The root-relative spelling of `path`, a resolved file inside one tree.

        A mounted file reads `<folder>/<path in the mount>`, so its identity is
        the same on every machine and never names the build directory.
        """
        for folder, directory in self.mounts:
            base = Path(directory).resolve()
            if path.is_relative_to(base):
                return _join(folder, path.relative_to(base))
        if path.is_relative_to(self.root.resolve()):
            return _join(_ROOT, path.relative_to(self.root.resolve()))
        raise HkpPackError(f"{path} lies outside the source root and its extra roots")

    def rel_of(self, path) -> str:
        """The root-relative spelling of `path`, lexically, like `identity`."""
        path = Path(path)
        for folder, directory in self.mounts:
            if path.is_relative_to(directory):
                return _join(folder, path.relative_to(directory))
        if path.is_relative_to(self.root):
            return _join(_ROOT, path.relative_to(self.root))
        raise HkpPackError(f"{path} lies outside the source root and its extra roots")


def _join(folder, rel: Path) -> str:
    return (PurePosixPath(folder) / rel.as_posix()).as_posix()


def _validated_folder(text) -> PurePosixPath:
    if not isinstance(text, str) or not text:
        raise HkpPackError(f"extra root folder {text!r} must be a non-empty string")
    posix = text.replace("\\", "/")
    if posix.startswith("/") or PureWindowsPath(text).is_absolute():
        raise HkpPackError(
            f"extra root folder '{text}' must be relative to the source root"
        )
    parts = posix.split("/")
    for part in parts:
        if part in ("", ".", "..") or part.startswith("."):
            raise HkpPackError(
                f"extra root folder '{text}' has an empty, '.', '..' or hidden segment"
            )
    if parts[0].lower() == _KPACK_DIR_NAME:
        raise HkpPackError(
            f"extra root folder '{text}' lands in the reserved '{_KPACK_DIR_NAME}/' "
            "folder, where the per-arch archive is written"
        )
    return PurePosixPath(posix)


def parse_extra_root(text: str) -> tuple[str, str]:
    """One `--extra-root <folder>=<dir>` value. A folder holds no '=', a path may."""
    folder, sep, directory = text.partition("=")
    if not sep or not folder or not directory:
        raise HkpPackError(
            f"--extra-root {text!r} is not '<folder>=<dir>' with both halves non-empty"
        )
    return folder, directory
