import os
import subprocess
from pathlib import Path

from .errors import HkpPackError
from .source_tree import SourceTree
from .variant import _hash_payload


def hip_source_relpath(rel_dir, source):
    """The compiled input's identity: its normalized path relative to the root.

    `source` alone is not an identity. Two descriptors in different child
    folders may both name `PointwiseAdd.cpp` and mean different files; keying on
    the bare name would collapse them onto one compiled .co and ship the first
    one's bytes for both. The root-relative path is what actually distinguishes
    the inputs.

    Flat layouts (`rel_dir == "."`) reduce to `source` unchanged.
    """
    return (Path(rel_dir) / source).as_posix().removeprefix("./")


def hip_variant_key(rel_source, build):
    """Stable input hash over (rel_source, build) for a hip variant.

    Drives both the toc_key and the intermediate .co filename. Two hip UKDs
    sharing rel_source+build (differing entry) hash identically and share one
    compiled .co; a different build hashes apart.

    `rel_source` is the root-relative source path from hip_source_relpath, not
    the authored `source` string — see there for why the bare name is unsafe.
    """
    payload = {"source": rel_source, "build": build}
    return _hash_payload(Path(rel_source).stem, payload)


def _hip_compile_command(
    compiler, source_path, arch, build, out_co, hip_path=None, device_lib_path=None
):
    cmd = [compiler, "--offload-device-only", "-x", "hip", f"--offload-arch={arch}"]
    if hip_path:
        cmd.append(f"--hip-path={hip_path}")
    if device_lib_path:
        cmd.append(f"--hip-device-lib-path={device_lib_path}")
    # hipcc defaulted to -O3 when no -O* flag was given. Preserve that default
    # so kernels compiled through the Python path match the old optimization level.
    authored_flags = list(build.get("flags") or [])
    if not any(f.startswith("-O") for f in authored_flags):
        cmd.append("-O3")
    for name, val in (build.get("defines") or {}).items():
        if isinstance(val, bool):
            val = "1" if val else "0"
        cmd.append(f"-D{name}={val}")
    cmd += authored_flags
    # Pin the compilation-unit id: clang++ otherwise defaults it to random, which
    # perturbs the __hip_cuid_ symbol so identical inputs emit different .co bytes
    # and an unstable sha256/provenance stamp. Appended after the authored build
    # flags so clang's last-flag-wins keeps this value; authored -fuse-cuid flags
    # are rejected in validation as well.
    cmd.append("-fuse-cuid=none")
    cmd += [str(source_path), "-o", str(out_co)]
    return cmd


def resolve_descriptor_file(source_root, rel_dir, name, label, where=None):
    """The file `name` a descriptor at `rel_dir` names, resolved and checked.

    Resolves `name` **relative to the descriptor that named it** --
    `source_root / rel_dir / name` -- and requires the result to be a file
    inside the root. `label` names the field in the messages ("source" for a
    hip UKD, "hsaco file" for an authored code object); `where`, when given,
    prefixes them with the descriptor.

    Resolution is descriptor-relative only, with no root-relative fallback. A
    fallback would fire exactly when the descriptor-local file is missing, so a
    typo in the name would stop being an error and instead bind silently to a
    same-named file elsewhere in the tree. Sharing one file between sibling
    folders stays expressible by saying so: `"../shared/Kernel.cpp"`. `..`
    segments collapse lexically before symlinks are followed, so a name means
    the same file on every platform. The resolved path must stay inside the
    root, or inside the extra root that holds the descriptor when `source_root`
    is a SourceTree.

    Missing file -> '<label> not found'; a path leaving the root -> '<label>
    escapes the source root'; a name the OS cannot resolve (NUL byte, over-long
    component) -> '<label> cannot be resolved'. All are hard errors, never
    skips.
    """
    prefix = f"{where}: " if where else ""
    base, local_dir = SourceTree.of(source_root).locate(rel_dir)
    root = base.resolve()
    try:
        path = Path(os.path.normpath(root / local_dir / name)).resolve()
        is_file = path.is_file()
    except (ValueError, OSError) as exc:
        raise HkpPackError(
            f"{prefix}{label} cannot be resolved: {name!r} "
            f"(from {Path(rel_dir).as_posix()}): {exc}"
        ) from exc
    if not path.is_relative_to(root):
        raise HkpPackError(
            f"{prefix}{label} escapes the source root: {name} "
            f"(from {Path(rel_dir).as_posix()}, resolved to {path})"
        )
    if not is_file:
        raise HkpPackError(
            f"{prefix}{label} not found: {name} (looked for {path}, "
            f"resolved relative to descriptor folder {Path(rel_dir).as_posix()})"
        )
    return path


def compile_hip_variant(
    hip_compiler,
    source_root,
    rel_dir,
    source,
    build,
    arch,
    out_dir,
    hip_path=None,
    device_lib_path=None,
):
    """Compile one (source, build) variant for one arch into out_dir.

    Resolves `source` through resolve_descriptor_file -- relative to the
    descriptor that named it, with no fallback -- and names the .co after
    hip_variant_key.

    Missing source -> 'source not found'; a non-zero compile -> 'compile failed'.
    Both are hard errors, never skips.
    """
    source_path = resolve_descriptor_file(source_root, rel_dir, source, "source")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_co = (
        out_dir / f"{hip_variant_key(hip_source_relpath(rel_dir, source), build)}.co"
    )

    cmd = _hip_compile_command(
        hip_compiler, source_path, arch, build, out_co, hip_path, device_lib_path
    )
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not out_co.is_file():
        raise HkpPackError(
            f"compile failed for {source} @ {arch} (exit {proc.returncode}): "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    return out_co
