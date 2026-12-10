import hashlib
import os
import subprocess
from pathlib import Path

from .agreement import digest
from .errors import HkpPackError
from .source_tree import SourceTree
from .variant import _hash_payload

#: The target name the dependency file names; only its prerequisites are read.
_DEPENDENCY_TARGET = "target"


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


def _hip_compile_options(arch, build):
    """What a hip compile asks of the compiler, without the toolchain, the input or the
    output: the offload mode, the arch, the optimisation level, the defines and the
    authored flags, in command-line order. `code_object_identity` digests these."""
    cmd = ["--offload-device-only", "-x", "hip", f"--offload-arch={arch}"]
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
    return cmd


def _hip_compile_command(
    compiler,
    source_path,
    arch,
    build,
    out_co,
    hip_path=None,
    device_lib_path=None,
    dependency_file=None,
):
    """The clang++ command compiling one hip variant.

    `hip_path` and `device_lib_path` locate the toolchain and are no part of
    `_hip_compile_options`. With `dependency_file`, clang also writes the user headers
    the source includes there: `-MMD -MF` are ignored under `--offload-device-only`, so
    the request goes to the device compile itself through `-Xclang`.
    """
    options = _hip_compile_options(arch, build)
    toolchain = []
    if hip_path:
        toolchain.append(f"--hip-path={hip_path}")
    if device_lib_path:
        toolchain.append(f"--hip-device-lib-path={device_lib_path}")
    cmd = [compiler, *options[:4], *toolchain, *options[4:]]
    if dependency_file is not None:
        cmd += ["-Xclang", "-dependency-file", "-Xclang", str(dependency_file)]
        cmd += ["-Xclang", "-MT", "-Xclang", _DEPENDENCY_TARGET]
    cmd += [str(source_path), "-o", str(out_co)]
    return cmd


def read_dependency_file(path):
    """The prerequisites a Makefile-style dependency file lists, in order.

    Reads the one rule clang writes (`target: a \\<newline> b ...`): continuation
    lines are joined and a backslash-escaped space stays part of its path.
    """
    text = Path(path).read_text(encoding="utf-8").replace("\\\r\n", " ")
    text = text.replace("\\\n", " ")
    _target, sep, rest = text.partition(":")
    if not sep:
        raise HkpPackError(f"dependency file {path} names no rule")
    files = []
    current = ""
    index = 0
    while index < len(rest):
        char = rest[index]
        if char == "\\" and index + 1 < len(rest) and rest[index + 1] == " ":
            current += " "
            index += 2
            continue
        if char.isspace():
            if current:
                files.append(current)
                current = ""
        else:
            current += char
        index += 1
    if current:
        files.append(current)
    return files


def _file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_object_identity(options, source_sha256, header_sha256s):
    """A compiler-independent digest of what a hip code object is compiled from.

    The hip counterpart of `rocke_compile.code_object_identity`: the compile options
    (`_hip_compile_options`, which carry the arch), the source's bytes and the bytes of
    every user header it includes. A compiler bump only rebuilds the bytes: it moves
    the code object's sha256 and keeps this, which the selector revision hashes in its
    place. The toolchain's own headers (`hip/hip_runtime.h`) are system headers the
    dependency file leaves out, so a HIP update leaves it unchanged too. Paths are no
    part of it, so moving a source or a header keeps it; an authored `-I` flag naming an
    absolute directory is part of the options, and ties it to that directory.
    """
    return digest(
        {
            "options": list(options),
            "source": source_sha256,
            # Sorted and de-duplicated: the source decides which headers it includes
            # and in what order, so their contents alone say what was compiled.
            "headers": sorted(set(header_sha256s)),
        }
    )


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

    Returns `(code object, observations)`. The observations hold the object's
    `code_object_identity`, read off the same compile: clang writes the user
    headers the source includes to a dependency file beside the object, which is
    read and removed.

    Missing source -> 'source not found'; a non-zero compile -> 'compile failed';
    a compile that leaves no dependency file -> 'wrote no dependency file'. All are
    hard errors, never skips.
    """
    source_path = resolve_descriptor_file(source_root, rel_dir, source, "source")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_co = (
        out_dir / f"{hip_variant_key(hip_source_relpath(rel_dir, source), build)}.co"
    )
    dependency_file = out_co.with_suffix(".d")
    dependency_file.unlink(missing_ok=True)

    cmd = _hip_compile_command(
        hip_compiler,
        source_path,
        arch,
        build,
        out_co,
        hip_path,
        device_lib_path,
        dependency_file=dependency_file,
    )
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not out_co.is_file():
        raise HkpPackError(
            f"compile failed for {source} @ {arch} (exit {proc.returncode}): "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    if not dependency_file.is_file():
        raise HkpPackError(
            f"compile of {source} @ {arch} wrote no dependency file ({dependency_file}), "
            "so the headers it includes, and its code identity, are unknown"
        )
    try:
        included = read_dependency_file(dependency_file)
    finally:
        dependency_file.unlink(missing_ok=True)
    # Relative entries are relative to the compiler's working directory, the
    # packer's own; the source is named by its absolute path, so it is skipped.
    source_resolved = source_path.resolve()
    headers = [
        Path(entry).resolve()
        for entry in included
        if Path(entry).resolve() != source_resolved
    ]
    for header in headers:
        if not header.is_file():
            raise HkpPackError(
                f"compile of {source} @ {arch} names an included header that is no "
                f"file: {header}"
            )
    observations = {
        "code_object_identity": code_object_identity(
            _hip_compile_options(arch, build),
            _file_sha256(source_path),
            [_file_sha256(header) for header in headers],
        )
    }
    return out_co, observations
