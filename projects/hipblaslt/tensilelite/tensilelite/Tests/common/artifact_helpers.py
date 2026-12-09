################################################################################
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
################################################################################

"""Artifact compression and extraction helpers.

These utilities are pytest-independent and can be used from standalone scripts.
"""

import ast
import contextlib
import os
import shutil
import subprocess
import tarfile
import warnings
from contextlib import contextmanager


_TESTS_ROOT_DIR = os.path.dirname(os.path.dirname(__file__))


def timing_requested(tensile_args):
    """Whether ``tensile_args`` turn on ``TimingInstrumentation``.

    Follows Tensile's rule: every ``--global-parameters`` takes the ``key=value`` words up to the
    next option, they are applied in order, and the last value of a key wins.
    """
    enabled = False
    in_global = False
    for arg in tensile_args:
        if arg.startswith("-"):
            in_global = arg == "--global-parameters"
        elif in_global and "=" in arg:
            key, value = arg.split("=", 1)
            if key == "TimingInstrumentation":
                try:
                    # Tensile parses each value with ast.literal_eval and uses it as a flag.
                    enabled = bool(ast.literal_eval(value.strip()))
                except (ValueError, SyntaxError):
                    enabled = False  # Tensile rejects a value that is not a literal.
    return enabled


@contextmanager
def artifact_timing(category, tensile_args):
    """Time the block as ``category`` when ``tensile_args`` turn on TimingInstrumentation.

    The block runs outside the Tensile invocation (packing after it, extraction before it), so
    the record is printed right away in the TIMING:<category>:<ms> format analyze_timing.py reads.
    """
    enabled = timing_requested(tensile_args)
    if not enabled:
        yield
        return
    from tensilelite.Common.TimingInstrumentation import flush_timing_buffer, timing_context
    try:
        with timing_context(category, enabled=True):
            yield
    finally:
        flush_timing_buffer()


def artifact_name_for_config(config_path):
    """Derive a deterministic artifact name from a YAML config path.

    Stable across machines because the relative path under tensilelite/Tests/
    is identical in every checkout. E.g. common/gemm/fp16_tn.yaml ->
    common__gemm__fp16_tn.
    """
    relpath = os.path.relpath(config_path, _TESTS_ROOT_DIR)
    name = os.path.splitext(relpath)[0]
    return name.replace("/", "__").replace("\\", "__")


def _is_use_cache_file(relpath):
    """Return True if relpath (relative to output_dir) is needed for --use-cache.

    Whitelist:
    - caches/<hash>/cache.yaml
    - caches/<hash>/source/library/* (.co, .hsaco, .yaml)
    - Data/*.yaml

    Everything else is build-only intermediate output.
    """
    parts = relpath.replace(os.sep, "/").split("/")

    if parts[-1] == "cache.yaml" and "caches" in parts:
        return True

    try:
        source_idx = parts.index("source")
        if (source_idx + 1 < len(parts)
                and parts[source_idx + 1] == "library"
                and "caches" in parts):
            return True
    except ValueError:
        pass

    if len(parts) >= 2 and parts[-2] == "Data" and parts[-1].endswith(".yaml"):
        return True

    return False


# gzip level of the artifacts. tarfile's default (9) took 137.7 s to pack the 124 gfx942 common
# artifacts on one core for 397.9 MB; level 4 takes 25.7 s for 443.6 MB (+11.5%). Levels 5 / 6
# save only 25 / 40 MB more for 5.7 / 20 s more.
ARTIFACT_COMPRESSLEVEL = 4
ARTIFACT_ZSTD_LEVEL = 3
ARTIFACT_MAX_THREADS = 4
ARTIFACT_EXTENSIONS = (".tar.zst", ".tar.gz")
_TAR_BUFSIZE = 1024 * 1024


def _compression_threads():
    """Pick a bounded thread count for parallel artifact compression."""
    try:
        usable = len(os.sched_getaffinity(0))
    except AttributeError:
        usable = os.cpu_count() or 1
    return max(1, min(ARTIFACT_MAX_THREADS, usable))


def _import_pyzstd():
    try:
        import pyzstd
        return pyzstd
    except ImportError:
        return None


def find_artifact(artifact_dir, name):
    """Locate a built artifact for ``name`` in ``artifact_dir`` (.tar.zst or .tar.gz)."""
    for ext in ARTIFACT_EXTENSIONS:
        candidate = os.path.join(artifact_dir, name + ext)
        if os.path.isfile(candidate):
            return candidate
    return None


def _collect_use_cache_files(output_dir, name):
    entries = []
    for root, _, files in os.walk(output_dir):
        for f in files:
            full_path = os.path.join(root, f)
            relpath = os.path.relpath(full_path, output_dir)
            if _is_use_cache_file(relpath):
                entries.append((full_path, os.path.join(name, relpath)))
    entries.sort(key=lambda item: item[1])
    return entries


def _write_tar_entries(tar, entries):
    for full_path, arcname in entries:
        tar.add(full_path, arcname=arcname)


def _compress_with_pyzstd(pyzstd, artifact_path, entries, threads):
    option = {
        pyzstd.CParameter.compressionLevel: ARTIFACT_ZSTD_LEVEL,
        pyzstd.CParameter.nbWorkers: threads,
    }
    with pyzstd.ZstdFile(artifact_path, "wb", level_or_option=option) as zst:
        with tarfile.open(
            fileobj=zst, mode="w", copybufsize=_TAR_BUFSIZE
        ) as tar:
            _write_tar_entries(tar, entries)


def _compress_with_zstd_cli(zstd_bin, artifact_path, entries, threads):
    proc = subprocess.Popen(
        [
            zstd_bin,
            f"-{ARTIFACT_ZSTD_LEVEL}",
            f"-T{threads}",
            "-q",
            "-f",
            "-o",
            artifact_path,
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        with tarfile.open(
            fileobj=proc.stdin, mode="w|", bufsize=_TAR_BUFSIZE, copybufsize=_TAR_BUFSIZE
        ) as tar:
            _write_tar_entries(tar, entries)
    finally:
        if proc.stdin is not None and not proc.stdin.closed:
            proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    if proc.stderr is not None:
        proc.stderr.close()
    if proc.wait() != 0:
        raise RuntimeError(f"zstd compression failed for '{artifact_path}': {stderr.strip()}")


def _compress_with_pigz_cli(pigz_bin, artifact_path, entries, threads):
    with open(artifact_path, "wb") as fout:
        proc = subprocess.Popen(
            [pigz_bin, f"-{ARTIFACT_COMPRESSLEVEL}", "-p", str(threads)],
            stdin=subprocess.PIPE,
            stdout=fout,
            stderr=subprocess.PIPE,
        )
        try:
            with tarfile.open(
                fileobj=proc.stdin, mode="w|", bufsize=_TAR_BUFSIZE, copybufsize=_TAR_BUFSIZE
            ) as tar:
                _write_tar_entries(tar, entries)
        finally:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.stderr is not None:
            proc.stderr.close()
        if proc.wait() != 0:
            raise RuntimeError(f"pigz compression failed for '{artifact_path}': {stderr.strip()}")


def _compress_with_stdlib_gzip(artifact_path, entries):
    with tarfile.open(
        artifact_path, "w:gz", compresslevel=ARTIFACT_COMPRESSLEVEL, copybufsize=_TAR_BUFSIZE
    ) as tar:
        _write_tar_entries(tar, entries)


def compress_output(output_dir, dest_dir=None, name=None):
    """Compress only the files needed for --use-cache into a .tar.zst or .tar.gz artifact.

    Uses pyzstd (.tar.zst) first, falling back to the zstd CLI (.tar.zst),
    pigz (.tar.gz), and finally stdlib gzip (.tar.gz).

    Excludes build-only intermediates (assembly .s/.o files, headers, build_tmp)
    which typically account for ~88% of the output directory size.

    Args:
        output_dir: The directory to compress.
        dest_dir: Where to write the artifact. Defaults to the parent of output_dir.
        name: Base name for the artifact file (without extension).
            Defaults to the basename of output_dir.

    Returns:
        Path to the created artifact (.tar.zst or .tar.gz).
    """
    if dest_dir is None:
        dest_dir = os.path.dirname(output_dir)
    if name is None:
        name = os.path.basename(output_dir)

    os.makedirs(dest_dir, exist_ok=True)
    entries = _collect_use_cache_files(output_dir, name)
    threads = _compression_threads()

    pyzstd = _import_pyzstd()
    zstd_bin = None if pyzstd is not None else shutil.which("zstd")
    pigz_bin = None if (pyzstd is not None or zstd_bin is not None) else shutil.which("pigz")

    if pyzstd is not None or zstd_bin is not None:
        chosen_ext = ".tar.zst"
    else:
        chosen_ext = ".tar.gz"
    artifact_path = os.path.join(dest_dir, name + chosen_ext)

    try:
        if pyzstd is not None:
            _compress_with_pyzstd(pyzstd, artifact_path, entries, threads)
        elif zstd_bin is not None:
            _compress_with_zstd_cli(zstd_bin, artifact_path, entries, threads)
        elif pigz_bin is not None:
            _compress_with_pigz_cli(pigz_bin, artifact_path, entries, threads)
        else:
            _compress_with_stdlib_gzip(artifact_path, entries)
    except Exception:
        with contextlib.suppress(OSError):
            os.remove(artifact_path)
        raise

    for ext in ARTIFACT_EXTENSIONS:
        if ext != chosen_ext:
            with contextlib.suppress(FileNotFoundError):
                os.remove(os.path.join(dest_dir, name + ext))

    if not entries:
        warnings.warn(
            f"compress_output produced an empty archive for '{output_dir}'. "
            f"No files matched the use-cache whitelist.",
            stacklevel=2,
        )

    return artifact_path


def _safe_extractall(tar, dest):
    """Extract with tarfile's data_filter when available, manual validation otherwise.

    Defense-in-depth — archives are self-generated.
    """
    if hasattr(tarfile, "data_filter"):
        tar.extractall(path=dest, filter="data")
    else:
        dest_real = os.path.realpath(dest)
        for member in tar:
            member_path = os.path.realpath(os.path.join(dest, member.name))
            if not member_path.startswith(dest_real + os.sep) and member_path != dest_real:
                raise ValueError(
                    f"Path traversal detected in tar member: {member.name}")
            if member.issym() or member.islnk():
                raise ValueError(
                    f"Symlinks/hardlinks not permitted in artifacts: {member.name}")
            tar.extract(member, path=dest)


def extract_artifact(artifact_path, dest_dir):
    """Extract a .tar.zst or .tar.gz artifact whose single top-level directory becomes dest_dir."""
    parent = os.path.dirname(dest_dir)
    os.makedirs(parent, exist_ok=True)
    if str(artifact_path).endswith(".tar.zst"):
        pyzstd = _import_pyzstd()
        if pyzstd is not None:
            with pyzstd.ZstdFile(artifact_path, "rb") as zst:
                with tarfile.open(
                    fileobj=zst, mode="r|", bufsize=_TAR_BUFSIZE, copybufsize=_TAR_BUFSIZE
                ) as tar:
                    _safe_extractall(tar, parent)
        else:
            zstd_bin = shutil.which("zstd")
            if zstd_bin is None:
                raise RuntimeError(
                    f"Cannot extract zstd artifact '{artifact_path}': neither pyzstd nor zstd CLI is available."
                )
            proc = subprocess.Popen(
                [zstd_bin, "-dc", str(artifact_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                with tarfile.open(
                    fileobj=proc.stdout, mode="r|", bufsize=_TAR_BUFSIZE, copybufsize=_TAR_BUFSIZE
                ) as tar:
                    _safe_extractall(tar, parent)
            finally:
                if proc.stdout is not None and not proc.stdout.closed:
                    proc.stdout.close()
            stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            if proc.stderr is not None:
                proc.stderr.close()
            if proc.wait() != 0:
                raise RuntimeError(f"zstd extraction failed for '{artifact_path}': {stderr.strip()}")
    else:
        with tarfile.open(artifact_path, "r:gz", copybufsize=_TAR_BUFSIZE) as tar:
            _safe_extractall(tar, parent)
    if not os.path.isdir(dest_dir):
        actual = os.listdir(parent)
        raise FileNotFoundError(
            f"Expected directory '{os.path.basename(dest_dir)}' after "
            f"extracting '{artifact_path}', but found: {actual}")

    for dirpath, _, filenames in os.walk(dest_dir):
        for f in filenames:
            relpath = os.path.relpath(os.path.join(dirpath, f), dest_dir)
            if not _is_use_cache_file(relpath):
                raise ValueError(
                    f"Unexpected file in artifact '{artifact_path}': {relpath}")

    code_object_exts = (".co", ".hsaco")
    has_code_objects = any(
        f.endswith(code_object_exts)
        for dirpath, _, filenames in os.walk(dest_dir)
        for f in filenames
    )
    if not has_code_objects:
        warnings.warn(
            f"Extracted artifact '{artifact_path}' contains no code object "
            f"files ({', '.join(code_object_exts)}). The _is_use_cache_file "
            f"whitelist may be out of sync with the TensileLite output layout.",
            stacklevel=2,
        )

    return dest_dir
