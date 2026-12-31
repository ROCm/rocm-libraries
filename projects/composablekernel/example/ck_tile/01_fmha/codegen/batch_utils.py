# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Batch close sibling FMHA kernel blobs into shared TUs to cut compile time."""

import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Callable, List, Sequence, Tuple

DEFAULT_BATCH_SIZE = int(os.environ.get("CK_TILE_FMHA_BATCH_SIZE", "16"))

# Regex matching the top-level specialization line in generated fmha_fwd / fmha_bwd blobs
_SPEC_RE = re.compile(
    r"(?m)^template\s*<\s*>\s*\n([^\n]*\bfmha_(?:fwd|bwd)[a-z0-9_]*<)"
)


def _strip_arch_guard(lines: List[str]) -> Tuple[List[str], List[str], List[str], List[str]]:
    """Separate preamble (everything through the last #include), outer #if/#endif arch guard, and inner body."""
    last_inc = -1
    for idx, line in enumerate(lines):
        if line.strip().startswith("#include"):
            last_inc = idx

    preamble = lines[: last_inc + 1] if last_inc >= 0 else []
    rem = lines[last_inc + 1 :]
    while rem and rem[0].strip() == "":
        rem.pop(0)
    while rem and rem[-1].strip() == "":
        rem.pop()

    guard_open: List[str] = []
    guard_close: List[str] = []
    if (
        len(rem) >= 2
        and rem[0].strip().startswith("#if")
        and rem[-1].strip().startswith("#endif")
    ):
        guard_open = [rem[0]]
        guard_close = [rem[-1]]
        body = rem[1:-1]
    else:
        body = rem

    return preamble, guard_open, guard_close, body


def _wrap_sibling(idx: int, filename: str, body_lines: List[str]) -> str:
    code = "\n".join(body_lines)
    m = _SPEC_RE.search(code)
    if not m:
        # Fallback: no template<> specialization found, emit verbatim inside anonymous block
        return f"// === sibling {idx}: {filename} ===\n{code}\n"

    decls = code[: m.start()]
    func = code[m.start() :]
    # Qualify `<*trait*` in specialization signatures with `sib_{idx}::`
    func = re.sub(r"<\s*([a-z0-9_]*trait(?:_[0-9]+)?)\s*([,>])", rf"<sib_{idx}::\1\2", func)
    # Inject `using namespace sib_{idx};` right after each specialization's opening `{`
    func = re.sub(r"(\)\s*\n?\s*\{)", rf"\1\n    using namespace sib_{idx};", func)
    return (
        f"// === sibling {idx}: {filename} ===\n"
        f"namespace sib_{idx} {{\n{decls}\n}} // namespace sib_{idx}\n"
        f"{func}\n"
    )


def _flag_bucket_for_filename(filename: str) -> str:
    """Bucket key ensuring all siblings in one TU share identical CMake per-file flags."""
    # Extract arch suffix (_gfx9.cpp, _gfx950.cpp, _gfx125.cpp, etc.)
    m_arch = re.search(r"_(gfx[0-9a-z]+)\.cpp$", filename)
    arch = m_arch.group(1) if m_arch else "generic"
    # Extract head dim and dtype prefix (e.g. fmha_fwd_d128_bf16)
    m_pre = re.match(r"^(fmha_[a-z0-9_]+?_d[0-9]+_[a-z0-9]+)_", filename)
    prefix = m_pre.group(1) if m_pre else filename.split("_")[0]
    # Preserve gfx125 per-file CMake flag regexes from fmha_fwd_source_flags.cmake
    flags = []
    for tok in (
        "_qr_hpad_",
        "_qr_tdm_fp8_sched_",
        "_qr_tdm_sched_",
        "_qr_tdm_pingpong_",
        "_qr_tdm_vr_",
        "_qr_tdm_vc_",
        "_mx_",
        "_blockscale_",
        "_nlse",
        "_lse",
        "_ndeterministic_",
        "_maxq0_",
        "_dmaxq32_",
    ):
        if tok in filename:
            flags.append(tok)
    return f"{prefix}|{arch}|{''.join(flags)}"


# Keep the gfx1250 backward instances with per-file scheduling flags separate.
_PER_FILE_FLAG_RE = re.compile(
    r"^fmha_bwd_d128_bf16_(batch|group)_.*_maxq0_tdm_npad_nbias_ndbias_(nmask|mask)"
    r"_ndropout_ndeterministic_(ntrload|ntl)_gfx125\.cpp$"
)


def make_batched_filename(first_filename: str, batch_idx: int) -> str:
    """Derive a batched filename that preserves prefix and _gfx*.cpp suffix for CMake regexes."""
    m = re.search(r"(_gfx[0-9a-z]+)\.cpp$", first_filename)
    if m:
        stem = first_filename[: m.start()]
        return f"{stem}_b{batch_idx}{m.group(1)}.cpp"
    stem = first_filename[:-4] if first_filename.endswith(".cpp") else first_filename
    return f"{stem}_b{batch_idx}.cpp"


def group_kernels(
    kernels: Sequence,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> List[Tuple[str, List]]:
    """Group kernels into (batched_filename, [kernel, ...]) chunks of at most batch_size."""
    if batch_size <= 1:
        return [(k.filename, [k]) for k in kernels]

    out: List[Tuple[str, List]] = []
    buckets = defaultdict(list)
    bucket_order: List[str] = []
    for k in kernels:
        if _PER_FILE_FLAG_RE.match(k.filename):
            out.append((k.filename, [k]))
            continue
        key = _flag_bucket_for_filename(k.filename)
        if key not in buckets:
            bucket_order.append(key)
        buckets[key].append(k)

    for key in bucket_order:
        items = buckets[key]
        for b_idx, start in enumerate(range(0, len(items), batch_size)):
            chunk = items[start : start + batch_size]
            if len(chunk) == 1:
                out.append((chunk[0].filename, chunk))
            else:
                out.append((make_batched_filename(chunk[0].filename, b_idx), chunk))
    return out


def combine_templates(chunk: Sequence, get_text: Callable) -> str:
    """Combine a chunk of sibling kernels into one C++ TU string."""
    if len(chunk) == 1:
        return get_text(chunk[0])

    preamble: List[str] = []
    guard_open: List[str] = []
    guard_close: List[str] = []
    wrapped: List[str] = []

    for i, k in enumerate(chunk):
        pre, g_open, g_close, body = _strip_arch_guard(get_text(k).splitlines())
        if i == 0:
            preamble = pre
            guard_open = g_open
            guard_close = g_close
        wrapped.append(_wrap_sibling(i, k.filename, body))

    parts = [
        "// SPDX-License-Identifier: MIT",
        "// Auto-generated batched FMHA TU",
        *preamble,
        "",
        *guard_open,
        *wrapped,
        *guard_close,
        "",
    ]
    return "\n".join(parts)
