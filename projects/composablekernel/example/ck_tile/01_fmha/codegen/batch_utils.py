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


def _strip_arch_guard(lines: List[str]) -> Tuple[List[str], List[str], List[str]]:
    """Separate leading #include lines, outer #if/#endif arch guard, and inner body."""
    includes: List[str] = []
    body: List[str] = []
    guard_open: List[str] = []
    guard_close: List[str] = []

    i = 0
    n = len(lines)
    while i < n:
        s = lines[i].strip()
        if s.startswith("#include") or s.startswith("//") or s == "":
            if s.startswith("#include"):
                includes.append(lines[i])
            i += 1
            continue
        break

    # Check if the remaining block is wrapped in a single #if ... #endif arch guard
    rem = lines[i:]
    while rem and rem[-1].strip() == "":
        rem.pop()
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

    return includes, guard_open, guard_close, body


def _wrap_sibling(idx: int, filename: str, body_lines: List[str]) -> str:
    code = "\n".join(body_lines)
    m = _SPEC_RE.search(code)
    if not m:
        # Fallback: no template<> specialization found, emit verbatim inside anonymous block
        return f"// === sibling {idx}: {filename} ===\n{code}\n"

    decls = code[: m.start()]
    func = code[m.start() :]
    # Qualify `<trait,` or `<trait>` in the specialization signature with `sib_{idx}::trait`
    func = re.sub(r"<\s*trait\s*([,>])", rf"<sib_{idx}::trait\1", func, count=1)
    # Inject `using namespace sib_{idx};` right after the function's opening `{`
    func = re.sub(r"(\)\s*\n?\s*\{)", rf"\1\n    using namespace sib_{idx};", func, count=1)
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
        "_qr_tdm_fp8_sched_",
        "_qr_tdm_sched_",
        "_qr_tdm_pingpong_",
        "_qr_tdm_vr_",
        "_qr_tdm_vc_",
        "_mx_",
        "_blockscale_",
        "_nlse",
        "_lse",
    ):
        if tok in filename:
            flags.append(tok)
    return f"{prefix}|{arch}|{''.join(flags)}"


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

    buckets = defaultdict(list)
    bucket_order: List[str] = []
    for k in kernels:
        key = _flag_bucket_for_filename(k.filename)
        if key not in buckets:
            bucket_order.append(key)
        buckets[key].append(k)

    out: List[Tuple[str, List]] = []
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

    all_includes: List[str] = []
    seen_inc = set()
    guard_open: List[str] = []
    guard_close: List[str] = []
    wrapped: List[str] = []

    for i, k in enumerate(chunk):
        inc, g_open, g_close, body = _strip_arch_guard(get_text(k).splitlines())
        for line in inc:
            if line not in seen_inc:
                seen_inc.add(line)
                all_includes.append(line)
        if i == 0:
            guard_open = g_open
            guard_close = g_close
        wrapped.append(_wrap_sibling(i, k.filename, body))

    parts = [
        "// SPDX-License-Identifier: MIT",
        "// Auto-generated batched FMHA TU",
        *all_includes,
        "",
        *guard_open,
        *wrapped,
        *guard_close,
        "",
    ]
    return "\n".join(parts)
