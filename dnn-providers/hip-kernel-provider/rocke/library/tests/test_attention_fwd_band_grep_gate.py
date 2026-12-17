# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Grep gate: forward attention bodies take their mask from ``attention_band``.

Every forward family (gfx942 / gfx950 tiled 2D / 3D and 4-warp, dense,
``fmha_mfma``, the unified scalar kernels) and its C++ twin derives the causal,
window and right-bound keep rule from :mod:`rocke.helpers.attention_band`. This
offline check scans every forward attention source, found by glob so a new
attention file is covered without editing this test, for the shapes of inline
band math the bodies used to carry: a key compared against a row limit, a
diagonal minus key distance, and the legacy ``mask_mode`` predicates.

A hit fails unless ``ALLOWLIST`` (one code line) or ``DEFERRED_FILES`` (a whole
family outside the band, a follow-up) names it with a reason. An entry that no
longer matches anything fails too, so both lists only shrink.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

from rocke.assets import platform_root
from rocke.tests.lanes import SOURCE_TREE, skip_until

# Python sources, relative to the parent of each package's directory.
_PY_GLOBS = {
    "kernels": ("*/*attention*.py", "*/fmha*.py"),
    "rocke.helpers": ("*attention*.py",),
}

# C++ sources, relative to the platform root and to the library root (prefixed
# "library/"); both are absent from an install tree.
_LIBRARY_CPP_GLOBS = (
    "cpp/instances/*/*attention*.cpp",
    "cpp/instances/*/*attention*.hpp",
    "cpp/include/rocke/*attention*.h",
)
_CPP_GLOBS = (
    "cpp/instances/*/*attention*.cpp",
    "cpp/instances/*/fmha*.cpp",
    "cpp/helpers/*attention*.cpp",
    "cpp/include/rocke/*attention*.h",
    "cpp/include/rocke/*fmha*.h",
)

# The backward pass keeps its own BandEmitter path.
_EXCLUDED_WORDS = ("bwd",)

# Where the keep rule and the legacy predicates are defined, not used.
_DEFINITION_FILES = frozenset(
    {
        "rocke/helpers/attention_band.py",
        "rocke/helpers/attention.py",
        "cpp/helpers/attention_band.cpp",
        "cpp/helpers/attention.cpp",
        "cpp/include/rocke/helper_rocke.helpers.attention_band.h",
        "cpp/include/rocke/helper_rocke.helpers.attention.h",
    }
)

# Scanned files the gate must always see; a glob that misses one fails.
_REQUIRED = (
    "kernels/gfx942/attention_dense.py",
    "kernels/gfx942/attention_tiled_2d.py",
    "kernels/gfx950/attention_tiled_3d.py",
    "kernels/common/attention_unified.py",
    "kernels/common/fmha_mfma.py",
    "rocke/helpers/mfma_attention.py",
)
_REQUIRED_CPP = (
    "cpp/instances/gfx942/attention_gfx942_4warp_gqa.cpp",
    "cpp/instances/gfx950/attention_tiled_2d_kv_body_qk_softmax.cpp",
    "cpp/instances/common/fmha_mfma.cpp",
    "cpp/instances/common/attention_unified_2d.cpp",
    "library/cpp/instances/gfx950/attention_dense_grid_math.cpp",
)

_KEY = r"(?:col|key|k_pos|kpos|k_idx|k_col|kv_pos|kcol|ktok)\w*"
_LIMIT = r"(?:causal_lim|context_len|qpos|q_pos|query_pos|diag|DIAG|row_q_pos|q_tok)\w*"

PATTERNS = {
    # k <= limit (right bound) or k > floor (window): a key against a row limit,
    # as a builder call or as the C++ (DENSE_)OP(cmp_le, k, limit) macro form.
    "key-vs-limit": re.compile(
        r"(?:cmp_(?:le|gt)\(\s*(?:b,\s*)?|\b(?:DENSE_)?OP\(\s*cmp_(?:le|gt)\s*,\s*)"
        r"(?:" + _KEY + r"|k\b)\s*,"
    ),
    # (diagonal + q) - k: the window distance.
    "diag-minus-key": re.compile(
        r"(?:\b|_)sub\(\s*(?:b,\s*)?" + _LIMIT + r"\s*,\s*" + _KEY + r"\s*\)"
    ),
    # The mask_mode predicates of rocke.helpers.attention.
    "legacy-predicate": re.compile(
        r"(?:\b|rocke_)(?:apply_attention_mask|causal_mask|sliding_window_mask)\b"
    ),
}

_MASK_MODE_PATH = (
    "mask_mode path of the shared MFMA / WMMA body for the forward families "
    "outside the band (sparse, sage, varlen, paged prefill, WMMA); fmha_mfma "
    "passes a DenseBand on wave64"
)
_ST_THRESHOLD = (
    "transposed 32x32 mask: compares against the band's valid_tail, pre-offset "
    "per register (strength-reduced, not separate band math)"
)
_OUT_OF_SCOPE = "forward family not yet routed through the band (follow-up)"

# (file, pattern, stripped code line) -> reason.
ALLOWLIST = {
    (
        "rocke/helpers/mfma_attention.py",
        "legacy-predicate",
        "apply_attention_mask,",
    ): _MASK_MODE_PATH,
    (
        "rocke/helpers/mfma_attention.py",
        "legacy-predicate",
        "s_r_scaled = apply_attention_mask(",
    ): _MASK_MODE_PATH,
    (
        "rocke/helpers/wmma_attention.py",
        "legacy-predicate",
        "apply_attention_mask,",
    ): _MASK_MODE_PATH,
    (
        "rocke/helpers/wmma_attention.py",
        "legacy-predicate",
        "s_r = apply_attention_mask(",
    ): _MASK_MODE_PATH,
    (
        "cpp/helpers/mfma_attention.cpp",
        "legacy-predicate",
        "s_r_scaled = rocke_apply_attention_mask(b,",
    ): _MASK_MODE_PATH,
    (
        "cpp/helpers/mfma_attention.cpp",
        "legacy-predicate",
        "s_r = rocke_apply_attention_mask(b,",
    ): _MASK_MODE_PATH,
    (
        "kernels/gfx942/attention_tiled_2d.py",
        "key-vs-limit",
        "m_ok = b.cmp_le(col_abs_base, st_mask_thresh[reg])",
    ): _ST_THRESHOLD,
    (
        "kernels/gfx950/attention_tiled_2d.py",
        "key-vs-limit",
        "m_ok = b.cmp_le(col_abs_base, st_mask_thresh[reg])",
    ): _ST_THRESHOLD,
    (
        "cpp/instances/gfx942/attention_tiled_2d_kv_body_qk_softmax.cpp",
        "key-vs-limit",
        "m_ok = rocke_b_cmp_le(b, col_abs_base, st_mask_thresh[reg]);",
    ): _ST_THRESHOLD,
    (
        "cpp/instances/gfx950/attention_tiled_2d_kv_body_qk_softmax.cpp",
        "key-vs-limit",
        "m_ok = rocke_b_cmp_le(b, col_abs_base, st_mask_thresh[reg]);",
    ): _ST_THRESHOLD,
}

# file -> reason: every hit in the file is a known follow-up.
DEFERRED_FILES = {
    "kernels/gfx1250/attention_tiled_2d.py": _OUT_OF_SCOPE,
    "kernels/gfx1250/attention_tiled_3d.py": _OUT_OF_SCOPE,
    "kernels/gfx1250/wmma_attention_fwd.py": _OUT_OF_SCOPE,
    "kernels/common/fmha_splitkv_decode.py": _OUT_OF_SCOPE,
    "cpp/instances/common/fmha_splitkv_decode.cpp": _OUT_OF_SCOPE,
}

_COMMENT_PREFIXES = ("#", "//", "/*", "*")


def _keep(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return rel not in _DEFINITION_FILES and not any(w in name for w in _EXCLUDED_WORDS)


def _py_sources() -> dict[str, Path]:
    """``{package-relative path: file}`` for every globbed Python source."""
    out = {}
    for package, globs in _PY_GLOBS.items():
        spec = importlib.util.find_spec(package)
        assert (
            spec is not None and spec.submodule_search_locations
        ), f"cannot locate package {package}"
        pkg_dir = Path(next(iter(spec.submodule_search_locations)))
        prefix = package.replace(".", "/")
        for g in globs:
            for p in pkg_dir.glob(g):
                rel = f"{prefix}/{p.relative_to(pkg_dir).as_posix()}"
                if _keep(rel):
                    out[rel] = p
    return out


def _cpp_sources() -> dict[str, Path]:
    root = platform_root()
    library = root.parent / "library"
    out = {}
    for base, prefix, globs in (
        (root, "", _CPP_GLOBS),
        (library, "library/", _LIBRARY_CPP_GLOBS),
    ):
        for g in globs:
            for p in base.glob(g):
                rel = prefix + p.relative_to(base).as_posix()
                if _keep(rel):
                    out[rel] = p
    return out


def _hits(sources):
    """``{(file, pattern, code): [locations]}`` for every pattern match."""
    hits: dict[tuple[str, str, str], list[str]] = {}
    for rel, path in sorted(sources.items()):
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            code = line.strip()
            if code.startswith(_COMMENT_PREFIXES):
                continue
            for name, pat in PATTERNS.items():
                if pat.search(line):
                    hits.setdefault((rel, name, code), []).append(f"{path}:{lineno}")
    return hits


def _check(sources, required, suffixes):
    missing = [r for r in required if r not in sources]
    assert not missing, f"the globs no longer reach: {missing}"
    hits = _hits(sources)
    bad = [
        f"{loc}: [{pat}] {code}"
        for (rel, pat, code), locs in hits.items()
        if (rel, pat, code) not in ALLOWLIST and rel not in DEFERRED_FILES
        for loc in locs
    ]
    assert not bad, (
        "inline band math outside rocke.helpers.attention_band (route it through "
        "TiledBand / DenseBand, or allowlist it with a reason):\n" + "\n".join(bad)
    )
    hit_files = {rel for rel, _, _ in hits}
    stale = [k for k in ALLOWLIST if k[0].endswith(suffixes) and k not in hits]
    stale += [f for f in DEFERRED_FILES if f.endswith(suffixes) and f not in hit_files]
    assert not stale, f"allowlist entries that no longer match: {stale}"


def test_python_forward_bodies_use_the_band():
    _check(_py_sources(), _REQUIRED, (".py",))


def test_cpp_twins_use_the_band():
    sources = _cpp_sources()
    if not sources:
        skip_until(SOURCE_TREE, reason="the C++ sources are not in this tree")
    _check(sources, _REQUIRED_CPP, (".cpp", ".h"))


@pytest.mark.parametrize(
    "line,pattern",
    [
        ("ok = b.cmp_le(kpos, upper)", "key-vs-limit"),
        ("keep = rocke_b_cmp_gt(b, key0, floor);", "key-vs-limit"),
        ("s = DENSE_OP(select, DENSE_OP(cmp_le, k, hi), s, neg_inf);", "key-vs-limit"),
        ("x = OP(select, OP(cmp_gt, ktok, win_lo), x, neg_inf);", "key-vs-limit"),
        ("dist = b.sub(causal_lim, col_abs)", "diag-minus-key"),
        ("d = rocke_b_sub(b, context_len, k_idx);", "diag-minus-key"),
        ("s = apply_attention_mask(b, s, mask_mode=m)", "legacy-predicate"),
        (
            "s = rocke_apply_attention_mask(b, s, mode, k, q, w, c, n);",
            "legacy-predicate",
        ),
    ],
)
def test_patterns_catch_the_legacy_forms(line, pattern):
    assert PATTERNS[pattern].search(line)


def test_a_new_attention_file_is_scanned(tmp_path):
    """A file the globs have never seen is scanned and its band math fails."""
    kdir = tmp_path / "gfx999"
    kdir.mkdir()
    (kdir / "attention_new.py").write_text("ok = b.cmp_le(kpos, upper)\n")
    sources = {
        f"kernels/{p.relative_to(tmp_path).as_posix()}": p
        for p in tmp_path.glob(_PY_GLOBS["kernels"][0])
    }
    assert list(sources) == ["kernels/gfx999/attention_new.py"]
    with pytest.raises(AssertionError, match="inline band math"):
        _check(sources, (), (".py",))
