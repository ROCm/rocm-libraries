# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-side correctness of the norm2d/batchnorm2d AOT sweep tooling, no GPU.

Mirrors ``test_run_conv_shards.py``'s scope: what needs GPUs is compiling and
launching kernels; what needs testing here is the MIOpenDriver line parser
(``parse_norm_miopen.py``), the ``ParsedCase`` methods every sweep script now
shares instead of rebuilding argv/keys by hand, the content-addressed
``norm_kernel_cache.py`` cache key, and ``norm_compile_all.py``'s
distinct-(dtype, mode) dedup for the ``--dynamic`` pre-warm path. No
``MIOpenDriver`` binary and no kernel compile/launch runs here -- the cache
and the dynamic-dedup tests stub the one function that would otherwise need
either (``norm_kernel_cache``'s lowering call, ``subprocess.run``).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from benchmarks.common import norm_compile_all, norm_kernel_cache
from benchmarks.common.norm_bench_common import miopen_argv, miopen_binary
from benchmarks.common.parse_norm_miopen import (
    ParsedCase,
    parse_bnorm_line,
    parse_lnorm_line,
)


# --------------------------------------------------------------------------- parser
def test_bnorm_line_accepts_in_scope_spatial_training():
    case, reason = parse_bnorm_line(
        "MIOpenDriver bnormfp16 -F 1 -n 16 -c 32 -H 28 -W 28 -m 1 -r 1 -s 1"
    )
    assert reason is None
    assert case.family == "bnorm"
    assert case.mode == "training"
    assert case.dims_dict == {"n": 16, "c": 32, "h": 28, "w": 28}


@pytest.mark.parametrize(
    "line,expect_reason_prefix",
    [
        # per-activation mode (0), not rocke's spatial (1) -- both spellings.
        ("bnormfp16 -F 1 -n 1 -c 1 -H 1 -W 1 -m 0", "unsupported-mode"),
        ("bnormfp16 -F 1 -n 1 -c 1 -H 1 -W 1 --mode 0", "unsupported-mode"),
        # fused activation -- both spellings.
        ("bnormfp16 -F 1 -n 1 -c 1 -H 1 -W 1 -m 1 -f 3", "fused-activation"),
        ("bnormfp16 -F 1 -n 1 -c 1 -H 1 -W 1 -m 1 --activ_mode 2", "fused-activation"),
        # wrong layout, both spellings.
        ("bnormfp16 -F 1 -n 1 -c 1 -H 1 -W 1 -m 1 -L NHWC", "unsupported-layout"),
        ("bnormfp16 -F 1 -n 1 -c 1 -H 1 -W 1 -m 1 --layout NHWC", "unsupported-layout"),
    ],
)
def test_bnorm_line_rejects_out_of_scope_flags(line, expect_reason_prefix):
    case, reason = parse_bnorm_line(line)
    assert case is None
    assert reason.startswith(expect_reason_prefix)


def test_bnorm_line_mode_omitted_defaults_to_miopens_own_default_and_is_rejected():
    # MIOpenDriver's own --mode default is 0 (per-activation); a line that
    # omits -m/--mode entirely must not be silently treated as in-scope.
    case, reason = parse_bnorm_line("bnormfp16 -F 1 -n 1 -c 1 -H 1 -W 1")
    assert case is None
    assert reason == "unsupported-mode(0)"


def test_lnorm_line_accepts_in_scope_weight_and_bias_cols_normalized():
    case, reason = parse_lnorm_line(
        "MIOpenDriver layernormfp16 -F 1 -N 2048 -W 1024 -L NW -m 1 -o 1"
    )
    assert reason is None
    assert case.family == "lnorm"
    assert case.dims_dict == {"rows": 2048, "cols": 1024}


@pytest.mark.parametrize(
    "line,expect_reason_prefix",
    [
        ("layernormfp16 -F 1 -N 1 -W 1 -L NW -m 1 -o 0", "unsupported-normalized-dim"),
        (
            "layernormfp16 -F 1 -N 1 -W 1 -L NW -m 1 --normalized_dim 0",
            "unsupported-normalized-dim",
        ),
        ("layernormfp16 -F 1 -N 1 -W 1 -L NW -m 0", "unsupported-mode"),
        ("layernormfp16 -F 1 -N 1 -W 1 -L NW --mode 0", "unsupported-mode"),
        ("layernormfp16 -F 1 -N 1 -W 1 -L NW -m 1 -f 1", "fused-activation"),
        ("layernormfp16 -F 1 -N 1 -W 1 -L NHWC -m 1", "unsupported-layout"),
        ("layernormfp16 -F 1 -N 1 -W 1 --layout NHWC -m 1", "unsupported-layout"),
    ],
)
def test_lnorm_line_rejects_out_of_scope_flags(line, expect_reason_prefix):
    case, reason = parse_lnorm_line(line)
    assert case is None
    assert reason.startswith(expect_reason_prefix)


# ----------------------------------------------------------------------- ParsedCase
def test_parsed_case_round_trips_through_dict():
    case = ParsedCase(
        family="bnorm",
        dims=(("c", 64), ("h", 28), ("n", 16), ("w", 28)),
        dtype="fp16",
        mode="training",
    )
    restored = ParsedCase.from_dict(case.to_dict())
    assert restored == case


def test_parsed_case_argv_bnorm_and_lnorm():
    bnorm = ParsedCase(
        family="bnorm",
        dims=(("c", 64), ("h", 28), ("n", 16), ("w", 28)),
        dtype="fp16",
        mode="inference",
    )
    argv = bnorm.argv(arch="gfx950")
    assert "--inference" in argv
    assert "--training" not in argv
    assert argv[argv.index("--n") + 1] == "16"

    lnorm = ParsedCase(
        family="lnorm",
        dims=(("cols", 1024), ("rows", 2048)),
        dtype="bf16",
        mode="forward",
    )
    argv = lnorm.argv(arch="gfx942")
    assert argv[argv.index("--rows") + 1] == "2048"
    assert argv[argv.index("--cols") + 1] == "1024"
    assert argv[argv.index("--arch") + 1] == "gfx942"


def test_parsed_case_key_matches_norm_bench_common_case_key():
    from benchmarks.common.norm_bench_common import case_key

    case = ParsedCase(
        family="bnorm",
        dims=(("c", 8), ("h", 4), ("n", 2), ("w", 4)),
        dtype="fp16",
        mode="training",
    )
    expected = case_key(
        case.dims_dict, dtype="fp16", family="batchnorm2d", extra="training=True"
    )
    assert case.key() == expected


def test_parsed_case_script_resolves_under_given_dir():
    case = ParsedCase(
        family="lnorm", dims=(("cols", 4), ("rows", 4)), dtype="fp16", mode="forward"
    )
    assert case.script(Path("/some/dir")).name == "benchmark_layernorm2d_aot.py"


# ------------------------------------------------------------------- miopen argv
def test_miopen_argv_bnorm_has_spatial_mode_and_dims():
    case = ParsedCase(
        family="bnorm",
        dims=(("c", 8), ("h", 4), ("n", 2), ("w", 4)),
        dtype="fp16",
        mode="training",
    )
    argv = miopen_argv(case)
    assert argv[0] == "bnormfp16"
    assert "-X" not in argv
    assert argv[argv.index("-m") + 1] == "1"


def test_miopen_argv_lnorm_uses_real_flags_not_dash_x():
    # Regression for the -X flag MIOpenDriver's layernorm driver does not
    # have: the correct invocation is -N/-C/-D/-H/-W + -L NW + -o 1.
    case = ParsedCase(
        family="lnorm",
        dims=(("cols", 1024), ("rows", 2048)),
        dtype="fp16",
        mode="forward",
    )
    argv = miopen_argv(case)
    assert argv[0] == "layernormfp16"
    assert "-X" not in argv
    assert argv[argv.index("-N") + 1] == "2048"
    assert argv[argv.index("-W") + 1] == "1024"
    assert argv[argv.index("-L") + 1] == "NW"
    assert argv[argv.index("-o") + 1] == "1"


def test_miopen_binary_absent_is_none_not_a_crash(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda _name: None)
    assert miopen_binary() is None


# ------------------------------------------------------------------- kernel cache
def test_cache_key_is_content_addressed_not_name_addressed(monkeypatch):
    """Two specs that lower to different IR text must not share a cache key,
    even behind the same candidate name -- the bug a name-only key had."""

    class _FakeCandidate:
        name = "same_name_both_specs"

        def build(self, spec, arch):
            return spec  # the "kernel_def" is just the spec itself here

    class _FakeComgrInput:
        def __init__(self, text):
            self.llvm_text = text
            self.kernel_name = "K"
            self.isa = "gfx950"
            self.options = ()

    # cache_key imports lower_kernel_for_comgr locally from rocke.helpers.compile
    # on every call; patch it at the source so that import picks up the fake.
    import rocke.helpers.compile as compile_mod

    monkeypatch.setattr(
        compile_mod,
        "lower_kernel_for_comgr",
        lambda kernel_def, arch: _FakeComgrInput(f"ir for {kernel_def}"),
    )
    # comgr_input_key's own content-key hashing needs no ROCm/COMGR install
    # to test here -- only that cache_key passes the lowered IR through it
    # faithfully, so stub it to a deterministic function of llvm_text.
    monkeypatch.setattr(
        norm_kernel_cache, "comgr_input_key", lambda comgr_input: comgr_input.llvm_text
    )

    candidate = _FakeCandidate()
    key_a = norm_kernel_cache.cache_key(
        family="batchnorm2d", candidate=candidate, spec="spec-a", arch="gfx950"
    )
    key_b = norm_kernel_cache.cache_key(
        family="batchnorm2d", candidate=candidate, spec="spec-b", arch="gfx950"
    )
    assert key_a != key_b
    key_a_again = norm_kernel_cache.cache_key(
        family="batchnorm2d", candidate=candidate, spec="spec-a", arch="gfx950"
    )
    assert key_a == key_a_again


def test_compile_candidate_cached_hits_cache_on_second_call(tmp_path, monkeypatch):
    class _FakeCandidate:
        name = "cand"

        def build(self, spec, arch):
            return spec

    class _FakeComgrInput:
        def __init__(self, text):
            self.llvm_text = text
            self.kernel_name = "K"
            self.isa = "gfx950"
            self.options = ()

    import rocke.helpers.compile as compile_mod

    monkeypatch.setattr(
        compile_mod,
        "lower_kernel_for_comgr",
        lambda kernel_def, arch: _FakeComgrInput(f"ir for {kernel_def}"),
    )
    monkeypatch.setattr(
        norm_kernel_cache, "comgr_input_key", lambda comgr_input: comgr_input.llvm_text
    )
    calls = []
    monkeypatch.setattr(
        norm_kernel_cache,
        "compile_candidate",
        lambda spec, candidate, *, arch: calls.append(spec) or f"artifact-{spec}",
    )

    candidate = _FakeCandidate()
    first = norm_kernel_cache.compile_candidate_cached(
        "spec-a",
        candidate,
        arch="gfx950",
        cache_dir=str(tmp_path),
        family="batchnorm2d",
    )
    second = norm_kernel_cache.compile_candidate_cached(
        "spec-a",
        candidate,
        arch="gfx950",
        cache_dir=str(tmp_path),
        family="batchnorm2d",
    )
    assert first == second == "artifact-spec-a"
    assert len(calls) == 1  # the second call hit the cache, no recompile


# -------------------------------------------------------------- dynamic dedup
def test_dynamic_cover_covers_the_union_per_dtype_and_mode():
    def bn(n, c, mode="training"):
        return ParsedCase(
            family="bnorm",
            dims=(("c", c), ("h", 4), ("n", n), ("w", 4)),
            dtype="fp16",
            mode=mode,
        )

    small, other, big, infer = bn(1, 3), bn(2, 4), bn(8, 64), bn(1, 3, "inference")
    lnorm = ParsedCase(
        family="lnorm", dims=(("cols", 4), ("rows", 4)), dtype="bf16", mode="forward"
    )
    admitted = {
        id(small): frozenset({"a"}),
        id(other): frozenset({"a", "b"}),
        id(big): frozenset({"a", "c"}),
        id(infer): frozenset({"x"}),
        id(lnorm): frozenset({"l"}),
    }
    plan = norm_compile_all.dynamic_cover(
        [small, other, big, infer, lnorm],
        arch="gfx950",
        admitted=lambda case, _arch: admitted[id(case)],
    )
    keys = [key for key, _case, _names in plan]
    assert keys == [
        ("bf16", None),
        ("fp16", "inference"),
        ("fp16", "training"),
        ("fp16", "training"),
    ]
    training = [
        (case, names) for key, case, names in plan if key == ("fp16", "training")
    ]
    # The union {a, b, c} needs two real cases; the first-seen (a)-only case
    # alone, the old one-representative plan, would have missed b and c.
    assert {n for _case, names in training for n in names} == {"a", "b", "c"}
    assert [case for case, _names in training] == [other, big]


def test_dynamic_cover_uses_the_dispatcher_admission():
    # The real admission: N=1, C=3 admits only cpb=1/ng=1 candidates, while
    # N=8, C=64 admits every channels_per_block / n_groups lever too.
    small = ParsedCase(
        family="bnorm",
        dims=(("c", 3), ("h", 7), ("n", 1), ("w", 7)),
        dtype="fp16",
        mode="training",
    )
    big = ParsedCase(
        family="bnorm",
        dims=(("c", 64), ("h", 7), ("n", 8), ("w", 7)),
        dtype="fp16",
        mode="training",
    )
    small_names = norm_compile_all._admitted_dynamic(small, "gfx950")
    big_names = norm_compile_all._admitted_dynamic(big, "gfx950")

    # The register-cached candidates (``_k<chunks>``) admit by capacity, so
    # each of the two shapes admits its own depth; the streaming ones admit
    # by the levers only.
    def streaming(names):
        return frozenset(n for n in names if not re.search(r"_k\d+(_|$)", n))

    assert streaming(small_names) < streaming(big_names)
    plan = norm_compile_all.dynamic_cover([small, big], arch="gfx950")
    assert plan[0][1] == big
    assert {n for _key, _case, names in plan for n in names} == small_names | big_names


def test_compile_dynamic_one_passes_real_representative_shape(monkeypatch, tmp_path):
    case = ParsedCase(
        family="bnorm",
        dims=(("c", 8), ("h", 4), ("n", 2), ("w", 4)),
        dtype="fp16",
        mode="training",
    )
    captured = {}

    class _FakeProc:
        returncode = 0
        stderr = ""

    def fake_run(argv, **kwargs):
        captured["argv"] = argv
        return _FakeProc()

    monkeypatch.setattr(norm_compile_all.subprocess, "run", fake_run)

    key, rc, _tail = norm_compile_all.compile_dynamic_one(
        ("fp16", "training"),
        case,
        arch="gfx950",
        cache_dir=str(tmp_path),
        timeout=10,
    )
    assert rc == 0
    assert key == ("fp16", "training")
    argv = captured["argv"]
    assert "--dynamic" in argv
    assert "--compile-only" in argv
    # The real case's shape, not an invented placeholder.
    assert argv[argv.index("--n") + 1] == "2"
    assert argv[argv.index("--c") + 1] == "8"


def test_sweep_space_splits_static_and_dynamic_candidates():
    # Both registries hold static and dynamic (opt_in) candidates; a static
    # sweep must never time a dynamic kernel and vice versa.
    from benchmarks.common import norm_sweep_space as nss

    ln = dict(rows=8, cols=4096, dtype="fp16", arch="gfx950", kind="layernorm")
    bn = dict(n=2, c=8, h=14, w=14, dtype="fp16", arch="gfx950", training=True)
    for static, dynamic in (
        (nss.norm_combos(**ln), nss.norm_dynamic_combos(**ln)),
        (nss.batchnorm_combos(**bn), nss.batchnorm_dynamic_combos(**bn)),
    ):
        assert static and dynamic
        assert not any(getattr(spec, "dynamic", False) for _c, spec in static)
        assert all(spec.dynamic for _c, spec in dynamic)
        assert all(c.opt_in for c, _spec in dynamic)
