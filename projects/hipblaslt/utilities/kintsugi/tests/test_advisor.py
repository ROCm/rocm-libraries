# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The advisor on the CPU, from reading a request to the files it writes."""

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time

import pytest

from ..advisor import corpus, engine, gpu, library, models, select
from ..advisor.spec import Request, from_arguments, parse_text, problems_from, type_char
from .advisor_cases import (
    A2A,
    BBS_TN,
    BENCH_RECORD,
    FILES,
    HANDWRITTEN,
    HHS,
    SHIPPED,
    STREAM_K,
    WIDE,
    calls,
    fake_bench,
    fake_gpu,
    isolate_cache,
    make_root,
    needs_generator,
)


@pytest.fixture
def root(tmp_path, monkeypatch):
    isolate_cache(monkeypatch, tmp_path)
    return make_root(tmp_path / "logic")


def quiet(*_):
    pass


# --- requests -------------------------------------------------------------------------------


def test_reads_a_library_request_in_plain_english():
    request = parse_text(
        "Build me a complete Origami library for bf16 GEMM with bias enabled, gradient enabled, "
        "fp32 compute, NT layout on MI355X with 85% or above performance without using any GPUs, "
        "within 20 minutes, at most 24 kernels"
    )
    spec = request.spec
    assert (spec.a, spec.compute, spec.bias, spec.gradient) == ("B", "S", True, True)
    assert (spec.trans_a, spec.trans_b) == (False, True)
    assert request.arch == "gfx950"
    assert request.mode == "library"
    assert request.target_efficiency == pytest.approx(0.85)
    assert request.time_budget_s == 1200
    assert request.max_kernels == 24
    assert not request.questions
    assert any("output type bf16" in note for note in request.assumptions)


def test_reads_a_request_for_every_data_type():
    request = parse_text(
        "Build me a complete Origami library for all data types on gfx1201, without any GPU."
    )
    assert request.all_types and request.mode == "library" and request.arch == "gfx1201"
    assert request.spec.a is None and request.spec.b is None
    assert not request.questions
    assert request.time_budget_s is None  # each data type gets the one-type default
    assert "time budget: 600 seconds per data type (default)" in request.assumptions
    assert any(note.startswith("data types: every input type") for note in request.assumptions)
    assert not any(note.startswith("performance goal") for note in request.assumptions)
    # A goal stated in words is reported as an assumption; it does not change the target.
    goal = parse_text(
        "Build me a complete Origami library for all data types on gfx1201, without any GPU. "
        "The goal is excellent out-of-the-box peak performance on gfx1201 for any M, N and K, "
        "including sizes not known in advance."
    )
    assert (
        goal.target_efficiency == 0.8
        and goal.efficiency_reference == "best_kernel"
        and not goal.questions
    )
    assert any(
        note.startswith("performance goal: not a selection parameter")
        and "80% of the best candidate kernel at each size" in note
        for note in goal.assumptions
    )
    for text in (
        "library of every supported data type for gfx942",
        "an Origami library for each precision on gfx950",
        "build a library for all the dtypes, gfx942",
        "a library for every supported type on gfx1201",
        "library for each type on gfx942",
        "library for all data type variants on gfx942",
    ):
        assert parse_text(text).all_types, text
    # Sizes, kernels and a single named type are not "all data types".
    for text in (
        "library for fp16 on gfx942 covering all sizes",
        "fp16 library on gfx942 that keeps all kernels",
    ):
        assert not parse_text(text).all_types, text
    # A type named beside "all data types", and a one-type mode, get a question.
    both = parse_text("library for fp16 and all data types on gfx942")
    assert both.all_types and any("fp16 and all data types" in q for q in both.questions)
    analytical = parse_text("all data types on gfx942 for 64x64x64, cpu only")
    assert analytical.mode == "analytical"
    assert any("applies to a library build" in q for q in analytical.questions)
    # A stated budget stays the whole request's; the structured field works alike.
    budgeted = parse_text("library for all data types on gfx942 within 20 minutes, no GPU")
    assert budgeted.time_budget_s == 1200 and not budgeted.questions
    structured = from_arguments({"arch": "gfx942", "mode": "library", "all_types": True})
    assert structured.all_types and not structured.questions
    named = from_arguments(
        {"arch": "gfx942", "mode": "library", "all_types": True, "a_type": "bf16"}
    )
    assert any("bf16 and all data types" in q for q in named.questions)
    with pytest.raises(ValueError, match="all_types must be true or false"):
        from_arguments({"arch": "gfx942", "all_types": "yes"})
    # Without "all data types" the type question stays.
    assert any(
        q.startswith("Which input data type") for q in parse_text("library on gfx942").questions
    )


def test_reads_sizes_modes_and_backends():
    gpu_request = parse_text(
        "most optimized fp16 kernel for M=4096 N=1024 K=512 on my MI300X, I have the GPU"
    )
    assert gpu_request.mode == "gpu" and gpu_request.backend == "gpu"
    assert gpu_request.problems == [dict(m=4096, n=1024, k=512, batch=1)]
    cpu = parse_text(
        "fp8 inputs, bf16 output, no bias, 8192x1024x4096 batch 4 on gfx942, cpu only, roofline"
    )
    assert cpu.mode == "analytical" and cpu.backend == "roofline"
    assert cpu.problems == [dict(m=8192, n=1024, k=4096, batch=4)]
    assert cpu.spec.bias is False and cpu.spec.d == "B"
    # gfx942 uses the FNUZ 8-bit floats.
    assert cpu.spec.resolved("gfx942").a == "F8N"
    assert parse_text("fp8 on gfx950 4kx4kx4k").spec.resolved("gfx950").a == "F8"
    assert parse_text("fp8 on gfx950 4kx4kx4k").problems == [dict(m=4096, n=4096, k=4096, batch=1)]


def test_asks_instead_of_guessing():
    request = parse_text("GEMM 4096x4096x4096")
    assert any("architecture" in question for question in request.questions)
    assert any("data type" in question for question in request.questions)
    assert any("Which mode" in question for question in request.questions)
    with pytest.raises(engine.NeedsInput) as error:
        engine.rank(request, progress=quiet)
    assert any("architecture" in question for question in error.value.questions)


def test_structured_fields_override_the_description():
    request = from_arguments(
        {
            "description": "fp16 NN on gfx942, analytical",
            "a_type": "bf16_r",
            "transpose": "TN",
            "problems": ["128x256x512", {"m": 1, "n": 2, "k": 3, "batch": 4}],
        }
    )
    assert request.spec.a == "B" and request.spec.trans_a and not request.spec.trans_b
    assert request.problems[1] == dict(m=1, n=2, k=3, batch=4)
    assert request.mode == "analytical" and not request.questions
    with pytest.raises(ValueError):
        problems_from(["12x34"])
    with pytest.raises(ValueError):
        type_char("fp17")
    with pytest.raises(ValueError):
        from_arguments({"arch": "gfx942", "a_type": "fp16", "backend": "magic"})
    # A field outside its values is refused by name, whatever tool schema stands before it.
    stated = {"arch": "gfx942", "a_type": "fp16"}
    for field, value, said in (
        ("mode", "fast", "unknown mode 'fast'; expected one of gpu, analytical, library"),
        (
            "efficiency_reference",
            "best",
            "unknown efficiency_reference 'best'; expected one of best_kernel, roofline",
        ),
        ("target_efficiency", 1.5, "target efficiency must be in (0, 1]"),
        ("activation_type", "tanh", "activation_type must be one of relu, gelu, swish, clamp"),
        ("bias_source", "e", "bias_source must be a, b or d"),
        ("transpose", "XX", "transpose must be NN, NT, TN or TT"),
        ("bias", "false", "bias must be true or false, not 'false'"),
        ("compute_units", 0, "compute_units must be a positive integer"),
    ):
        with pytest.raises(ValueError, match=re.escape(said)):
            from_arguments(dict(stated, **{field: value}))
    for sizes, said in (
        ("64x64x64", "problems must be a list"),
        (["1x1x1"] * 257, "at most 256 problem sizes per request"),
        ([{"m": 1, "n": 1, "k": 1, "x": 1}], "unknown problem fields ['x']"),
        ([3], "expected a problem object or string, not 3"),
    ):
        with pytest.raises(ValueError, match=re.escape(said)):
            problems_from(sizes)
    assert type_char(None) is None  # no type named is no type, not an unknown one


def test_a_zero_shot_description_assigns_the_efficiency_reference_by_its_name_only():
    """``efficiency_reference=roofline`` is the field. The name ``basis`` and the value ``pool``
    are not read as it."""
    stated = {"arch": "gfx942", "a_type": "fp16", "mode": "library"}

    def read(words, zero_shot=True, **fields):
        asked = dict(stated, description=f"a library, {words}", **fields)
        return from_arguments(asked, zero_shot=zero_shot)

    for words, value in (
        ("efficiency_reference=best_kernel", "best_kernel"),
        ("efficiency_reference: roofline", "roofline"),
    ):
        request = read(words)
        assert request.efficiency_reference == value and not request.questions, words
        assert "efficiency_reference" in request.stated and "basis" not in request.stated
        # The value is the field's, not a backend named in a sentence.
        assert request.backend == "auto" and not hasattr(request, "basis"), words
    for words in ("basis=pool", "basis: roofline", "efficiency_reference=pool"):
        request = read(words)
        assert "efficiency_reference" not in request.stated, words
        assert request.efficiency_reference != "roofline" and not hasattr(request, "basis"), words
        assert request.efficiency_reference == "best_kernel", words  # the default, unstated
    # basis= assigns nothing to the field. Its pair is kept as a constraint that no field
    # holds, like the pair of any unknown name.
    for word in ("pool", "roofline", "best"):
        request = read(f"basis={word}")
        assert request.problem_fields == {"basis": word} and not request.questions, word
        assert request.efficiency_reference == "best_kernel" and request.backend == "auto", word
        assert "basis" in request.stated and "efficiency_reference" not in request.stated, word
    # With a colon it is a sentence, and its word names a backend as in any other sentence.
    sentence = read("basis: roofline")
    assert sentence.backend == "roofline" and "backend" in sentence.stated
    assert not sentence.problem_fields and not sentence.questions
    assert "basis" not in sentence.stated
    # "pool" and "best" are no values of the field, so the pair is asked about and not taken
    # for the default.
    for word in ("pool", "best"):
        unread = read(f"efficiency_reference={word}")
        assert unread.questions == [
            f"Could not read efficiency_reference={word} in the description. Give "
            "efficiency_reference as a structured field?"
        ]
        assert unread.backend == "auto" and not unread.problem_fields, word
    assert read("efficiency_reference=best").questions == [
        "Could not read efficiency_reference=best in the description. Give "
        "efficiency_reference as a structured field?"
    ]
    assert read("efficiency_reference=best_kernel", efficiency_reference="roofline").questions == [
        "efficiency_reference conflicts with the description ('roofline' and 'best_kernel'). "
        "Which value?"
    ]
    assert read("efficiency_reference=best_kernel and efficiency_reference=roofline").questions == [
        "The description gives efficiency_reference more than once (best_kernel, roofline). "
        "Which value?"
    ]
    # basis= is compared neither with the field nor with an efficiency_reference= pair, in
    # either order. The value given as efficiency_reference stands and nothing is asked.
    for request in (
        read("basis=pool", efficiency_reference="roofline"),
        read("basis=pool and efficiency_reference=roofline"),
        read("efficiency_reference=roofline and basis=pool"),
    ):
        assert request.efficiency_reference == "roofline" and not request.questions
        assert request.problem_fields == {"basis": "pool"}
        assert {"basis", "efficiency_reference"} <= set(request.stated)
    # A dashed name of the field is a sentence, so its word names a backend. --basis is an
    # option that no field has and is kept as one; the rest reads the same.
    dashed = read("--efficiency_reference roofline")
    assert dashed.efficiency_reference == "best_kernel" and dashed.backend == "roofline"
    assert "efficiency_reference" not in dashed.stated and not dashed.questions
    assert not dashed.problem_fields
    former = read("--basis roofline")
    for name in ("efficiency_reference", "backend", "questions"):
        assert getattr(former, name) == getattr(dashed, name), name
    assert former.stated == sorted([*dashed.stated, "--basis"])
    assert former.problem_fields == {"--basis": True}
    # No other request reads a pair, under either name.
    for words in ("basis=roofline", "efficiency_reference=roofline"):
        plain = read(words, zero_shot=False)
        assert plain.efficiency_reference == "best_kernel", words
        assert "efficiency_reference" not in plain.stated and "basis" not in plain.stated, words
        assert not plain.problem_fields and not hasattr(plain, "basis"), words


@pytest.mark.parametrize(
    "text",
    [
        "fp16 NN gfx942 64x64x64 without using a GPU",
        "I do not have a GPU, 64x64x64 fp16 on gfx942",
        "do not benchmark on GPU, fp16 64x64x64 gfx942",
        "fp16 64x64x64 gfx942, no GPU please",
        "fp16 64x64x64 gfx942, I don't have access to a GPU",
    ],
)
def test_a_refused_gpu_is_never_read_as_permission(text):
    request = parse_text(text)
    assert request.no_gpu and request.mode == "analytical" and request.backend != "gpu"


def test_contradictory_gpu_instructions_are_asked_about():
    request = parse_text("I have a GPU but don't benchmark, fp16 gfx942 64x64x64")
    assert request.mode is None and request.questions
    assert "rules out a GPU" in request.questions[0]
    forced = from_arguments({"description": "fp16 gfx942 64x64x64 without a GPU", "mode": "gpu"})
    assert any("rules out a GPU" in question for question in forced.questions)


def test_sizes_with_commas_lists_and_batches():
    assert parse_text("M=128,N=64,K=32 fp16").problems == [dict(m=128, n=64, k=32, batch=1)]
    assert parse_text("1024x1024x1024,2048x2048x2048 fp16").problems == [
        dict(m=1024, n=1024, k=1024, batch=1),
        dict(m=2048, n=2048, k=2048, batch=1),
    ]
    assert parse_text("1,024x2kx512 fp16").problems == [dict(m=1024, n=2048, k=512, batch=1)]
    library_request = parse_text("library fp16 gfx942 batch 8")
    assert library_request.batch == 8 and not library_request.problems
    with pytest.raises(ValueError):
        parse_text("fp16 99999999999x2x2")


def test_type_roles_negations_layout_and_architectures():
    request = parse_text("int8 inputs int32 output gfx942 cpu only 64x64x64")
    assert (request.spec.a, request.spec.d) == ("I8", "I")
    accumulate = parse_text("fp32 accumulation only gfx942")
    assert accumulate.spec.compute == "S" and accumulate.spec.a is None
    assert any("input data type" in question for question in accumulate.questions)
    flags = parse_text("bias disabled, gradient off fp16 gfx942 library")
    assert flags.spec.bias is False and flags.spec.gradient is False
    assert parse_text("with bias and no gradient fp16").spec.bias is True
    assert parse_text("no transpose A fp16").spec.trans_a is False
    assert parse_text("A transposed fp16").spec.trans_a is True
    assert parse_text("fp16 on gfx90a").arch == "gfx90a"
    assert parse_text("fp16 on gfx1250-strict").arch == "gfx1250-strict"
    # TF32 is stored as FP32, so its output defaults to FP32.
    assert parse_text("tf32 gfx942").spec.resolved("gfx942").d == "S"


def test_budgets_targets_and_backends():
    twenty = parse_text("Origami library for bf16 gfx950, no GPU, in twenty minutes")
    assert twenty.time_budget_s == 1200
    assert parse_text("library fp16 gfx942 within 1 hour 30 minutes").time_budget_s == 5400
    # "as fast as possible" is not "a s" (one second), even with "in advance" nearby.
    plain = parse_text(
        "Origami library for fp16 on gfx942 for any MNK not known in advance, "
        "as fast as possible"
    )
    assert plain.time_budget_s == 600
    assert parse_text("library fp16 gfx942 within 90s").time_budget_s == 90
    roofline = parse_text("library fp16 gfx942 80% of roofline")
    assert roofline.efficiency_reference == "roofline" and roofline.backend == "auto"
    assert parse_text("library fp16 gfx942 not formocast, use roofline").backend == "roofline"
    origami = parse_text("build an Origami library with the origami model, fp16 gfx942")
    assert origami.backend == "origami-analytical"
    assert parse_text("an Origami library for fp16 on gfx942").backend == "auto"
    several = parse_text("library fp16 gfx942 with roofline and formocast")
    assert any("several analytical backends" in question for question in several.questions)
    assert any("not between 0 and 100" in q for q in parse_text("library fp16 150%").questions)


# --- corpus ---------------------------------------------------------------------------------


def test_finds_the_exact_problem_type_and_its_pool(root, monkeypatch):
    entries = corpus.scan(root)
    assert len(entries) == 3 and {entry.arch for entry in entries} == {"gfx942"}
    spec = parse_text("fp16 NN gfx942").spec.resolved("gfx942")
    matches = corpus.match(spec, "gfx942", root)
    assert matches[0].exact and matches[0].entry.path == root / HHS
    family = corpus.problem_family(matches)
    assert {item.entry.library_type for item in family} == {"Equality", "FreeSize"}
    kernels, _ = corpus.pool([item.entry for item in family])
    assert len({kernel.key for kernel in kernels}) == len(kernels) > 10
    assert any(kernel.exact_rows for kernel in kernels)
    _pools_both_files(family, kernels)
    # A second scan reads the cache file instead of the headers.
    assert list(root.parent.joinpath("cache").rglob("logic-index-*.json"))
    assert corpus.scan(root) == entries
    # The same with the in-memory index empty and no header readable.
    monkeypatch.setattr(corpus, "_INDEX", {})
    monkeypatch.setattr(corpus, "_header", lambda path: 1 / 0)
    assert corpus.scan(root) == entries and corpus.scan_failures(root) == []


def _pools_both_files(family, kernels):
    """The candidate kernels of a family are the union of its files', with kernels of each."""
    alone = [corpus.pool([item.entry])[0] for item in family]
    assert {kernel.key for kernel in kernels} == {k.key for pool in alone for k in pool}
    assert {kernel.source for kernel in kernels} == {item.entry.path for item in family}


def test_the_scan_the_exact_match_and_the_cache_need_no_generator(root, monkeypatch):
    # The part of the test above that needs no generator. It runs in a Python-only run, where
    # that test is skipped.
    entries = corpus.scan(root)
    assert len(entries) == 3 and {entry.arch for entry in entries} == {"gfx942"}
    spec = parse_text("fp16 NN gfx942").spec.resolved("gfx942")
    matches = corpus.match(spec, "gfx942", root)
    assert matches[0].exact and matches[0].entry.path == root / HHS
    assert list(root.parent.joinpath("cache").rglob("logic-index-*.json"))
    assert corpus.scan(root) == entries
    monkeypatch.setattr(corpus, "_INDEX", {})
    monkeypatch.setattr(corpus, "_header", lambda path: 1 / 0)
    assert corpus.scan(root) == entries and corpus.scan_failures(root) == []


def _stored_identity(monkeypatch, problem_type):
    """``dispatch_identity`` as it answers where the generator cannot be imported."""
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "tensilelite.LibraryIO", None)
        return corpus.dispatch_identity(problem_type)


def test_without_the_generator_a_family_is_compared_on_the_stored_fields(monkeypatch):
    stored = {"OperationType": "GEMM", "DataType": 4, "UseBeta": True}
    written = repr(sorted((key, repr(value)) for key, value in stored.items()))
    assert _stored_identity(monkeypatch, stored) == written
    assert _stored_identity(monkeypatch, dict(reversed(stored.items()))) == written
    # A changed value, or a field one header lacks, makes another family.
    assert _stored_identity(monkeypatch, dict(stored, UseBeta=False)) != written
    assert _stored_identity(monkeypatch, dict(stored, SupportUserArgs=False)) != written


@needs_generator
def test_the_stored_fields_never_join_files_the_generator_keeps_apart(tmp_path, monkeypatch):
    # Every pair of shipped files the advisor can put in one family (one architecture, device
    # directory and variant). Without the generator a family may be smaller than with it but
    # never larger, so two files of different problem types are not pooled.
    inventory = {p for p in SHIPPED.rglob("*.yaml") if p.is_file() and not p.is_symlink()}
    if not inventory:
        pytest.skip("requires the shipped logic tree")
    isolate_cache(monkeypatch, tmp_path)
    entries = corpus.scan(SHIPPED)
    # No shipped file is left out of the comparison below.
    assert corpus.scan_failures(SHIPPED) == [] and {entry.path for entry in entries} == inventory
    groups = {}
    for entry in entries:
        groups.setdefault((entry.arch, entry.device, entry.variant), []).append(entry)
    pairs, joined, kept, wrong = 0, 0, 0, []
    assert groups
    for members in groups.values():
        stored = [_stored_identity(monkeypatch, entry.problem_type) for entry in members]
        built = [corpus.dispatch_identity(entry.problem_type) for entry in members]
        assert all(s != b for s, b in zip(stored, built))  # two different ways of telling
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                pairs += 1
                joined += built[i] == built[j]
                kept += stored[i] == stored[j]
                if stored[i] == stored[j] and built[i] != built[j]:
                    wrong.append([str(members[k].path.relative_to(SHIPPED)) for k in (i, j)])
    assert not wrong, wrong[:10]
    assert kept <= joined <= pairs
    # A control with both answers, where the tree holds the two files of the family test. A
    # header is one family with its own copy. The two files are one family for the generator
    # and two as stored (the FreeSize header states fields the Equality one lacks).
    found = {entry.path: entry for entry in entries}
    if SHIPPED / FILES[0] in found and SHIPPED / FILES[1] in found:
        equality, free = (found[SHIPPED / name] for name in FILES[:2])
        assert (equality.arch, equality.device, equality.variant) == (
            free.arch,
            free.device,
            free.variant,
        )
        copied = _stored_identity(monkeypatch, dict(equality.problem_type))
        assert copied == _stored_identity(monkeypatch, equality.problem_type)
        assert copied != _stored_identity(monkeypatch, free.problem_type)
        same = corpus.dispatch_identity(equality.problem_type)
        assert same == corpus.dispatch_identity(free.problem_type)
        assert 1 <= joined - kept


def test_a_missing_problem_type_names_the_nearest_files(root):
    request = from_arguments(
        {
            "arch": "gfx942",
            "a_type": "fp16",
            "bias": True,
            "mode": "analytical",
            "problems": ["64x64x64"],
        }
    )
    with pytest.raises(engine.NeedsInput) as error:
        engine.context(request, root)
    assert "nearest differ in" in error.value.questions[0]
    assert "bias" in error.value.questions[0]
    unknown = from_arguments(
        {"arch": "gfx90a", "a_type": "fp16", "mode": "analytical", "problems": ["64x64x64"]}
    )
    with pytest.raises(engine.NeedsInput, match="No logic file targets gfx90a"):
        engine.context(unknown, root)
    # A layout the request states and no file has is a difference of the nearest files.
    transposed = from_arguments(
        {
            "arch": "gfx942",
            "a_type": "fp16",
            "transpose": "TN",
            "mode": "analytical",
            "problems": ["64x64x64"],
        }
    )
    with pytest.raises(engine.NeedsInput, match="trans_a: False instead of True"):
        engine.context(transposed, root)


def test_headers_are_read_in_any_order_and_devices_by_folder(tmp_path, monkeypatch):
    isolate_cache(monkeypatch, tmp_path)
    root = tmp_path / "logic"
    late = root / "gfx950/Origami/Origami_nta4/gfx950_Cijk_Ailk_Bljk_HHS_BH_UserArgs.yaml"
    late.parent.mkdir(parents=True)
    late.write_text(
        "ArchitectureName: gfx950\nCUCount: null\nDefaultSolution:\n  DepthU: 64\n"
        "Solutions:\n- {SolutionIndex: 0}\nProblemType:\n  DataType: 4\n  TransposeA: false\n"
        "  TransposeB: false\nExactLogic: null\nLibraryType: Prediction\n",
        encoding="utf-8",
    )
    (root / "gfx950/Origami/broken.yaml").write_text("not: [logic\n", encoding="utf-8")
    (root / "gfx950/Origami/link.yaml").symlink_to(late)
    entries = corpus.scan(root)
    assert len(entries) == 1
    entry = entries[0]
    assert (entry.arch, entry.device, entry.variant) == ("gfx950", "gfx950", "Origami_nta4")
    assert entry.library_type == "Prediction" and entry.problem_type["DataType"] == 4
    assert corpus.scan_failures(root) == ["gfx950/Origami/broken.yaml"]
    # A file in the list layout, outside every library folder, is read whole like a dict file.
    listed = root / "listed.yaml"
    listed.write_text(
        "- {MinimumRequiredVersion: 5.0.0}\n- gfx950\n- {Architecture: gfx950, CUCount: 256}\n"
        "- [Device 75a0]\n- {DataType: 4}\n- - {SolutionIndex: 0}\n- [2, 3, 0, 1]\n- []\n"
        "- null\n- null\n- DeviceEfficiency\n- Equality\n",
        encoding="utf-8",
    )
    whole = corpus.read_logic(listed)
    assert (whole["ArchitectureName"], whole["CUCount"]) == ("gfx950", 256)
    assert (whole["PerfMetric"], whole["LibraryType"]) == ("DeviceEfficiency", "Equality")
    assert whole["Solutions"] == [{"SolutionIndex": 0}] and whole["IndexOrder"] == [2, 3, 0, 1]
    found = {
        (entry.device, entry.layout, entry.library_type, entry.compute_units)
        for entry in corpus.scan(root)
    }
    assert found == {("gfx950", "dict", "Prediction", None), (".", "list", "Equality", 256)}
    # What is no logic file is refused by name.
    plain = root / "plain.yaml"
    plain.write_text("Solutions: none\n", encoding="utf-8")
    for path, said in (
        (root, "not a regular logic file of at most"),
        (plain, "expected TensileLite library logic"),
    ):
        with pytest.raises(ValueError, match=said):
            corpus.read_logic(path)


@needs_generator
def test_families_keep_fused_operations_and_handwritten_kernels_out(tmp_path, monkeypatch):
    isolate_cache(monkeypatch, tmp_path)
    root = make_root(tmp_path / "logic", WIDE)
    # A plain bf16 TN request never pools the fused all-to-all GEMM with the plain one.
    request = from_arguments(
        {"arch": "gfx950", "a_type": "bf16", "transpose": "TN", "mode": "analytical"}
    )
    ctx = engine.context(request, root)
    assert [item.entry.path for item in ctx.family] == [root / BBS_TN]
    assert all(kernel.source != root / A2A for kernel in ctx.kernels)
    # Handwritten kernels (CustomKernel with generated: false) are never candidate kernels.
    handwritten = corpus.read_logic(root / HANDWRITTEN)
    assert handwritten["Solutions"] and all(
        corpus.unchecked({**(handwritten.get("DefaultSolution") or {}), **solution})
        for solution in handwritten["Solutions"]
    )
    fp16 = from_arguments({"arch": "gfx950", "a_type": "fp16", "transpose": "TN"})
    with pytest.raises(engine.Failed, match="handwritten"):
        engine.context(fp16, root)
    # The Stream-K file of the HHS family is classified by the normalized execution policy.
    hhs = engine.context(
        from_arguments({"arch": "gfx942", "a_type": "fp16", "transpose": "NN"}), root
    )
    by_source = {}
    for kernel in hhs.kernels:
        by_source.setdefault(kernel.source.name, set()).add(kernel.stream_k)
    stream = [kernel for kernel in hhs.kernels if kernel.source == root / STREAM_K]
    assert stream and all(kernel.stream_k for kernel in stream)
    assert models.OrigamiProbe.refuses(stream[0].solution, stream[0].stream_k)
    assert corpus.unchecked({"NoReject": True})  # exempt from rejection, so never checked either


# --- models ---------------------------------------------------------------------------------


def geometry(**changes):
    values = dict(
        tile0=256,
        tile1=256,
        depth=64,
        split=1,
        stream_k=False,
        threads=256,
        wave=64,
        lds=32768,
        matrix=True,
        swap=False,
    )
    values.update(changes)
    return models.Geometry(**values)


def test_the_roofline_counts_tiles_waves_and_bytes():
    device = models.hardware("gfx942")
    model = models.Roofline(device)
    types = models.Types("H", "H", "H", "S")
    small = dict(m=1024, n=1024, k=1024, batch=1)
    large = dict(m=8192, n=8192, k=8192, batch=1)
    for size in (small, large):
        value, reason = model.latency(geometry(), size, types)
        assert reason is None and value >= models.ideal_us(size, types, device) - 1e-9
    assert model.latency(geometry(), large, types)[0] > model.latency(geometry(), small, types)[0]
    # A big tile wastes most of a small problem; a smaller one does not.
    tiny = dict(m=64, n=64, k=8192, batch=1)
    assert (
        model.latency(geometry(tile0=64, tile1=64), tiny, types)[0]
        < model.latency(geometry(), tiny, types)[0]
    )
    # The runtime's automatic split helps a long, narrow K, and is bounded by the loop count.
    narrow = dict(m=256, n=256, k=65536, batch=1)
    assert (
        model.latency(geometry(split=0), narrow, types)[0]
        < model.latency(geometry(split=1), narrow, types)[0]
    )
    assert (
        model.latency(geometry(split=64, depth=64), dict(m=64, n=64, k=64, batch=1), types)[0]
        is None
    )
    assert models.hardware("gfx942", 80).compute_units == 80
    with pytest.raises(ValueError, match="no nominal limits"):
        models.hardware("gfx9999")
    custom = models.hardware(
        "gfx9999",
        override=dict(compute_units=8, clock_ghz=1.0, hbm_gbps=100.0, peak_tflops={"f16": 10.0}),
    )
    assert custom.source == "nominal, with overrides" and custom.peak("H", "H", "S") == 10.0
    with pytest.raises(ValueError, match=re.escape("unknown hardware fields ['x']")):
        models.hardware("gfx942", override={"x": 1})
    profile = {"N_CU": 64, "compute_clock_ghz": 2.0, "mem3_perf_ratio": 8.0, "lds_capacity": 65536}
    single = {"Float": {"bits": 32, "instructions": [(16, 16, 4, 8)]}}
    with pytest.raises(ValueError, match="Origami lists no fp16 matrix instruction for gfxX"):
        models.hardware_from_origami("gfxX", profile, single)
    # The geometry is the kernel's stored fields, else what its name spells out; a kernel
    # without a thread count has its work group's, and one without a macro tile has none.
    stored = {"MacroTile0": 64, "MacroTile1": 32, "DepthU": 8, "WorkGroup": [16, 8, 1]}
    read = models.Geometry.of(stored, {"Index01B": 0})
    assert (read.tile0, read.tile1, read.depth, read.threads, read.swap) == (64, 32, 8, 128, True)
    name = "Cijk_Ailk_Bljk_HHS_BH_MT64x32x8_WG16_8_1"
    named = models.Geometry.of({"SolutionNameMin": name}, {})
    assert (named.tile0, named.tile1, named.depth, named.threads) == (64, 32, 8, 128)
    assert not named.swap
    assert models.Geometry.of({"SolutionNameMin": "Cijk_Ailk_Bljk_HHS_BH"}, {}) is None
    assert models.Geometry.of(dict(stored, DepthU=0), {}) is None
    # With swapped free indices a size is tiled as its transpose is without the swap.
    long = dict(m=256000, n=64, k=64, batch=1)
    tall = geometry(tile0=64, tile1=256)
    swapped = model.latency(geometry(tile0=64, tile1=256, swap=True), long, types)
    assert swapped == model.latency(tall, dict(long, m=64, n=256000), types)
    assert swapped != model.latency(tall, long, types)
    # A stored kernel without a macro tile gets no latency, and the reason is counted.
    plain = {"TransposeA": False, "TransposeB": False}
    scores = models.roofline_scores(model, [_Kernel("bare")], [small, large], plain, types)
    assert not scores.latency and scores.reasons == {"no macro tile in the stored kernel": 2}


def test_kernel_predicates_decide_applicability():
    types = models.Types("H", "H", "H", "S")
    size = dict(m=100, n=64, k=80, batch=1)
    assert (
        models.not_applicable({"AssertFree0ElementMultiple": 8}, size, types)
        == "AssertFree0ElementMultiple 8"
    )
    assert models.not_applicable({"AssertSummationElementMultiple": 32}, size, types) is not None
    assert models.not_applicable({"AssertSizeLessThan": [{3: 64}]}, size, types) is not None
    assert models.not_applicable({"AssertSizeGreaterThan": {1: 8}}, size, types) is None
    assert models.not_applicable({"AssertAIGreaterThanEqual": 1e6}, size, types) is not None
    assert models.not_applicable({}, size, types) is None
    # A size assertion names the index and the bound it broke; a negative size is no bound.
    assert (
        models.not_applicable({"AssertSizeEqual": {0: 128}}, size, types) == "AssertSizeEqual 0=128"
    )
    assert models.not_applicable({"AssertSizeEqual": {0: 100, 3: -1}}, size, types) is None
    below = {"AssertSizeLessThan": {3: 81, 1: 64}}  # K is below its bound, N is not
    assert models.not_applicable(below, size, types) == "AssertSizeLessThan 1<64"
    assert (
        models.not_applicable({"AssertAILessThanEqual": 0.001}, size, types)
        == "AssertAILessThanEqual 0.001"
    )
    assert models.not_applicable({"AssertAILessThanEqual": 1e6}, size, types) is None


def test_runtime_predicates_of_the_generator_are_checked():
    types = models.Types("H", "H", "H", "S")
    nn = {"TransposeA": False, "TransposeB": False}
    wide = {"GlobalReadVectorWidthA": 8, "GlobalReadVectorWidthB": 8}
    tiny = dict(m=1, n=64, k=128, batch=1)
    assert models.not_applicable(wide, tiny, types, nn) == "LeadingFree0SizesGreaterOrEqual 8"
    assert models.not_applicable(wide, dict(tiny, m=8), types, nn) is None
    tn = {"TransposeA": True, "TransposeB": True}
    assert models.not_applicable(wide, dict(tiny, n=4), types, tn) is not None
    split = {"GlobalSplitU": 4, "_GlobalAccumulation": "MultipleBuffer"}
    short = dict(tiny, m=64, k=64)
    assert "GlobalSplitUCheckMinK" in models.not_applicable(split, short, types, nn)
    assert models.not_applicable(split, dict(short, k=128), types, nn) is None
    assert models.not_applicable(split, short, types, nn, stream_k=True) is None
    assert models.not_applicable({"BatchSizeEqual": 2}, tiny, types, nn) == "BatchSizeEqual 2"
    store = {"BufferStore": True, "MacroTile1": 256}
    huge = dict(m=1 << 24, n=512, k=64, batch=1)
    assert models.not_applicable(store, huge, types, nn) == "BufferStoreOffsetLimitCheck"


def test_backends_are_checked_against_the_device(tmp_path, monkeypatch):
    scorer = tmp_path / "origami-score"
    scorer.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    scorer.chmod(0o755)
    monkeypatch.setenv("KINTSUGI_SCORER", str(scorer))
    # The scorer module reports a device's limits, or why an architecture has no profile.
    reported = {
        "gfx942": {"compute_units": 304, "formocast": True},
        "gfx90a": "no device record for gfx90a",
    }
    monkeypatch.setattr(models, "origami_hardware", lambda executable=None: dict(reported))
    assert models.resolve("auto", "gfx942", 304) == "origami-analytical"
    assert models.resolve("auto", "gfx90a") == "roofline"
    assert models.resolve("auto", "gfx942", 80) == "roofline"
    with pytest.raises(ValueError, match="no hardware model for gfx90a"):
        models.resolve("formocast", "gfx90a")
    with pytest.raises(ValueError, match="304 CUs, not 80"):
        models.resolve("origami-analytical", "gfx942", 80)
    with pytest.raises(ValueError, match="names no architecture gfxX"):
        models.resolve("origami-analytical", "gfxX")
    monkeypatch.setattr(models, "origami_hardware", lambda executable=None: {})
    assert models.resolve("auto", "gfx942", 304) == "roofline"  # an executable with no module
    kernel = _Kernel("k")
    kernel.solution = {"PrefetchGlobalRead": 1}
    plan, _ = models.OrigamiProbe("formocast", compute_units=80)._probe(
        tmp_path, [kernel], [(0, 0)], _HEADER, [dict(m=64, n=64, k=64, batch=1)]
    )
    assert plan["compute_units"] == 80
    assert models.origami_unsupported(None) is None  # no device to check, and a scorer is there


# Device records as origami-score states them. Each has Origami's CU count, the record, the
# count HIP reports for the device and Origami's CUs in one unit HIP reports there.
SCORER_DEVICES = [
    ("gfx1201", 64, dict(kind="properties", multiProcessorCount=32), 32, 2),
    ("gfx1201", 64, dict(kind="nominal", compute_units=64), 32, 2),
    ("gfx942", 304, dict(kind="properties", multiProcessorCount=304), 304, 1),
    ("gfx942", 304, dict(kind="nominal", compute_units=304), 304, 1),
]


def _scorer_of(tmp_path, monkeypatch, arch, modeled, record):
    """Put an origami-score on the path whose module reports one hardware profile."""
    from types import SimpleNamespace

    from ..advisor.zeroshot import scoring as profiles

    scorer = tmp_path / "origami-score"
    scorer.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    scorer.chmod(0o755)
    monkeypatch.setenv("KINTSUGI_SCORER", str(scorer))
    profile = {"arch": arch, "N_CU": modeled, "device": dict(record, arch=arch), "formocast": None}
    module = SimpleNamespace(
        architectures=lambda: [arch], hardware_profile=lambda name: dict(profile)
    )
    monkeypatch.setattr(profiles, "native_module", lambda executable=None: (module, "module"))


def _ratio(monkeypatch, held):
    """Stand in for Origami's ratio, or for a missing conversion with ``held`` of None.

    Returns the list of the conversions asked for.
    """
    from tensilelite.Kintsugi import automatic

    asked = []

    def convert(arch, count):
        asked.append((arch, count))
        return None if held is None or count % held else count // held

    monkeypatch.setattr(automatic, "reported_units", convert)
    return asked


@pytest.mark.parametrize("arch, modeled, record, units, held", SCORER_DEVICES)
def test_a_backend_is_checked_against_the_count_hip_reports(
    tmp_path, monkeypatch, arch, modeled, record, units, held
):
    """The scorer states Origami's CU count and its device record. A stated count is the one
    HIP reports, and the count of a nominal device is Origami's."""
    _scorer_of(tmp_path, monkeypatch, arch, modeled, record)
    assert models.origami_hardware() == {arch: {"compute_units": modeled, "formocast": False}}
    asked = _ratio(monkeypatch, held)
    others = sorted({modeled, 2 * units, units // 2, units + 1} - {units})
    assert models.origami_unsupported(arch, units) is None
    assert models.resolve("auto", arch, units) == "origami-analytical"
    assert models.resolve("origami-analytical", arch, units) == "origami-analytical"
    for other in others:
        assert models.resolve("auto", arch, other) == "roofline"
        with pytest.raises(ValueError, match=f"with {modeled} CUs.*, not {other}\\."):
            models.resolve("origami-analytical", arch, other)
    # A record of device properties states the reported count, so nothing is converted.
    assert (asked == []) == (record["kind"] == "properties")
    # A nominal count is in the scorer's unit and needs no conversion.
    del asked[:]
    assert models.resolve("auto", arch, nominal=modeled) == "origami-analytical"
    for other in sorted({units, modeled + 1} - {modeled}):
        assert models.resolve("auto", arch, nominal=other) == "roofline"
        with pytest.raises(ValueError, match=f"with {modeled} CUs, not {other}\\."):
            models.resolve("origami-analytical", arch, nominal=other)
    assert asked == []
    assert models.reported_units(arch, modeled) == units and asked == [(arch, modeled)]
    # Without Origami's ratio only a record of device properties states the reported count.
    _ratio(monkeypatch, None)
    assert models.reported_units(arch, modeled) is None
    assert models.resolve("auto", arch, nominal=modeled) == "origami-analytical"
    for stated in [units, *others]:
        if record["kind"] == "properties":
            assert (models.origami_unsupported(arch, stated) is None) == (stated == units)
            continue
        assert "cannot be converted" in models.origami_unsupported(arch, stated)
        assert models.resolve("auto", arch, stated) == "roofline"
        with pytest.raises(ValueError, match="cannot be converted"):
            models.resolve("origami-analytical", arch, stated)


@pytest.mark.parametrize(
    "arch, modeled, units, held", [("gfx1201", 64, 32, 2), ("gfx942", 304, 304, 1)]
)
def test_the_engine_hands_on_the_count_hip_reports(monkeypatch, arch, modeled, units, held):
    """A request and a logic file state the count HIP reports. The nominal device states
    Origami's count, which is converted before it leaves the engine."""
    from types import SimpleNamespace

    def context(requested=None, logic=None):
        return SimpleNamespace(
            arch=arch,
            request=SimpleNamespace(compute_units=requested),
            family=[SimpleNamespace(entry=SimpleNamespace(compute_units=logic))],
            device=SimpleNamespace(compute_units=requested or logic or modeled),
            kernels=[],
            header={"ProblemType": {}},
            types=None,
        )

    seen, handed = [], []
    monkeypatch.setattr(models, "resolve", lambda *args, **named: seen.append((args, named)))
    monkeypatch.setattr(
        select, "evaluate", lambda *args, **named: handed.append(named["compute_units"])
    )
    asked = _ratio(monkeypatch, held)
    nominal = context()
    assert engine._reported_units(nominal) == units and asked == [(arch, modeled)]
    engine._backend(nominal, "gpu")
    assert seen.pop() == ((None, arch, None), {"nominal": modeled})
    engine.model_matrix(nominal, [], "auto", None, lambda text: None)
    assert handed == [units] and seen.pop() == (("auto", arch, None), {"nominal": modeled})
    for stated in (context(logic=units), context(requested=units, logic=units + 1)):
        del asked[:], handed[:]
        assert engine._reported_units(stated) == units
        engine._backend(stated, "formocast")
        assert seen.pop() == (("formocast", arch, units), {"nominal": None})
        engine.model_matrix(stated, [], "formocast", None, lambda text: None)
        assert handed == [units] and asked == []
    # Without Origami's ratio the nominal count has no reported count, and a stated one stands.
    _ratio(monkeypatch, None)
    assert engine._reported_units(nominal) is None
    assert engine._reported_units(context(logic=units)) == units


def test_a_probe_states_its_count_in_the_plan_and_not_in_its_scratch_logic(tmp_path):
    """The scorer reads a logic file's CUCount in its own unit. A plan that states the count
    HIP reports is checked on the scorer's response, so its scratch logic states none."""
    import yaml

    kernel = _Kernel("k")
    kernel.solution = {"PrefetchGlobalRead": 1}
    header = dict(_HEADER, CUCount=32)
    for stated, written in ((32, None), (None, 32)):
        plan, _ = models.OrigamiProbe("formocast", compute_units=stated)._probe(
            tmp_path, [kernel], [(0, 0)], header, [dict(m=64, n=64, k=64, batch=1)]
        )
        text = (tmp_path / plan["source"]["logic_file"]).read_text(encoding="utf-8")
        assert (plan["compute_units"], yaml.safe_load(text)["CUCount"]) == (stated, written)


def test_the_probe_says_why_a_kernel_or_a_scorer_cannot_be_probed(tmp_path, monkeypatch):
    from .. import scoring

    sent = []

    def predict(self, plan):  # what an origami-score built before structural edits answers
        sent.extend(plan["edits"])
        rows = [
            dict(edit_id=edit["id"], status="unsupported", detail="unsupported parameter")
            for edit in plan["edits"]
        ]
        return {"predictions": rows}

    monkeypatch.setattr(scoring.OrigamiScorer, "predict", predict)
    kernels = [_Kernel("probed"), _Kernel("no-pgr"), _Kernel("bool-pgr")]
    kernels[0].solution = {"PrefetchGlobalRead": 1}
    kernels[2].solution = {"PrefetchGlobalRead": True}
    probe = models.OrigamiProbe("formocast", sys.executable)
    size = [dict(m=64, n=64, k=64, batch=1)]
    scores = probe.scores(kernels, [(0, 0), (1, 0), (2, 0)], _HEADER, size)
    assert not scores.latency and [edit["solution_index"] for edit in sent] == [0]
    assert sent[0]["tier"] == "compile_time" and sent[0]["param"] == models.PROBE_PARAM
    assert scores.reasons == {
        probe.stale(): 1,
        models.OrigamiProbe.unprobeable(kernels[1].solution): 2,
    }
    assert "predates structural" in probe.stale()
    assert "no PrefetchGlobalRead" in models.OrigamiProbe.unprobeable({})
    # What the probe refuses before it asks the scorer.
    with pytest.raises(ValueError, match="unknown Origami model 'origami-fast'"):
        models.OrigamiProbe("origami-fast")
    clustered = models.OrigamiProbe.refuses({"ClusterDim": [2, 2]})
    assert clustered == "origami-score scores unclustered kernels"
    assert models.OrigamiProbe.refuses({"ClusterDim": [1, 1]}) is None
    absent = models.OrigamiProbe("formocast", str(tmp_path / "no-origami-score"))
    with pytest.raises(ValueError, match="is not on PATH"):
        absent.scores(kernels, [(0, 0)], _HEADER, size)
    # With a deadline that has passed, or a scorer that outlives it, the pair is counted, not
    # scored.
    spent = "time budget reached before this pair was scored"
    late = probe.scores(kernels, [(0, 0)], _HEADER, size, deadline=time.monotonic() - 1)
    assert (late.complete, late.latency, late.reasons) == (False, {}, {spent: 1})
    assert len(sent) == 1  # nothing more was sent

    def outlives(self, plan):
        raise subprocess.TimeoutExpired("origami-score", 1)

    monkeypatch.setattr(scoring.OrigamiScorer, "predict", outlives)
    stopped = probe.scores(kernels, [(0, 0)], _HEADER, size)
    assert (stopped.complete, stopped.latency, stopped.reasons) == (False, {}, {spent: 1})


_HEADER = {
    "ArchitectureName": "gfx942",
    "ProblemType": {"DataType": 4, "TransposeA": False, "TransposeB": False},
}


# --- selection ------------------------------------------------------------------------------


class _Kernel:
    def __init__(self, name):
        self.name = self.key = name
        self.solution = {}
        self.stream_k = False


def synthetic(latencies):
    """A matrix from rows of latencies, where None is no answer."""
    kernels = [_Kernel(f"k{row}") for row in range(len(latencies))]
    problems = [
        dict(m=64 * (column + 1), n=64, k=64, batch=1) for column in range(len(latencies[0]))
    ]
    scores = models.Scores({"name": "test"})
    for row, values in enumerate(latencies):
        for column, value in enumerate(values):
            if value is not None:
                scores.latency[row, column] = value
    return select.Matrix(
        kernels, problems, models.Types("H", "H", "H", "S"), models.hardware("gfx942"), scores
    )


def test_the_cover_is_greedy_then_refined():
    matrix = synthetic(
        [
            [1.0, 1.0, 9.0, 9.0],  # fast on the first half
            [9.0, 9.0, 1.0, 1.0],  # fast on the second half
            [1.1, 1.1, 1.1, 1.1],  # within 10% everywhere
            [2.0, None, 2.0, 2.0],
        ]
    )
    loose = select.cover(matrix, 0.8)
    report = loose.report()
    # Kernel 2 alone covers every size; the refinement then adds the two specialists.
    assert loose.chosen == [2, 0, 1] and report["first_covering_kernels"] == 1
    assert report["refinement_kernels"] == 2 and report["all_sizes_at_target"]
    assert loose.stopped == "refinement gain below threshold"
    exact = select.cover(matrix, 1.0)
    assert sorted(exact.chosen[:2]) == [0, 1] and exact.covering == 2
    assert exact.report()["sizes_at_target"] == 4 and exact.report()["min_efficiency"] == 1.0
    capped = select.cover(matrix, 1.0, max_kernels=1)
    assert capped.stopped == "kernel limit" and capped.report()["fraction_at_target"] == 0.5
    # A spent deadline still chooses one kernel, and says what stopped it.
    late = select.cover(matrix, 1.0, deadline=time.monotonic() - 1)
    assert len(late.chosen) == 1 and late.stopped == "time budget"
    matrix.drop({0, 1})
    assert matrix.best == [1.1, 1.1, 1.1, 1.1]
    # With a limit above the number of candidate kernels, every kernel that adds something is
    # chosen and then it ends.
    halves = synthetic([[1.0, 9.0], [9.0, 1.0]])
    every = select.cover(halves, 1.0, max_kernels=5)
    assert every.chosen == [0, 1] and every.stopped is None and every.covering == 2


def test_coverage_counts_unserved_sizes_exactly():
    matrix = synthetic([[1.0, None], [None, 1.0]])
    report = select.cover(matrix, 0.8, max_kernels=1).report()
    assert report["sizes_served"] == 1 and report["sizes_unserved"] == 1
    assert not report["all_sizes_at_target"] and report["fraction_at_target"] == 0.5
    assert report["statistics_over"] == "served sizes" and report["min_efficiency"] == 1.0
    assert report["unserved"][0]["problem"] == matrix.problems[1]
    many = synthetic([[1.0] * 20000 + [None]])
    big = select.cover(many, 0.8).report()
    assert not big["all_sizes_at_target"] and big["fraction_at_target"] < 1.0
    assert matrix.efficiency(0, 0) == 1.0 and matrix.efficiency(0, 1) is None  # never scored


def test_an_efficiency_is_measured_against_the_named_reference():
    matrix = synthetic([[1.0, 4.0], [2.0, 2.0]])
    assert matrix.efficiency(1, 0) == matrix.efficiency(1, 0, "best_kernel") == 0.5
    against_roofline = min(1.0, matrix.ideal[0] / 2.0)
    assert matrix.efficiency(1, 0, "roofline") == against_roofline
    assert matrix.efficiencies("roofline")[1][0] == against_roofline
    assert matrix.efficiencies()[1] == {0: 0.5, 1: 1.0}
    report = select.cover(matrix, 0.8).report()
    assert report["efficiency_reference"] == "best_kernel"
    assert report["reference"] == "all candidate kernels"
    by_roofline = select.cover(matrix, 0.8, efficiency_reference="roofline").report()
    assert by_roofline["efficiency_reference"] == "roofline"
    # A name that is no reference is refused, never read as another one.
    for former in ("pool", "basis"):
        with pytest.raises(KeyError):
            matrix.efficiency(1, 0, former)
        with pytest.raises(KeyError):
            select.cover(matrix, 0.8, efficiency_reference=former)


def test_the_modeled_matrix_is_bounded(monkeypatch):
    monkeypatch.setattr(select, "MAX_CELLS", 100)
    with pytest.raises(ValueError, match="exceed 100 modeled pairs"):
        select.evaluate(
            [_Kernel("k")] * 11,
            [dict(m=64, n=64, k=64, batch=1)] * 10,
            {},
            models.Types("H", "H", "H", "S"),
            models.hardware("gfx942"),
            "roofline",
        )
    tuned = [dict(m=3 + index, n=3, k=3, batch=1) for index in range(50)]
    problems, notes = select.fit_coverage(1, 60, tuned)
    assert len(problems) == 100 and notes
    # Past the bound even without the tuned sizes, it uses the small grid or refuses.
    problems, notes = select.fit_coverage(1, None, [])
    grid = len(select.SMALL_GRID) ** 3 + len(select.SMALL_EDGE) ** 3
    assert len(problems) == grid and notes[-1] == "used the small grid to bound the model"
    with pytest.raises(ValueError, match=f"2 kernels on {grid} sizes exceed 100 modeled pairs"):
        select.fit_coverage(2, None, [])


def test_an_origami_backend_scores_the_shortlist_and_counts_what_it_refuses(monkeypatch):
    from .. import scoring

    def predict(self, plan):  # a scorer that gives every pair it is sent 5 us
        rows = [
            dict(edit_id=edit["id"], status="ok", base_us=5.0, detail="") for edit in plan["edits"]
        ]
        return {"predictions": rows}

    monkeypatch.setattr(scoring.OrigamiScorer, "predict", predict)
    monkeypatch.setenv("KINTSUGI_SCORER", sys.executable)  # stands for an installed scorer
    stored = {"MacroTile0": 64, "MacroTile1": 64, "DepthU": 8, "PrefetchGlobalRead": 1}
    grid, stream = _Kernel("grid"), _Kernel("stream")
    grid.solution, stream.solution, stream.stream_k = dict(stored), dict(stored), True
    matrix = select.evaluate(
        [grid, stream],
        [dict(m=64, n=64, k=64, batch=1)],
        _HEADER["ProblemType"],
        models.Types("H", "H", "H", "S"),
        models.hardware("gfx942"),
        "formocast",
        header=_HEADER,
    )
    # The Stream-K kernel is never sent. It is counted under the reason the probe gives.
    refused = "origami-score scores grid kernels; this one is a Stream-K kernel"
    assert matrix.latency == {(0, 0): 5.0} and matrix.reasons == {refused: 1}
    assert matrix.prefilter["pairs_attempted"] == matrix.prefilter["pairs_scored"] == 1
    assert matrix.prefilter["pairs_refused_in_advance"] == 1


# --- end to end on the CPU ------------------------------------------------------------------


def request_for(**changes):
    fields = dict(arch="gfx942", a_type="fp16", transpose="NN", backend="roofline")
    fields.update(changes)
    return from_arguments(fields)


@needs_generator
def test_analytical_mode_writes_an_equality_file_the_loader_accepts(root, tmp_path):
    sizes = ["4096x4096x1024", "128x8192x2048", "1000x300x5000x4"]
    request = request_for(mode="analytical", problems=sizes)
    result = engine.analytical(request, tmp_path / "out", logic_root=root, progress=quiet)
    assert result["loader_check"]["status"] == "accepted"
    assert result["loader_check"]["exact_rows"] == 3
    path = result["logic_file"]
    data = corpus.read_logic(path)
    assert data["LibraryType"] == "Equality" and data["IndexOrder"] == [2, 3, 0, 1]
    assert [row[0][:4] for row in data["ExactLogic"]] == [
        [4096, 4096, 1, 1024],
        [128, 8192, 1, 2048],
        [1000, 300, 4, 5000],
    ]
    # Each size names the kernel the model ranks first.
    ranked = engine.rank(request, logic_root=root, top=1, progress=quiet)["ranking"]
    for size, best in zip(result["sizes"], ranked):
        assert size["kernel"] == best["candidates"][0]["kernel"]
        assert size["predicted_us"] >= size["ideal_us"] - 1e-6
    # Copies get UIDs that no source kernel uses.
    sources = {
        kernel.solution.get("SolutionUID") for kernel in engine.context(request, root).kernels
    }
    uids = [solution["SolutionUID"] for solution in data["Solutions"]]
    assert len(set(uids)) == len(uids) and not set(uids) & sources
    assert result["evidence"] == "analytical" and result["backend"]["name"] == "roofline"
    assert result["outcome"] == "built"
    assert open(path, encoding="utf-8").read().startswith("# Generated by hipBLASLt Kintsugi")
    # The install hint keeps the tree's device directory and gives argument lists.
    assert result["install"]["logic_tree_path"] == (
        f"aquavanjaram/gfx942/Equality/{os.path.basename(path)}"
    )
    assert result["install"]["copy_argv"][-1] == str(root / result["install"]["logic_tree_path"])
    # A second run into the same directory never replaces the file.
    with pytest.raises(FileExistsError):
        engine.analytical(request, tmp_path / "out", logic_root=root, progress=quiet)


@needs_generator
def test_a_tiny_size_gets_a_kernel_whose_predicates_admit_it(tmp_path, monkeypatch):
    isolate_cache(monkeypatch, tmp_path)
    root = make_root(tmp_path / "logic", WIDE)
    request = request_for(mode="analytical", problems=["1x64x128"])
    result = engine.analytical(request, tmp_path / "out", logic_root=root, progress=quiet)
    assert result["loader_check"]["status"] == "accepted"
    ctx = engine.context(request, root)
    chosen = next(k for k in ctx.kernels if k.name == result["sizes"][0]["kernel"])
    types = models.Types("H", "H", "H", "S")
    assert (
        models.runtime_predicates(
            chosen.solution, request.problems[0], ctx.header["ProblemType"], types
        )
        is None
    )
    # Kernels whose leading-free-size predicate rejects M=1 were left out, and counted.
    assert any(reason.startswith("LeadingFree0") for reason in result["unscored"])


def test_file_names_never_leave_the_output_directory(tmp_path):
    name = "gfx942_Cijk_Ailk_Bljk_HHS_BH_UserArgs.yaml"
    assert library.file_name(name, "gfx942", "aquavanjaram") == "aquavanjaram" + name[6:]
    for schedule in ("../../sibling/override", "a/b", ".hidden", "x\x00"):
        with pytest.raises(ValueError):
            library.file_name(name, "gfx942", schedule)
    target = tmp_path / "out" / "x.yaml"
    library.publish(target, b"one")
    with pytest.raises(FileExistsError):
        library.publish(target, b"two")
    assert target.read_bytes() == b"one"
    # A source name that is no plain YAML name is refused too; one of another device is kept.
    for source in ("notes.txt", "a..b.yaml", ".hidden.yaml"):
        with pytest.raises(ValueError, match="refusing to write a logic file named"):
            library.file_name(source, "gfx942", "aquavanjaram")
    assert library.file_name("other_Cijk.yaml", "gfx942", "aquavanjaram") == "other_Cijk.yaml"
    # Generated solution ids avoid the taken ones and each other; a taken value that is no id
    # is passed over. The generator's draws here are a taken id, 1, 1 again and 2.
    from tensilelite import SolutionIdGen

    taken = ["0uTaken", "not-an-id", None]
    draws = iter([SolutionIdGen.decode_solution_uid("0uTaken"), 1, 1, 2])
    with pytest.MonkeyPatch.context() as drawn:
        drawn.setattr(SolutionIdGen, "generate_solution_id", lambda: next(draws))
        fresh = library.fresh_uids(2, taken)
    assert fresh == ["0u1", "0u2"]
    assert len(set(fresh)) == 2 and not set(fresh) & set(taken)
    assert all(uid.startswith("0u") for uid in fresh)


@pytest.mark.timing
@needs_generator
def test_library_mode_covers_every_size_within_the_budget(root, tmp_path):
    request = parse_text(
        "Build me a complete Origami library for fp16 NN GEMM on gfx942 with 80% or above "
        "performance without using any GPUs, within 1 minute, use roofline"
    )
    started = time.monotonic()
    result = engine.build_library(request, tmp_path / "lib", logic_root=root, progress=quiet)
    assert time.monotonic() - started < 60
    assert result["target_met"] and result["budget"]["within_budget"]
    assert result["outcome"] == "built"
    coverage = result["coverage"]
    assert coverage["all_sizes_at_target"] and coverage["min_efficiency"] >= 0.8
    assert coverage["sizes"] == result["coverage_sizes"]["count"] >= 64
    assert len(result["kernels"]) == coverage["kernels"] == result["loader_check"]["solutions"]
    assert sum(kernel["sizes_won"] for kernel in result["kernels"]) == coverage["sizes"]
    data = corpus.read_logic(result["logic_file"])
    assert data["LibraryType"] == "Prediction" and data["ExactLogic"] is None
    assert result["install"]["logic_tree_path"].endswith(
        f"Origami/{os.path.basename(result['logic_file'])}"
    )
    # A stricter target takes at least as many kernels.
    strict = engine.build_library(
        request_for(mode="library", target_efficiency=0.99, time_budget_s=60),
        tmp_path / "strict",
        logic_root=root,
        progress=quiet,
    )
    assert strict["coverage"]["kernels"] >= coverage["kernels"]
    # The roofline reference reports sizes no candidate kernel can bring to the target.
    roofline = engine.build_library(
        request_for(mode="library", target_efficiency=0.99, time_budget_s=60),
        tmp_path / "roofline",
        logic_root=root,
        efficiency_reference="roofline",
        progress=quiet,
    )
    assert roofline["coverage"]["efficiency_reference"] == "roofline"
    report = roofline["coverage"]
    assert (
        report["sizes_at_target"] + report["sizes_unreachable_by_candidates"]
        >= report["sizes"] - len(report["below_target"]) - 1
    )


@needs_generator
def test_a_kernel_the_loader_refuses_is_replaced(root, tmp_path, monkeypatch):
    real = library.validate
    seen = []

    def validate(path, rows=None):
        seen.append(path)
        if len(seen) == 1:
            return {"status": "refused", "detail": "test", "invalid_slots": [0]}
        return real(path, rows)

    monkeypatch.setattr(library, "validate", validate)
    request = request_for(mode="analytical", problems=["4096x4096x1024"])
    result = engine.analytical(request, tmp_path / "out", logic_root=root, progress=quiet)
    assert len(seen) == 2 and result["loader_check"]["status"] == "accepted"
    assert len(result["loader_check"]["refused_kernels"]) == 1
    assert result["sizes"][0]["kernel"] != result["loader_check"]["refused_kernels"][0]
    # Refused files are loaded in a scratch directory and never published.
    assert seen[0].parent != tmp_path / "out"


@needs_generator
def test_a_refused_file_is_not_published_and_fails(root, tmp_path, monkeypatch):
    monkeypatch.setattr(
        library, "validate", lambda path, rows=None: {"status": "refused", "detail": "no"}
    )
    request = request_for(mode="analytical", problems=["4096x4096x1024"])
    result = engine.analytical(request, tmp_path / "out", logic_root=root, progress=quiet)
    assert result["outcome"] == "failed" and result["logic_file"] is None
    assert "install" not in result and not (tmp_path / "out").exists()


@needs_generator
def test_type_mismatches_refuse_the_file(tmp_path, monkeypatch):
    import tensilelite.Kintsugi.logic_loader as loader

    class Loaded:
        solutions = [{"Valid": True}]
        typeMismatches = {"DataType": "mismatch"}
        exactLogic = []

    monkeypatch.setattr(loader, "load_logic", lambda path: Loaded())
    verdict = library.validate(tmp_path / "x.yaml")
    assert verdict["status"] == "refused" and "type mismatches" in verdict["detail"]


@needs_generator
def test_a_spent_budget_is_reported_not_hidden(root, tmp_path):
    request = request_for(mode="library", time_budget_s=0.001)
    result = engine.build_library(request, tmp_path / "lib", logic_root=root, progress=quiet)
    assert not result["target_met"] and result["outcome"] != "built"
    assert result["budget"]["model_complete"] is False
    assert result["unscored"]
    if result["loader_check"]["status"] == "not written":
        assert "time budget" in result["loader_check"]["detail"]


def gpu_records(winner, runner_up):
    return [
        {"index": 7, "uid": "0uNotInThePool", "kernel_name": "rocroller_kernel", "us": 5.0},
        {"index": 11, "uid": winner.solution["SolutionUID"], "us": 9.0},
        {"index": 12, "name": runner_up.solution["SolutionNameMin"], "us": 12.0},
        {"index": 13, "kernel_name": "broken", "us": 1.0, "status": "error"},
    ]


@needs_generator
def test_gpu_mode_times_installed_kernels_and_writes_the_measured_winner(
    root, tmp_path, monkeypatch
):
    fake_gpu(monkeypatch, tmp_path)
    monkeypatch.setenv("HIPBLASLT_TUNING_FILE", str(tmp_path / "tuning.txt"))
    request = request_for(mode="gpu", backend="gpu", problems=["640x480x320", "1000x300x5000"])
    kernels = engine.context(request, root).kernels
    winner, runner_up = kernels[3], kernels[5]
    bench, sweep = fake_bench(tmp_path, gpu_records(winner, runner_up))
    result = gpu.optimize(
        request, tmp_path / "gpu", logic_root=root, bench=str(bench), devices="0", progress=quiet
    )
    assert result["evidence"] == "measured" and result["outcome"] == "built"
    first = result["sizes"][0]
    assert first["kernels_timed"] == 3 and first["failed_records"] == 1
    assert first["fastest_installed"]["uid"] == "0uNotInThePool"
    assert first["chosen"]["kernel"] == winner.name and first["chosen"]["measured_us"] == 9.0
    assert "not a generator-checked kernel" in first["note"]
    assert first["analytical_choice"]["predicted_us"] > 0
    assert "runtime_edits" not in first  # not an exact row of a shipped file
    assert result["loader_check"]["status"] == "accepted"
    data = corpus.read_logic(result["logic_file"])
    assert len(data["Solutions"]) == 1 and len(data["ExactLogic"]) == 2
    invocations = calls(sweep)
    assert len(invocations) == 2
    for argv in invocations:
        assert argv[argv.index("--algo_method") + 1] == "all"
        assert "--use_gpu_timer" in argv and "--adaptive" in argv
        assert argv[argv.index("--a_type") + 1] == "f16_r"


@needs_generator
@pytest.mark.parametrize(
    "change, reason",
    [
        ({"schema": "other/1"}, "unknown record schema"),
        ({"problem": {"m": 641}}, "problem m"),
        ({"arch": "gfx950"}, "device gfx950"),
        ({"cus": 80}, None),  # a CU-agnostic logic file takes any CU count
        ({"timing_status": "noisy"}, "timing noisy"),
        ({"failures": 2}, "failed the bench's checks"),
    ],
)
def test_gpu_mode_rejects_records_of_another_problem_or_device(
    root, tmp_path, monkeypatch, change, reason
):
    fake_gpu(monkeypatch, tmp_path)
    request = request_for(mode="gpu", problems=["640x480x320"])
    kernel = engine.context(request, root).kernels[3]
    record = dict({"index": 1, "uid": kernel.solution["SolutionUID"], "us": 9.0}, **change)
    bench, _ = fake_bench(tmp_path, [record])
    result = gpu.optimize(
        request, tmp_path / "gpu", logic_root=root, bench=str(bench), progress=quiet
    )
    size = result["sizes"][0]
    if reason is None:
        assert size["chosen"]["kernel"] == kernel.name
        return
    assert size["chosen"] is None and result["evidence"] == "none"
    assert result["outcome"] == "failed" and result["logic_file"] is None
    assert any(key.startswith(reason) for key in size["rejected_records"])


def _json_types(value):
    """The JSON type of a value, and of every member of an object. A whole number is told
    from one with a fraction."""
    if isinstance(value, dict):
        return {name: _json_types(member) for name, member in value.items()}
    return {int: "integer", float: "number"}.get(type(value), type(value).__name__)


def _typed_alike(fake, real):
    """Whether every field of ``fake`` has the type ``real`` gives it. A field the bench
    writes with a fraction may hold a whole number."""
    if isinstance(fake, dict):
        return isinstance(real, dict) and all(
            name in real and _typed_alike(kind, real[name]) for name, kind in fake.items()
        )
    return fake == real or (fake, real) == ("integer", "number")


def test_gpu_mode_takes_a_record_as_hipblaslt_bench_writes_it(tmp_path):
    """A record hipblaslt-bench wrote counts for its own size and device, and the fake bench
    gives each field it writes the JSON type the bench gives it."""
    real = json.loads(BENCH_RECORD.read_text(encoding="utf-8"))
    described, device = real["problem"], real["device"]
    size = {"batch": described["batch_count"], **{name: described[name] for name in "mnk"}}
    arch = device["gcnArchName"].split(":")[0]

    def unusable(record):
        return gpu._check_record(record, size, {}, arch, device["CUs"])

    def flag(record):
        timed = record["timing"]["use_gpu_timer"]
        return type(timed), timed

    assert unusable(real) is None and flag(real) == (int, 1)
    # The bench writes a flag as 0 or 1. Only its 1 is a GPU timing.
    for other in (0, 2, 1.0, True, "1", None):
        record = dict(real, timing=dict(real["timing"], use_gpu_timer=other))
        assert unusable(record) == "not timed with the GPU timer", other
    # It writes the status of a timing with --adaptive only, and a timing without one is unusable.
    assert real["timing"]["status"] == "converged"
    record = dict(real, timing={k: v for k, v in real["timing"].items() if k != "status"})
    assert unusable(record) == "timing without adaptive status"
    record = {"index": 1, "us": 9.5, "arch": device["gcnArchName"], "cus": device["CUs"]}
    bench, _ = fake_bench(tmp_path, [record])
    output = tmp_path / "records.jsonl"
    stated = [word for name in "mnk" for word in (f"-{name}", str(size[name]))]
    stated += ["--batch_count", str(described["batch_count"])]
    stated += ["--transA", described["transA"], "--transB", described["transB"]]
    kinds = _json_types(real)

    def run(*options):
        subprocess.run([str(bench), *stated, "--output_json", str(output), *options], check=True)
        (fake,) = map(json.loads, output.read_text(encoding="utf-8").splitlines())
        assert _typed_alike(_json_types(fake), kinds), fake
        assert fake["problem"] == {name: described[name] for name in fake["problem"]}
        return fake

    # With the options of the sweep the fake writes a usable record, as the bench does.
    fake = run("--use_gpu_timer", "--adaptive")
    assert flag(fake) == (int, 1) and fake["timing"]["status"] == "converged"
    assert unusable(fake) is None
    fake = run("--adaptive")
    assert flag(fake) == (int, 0) and unusable(fake) == "not timed with the GPU timer"
    fake = run("--use_gpu_timer")
    assert "status" not in fake["timing"]
    assert unusable(fake) == "timing without adaptive status"


@needs_generator
def test_gpu_mode_trusts_uids_over_names_and_fails_on_a_bad_exit(root, tmp_path, monkeypatch):
    fake_gpu(monkeypatch, tmp_path)
    request = request_for(mode="gpu", problems=["640x480x320"])
    kernel = engine.context(request, root).kernels[3]
    # A record with an unknown nonzero UID is never matched to a candidate kernel by name.
    conflicting = {"index": 1, "uid": "0uFromAnotherBuild", "name": kernel.name, "us": 9.0}
    bench, _ = fake_bench(tmp_path, [conflicting])
    result = gpu.optimize(
        request, tmp_path / "a", logic_root=root, bench=str(bench), progress=quiet
    )
    assert result["sizes"][0]["chosen"] is None and result["outcome"] == "failed"
    good = {"index": 1, "uid": kernel.solution["SolutionUID"], "us": 9.0}
    bench, _ = fake_bench(tmp_path, [good], exit_code=3)
    with pytest.raises(RuntimeError, match="exited with status 3"):
        gpu.optimize(request, tmp_path / "b", logic_root=root, bench=str(bench), progress=quiet)


@needs_generator
def test_gpu_mode_narrows_devices_and_drops_tuning_overrides(root, tmp_path, monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "-1")
    request = request_for(mode="gpu", problems=["640x480x320"])
    bench, sweep = fake_bench(tmp_path, [])
    with pytest.raises(engine.NeedsInput, match="No GPU is visible"):
        gpu.optimize(request, tmp_path / "gpu", logic_root=root, bench=str(bench), progress=quiet)
    assert calls(sweep) == []
    monkeypatch.setenv("HIPBLASLT_TUNING_FILE", "x")
    environment = gpu.bench_environment("1")
    assert environment["HIP_VISIBLE_DEVICES"] == "1" and "HIPBLASLT_TUNING_FILE" not in environment
    with pytest.raises(ValueError, match="one GPU index"):
        gpu._devices("0,1")


def test_gpu_mode_refuses_a_request_that_rules_out_a_gpu(root, tmp_path, monkeypatch):
    fake_gpu(monkeypatch, tmp_path)
    bench, sweep = fake_bench(tmp_path, [])
    request = from_arguments(
        {"description": "fp16 NN gfx942 64x64x64 without using a GPU", "mode": "gpu"}
    )
    with pytest.raises(engine.NeedsInput, match="rules out a GPU"):
        gpu.optimize(request, tmp_path / "gpu", logic_root=root, bench=str(bench), progress=quiet)
    assert calls(sweep) == []
    # A request without sizes is asked for them before a bench or a logic file is looked at.
    unsized = from_arguments({"arch": "gfx942", "a_type": "fp16", "mode": "gpu"})
    for mode in (gpu.optimize, engine.analytical):
        with pytest.raises(engine.NeedsInput, match="Which problem sizes") as asked:
            mode(unsized, tmp_path / "unsized", logic_root=root, progress=quiet)
        assert asked.value.questions == ["Which problem sizes (M, N, K and batch)?"]
    assert calls(sweep) == [] and not (tmp_path / "unsized").exists()


@needs_generator
def test_gpu_time_budget_stops_the_bench_and_keeps_what_was_measured(root, tmp_path, monkeypatch):
    fake_gpu(monkeypatch, tmp_path)
    request = request_for(mode="gpu", problems=["640x480x320", "1000x300x5000"], time_budget_s=30)
    kernel = engine.context(request, root).kernels[3]
    bench, _ = fake_bench(
        tmp_path, [{"index": 1, "uid": kernel.solution["SolutionUID"], "us": 9.0}]
    )
    real = gpu.sweep
    calls_made = []

    def sweep(*arguments, **options):
        calls_made.append(options["timeout"])
        if len(calls_made) == 2:
            raise gpu.TimedOut("hipblaslt-bench ran past the time budget and was stopped")
        return real(*arguments, **options)

    monkeypatch.setattr(gpu, "sweep", sweep)
    result = gpu.optimize(
        request, tmp_path / "gpu", logic_root=root, bench=str(bench), progress=quiet
    )
    assert all(timeout <= 30 for timeout in calls_made)
    assert result["outcome"] == "partial" and result["stopped_by"].startswith("time budget")
    assert result["sizes"][0]["chosen"]["kernel"] == kernel.name
    assert "skipped" in result["sizes"][1] and result["logic_file"]


def test_a_timed_out_child_is_stopped_with_its_descendants(tmp_path):
    marker = tmp_path / "grandchild-ran"
    grandchild = tmp_path / "grandchild.py"
    grandchild.write_text(
        f"import time\ntime.sleep(3)\nopen({str(marker)!r}, 'w').close()\n", encoding="utf-8"
    )
    child = tmp_path / "child.py"
    child.write_text(
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, {str(grandchild)!r}])\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    started = time.monotonic()
    with pytest.raises(gpu.TimedOut):
        gpu.run([sys.executable, str(child)], cwd=tmp_path, env=dict(os.environ), timeout=1)
    assert time.monotonic() - started < 10
    time.sleep(3.5)
    assert not marker.exists()
    with pytest.raises(gpu.TimedOut):
        gpu.run([sys.executable, "-c", "pass"], cwd=tmp_path, env=None, timeout=0)


def test_runtime_edits_come_from_the_whole_graph():
    def edit(row, param, status="preview", delta=-1.0, **changes):
        item = {
            "node": f"edit:{row}{param}",
            "selector": f"{row}:{param}",
            "exact_index": row,
            "param": param,
            "tier": "runtime",
            "status": status,
            "measurable": True,
            "legality": {"legal": True, "reject_reasons": []},
            "prediction": {"expected_delta_pct": delta},
        }
        item.update(changes)
        return item

    graph = {
        "edits": [
            edit(3, "GlobalSplitU", delta=-1.0),
            edit(3, "WorkGroupMapping", status="not_queued", delta=-4.0),
            edit(3, "StaggerU", status="blocked", delta=-9.0),
            edit(3, "ClusterDim", status="illegal", delta=-8.0),
            edit(3, "PrefetchGlobalRead", tier="compile_time", delta=-7.0),
            edit(3, "Unmeasurable", measurable=False, delta=-6.0),
            edit(1, "GlobalSplitU", delta=-20.0),
        ],
        # Empty on purpose. The summary leaves previews out and is truncated across rows.
        "summary_index": {"next_edits": []},
    }
    ranked = gpu.select_edits(graph, 3, 5)
    assert [item["selector"] for item in ranked] == ["3:WorkGroupMapping", "3:GlobalSplitU"]
    assert gpu.select_edits(graph, 3, 1)[0]["selector"] == "3:WorkGroupMapping"


@needs_generator
def test_gpu_mode_measures_the_graphs_best_runtime_edits_of_an_exact_row(
    root, tmp_path, monkeypatch
):
    fake_gpu(monkeypatch, tmp_path, ids=("0", "2"))
    ctx = engine.context(request_for(mode="gpu", problems=["64x64x64"]), root)
    data = corpus.read_logic(root / HHS)
    (m, n, batch, k, *_), _ = data["ExactLogic"][3]
    request = request_for(mode="gpu", problems=[f"{m}x{n}x{k}x{batch}"])
    kernel = ctx.kernels[0]
    bench, _ = fake_bench(
        tmp_path, [{"index": 1, "uid": kernel.solution["SolutionUID"], "us": 3.0}]
    )
    previews, measured = [], []
    graph = json.loads(
        json.dumps(
            {
                "edits": [
                    {
                        "node": f"edit:{selector}",
                        "selector": selector,
                        "exact_index": int(selector.split(":")[0]),
                        "param": selector.split(":")[1],
                        "tier": "runtime",
                        "status": "preview",
                        "measurable": True,
                        "legality": {"legal": True, "reject_reasons": []},
                        "prediction": {"expected_delta_pct": delta},
                    }
                    for selector, delta in (
                        ("1:GlobalSplitU", -9.0),
                        ("3:WorkGroupMapping", -4.0),
                        ("3:GlobalSplitU", -1.0),
                    )
                ],
                "summary_index": {"next_edits": []},
            }
        )
    )

    def preview(logic, work, graph_path, timeout):
        previews.append((logic, work))
        graph_path.write_text(json.dumps(graph), encoding="utf-8")
        return 0, {}, ""

    def measure(logic, selectors, executable, work, *, devices=None, timeout=1800):
        measured.append((logic, selectors, devices, work))
        return {"status": "measured", "measurements": [], "overlay": None}

    monkeypatch.setattr(gpu, "_preview", preview)
    monkeypatch.setattr(gpu, "measure_edits", measure)
    output = tmp_path / "gpu"
    result = gpu.optimize(
        request, output, logic_root=root, bench=str(bench), devices="2", edits=5, progress=quiet
    )
    edits = result["sizes"][0]["runtime_edits"]
    assert edits["exact_row"] == 3 and [logic for logic, _ in previews] == [root / HHS]
    assert [item["selector"] for item in edits["ranked_by_graph"]] == [
        "3:WorkGroupMapping",
        "3:GlobalSplitU",
    ]
    assert measured[0][:3] == (root / HHS, ["3:WorkGroupMapping", "3:GlobalSplitU"], "2")
    # Each attempt works in its own absolute directory under the output.
    work = measured[0][3]
    assert work.is_absolute() and work.parent == output.resolve()


@pytest.mark.skipif(
    not shutil.which(os.environ.get("KINTSUGI_SCORER", "origami-score")),
    reason="set KINTSUGI_SCORER or put origami-score on PATH",
)
@needs_generator
def test_the_real_graph_proposes_runtime_edits_of_an_exact_row(tmp_path):
    # The graph reads logic only inside this checkout, so this uses the shipped file.
    if not (SHIPPED / HHS).is_file():
        pytest.skip(f"requires the shipped logic file {HHS}")
    ranked, problem = gpu.graph_edits(SHIPPED / HHS, 3, tmp_path, limit=3)
    assert problem is None and ranked
    assert all(item["selector"].startswith("3:") for item in ranked)


@pytest.mark.skipif(
    not shutil.which(os.environ.get("KINTSUGI_SCORER", "origami-score")),
    reason="set KINTSUGI_SCORER or put origami-score on PATH",
)
def test_origami_backends_rank_the_grid_kernels(root):
    for backend in ("origami-analytical", "formocast"):
        request = request_for(
            mode="analytical", backend=backend, problems=["4096x4096x1024", "128x8192x2048"]
        )
        result = engine.rank(request, logic_root=root, top=3, progress=quiet)
        assert result["backend"]["name"] == backend and result["prefilter"]["backend"] == "roofline"
        for item in result["ranking"]:
            values = [candidate["predicted_us"] for candidate in item["candidates"]]
            assert (
                values
                and values == sorted(values)
                and all(math.isfinite(value) for value in values)
            )


# What origami-score answers when it refuses the probe edit itself, not the kernel.
_PROBE_REFUSALS = {
    "unsupported parameter",
    "edit does not start at the incumbent value",
    "expected the stored fields that the edit rewrites",
    "expected the same launch for both kernels",
    "expected TensileLite kernels",
    "The model reads no field that this edit changes.",
    "not the ExactLogic incumbent",
    "exact row mismatch",
    "invalid or duplicate edit id",
}


@pytest.mark.skipif(
    not shutil.which(os.environ.get("KINTSUGI_SCORER", "origami-score")),
    reason="set KINTSUGI_SCORER or put origami-score on PATH",
)
def test_the_origami_probe_edit_is_scorable(root):
    # Fails when origami-score stops accepting the probe edit, which would leave both Origami
    # backends without a single score while every kernel looked merely unsupported.
    request = request_for(mode="analytical", problems=["4096x4096x1024", "128x8192x2048"])
    ctx = engine.context(request, root)
    grid = [
        row
        for row, kernel in enumerate(ctx.kernels)
        if models.OrigamiProbe.refuses(kernel.solution, kernel.stream_k) is None
        and models.OrigamiProbe.unprobeable(kernel.solution) is None
    ]
    assert len(grid) >= 10
    cells = [(row, column) for row in grid for column in range(len(request.problems))]
    for backend in ("origami-analytical", "formocast"):
        probe = models.OrigamiProbe(backend, compute_units=engine._reported_units(ctx))
        scores = probe.scores(ctx.kernels, cells, ctx.header, request.problems)
        refused = {reason for reason in scores.reasons if reason in _PROBE_REFUSALS}
        assert not refused and probe.stale() not in scores.reasons, (backend, scores.reasons)
        scored = {row for row, _ in scores.latency}
        assert len(scored) * 2 >= len(grid), (backend, len(scored), len(grid), scores.reasons)
        assert all(math.isfinite(value) and value > 0 for value in scores.latency.values())


def test_auto_resolves_to_a_backend_that_exists(monkeypatch, tmp_path):
    monkeypatch.setenv("KINTSUGI_SCORER", str(tmp_path / "missing"))
    assert models.resolve("auto") == "roofline"
    with pytest.raises(ValueError, match="not installed"):
        models.resolve("formocast", "gfx942")
    with pytest.raises(ValueError):
        models.resolve("gpu")
    assert Request().target_efficiency == 0.8


@needs_generator
def test_library_mode_builds_every_served_data_type(root, tmp_path):
    request = parse_text(
        "Build me a complete Origami library for all data types on gfx942 without using any "
        "GPUs, within 2 minutes, use roofline"
    )
    served, not_served = engine.served_types(request, root)
    # The tree holds a plain FP16 family and a BF16 family with bias.
    assert [label for _, label in served] == ["fp16", "bf16"]
    assert all(not one.all_types and not one.questions for one, _ in served)
    # gfx942 resolves the 8-bit floats to their FNUZ variants.
    assert {item["type"] for item in not_served} >= {
        "fp32",
        "fp64",
        "int8",
        "fp8 (fnuz)",
        "bf8 (fnuz)",
    }
    result = engine.build_libraries(request, tmp_path / "libs", logic_root=root, progress=quiet)
    assert result["kind"] == "library-set" and result["outcome"] == "built"
    # The 2-minute budget covers the whole job. The first type gets half of what is left after
    # discovery, and the second whatever the first left unused.
    shares = result["budget"]["per_type_s"]
    assert len(shares) == 2 and 50 < shares[0] <= 60 and shares[0] <= shares[1] <= 120
    assert result["budget"]["within_budget"] and result["budget"]["elapsed_s"] <= 120
    rows = result["data_types"]
    assert [row["type"] for row in rows] == ["fp16", "bf16"]
    for row, built in zip(rows, result["libraries"]):
        assert row["outcome"] == built["outcome"] == "built"
        assert row["loader_check"] == "accepted" and row["backend"] == "roofline"
        assert row["kernels"] == len(built["kernels"]) == built["loader_check"]["solutions"] > 0
        assert row["backend_fallback"] is None
        assert row["sizes_at_target"] == row["coverage_sizes"]
        # Every coverage size, the small and irregular ones included, is admitted by a solution
        # TensileLite derived from the written file; the row names its efficiency reference.
        assert row["sizes_unserved_after_derivation"] == 0
        derived = built["coverage"]["after_derivation"]
        assert derived["checked"] and derived["served"] == derived["sizes"] == row["coverage_sizes"]
        assert (
            row["efficiency_reference"] == "best_kernel"
            and row["reference"] == "all candidate kernels"
        )
        assert row["candidate_logic_files"] and row["mean_roofline_efficiency"] > 0
        assert [attempt["backend"] for attempt in row["attempts"]] == ["roofline"]
        logic = corpus.read_logic(row["logic_file"])
        assert logic["LibraryType"] == "Prediction"
        assert os.path.dirname(row["logic_file"]) == str(tmp_path / "libs" / row["type"])
    assert result["libraries"][0]["context"]["problem_type"]["a"] == "H"
    assert result["libraries"][1]["context"]["problem_type"]["a"] == "B"


def test_library_set_retries_with_the_roofline_when_origami_scores_no_kernel(
    root, tmp_path, monkeypatch
):
    request = parse_text("library for all data types on gfx942, no GPU, within 2 minutes")
    calls_made = []

    def fake_build(one, directory, **options):
        calls_made.append((one.spec.a, one.backend, str(directory)))
        if one.backend == "auto":
            return {
                "outcome": "failed",
                "backend": {"name": "origami-analytical"},
                "coverage": {"sizes_served": 0},
                "loader_check": {"status": "not written", "reason": "no_selection", "detail": "x"},
                "budget": {"model_complete": True, "elapsed_s": 0.1},
            }
        return {
            "outcome": "built",
            "backend": {"name": "roofline"},
            "coverage": {"sizes_served": 5, "sizes_at_target": 5, "sizes": 5},
            "loader_check": {"status": "accepted"},
            "kernels": [{}],
            "logic_file": str(directory / "f.yaml"),
        }

    monkeypatch.setattr(engine, "build_library", fake_build)
    result = engine.build_libraries(request, tmp_path / "libs", logic_root=root, progress=quiet)
    assert result["outcome"] == "built"
    assert [(a, backend) for a, backend, _ in calls_made] == [
        ("H", "auto"),
        ("H", "roofline"),
        ("B", "auto"),
        ("B", "roofline"),
    ]
    assert calls_made[1][2].endswith("fp16/roofline")
    for row in result["data_types"]:
        assert row["backend"] == "roofline" and row["backend_fallback"].startswith(
            "origami-analytical scored no kernel"
        )
    # A named backend never falls back, and a set where no type wrote a file fails.
    calls_made.clear()
    named = parse_text("library for all data types on gfx942, no GPU, use origami")
    monkeypatch.setattr(
        engine,
        "build_library",
        lambda one, directory, **options: calls_made.append(one.backend)
        or {
            "outcome": "failed",
            "backend": {"name": "origami-analytical"},
            "coverage": {"sizes_served": 0},
            "loader_check": {"status": "not written", "reason": "no_selection"},
        },
    )
    failed = engine.build_libraries(named, tmp_path / "named", logic_root=root, progress=quiet)
    assert calls_made == ["origami-analytical", "origami-analytical"]
    assert failed["outcome"] == "failed" and "no data type" in failed["loader_check"]["detail"]


def test_library_coverage_includes_small_and_irregular_sizes():
    problems = select.coverage_problems(600)
    keys = {(size["m"], size["n"], size["k"]) for size in problems}
    # Skinny M and N below every global read vector width, and odd K, are asked for.
    assert {(1, 5003, 5003), (2, 1013, 53), (5003, 1, 2), (1, 1, 1)} <= keys
    assert select.edge_problems(600) <= {(*key, 1) for key in keys}
    assert len(problems) == len(select.GRID) ** 3 + len(select.EDGE) ** 3
    short = select.coverage_problems(60)
    assert (1, 2, 1013) in {(size["m"], size["n"], size["k"]) for size in short}
    assert len(short) == len(select.SMALL_GRID) ** 3 + len(select.SMALL_EDGE) ** 3
    # A size of both grids is asked for once.
    shared = select.coverage_problems(grid=(64,), edge=(64, 1))
    keys = [(size["m"], size["n"], size["k"]) for size in shared]
    assert len(keys) == len(set(keys)) == 8 and keys[0] == (64, 64, 64)


class _Record:
    def __init__(self, name, **solution):
        self.name, self.solution, self.stream_k, self.exact_rows = name, solution, None, []


def test_the_cover_keeps_the_only_kernel_of_a_skinny_size():
    # A wide kernel is fastest wherever it applies; only the narrow one admits M = 1.
    kernels = [
        _Record("wide", GlobalReadVectorWidthA=8, MacroTile0=128, MacroTile1=128, DepthU=32),
        _Record("narrow", GlobalReadVectorWidthA=1, MacroTile0=16, MacroTile1=128, DepthU=32),
    ]
    problems = [dict(m=4096, n=4096, k=4096, batch=1), dict(m=1, n=4099, k=4099, batch=1)]
    types = models.Types("H", "H", "H", "S")
    reasons = [
        models.runtime_predicates(kernel.solution, problems[1], {"TransposeA": False}, types)
        for kernel in kernels
    ]
    assert reasons == ["LeadingFree0SizesGreaterOrEqual 8", None]
    scores = models.Scores({"name": "fake"})
    scores.latency = {(0, 0): 1.0, (1, 0): 4.0, (1, 1): 2.0}
    matrix = select.Matrix(kernels, problems, types, models.hardware("gfx942"), scores)
    coverage = select.cover(matrix, 0.8)
    assert sorted(coverage.chosen) == [0, 1] and coverage.report()["all_sizes_at_target"]
    # A pair the derived predicates reject is forgotten, and the size reports no kernel.
    matrix.drop_cells({(1, 1)})
    report = select.cover(matrix, 0.8).report()
    assert report["sizes_unserved"] == 1 and report["unserved"][0]["problem"] == problems[1]


@needs_generator
def test_the_loader_checks_every_size_against_the_derived_solutions(root, tmp_path):
    request = request_for(mode="library", time_budget_s=60)
    result = engine.build_library(request, tmp_path / "lib", logic_root=root, progress=quiet)
    assert result["outcome"] == "built"
    derived = result["coverage"]["after_derivation"]
    assert derived["checked"] and derived["unserved"] == 0
    # The fixture's FP16 candidate kernels read at least 8 elements of M at once, so the skinny
    # sizes are left out with a note.
    sizes = result["coverage_sizes"]
    assert sizes["small_or_irregular_outside_candidates_count"] > 0
    assert all(size["m"] < 8 for size in sizes["small_or_irregular_outside_candidates"])
    assert any("small or irregular sizes left out" in note for note in sizes["notes"])
    # The loader refuses a slot counted on a size its derived predicates reject.
    skinny = dict(m=1, n=4099, k=4099, batch=1)
    square = dict(m=4096, n=4096, k=4096, batch=1)
    verdict = library.validate(result["logic_file"], None, [(square, []), (skinny, [0])])
    assert verdict["status"] == "refused" and verdict["invalid_cells"] == [(0, 1)]
    assert verdict["size_check"]["unserved_sizes"] == [1]
    assert verdict["size_check"]["served"] == 1


@needs_generator
def test_a_cell_the_derived_predicates_reject_is_chosen_again(root, tmp_path, monkeypatch):
    real = library.validate
    seen = []

    def validate(path, rows=None, sizes=None):
        seen.append(sizes)
        if len(seen) == 1:
            counted = [(slot, column) for column, (_, slots) in enumerate(sizes) for slot in slots]
            return {"status": "refused", "detail": "test", "invalid_cells": counted[:1]}
        return real(path, rows, sizes)

    monkeypatch.setattr(library, "validate", validate)
    request = request_for(mode="library", problems=["4096x4096x1024", "128x8192x2048"])
    result = engine.build_library(request, tmp_path / "out", logic_root=root, progress=quiet)
    assert len(seen) == 2 and result["loader_check"]["status"] == "accepted"
    assert all(sizes is not None and len(sizes) == 2 for sizes in seen)
    assert result["coverage"]["after_derivation"]["served"] == 2


def _fake_library(backend, *, served=5, complete=True, elapsed=0.1, logic=None):
    result = {
        "outcome": "built" if served else "failed",
        "backend": {"name": backend},
        "coverage": {"sizes_served": served, "sizes_at_target": served, "sizes": 5},
        "loader_check": (
            {"status": "accepted"}
            if served
            else {"status": "not written", "reason": "no_selection", "detail": "x"}
        ),
        "budget": {"model_complete": complete, "elapsed_s": elapsed},
        "kernels": [{}] if served else [],
        "logic_file": logic if served else None,
    }
    return result


def test_a_library_set_keeps_one_deadline_and_never_retries_a_timeout(root, tmp_path, monkeypatch):
    calls_made = []

    def timed_out(one, directory, **options):
        calls_made.append((one.spec.a, one.backend, one.time_budget_s))
        return _fake_library("origami-analytical", served=0, complete=False)

    monkeypatch.setattr(engine, "build_library", timed_out)
    request = parse_text("library for all data types on gfx942, no GPU, within 10 seconds")
    result = engine.build_libraries(request, tmp_path / "a", logic_root=root, progress=quiet)
    # A type the budget cut short is not built again with the roofline.
    assert [backend for _, backend, _ in calls_made] == ["auto", "auto"]
    assert all(budget <= 10 for _, _, budget in calls_made)
    assert sum(budget for _, _, budget in calls_made[:1]) <= 5
    for row in result["data_types"]:
        assert row["backend_fallback"] is None
        assert "time budget stopped its scoring" in row["backend_fallback_skipped"]
        assert len(row["attempts"]) == 1 and row["attempts"][0]["model_complete"] is False
    assert result["outcome"] == "failed"

    # The retry gets only what is left of the type's share, not a fresh one.
    calls_made.clear()
    clock = [1000.0]
    monkeypatch.setattr(engine.time, "monotonic", lambda: clock[0])

    def slow_then_roofline(one, directory, **options):
        calls_made.append((one.spec.a, one.backend, one.time_budget_s))
        if one.backend == "roofline":
            clock[0] += 1.0
            return _fake_library("roofline", logic=str(directory / "f.yaml"))
        clock[0] += 3.0
        return _fake_library("origami-analytical", served=0)

    monkeypatch.setattr(engine, "build_library", slow_then_roofline)
    result = engine.build_libraries(request, tmp_path / "b", logic_root=root, progress=quiet)
    assert [(a, backend) for a, backend, _ in calls_made] == [
        ("H", "auto"),
        ("H", "roofline"),
        ("B", "auto"),
        ("B", "roofline"),
    ]
    assert calls_made[0][2] == pytest.approx(5.0) and calls_made[1][2] == pytest.approx(2.0)
    # The second type gets what is left of the job, 10 - 4 s.
    assert calls_made[2][2] == pytest.approx(6.0) and calls_made[3][2] == pytest.approx(3.0)
    row = result["data_types"][0]
    assert [attempt["backend"] for attempt in row["attempts"]] == ["origami-analytical", "roofline"]
    assert row["elapsed_s"] == pytest.approx(4.0) and result["budget"]["elapsed_s"] == 8.0
    assert result["budget"]["per_type_s"] == [5.0, 6.0] and result["budget"]["within_budget"]

    # A spent share is not retried, and a retry's error stays within its type's row.
    calls_made.clear()

    def spent_then_error(one, directory, **options):
        calls_made.append((one.spec.a, one.backend))
        if one.spec.a == "H":
            clock[0] += 11.0  # beyond the fp16 share of 10 s
            return _fake_library("origami-analytical", served=0)
        if one.backend == "roofline":
            raise engine.Failed("no_checked_kernels", "roofline found nothing")
        return _fake_library("origami-analytical", served=0)

    monkeypatch.setattr(engine, "build_library", spent_then_error)
    big = parse_text("library for all data types on gfx942, no GPU, within 20 seconds")
    result = engine.build_libraries(big, tmp_path / "c", logic_root=root, progress=quiet)
    assert calls_made == [("H", "auto"), ("B", "auto"), ("B", "roofline")]
    fp16, bf16 = result["data_types"]
    assert "share of the time budget is spent" in fp16["backend_fallback_skipped"]
    assert bf16["outcome"] == "failed" and "roofline found nothing" in bf16["detail"]
    assert [attempt["backend"] for attempt in bf16["attempts"]] == ["origami-analytical", None]
    assert result["outcome"] == "failed"

    # A type whose turn comes after the job's budget is spent is not built, and its row says so.
    calls_made.clear()

    def takes_it_all(one, directory, **options):
        calls_made.append((one.spec.a, one.backend))
        clock[0] += 10.0  # the whole budget of the job
        return _fake_library("roofline", logic=str(directory / "f.yaml"))

    monkeypatch.setattr(engine, "build_library", takes_it_all)
    result = engine.build_libraries(request, tmp_path / "d", logic_root=root, progress=quiet)
    assert calls_made == [("H", "auto")]
    fp16, bf16 = result["data_types"]
    assert (fp16["outcome"], bf16["outcome"], result["outcome"]) == (
        "built",
        "failed",
        "partial",
    )
    assert bf16["detail"] == "time budget: the job's budget was spent before this type started"
    assert result["budget"]["per_type_s"] == [5.0, 0.0]


def test_a_library_set_with_one_failed_type_is_partial(root, tmp_path, monkeypatch):
    def mixed(one, directory, **options):
        if one.spec.a == "B":
            raise ValueError("too many pairs")
        return _fake_library("roofline", logic=str(directory / "f.yaml"))

    monkeypatch.setattr(engine, "build_library", mixed)
    request = parse_text("library for all data types on gfx942, no GPU, use roofline")
    result = engine.build_libraries(request, tmp_path / "libs", logic_root=root, progress=quiet)
    assert result["outcome"] == "partial"
    assert [row["outcome"] for row in result["data_types"]] == ["built", "failed"]
    assert "too many pairs" in result["data_types"][1]["detail"]
    assert result["budget"]["per_type_s"] == [600.0, 600.0]


def test_an_all_types_request_no_type_can_serve_asks_why(root, tmp_path):
    request = from_arguments(
        {"arch": "gfx942", "mode": "library", "all_types": True, "d_type": "fp6"}
    )
    served, not_served = engine.served_types(request, root)
    assert not served and not_served
    with pytest.raises(engine.NeedsInput) as error:
        engine.build_libraries(request, tmp_path / "libs", logic_root=root, progress=quiet)
    question = error.value.questions[0]
    assert question.startswith("No data type has checked candidate kernels on gfx942")
    assert "fp16:" in question and "output or compute type" in question
