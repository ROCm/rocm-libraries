# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The catalog of run-time conditions is derived from the runtime, the client and a library's
header, pinned to those sources, and checked against the request a command states."""

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest
from kintsugi.advisor import models
from kintsugi.advisor.zeroshot import conditions, mx

from . import zeroshot_fakes as fakes

SIZE = {"m": 10, "n": 20, "k": 30, "batch": 1}


@pytest.fixture(autouse=True)
def _fresh_sources():
    conditions.clear_cache()
    yield
    conditions.clear_cache()


def _statuses(header, kernels=()):
    return {row["condition"]: row for row in conditions.for_library(header, list(kernels))}


REAL_TEXT = conditions._text.__wrapped__


def _patched(monkeypatch, edits):
    """Serve edited source text. ``edits`` maps a source name to a function of its text."""
    monkeypatch.setattr(
        conditions, "_text", lambda name: edits.get(name, lambda text: text)(REAL_TEXT(name))
    )
    conditions.clear_cache()


# --- the catalog is derived, and pinned to its sources ---------------------------------------


def test_every_runtime_predicate_and_client_option_is_classified():
    assert conditions.unclassified() == {"predicates": [], "options": []}
    predicates, options = conditions.runtime_predicates(), conditions.bench_options()
    other = [name for names in conditions.OTHER_PREDICATES.values() for name in names.split()]
    assert len(other) == len(set(other)) and set(other) <= set(predicates)  # none stale
    assert not [name for name in other if predicates[name]["reads"]]  # none in two classes
    stated = conditions.request_options()
    rest = [name for names in conditions.OTHER_OPTIONS.values() for name in names.split()]
    assert len(rest) == len(set(rest)) and set(rest) | stated == set(options)
    assert not stated & set(rest)
    # every predicate type string in the header was parsed, whatever its indentation
    text = conditions._text("predicates")
    assert len(re.findall(r"static\s+std::string\s+Type\(\)", text)) == len(predicates)


# What decides from the files a pull request changes whether it runs the Kintsugi suites.
COMPONENT_CI = conditions.PROJECT.parents[1] / ".github" / "scripts" / "component_ci.py"


def test_a_change_to_a_file_kintsugi_parses_runs_the_suites():
    """A pull request that changes a hipBLASLt file that the catalog or the MX tables are
    derived from runs the Kintsugi lane, which checks that Kintsugi still reads the file."""
    if not COMPONENT_CI.is_file():
        pytest.skip(".github/scripts is not in this tree")
    sys.path.insert(0, str(COMPONENT_CI.parent))  # for its ci_utils
    try:
        spec = importlib.util.spec_from_file_location("component_ci", COMPONENT_CI)
        component_ci = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(component_ci)
    finally:
        sys.path.remove(str(COMPONENT_CI.parent))
    parsed = {*conditions.SOURCES.values(), conditions.HOST_SOURCE, *mx.SOURCES.values()}
    missed = sorted(
        name
        for name in parsed
        if not component_ci.detect_changed_components({f"projects/hipblaslt/{name}"})["kintsugi"]
    )
    assert not missed


PREDICATE = (
    "\n{indent}struct Fresh : public Predicate_CRTP<Fresh, X>\n{indent}{{\n"
    '{indent}    static std::string Type()\n{indent}    {{\n{indent}        return "{name}";\n'
    "{indent}    }}\n{body}{indent}}};\n"
)


@pytest.mark.parametrize("indent", ["", "        ", "            ", "\t"])
def test_a_new_predicate_is_reported_at_any_indentation(monkeypatch, indent):
    added = PREDICATE.format(indent=indent, name="FreshCheck", body="")
    _patched(monkeypatch, {"predicates": lambda text: text + added})
    assert conditions.unclassified()["predicates"] == ["FreshCheck"]


def test_a_new_option_is_reported_in_any_option_group(monkeypatch):
    first = lambda text: text.replace(  # noqa: E731
        '("version"',
        '("fresh_option",\n         value<int>(&x),\n         "new")\n\n        ("version"',
    )
    _patched(monkeypatch, {"bench": first})
    assert conditions.unclassified()["options"] == ["fresh_option"]
    second = lambda text: text + (  # noqa: E731
        '\n    more.add_options()\n        ("late_option", bool_switch(&y), "another group");\n'
    )
    _patched(monkeypatch, {"bench": second})
    assert conditions.unclassified()["options"] == ["late_option"]
    assert conditions.bench_options()["late_option"]["flag"] is True


def test_a_predicate_that_reads_a_request_property_joins_its_condition(monkeypatch):
    body = (
        "                bool operator()(P const& problem) const\n                {\n"
        "                    return problem.d().strides()[1] > 0;\n                }\n"
    )
    added = PREDICATE.format(indent="  ", name="PaddedOnly", body=body)
    _patched(monkeypatch, {"predicates": lambda text: text + added})
    assert "PaddedOnly" in conditions.predicate_reads("storage")
    assert conditions.unclassified()["predicates"] == []
    assert any(
        "PaddedOnly" in item
        for item in conditions.definitions()["padded_leading_dimensions"]["predicates"]
    )


def test_an_accessor_in_a_comment_or_a_string_is_not_a_read(monkeypatch):
    body = '                // problem.beta() is not read\n                const char* s = ".strides()";\n'
    added = PREDICATE.format(indent="    ", name="Quiet", body=body)
    _patched(monkeypatch, {"predicates": lambda text: text + added})
    assert conditions.runtime_predicates()["Quiet"]["reads"] == []


def test_the_conditions_cover_every_request_property_the_runtime_reads():
    names = {condition.name for condition in conditions.conditions()}
    required = {
        "beta",
        "c_differs_from_d",
        "c_equals_d",
        "bias",
        "padded_leading_dimensions",
        "padded_batch_strides",
        "general_batched",
        "alpha_host_scalar",
        "alpha_device_scalar",
        "alpha_vector",
    }
    assert required <= names
    # the batch count is an axis of the challenge sizes, and its predicates read a size
    assert "batch" not in names
    sizes = next(v for k, v in conditions.OTHER_PREDICATES.items() if k.startswith("sizes"))
    assert {"BatchSizeEqual", "BatchSizeMultiple"} <= set(sizes.split())
    activations = conditions.bench_activations()
    assert {
        f"activation_{item['activation'] or name}" for name, item in activations.items()
    } <= names
    varied = {condition.reads for condition in conditions.conditions()}
    assert set(conditions.ACCESSORS) <= varied  # no request property without a condition
    definitions, options = conditions.definitions(), conditions.bench_options()
    for condition in conditions.conditions():
        found = definitions[condition.name]
        assert found["predicates"], condition.name  # a runtime predicate reads it
        assert set(condition.options) <= set(options), condition.name  # the client states it
        assert all(re.search(r":\d+\)$", item) for item in found["predicates"] + found["options"])
        assert condition.varies() <= set(conditions.FIELDS), condition.name
    assert set(conditions.MODEL_FIELDS) <= models.REQUEST_FIELDS


@pytest.mark.generator
def test_stride_assertions_and_alpha_modes_come_from_their_sources():
    from tensilelite.Contractions import ASSERT_DIM_MAP_PREDICATES

    assertions = conditions.stride_assertions()
    assert assertions == {k: v for k, v in ASSERT_DIM_MAP_PREDICATES.items() if "Stride" in k}
    assert set(assertions.values()) <= set(conditions.predicate_reads("storage"))
    assert set(assertions) == set(models.STRIDE_ASSERTIONS)  # the size model evaluates each
    modes = conditions.alpha_modes()
    assert modes["request_modes"] == [0, 1, 2, 4] and modes["host_modes"] == [0, 1, 4]
    vectors = [c.name for c in conditions.conditions() if c.name.startswith("alpha_vector")]
    assert vectors == ["alpha_vector", "alpha_vector_mode_2"]  # one per vector bit of the mask


def test_the_host_copies_are_pinned_to_the_host_source():
    # a library-free session is denied the host's directory, so the catalog carries copies
    facts = conditions.host_facts()
    assert facts["vector_mode"] == conditions.HOST_VECTOR_MODE
    for epilogue, activation in conditions.HOST_ACTIVATIONS.items():
        assert facts["activations"][epilogue] == activation, epilogue
    switch = r"case hipblaslt_activation_type::\w+:\s*epilogue\[i\]\s*=\s*HIPBLASLT_EPILOGUE_(\w+);"
    found = re.findall(switch, conditions._text("bench_cases"))
    forwarded = {epilogue for epilogue in found if "BIAS" not in epilogue}
    assert forwarded <= set(conditions.HOST_ACTIVATIONS)  # every epilogue the client sets
    assert conditions.HOST_SOURCE not in conditions.SOURCES.values()


@pytest.mark.generator
def test_the_catalog_reads_nothing_a_library_free_session_is_denied(tmp_path):
    with fakes.session(tmp_path):
        conditions.clear_cache()
        found = conditions.catalog([("a", "NN", fakes.HEADER, [], None)])
        request, problems = conditions.request_of("bench --beta 1", SIZE, "NN", fakes.HEADER)
    assert found["counts"]["planned"] > 0 and not problems and request["beta"] == 1
    with fakes.session(tmp_path), pytest.raises(conditions.CatalogError, match="may not read"):
        conditions.host_facts()


@pytest.mark.generator
def test_a_new_alpha_vector_bit_becomes_a_condition(monkeypatch):
    wider = lambda text: text.replace(
        "ScaleAlphaVecVectorMask      = 0x3", "ScaleAlphaVecVectorMask = 0xb"
    )  # noqa: E731
    _patched(monkeypatch, {"alpha_modes": wider})
    assert conditions.alpha_modes()["request_modes"] == [0, 1, 2, 8, 4]
    row = _statuses(fakes.HEADER)["alpha_vector_mode_8"]
    assert row["status"] == "excluded" and "host sets only modes [0, 1, 4]" in row["reason"]


def test_the_client_options_carry_their_defaults_and_kinds():
    options = conditions.bench_options()
    assert options["beta"]["default"] == 0.0 and options["alpha"]["default"] == 1.0
    assert (
        options["batch_count"]["default"] == 1 and options["activation_type"]["default"] == "none"
    )
    assert options["c_equal_d"] == dict(options["c_equal_d"], flag=True, default=False)
    # A value<bool> option is a switch too. The client's parser sets it without an argument.
    assert options["any_stride"]["flag"] is True and options["any_stride"]["default"] is False
    assert options["flush"]["flag"] is True and options["print_kernel_info"]["flag"] is True
    assert options["lda"]["default"] is None and options["workspace"]["default"] is None
    assert conditions._codes("batch_mode") == {0: "strided", 1: "general"}
    assert conditions._codes("scaleA")[1] == "scalar" and conditions._codes("scaleA")[2] == "vector"
    assert conditions._listed("bias_source") == ["a", "b", "d"]
    assert "default" in conditions._listed("bias_type")


@pytest.mark.generator
def test_the_activations_follow_the_client_switch_and_the_host():
    from tensilelite.Activation import ActivationType

    names = conditions.bench_activations()
    assert names["swish"]["activation"] == "silu" and names["relu"]["activation"] == "relu"
    assert "none" not in names
    # the client accepts sigmoid by name and its epilogue switch never forwards it
    assert names["sigmoid"] == {"activation": None, "forwarded": None}
    forwarded = {name for name, item in names.items() if item["forwarded"]}
    assert forwarded == {"relu", "gelu", "swish", "clamp"}
    cases = conditions._text("bench_cases").splitlines()
    assert all(f"::{name}:" in cases[names[name]["forwarded"] - 1] for name in forwarded)
    admitted = conditions.library_activations(fakes.HEADER)
    assert set(admitted) <= set(ActivationType.lookup) and "none" not in admitted
    assert conditions.library_activations(fakes.PLAIN_HEADER) == []
    assert conditions.library_activations(dict(fakes.HEADER, ActivationType="relu")) == ["relu"]


@pytest.mark.generator
def test_an_activation_the_client_starts_to_forward_becomes_planned(monkeypatch):
    row = _statuses(fakes.HEADER)["activation_sigmoid"]
    assert row["status"] == "excluded" and "never forwards it" in row["reason"]
    assert row["evidence"] == {"client": conditions.SOURCES["bench_cases"]}
    forward = lambda text: text.replace(  # noqa: E731
        "                case hipblaslt_activation_type::clamp:\n"
        "                    epilogue[i]    = HIPBLASLT_EPILOGUE_CLAMP_EXT;",
        "                case hipblaslt_activation_type::sigmoid:\n"
        "                    epilogue[i]    = HIPBLASLT_EPILOGUE_SIGMOID;\n"
        "                    break;\n"
        "                case hipblaslt_activation_type::clamp:\n"
        "                    epilogue[i]    = HIPBLASLT_EPILOGUE_CLAMP_EXT;",
        1,
    )
    _patched(monkeypatch, {"bench_cases": forward})
    assert conditions.bench_activations()["sigmoid"]["activation"] == "sigmoid"
    assert _statuses(fakes.HEADER)["activation_sigmoid"]["status"] == "planned"


def test_the_client_layout_rule_is_pinned_to_its_source(monkeypatch):
    assert conditions.client_layout()["strides_kept_with"] == "any_stride"
    assert conditions.stored(SIZE, "TN") == models.stored_shape(10, 20, 30, True, False)
    changed = lambda text: text.replace(
        "raise(ldc[i], M[i]);", "raise(ldc[i], N[i]);"
    )  # noqa: E731
    _patched(monkeypatch, {"bench_layout": changed})
    with pytest.raises(conditions.CatalogError, match="layout rule changed"):
        conditions.request_of("bench", SIZE, "NN")


def test_a_missing_source_is_an_error_not_an_empty_catalog(monkeypatch):
    monkeypatch.setattr(conditions, "PROJECT", Path("/nonexistent"))
    with pytest.raises(conditions.CatalogError, match="ContractionProblemPredicates.hpp"):
        conditions.runtime_predicates()


@pytest.mark.parametrize(
    "source, edit, read, words",
    [
        (
            "alpha_modes",
            lambda text: text.replace("ScaleAlphaVecDeviceScalarBit", "DeviceScalarBit"),
            conditions.alpha_modes,
            r"ScaleAlphaVec\.hpp: ScaleAlphaVecDeviceScalarBit not found",
        ),
        (
            "predicates",
            lambda text: text + "\nstruct Open : public Predicate_CRTP<Open, X>\n{\n",
            conditions.runtime_predicates,
            r"ContractionProblemPredicates\.hpp: unbalanced \{ at line \d+",
        ),
        (
            "predicates",
            lambda text: text + '\nstatic std::string Type()\n{\n    return "Stray";\n}\n',
            conditions.runtime_predicates,
            r"ContractionProblemPredicates\.hpp:\d+: a predicate type outside any struct",
        ),
        (
            "assertions",
            lambda text: text.replace("ASSERT_DIM_MAP_PREDICATES", "ASSERT_DIM_PREDICATES"),
            conditions.stride_assertions,
            r"Contractions\.py: ASSERT_DIM_MAP_PREDICATES not found",
        ),
        (
            "bench",
            lambda text: text.replace('("version"', '(std::string("version")', 1),
            conditions.bench_options,
            r"client\.cpp:\d+: an option without a name",
        ),
        (
            "bench_cases",
            lambda text: text.replace(
                "epilogue[i]    = HIPBLASLT_EPILOGUE_CLAMP_EXT;",
                "epilogue[i]    = HIPBLASLT_EPILOGUE_TANH;",
            ),
            conditions.bench_activations,
            r"testing_matmul\.hpp:\d+: the client sets epilogue TANH, whose host activation is "
            "not recorded",
        ),
    ],
)
def test_a_source_that_no_longer_reads_as_it_did_is_an_error(
    monkeypatch, source, edit, read, words
):
    assert edit(REAL_TEXT(source)) != REAL_TEXT(source)
    _patched(monkeypatch, {source: edit})
    with pytest.raises(conditions.CatalogError, match=words):
        read()


@pytest.mark.parametrize(
    "module, words",
    [
        ("tensilelite.Common.DataType", "the generator's data types: "),
        pytest.param(
            "tensilelite.Activation",
            "the generator's activation table: ",
            marks=pytest.mark.generator,  # the type codes are read first, and for real
        ),
    ],
)
def test_no_library_header_is_read_without_the_generator(monkeypatch, module, words):
    """The type codes and the activation whitelist of a header are TensileLite's own tables.
    A process that cannot import them has no catalog, and says which table it lacks."""
    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(conditions.CatalogError, match=words):
        conditions.catalog([("a", "NN", fakes.HEADER, [], None)])


# --- the request a command makes the client issue --------------------------------------------


def test_a_command_without_client_options_issues_the_default_request():
    request, problems = conditions.request_of("fakebench --size 1x2x3 --lib x", SIZE, "NN")
    assert not problems and set(request) == set(conditions.FIELDS)
    assert request["beta"] == 0 and request["alpha"] == 1 and request["alpha_source"] == "host"
    assert request["c_equals_d"] is False  # the client's default, C and D apart
    assert request["bias"] is False and request["activation"] == "none" and request["batch"] == 1
    assert request["batch_layout"] == "strided" and request["workspace_bytes"] is None
    assert (request["lda"], request["ldb"], request["ldc"], request["ldd"]) == (10, 30, 10, 10)
    assert (request["stride_a"], request["stride_d"]) == (10 * 30, 10 * 20)
    transposed, _ = conditions.request_of("bench", SIZE, "TC")
    assert (transposed["lda"], transposed["ldb"]) == (30, 20)


@pytest.mark.generator
def test_stated_options_are_read_with_the_clients_own_layout_rule():
    request, problems = conditions.request_of(
        "bench --beta 0.5 --c_equal_d --alpha 2 --batch_count 3 --lda 4 --ldb 64 --stride_a 0 "
        "--activation_type swish --bias_vector --bias_type f32_r --workspace 4096",
        SIZE,
        "NN",
    )
    assert not problems
    assert request["beta"] == 0.5 and request["c_equals_d"] is True and request["alpha"] == 2
    assert request["lda"] == 10 and request["ldb"] == 64  # raised to the stored rows; kept above
    assert request["stride_a"] == 300 and request["stride_b"] == 64 * 20  # raised to packed
    assert request["activation"] == "silu" and request["bias_type"] == "f32_r"
    assert request["batch"] == 3 and request["workspace_bytes"] == 4096
    kept, problems = conditions.request_of(
        "bench --any_stride --stride_a 0 --stride_b 1 --stride_c 2 --stride_d 3", SIZE, "NN"
    )
    assert not problems and [kept[f"stride_{o}"] for o in "abcd"] == [0, 1, 2, 3]
    assert conditions.request_of("bench --any_stride --stride_a 5", SIZE, "NN")[1] == [
        f"--any_stride is stated without --stride_{o}" for o in "bcd"
    ]
    default, _ = conditions.request_of("bench --bias_vector", SIZE, "NN", fakes.HEADER)
    assert default["bias_type"] == "f16_r"  # the default bias type is the library's D type


@pytest.mark.parametrize(
    "command, words",
    [
        ("bench --lda 40 --lda 50", "--lda is stated twice: the client would hold both values"),
        ("bench --beta 1 --beta 2", "--beta is stated twice"),
        ("bench --beta bad --beta 1", "--beta bad is not a value of the option"),
        ("bench --alpha 1_000", "--alpha 1_000 is not a value of the option"),
        ("bench --batch_count 0x10", "--batch_count 0x10 is not a value of the option"),
        ("bench --workspace -5", "--workspace -5 is not a value of the option"),
        # every value is read, of a part that does not count and of an option beside a condition
        ("bench --beta 1 --betai bad --c_equal_d", "--betai bad is not a value of the option"),
        (
            "bench --activation_type relu --activation_arg1 bad",
            "--activation_arg1 bad is not a value of the option",
        ),
        ("bench --iters 1.5", "--iters 1.5 is not a value of the option"),
        # a number the option's type does not hold, where sscanf reads another one without an error
        (
            "bench --activation_type relu --activation_arg1 1e40",
            "--activation_arg1 1e40 is not a value of the option",
        ),
        (
            "bench --activation_type relu --activation_arg1 1e-60",
            "--activation_arg1 1e-60 is not a value of the option",
        ),
        ("bench --activation_arg1 1e-400", "--activation_arg1 1e-400 is not a value of the option"),
        ("bench --beta 1e-400", "--beta 1e-400 is not a value of the option"),
        ("bench --iters 2147483648", "--iters 2147483648 is not a value of the option"),
        ("bench --workspace 18446744073709551616", "is not a value of the option"),
        ("bench --bet 1", "--bet abbreviates --beta: state the option in full"),
        ("bench --beta", "--beta has no value"),
        ("bench --beta one", "--beta one is not a value of the option"),
        ("bench --activation_type tanh", "--activation_type tanh is not a value of the client"),
        ("bench --activation_type sigmoid", "does not forward --activation_type sigmoid"),
        ("bench --scaleA 3", "--scaleA 3 is not scalar or vector scaling"),
        ("bench --device_scalar_alpha --scaleAlpha_vector", "are both stated"),
        ("bench --beta '1", "the command does not parse"),
        # another runner may join a value to an option, and a switch takes a truth value alone
        ("mybench run --c_equal_d=maybe", "--c_equal_d maybe is not a value of the option"),
    ],
)
def test_a_command_that_misstates_an_option_is_a_problem(command, words):
    assert any(words in problem for problem in conditions.request_of(command, SIZE, "NN")[1])


def _check(name, arguments, header=fakes.HEADER, size=SIZE, layout="NN", command="bench {c}"):
    """The problems of one case, with ``arguments`` placed at ``{c}`` of ``command``. A name
    that is no condition of the header is a base case, checked as the command it runs."""
    condition = {c.name: c for c in conditions.conditions(header)}.get(name)
    if condition is None:
        whole = " ".join(command.replace("{c}", arguments).split())
        return conditions.check_case(None, whole, size, layout, header)[1]
    placed = command.replace("{c}", conditions.PLACE)
    return conditions.check_case(condition, placed, size, layout, header, arguments)[1]


@pytest.mark.generator
@pytest.mark.parametrize(
    "name, arguments",
    [
        ("beta", "--beta 0.5 --c_equal_d"),
        ("c_differs_from_d", "--beta 2"),
        ("c_equals_d", "--c_equal_d"),
        ("bias_f32_r", "--bias_vector --bias_type f32_r"),
        ("bias_f16_r", "--bias_vector"),  # the default type is the D type
        ("activation_silu", "--activation_type swish"),
        ("padded_leading_dimensions", "--lda 13 --ldb 33 --ldc 13 --ldd 13"),
        ("alpha_host_scalar", "--alpha 2"),
        ("alpha_vector", "--scaleAlpha_vector"),
        (None, ""),
        (None, "--beta 0 --alpha 1 --batch_count 1"),  # the defaults, stated
    ],
)
def test_a_command_that_states_the_condition_and_nothing_else_is_accepted(name, arguments):
    assert _check(name, arguments) == []


@pytest.mark.generator
@pytest.mark.parametrize(
    "name, arguments, words",
    [
        ("beta", "--beta 0 --c_equal_d", "beta is 0.0: it must be nonzero"),
        ("beta", "--beta 0.5", "c_equals_d is False: it must be True"),
        ("c_differs_from_d", "--beta 0.5 --c_equal_d", "c_equals_d is True: it must be False"),
        ("alpha_host_scalar", "--alpha 1", "alpha is 1.0: it must be not 1"),
        ("activation_relu", "--activation_type none", "activation is none: it must be relu"),
        ("activation_relu", "--activation_type gelu", "activation is gelu: it must be relu"),
        ("bias_f32_r", "--bias_vector", "bias_type is f16_r: it must be f32_r"),
        ("bias_f32_r", "--bias_type f32_r", "bias is False: it must be True"),
        ("bias_f16_r", "--bias_vector --bias_source a", "bias_source is a: it must be d"),
        ("padded_leading_dimensions", "--lda 13 --ldb 30 --ldc 13 --ldd 13", "ldb is 30"),
        (
            "padded_leading_dimensions",
            "--lda 4 --ldb 4 --ldc 4 --ldd 4",
            "lda is 10: it must exceed",
        ),
        ("beta", "--beta 0.5 --c_equal_d --bias_vector", "bias is True, not the False"),
        ("bias_f16_r", "--bias_vector --alpha 3", "alpha is 3.0, not the 1.0"),
        ("beta", "--beta 0.5 --c_equal_d --batch_count 4", "states batch 4; the case is planned"),
        (None, "--beta 0.5", "beta is 0.5, not the 0.0 of the library's base request"),
        (None, "--c_equal_d", "c_equals_d is True, not the False"),
        (
            "padded_leading_dimensions",
            "--lda 13 --lda 14 --ldb 33 --ldc 13 --ldd 13",
            "--lda is stated twice",
        ),
        (
            "bias_f16_r",
            "--bias_vector --bias_type bf16_r",
            "BiasDataTypeWhiteList refuses a bf16_r bias: the header enables f32_r, f16_r",
        ),
    ],
)
def test_a_command_that_states_another_request_is_named(name, arguments, words):
    problems = _check(name, arguments)
    assert any(words in problem for problem in problems), problems


@pytest.mark.generator
def test_batch_and_stride_cases_are_checked_at_their_planned_batch():
    batched = dict(SIZE, batch=4)
    assert _check(None, "--batch_count 4", size=batched) == []
    assert (
        "states batch 1; the case is planned at batch 4"
        in _check(None, "--batch_count 1", size=batched)[0]
    )
    strides = "--batch_count 2 --stride_a 305 --stride_b 605 --stride_c 205 --stride_d 205"
    assert _check("padded_batch_strides", strides, size=dict(SIZE, batch=2)) == []
    packed = strides.replace("305", "300")
    problems = _check("padded_batch_strides", packed, size=dict(SIZE, batch=2))
    assert problems == ["stride_a is 300: it must exceed the packed 300"]
    # a library whose header is not batched refuses a batch, and has no condition on one
    single = dict(fakes.HEADER, Batched=False)
    assert _check(None, "--batch_count 4", header=single, size=batched) == [
        "the library refuses the request: the header has Batched false"
    ]
    excluded = _statuses(single)["padded_batch_strides"]
    assert excluded["status"] == "excluded" and excluded["evidence"] == {"Batched": False}
    assert excluded["reason"] == "the header has Batched false"


BENCH = (
    "env -u X Y=1 ./clients/hipblaslt-bench -m 10 -n 20 -k 30 --transA N --iters 5 "
    "--initialization trig_float --algo_method heuristic --alpha 1 --beta 0 {c}"
)


@pytest.mark.generator
def test_only_a_condition_restates_an_option_of_the_timing_command():
    # the client's parser gives a scalar option its later value, so a timing command may state
    # the base request itself (--alpha 1 --beta 0) and a condition, placed after, its own
    for base in ("bench --alpha 1 --beta 0 {c}", BENCH):
        assert _check(None, "", command=base) == []
        assert _check("beta", "--beta 1 --c_equal_d", command=base) == []
        assert _check("alpha_host_scalar", "--alpha 2", command=base) == []
        # one statement by the command, one by the condition, and no third
        assert _check("beta", "--beta 1 --beta 2 --c_equal_d", command=base) == [
            "--beta is stated 3 times"
        ]
        # only its own options, so beta does not restate alpha
        assert _check("beta", "--beta 1 --c_equal_d --alpha 1", command=base) == [
            "--alpha is stated by the timing command: the arguments of this condition may "
            "restate only --beta, --c_equal_d"
        ]
        # the client reads every statement and refuses a bad one, replaced or not
        bad = base.replace("--beta 0", "--beta bad")
        assert _check("beta", "--beta 1 --c_equal_d", command=bad) == [
            "--beta bad is not a value of the option"
        ]
    assert "--beta is stated twice" in _check("beta", "--beta 1 --beta 2 --c_equal_d")
    assert conditions.request_of("bench --alpha 1 --alpha 1", SIZE, "NN")[1] == [
        "--alpha is stated twice"
    ]
    # a restatement is a problem, and the request read is still the client's, the later value
    request, problems = conditions.request_of("bench --beta 0 --beta 1 --beta 0.5", SIZE, "NN")
    assert request["beta"] == 0.5 and problems == ["--beta is stated 3 times"]
    again, problems = conditions.request_of("bench --c_equal_d --c_equal_d", SIZE, "NN")
    assert again["c_equals_d"] is True  # a switch stays set
    assert problems == ["--c_equal_d is stated twice"]
    # placed before the command's own statement, the condition's value is not the later one
    early = _check("beta", "--beta 1 --c_equal_d", command="bench {c} --alpha 1 --beta 0")
    assert early == [
        "--beta is stated again after the condition's arguments: the client reads the later "
        "value",
        "beta is 0.0: it must be nonzero",
    ]
    # a batch stated again is read as the later one, with no batch problem beside the restatement
    later = _check(
        None, "--batch_count 4", size=dict(SIZE, batch=4), command="bench --batch_count 1 {c}"
    )
    assert later == ["--batch_count is stated twice"]
    # the batch is the case's, and the timing command's to state
    strides = "--stride_a 305 --stride_b 605 --stride_c 205 --stride_d 205"
    batched = _check(
        "padded_batch_strides",
        f"{strides} --batch_count 2",
        size=dict(SIZE, batch=2),
        command="bench --batch_count 2 {c}",
    )
    assert len(batched) == 1 and batched[0].startswith(
        "--batch_count is stated by the timing command: the arguments of this condition may"
    )
    replaced = _check(
        "padded_batch_strides",
        f"{strides} --batch_count 2",
        size=dict(SIZE, batch=2),
        command="bench --batch_count 1 {c}",
    )
    # the later 2 is the batch read, so the case planned at 2 has no other problem
    assert len(replaced) == 1 and replaced[0].startswith(
        "--batch_count is stated by the timing command: the arguments of this condition may"
    )
    # a list option holds every value it is given, so the request would not be the one derived
    lists = {name for name, option in conditions.bench_options().items() if option["list"]}
    assert {f"ld{o}" for o in "abcd"} | {f"stride_{o}" for o in "abcd"} <= lists
    assert not lists & {"alpha", "beta", "batch_count", "workspace", "scaleA", "bias_type"}
    twice = _check("padded_leading_dimensions", "--lda 13 --ldb 33 --ldc 13 --ldd 13 --ldd 14")
    assert twice == ["--ldd is stated twice: the client would hold both values"]


@pytest.mark.generator
@pytest.mark.parametrize(
    "arguments, option",
    [
        ("--iters 1", "--iters"),
        ("-i 1", "--iters"),  # the one-letter spelling is the same option
        ("--initialization zero", "--initialization"),
        ("--transA T", "--transA"),
        ("-m 64", "--sizem"),
        ("--algo_method all", "--algo_method"),
        ("--verify", "--verify"),
    ],
)
def test_a_condition_states_only_options_of_conditions(arguments, option):
    # an iteration count, an initialization, a transpose or a size in a condition's arguments
    # would run another experiment than the plan records
    problems = _check("beta", f"--beta 1 --c_equal_d {arguments}", command=BENCH)
    assert (
        f"{option} is not an option of a run-time condition: the timing command and its "
        "settings state it"
    ) in problems
    # a value that belongs to a planned condition may be stated with it
    clamp = "--activation_type clamp --activation_arg1 0 --activation_arg2 6"
    assert _check("activation_clamp", clamp, command=BENCH) == []
    assert not [n for n in conditions.request_options() if conditions.bench_options()[n]["short"]]


def test_the_clients_own_arguments_are_read_word_for_word():
    def read(command):
        return conditions.request_of(command, SIZE, "NN")

    whole = "env -u X Y=1 ./clients/hipblaslt-bench -m 10 -n 20 -k 30 --batch 3 --beta -1E+2"
    request, problems = read(whole + " --bias_vector --bias_type f32_r")
    # --batch is the spelling the client rewrites to --batch_count; -1E+2 is a number to it
    assert not problems and request["batch"] == 3 and request["beta"] == -100.0
    for command, words in (
        ("hipblaslt-bench --c_equal_d 0", "0 is not an option of the client"),
        ("hipblaslt-bench --unexpected", "--unexpected is not an option of the client"),
        ("hipblaslt-bench -z", "-z is not an option of the client"),
        ("hipblaslt-bench stray", "stray is not an option of the client"),
        (
            "hipblaslt-bench --beta=1",
            "--beta=1: the client reads the value of an option as the next word",
        ),
        ("hipblaslt-bench --beta", "--beta has no value"),
        # the value of an option is the next word, whatever it looks like
        ("hipblaslt-bench --beta --c_equal_d", "--beta --c_equal_d is not a value of the option"),
    ):
        assert any(words in problem for problem in read(command)[1]), command
    # another executable is a replacement runner, and the client options among its words are read
    request, problems = read("mybench run --size 3x4x5 --beta=0.5 extra --fast")
    assert not problems and request["beta"] == 0.5


@pytest.mark.generator
def test_scaling_is_read_for_each_operand():
    rich = dict(fakes.HEADER, UseScaleAB="Vector", UseScaleCD=True)
    assert _check("scale_ab_vector", "--scaleA 2 --scaleB 2", header=rich) == []
    assert _check("scale_cd", "--scaleC 1 --scaleD 1", header=rich) == []
    # half a condition is not the condition
    assert _check("scale_ab_vector", "--scaleB 2", header=rich) == [
        "scale_a is none: it must be vector"
    ]
    assert _check("scale_cd", "--scaleC 1", header=rich) == ["scale_d is none: it must be scalar"]
    # nor is one that the command cancels after the arguments
    later = "hipblaslt-bench {c} --scaleA 0 --scaleD 0"
    problems = _check("scale_ab_vector", "--scaleA 2 --scaleB 2", header=rich, command=later)
    assert problems == [
        "--scaleA is stated again after the condition's arguments: the client reads the later "
        "value",
        "scale_a is none: it must be vector",
    ]
    assert "--scaleD is stated again after the condition's arguments" in " ".join(
        _check("scale_cd", "--scaleC 1 --scaleD 1", header=rich, command=later)
    )
    scalar = dict(fakes.HEADER, UseScaleAB="Scalar")
    assert "UseScaleAB refuses vector scaling" in " ".join(
        _check("scale_ab_scalar", "--scaleA 1 --scaleB 2", header=scalar)
    )
    # a code that is no scaling format is named, and the rest is still checked
    invalid = _check("scale_ab_scalar", "--scaleA 99 --scaleB 2", header=scalar)
    assert invalid[0] == "--scaleA 99 is not scalar or vector scaling"
    assert "UseScaleAB refuses vector scaling" in " ".join(invalid)


@pytest.mark.generator
def test_alpha_and_beta_are_what_the_client_converts_them_to():
    char = conditions._type_names()[1]
    codes = {char(code): code for code in range(8)}

    def read(command, header=fakes.HEADER):
        return conditions.request_of(command, SIZE, "NN", header)

    # in single precision (the fixture's compute type) the client hands the library a float
    assert codes["S"] == fakes.HEADER["ComputeDataType"]
    assert read("bench --alpha 1.00000001")[0]["alpha"] == 1.0
    assert read("bench --beta 1e-60")[0]["beta"] == 0.0
    assert _check("alpha_host_scalar", "--alpha 1.00000001") == ["alpha is 1.0: it must be not 1"]
    assert _check("beta", "--beta 1e-60 --c_equal_d") == ["beta is 0.0: it must be nonzero"]
    assert read("bench --beta 0.5")[0]["beta"] == 0.5
    double = dict(fakes.HEADER, ComputeDataType=codes["D"])
    assert read("bench --alpha 1.00000001", double)[0]["alpha"] == 1.00000001
    # an integer scalar drops the fraction; the default's nonzero beta of 1 stays 1
    integer = dict(fakes.HEADER, ComputeDataType=codes["I"])
    assert read("bench --beta 0.5", integer)[0]["beta"] == 0.0
    assert read("bench --alpha 2.9", integer)[0]["alpha"] == 2.0
    assert read("bench --beta 1", integer)[0]["beta"] == 1.0
    assert "does not fit the client's integer scalar" in read("bench --alpha 3e9", integer)[1][0]
    # with a header without a compute type, a value every scalar type keeps is still known
    unknown = {key: value for key, value in fakes.HEADER.items() if key != "ComputeDataType"}
    assert read("bench --alpha 1 --beta 0", unknown)[1] == []
    assert read("bench --alpha 2", unknown) == (read("bench --alpha 2"))
    assert read("bench --beta 0.5", unknown)[1] == [
        "the library header names no compute type the client has a scalar type for: what it "
        "makes of alpha and beta is unknown"
    ]
    # without a library the scalars are as stated
    assert conditions.request_of("bench --beta 1e-60", SIZE, "NN")[0]["beta"] == 1e-60
    # a finite value the scalar type cannot hold is no request, and is not recorded as one
    for command, words in (
        ("bench --alpha 1e40", "1e+40 is not finite in the client's float32 scalar"),
        ("bench --beta 1e60", "1e+60 is not finite in the client's float32 scalar"),
        ("bench --beta 1e400", "--beta 1e400 is not a value of the option"),
    ):
        request, problems = read(command)
        assert problems == [words], command
        json.dumps(request, allow_nan=False)
    assert read("bench --alpha 1e40", double) == (dict(read("bench", double)[0], alpha=1e40), [])


@pytest.mark.generator
def test_the_imaginary_part_counts_for_a_complex_problem_alone():
    char = conditions._type_names()[1]
    codes = {char(code): code for code in range(8)}

    def read(command, header=fakes.HEADER):
        return conditions.request_of(command, SIZE, "NN", header)

    dropped = "the client drops the imaginary part of a real scalar"
    request, problems = read("bench --alpha 1 --alphai 2")
    assert request["alpha"] == 1.0 and problems == [f"--alphai 2: {dropped}"]
    request, problems = read("bench --beta 0 --betai 2")
    assert request["beta"] == 0.0 and problems == [f"--betai 2: {dropped}"]
    # so an imaginary part alone states neither condition
    assert _check("alpha_host_scalar", "--alpha 1 --alphai 2") == [
        f"--alphai 2: {dropped}",
        "alpha is 1.0: it must be not 1",
    ]
    assert _check("beta", "--beta 0 --betai 2 --c_equal_d") == [
        f"--betai 2: {dropped}",
        "beta is 0.0: it must be nonzero",
    ]
    assert read("bench --alpha 2 --alphai 0 --betai 0")[1] == []  # stated as zero, nothing dropped
    # a complex A input is handed both parts
    both = dict(fakes.HEADER, DataType=codes["C"], ComputeDataType=codes["C"])
    request, problems = read("bench --alpha 1 --alphai 2 --betai 2", both)
    assert request["alpha"] == "1.0+2.0i" and request["beta"] == "0.0+2.0i" and not problems
    # both parts of beta, as of alpha, so the client hands the library 1+2i, not 1
    request, problems = read("bench --beta 1 --betai 2 --c_equal_d", both)
    assert request["beta"] == "1.0+2.0i" and not problems
    assert read("bench --beta 1 --betai 0 --c_equal_d", both)[0]["beta"] == 1.0
    # The bench takes the scalar type from the A input. A complex fp16 or bf16 input gets
    # complex fp32 scalars, as a complex fp32 or fp64 one gets its own type.
    from tensilelite.Common.DataType import DataType

    assert re.search(
        r"hipDataType Talpha = hipblaslt_complex::is_lowp\(TiA\)\s*\? HIP_C_32F\s*"
        r": \(TiA == HIP_C_32F \|\| TiA == HIP_C_64F\) \? TiA\s*: Tc;",
        conditions._text("bench_cases"),
    )
    for a, compute in (("Z", "Z"), ("CH", "C"), ("CBF", "C")):
        a, compute = DataType(a).value, DataType(compute).value
        for header in (
            dict(fakes.HEADER, DataType=a, ComputeDataType=compute),
            dict(fakes.HEADER, DataTypeA=a, ComputeDataType=compute),
            dict(fakes.HEADER, DataTypeA=a, DataType=codes["S"], ComputeDataType=compute),
        ):
            request, problems = read("bench --alpha 1 --alphai 2 --betai 4", header)
            assert (request["alpha"], request["beta"]) == ("1.0+2.0i", "0.0+4.0i")
            assert not problems
    # The storage type of A decides where it differs from the data type of the problem.
    real = dict(fakes.HEADER, DataTypeA=codes["S"], DataType=codes["C"], ComputeDataType=codes["C"])
    request, problems = read("bench --alpha 1 --alphai 2 --betai 4", real)
    assert (request["alpha"], request["beta"]) == (1.0, 0.0)
    assert problems == [f"--alphai 2: {dropped}", f"--betai 4: {dropped}"]
    # A header without an A type is read by its compute type.
    assert not {"DataTypeA", "DataType"} & set(fakes.HEADER)
    request, problems = read("bench --alpha 1 --alphai 2", dict(fakes.HEADER, ComputeDataType=2))
    assert codes["C"] == 2 and request["alpha"] == "1.0+2.0i" and not problems


@pytest.mark.generator
def test_a_bias_stride_the_client_refuses_is_a_problem():
    stated = "--bias_vector --bias_type f32_r --bias_stride"
    assert _check("bias_f32_r", f"{stated} {SIZE['m']}") == []
    assert _check("bias_f32_r", f"{stated} 999999") == [
        "--bias_stride 999999 is above M (10): the client refuses it for a bias that follows D"
    ]
    # the comparison the client makes, not the words of its message (which say the opposite)
    refusal = (
        "if(arg.bias_source == hipblaslt_bias_source::d && arg.bias_stride > arg.M[0] "
        "&& arg.batch_mode == 0) throw std::invalid_argument("
    )
    assert refusal in " ".join(REAL_TEXT("bench").split())


@pytest.mark.generator
def test_an_option_of_a_replacement_runner_is_its_own():
    # the client's options are read among the words of another executable; the rest are its
    # own, in a condition's arguments too
    assert _check("beta", "--beta 1 --c_equal_d --custom", command="mybench run {c}") == []
    assert _check("beta", "--beta 1 --c_equal_d --custom 5", command="mybench run {c}") == []
    # the client itself has no such option
    assert _check("beta", "--beta 1 --c_equal_d --custom", command=BENCH) == [
        "--custom is not an option of the client"
    ]
    # a one-letter word among a condition's arguments could be the client's -i or -m
    assert _check("beta", "--beta 1 --c_equal_d -i 5", command="mybench run {c}") == [
        "-i: a condition states an option by its full name"
    ]


@pytest.mark.generator
@pytest.mark.parametrize("source", "AB")
def test_a_bias_that_follows_a_or_b_cannot_be_stated(source):
    header = dict(fakes.HEADER, Gradient=True, Activation=False, BiasSrc=source)
    assert _statuses(header)["bias_f32_r"]["status"] == "planned"
    lower, size = source.lower(), "M" if source == "A" else "N"
    # the documented arguments request a bias that follows D
    assert _check("bias_f32_r", "--bias_vector --bias_type f32_r", header=header) == [
        f"bias_source is d: it must be {lower}",
        f"the library refuses the request: BiasSrcWhiteList refuses bias source d: the header "
        f"has {lower}",
    ]
    # and the client refuses the source without a bias stride and its gradient mode
    stated = f"--bias_vector --bias_type f32_r --bias_source {lower}"
    assert _check("bias_f32_r", stated, header=header) == [
        f"a bias from source {lower} needs the client's gradient mode and a bias stride of at "
        f"least {size}: no document states that recipe, and this check does not read it"
    ]
    client = REAL_TEXT("bench")
    assert f"Bias stride should be >= {size} when bias source is {source}" in client


PARSER_EDITS = [
    # a value<bool> that reads a word is not a switch
    lambda text: text.replace("ptr->actual_value(true);\n                    return;", "return;"),
    lambda text: text.replace(
        "using bool_switch = value<bool>;", "using bool_switch = value<int>;"
    ),
    # an option matched by a prefix would make an abbreviation an option
    lambda text: text.replace("*argv == prefix + tok->str()", "starts(*argv, prefix + tok->str())"),
    # a scalar that keeps its first value, by a guard or in the setter of a pointer
    lambda text: re.sub(
        r"(value& actual_value\(T val\)\s*\{)", r"\1 if(m_has_actual) return *this;", text, count=1
    ),
    lambda text: text.replace("*m_var_ptr = std::move(val);", "*m_var_ptr = *m_var_ptr;", 1),
    lambda text: text.replace("m_var = std::move(val);", "m_var.push_back(val);", 1),
    # a list that keeps only its last value, in either setter
    lambda text: text.replace("push_back(val);", "assign(1, val);"),
    lambda text: text.replace("(*m_var_ptr).push_back(val);", "(*m_var_ptr) = {val};", 1),
    # a value that is read and not consumed, or an option that is matched and not consumed
    lambda text: re.sub(r"// Skip past the argument's value\s*\+\+argv;\s*--argc;", "", text),
    lambda text: re.sub(
        r"(== prefix \+ tok->str\(\)\)\s*\{)\s*\+\+argv;\s*--argc;", r"\1", text, count=1
    ),
    # words that are not read in order
    lambda text: text.replace("while(argc)\n", "if(argc)\n"),
]


@pytest.mark.parametrize("edit", PARSER_EDITS)
def test_the_parser_rules_are_pinned_to_the_clients_source(monkeypatch, edit):
    found = conditions.client_parser()
    assert found["stated_again"] == {
        "value": "the later value counts",
        "valueVec": "both values are held",
    }
    assert edit(REAL_TEXT("bench_parser")) != REAL_TEXT("bench_parser")
    _patched(monkeypatch, {"bench_parser": edit})
    with pytest.raises(conditions.CatalogError, match="argument parser changed"):
        conditions.request_of("bench --beta 1", SIZE, "NN")


def test_option_kinds_are_what_the_clients_parser_makes_of_them():
    options = conditions.bench_options()
    # scaling formats are numbers, so the options take a value (0 = none, 1 = scalar, 2 = vector)
    for name in ("scaleA", "scaleB", "scaleC", "scaleD"):
        assert options[name]["flag"] is False and options[name]["default"] == 0
    assert conditions._codes("scaleC") == {0: "none", 1: "scalar"}
    request, problems = conditions.request_of("bench --scaleA 1 --scaleB 1", SIZE, "NN")
    assert request["scale_a"] == request["scale_b"] == "scalar" and not problems
    assert request["scale_c"] == request["scale_d"] == "none"
    assert options["iters"]["short"] == "i" and options["sizem"]["short"] == "m"
    assert options["beta"]["short"] is None
    assert (
        "--scaleB has no value" in conditions.request_of("bench --scaleA 1 --scaleB", SIZE, "NN")[1]
    )
    # every value<bool> option is a switch, under either spelling of the type
    source = REAL_TEXT("bench")
    switches = set(re.findall(r'\("([\w-]+)(?:,\w)?",\s*(?:bool_switch|value<bool>)\(', source))
    assert {"any_stride", "flush", "c_equal_d", "print_kernel_info"} <= switches
    assert all(options[name]["flag"] for name in switches)
    valued = {name for name, option in options.items() if not option["flag"]}
    assert not valued & switches and {"alpha", "lda", "workspace", "batch_mode"} <= valued


@pytest.mark.generator
def test_case_values_come_from_the_catalog_and_the_parameters():
    by_name = {c.name: c for c in conditions.conditions(fakes.HEADER)}
    values = conditions.case_values(
        by_name["padded_leading_dimensions"], SIZE, "TN", {"padding": 3}
    )
    assert values == {"lda": 33, "ldb": 33, "ldc": 13, "ldd": 13}  # A is stored K x M under T
    values = conditions.case_values(by_name["padded_batch_strides"], SIZE, "NN", {"padding": 5})
    # the batch is the size's own, and the catalog supplies the strides only
    assert "batch" not in values and values["stride_a"] == 10 * 30 + 5
    assert conditions.case_values(by_name["activation_silu"], SIZE, "NN", {}) == {
        "activation": "swish"  # the client's name for the silu activation
    }
    assert conditions.case_values(by_name["bias_f32_r"], SIZE, "NN", {}) == {
        "bias_type": "f32_r",
        "bias_source": "d",
    }
    assert conditions.case_values(by_name["workspace"], SIZE, "NN", {"workspace_bytes": 9}) == {
        "workspace_bytes": 9
    }


# --- per library, planned or excluded with its evidence --------------------------------------


@pytest.mark.generator
def test_a_library_with_the_epilogue_plans_what_its_header_enables():
    found = _statuses(fakes.HEADER)
    planned = {name for name, row in found.items() if row["status"] == "planned"}
    assert {
        "beta",
        "c_differs_from_d",
        "c_equals_d",
        "padded_leading_dimensions",
    } <= planned
    assert {"padded_batch_strides", "alpha_host_scalar", "alpha_vector"} <= planned
    assert {"bias_f32_r", "bias_f16_r"} <= planned  # one per data type the header enables
    assert {"activation_relu", "activation_gelu", "activation_silu", "activation_clamp"} <= planned
    assert "activation_swish" not in found  # rows are the library's values, not client names
    assert found["alpha_device_scalar"]["status"] == "excluded"
    assert "scalar bit 0x4" in found["alpha_device_scalar"]["reason"]
    assert found["alpha_device_scalar"]["evidence"] == {"UseScaleAlphaVec": 1}
    assert "host sets only modes [0, 1, 4]" in found["alpha_vector_mode_2"]["reason"]
    assert "StridedBatched true" in found["general_batched"]["reason"]
    assert found["scale_ab_scalar"]["status"] == found["scale_cd"]["status"] == "excluded"
    assert "no kernel of the library uses a split workspace" in found["workspace"]["reason"]
    assert all(
        row.get("reason") and row.get("evidence")
        for row in found.values()
        if row["status"] == "excluded"
    )


@pytest.mark.generator
def test_a_library_without_the_epilogue_excludes_it_with_the_header_as_evidence():
    found = _statuses(fakes.PLAIN_HEADER)
    assert found["bias"]["status"] == "excluded" and found["bias"]["evidence"] == {"UseBias": 0}
    for name in ("gelu", "relu", "silu", "clamp"):
        row = found[f"activation_{name}"]
        assert row["status"] == "excluded" and row["evidence"]["Activation"] is False
    assert found["alpha_vector"]["status"] == "excluded"
    assert found["beta"]["status"] == found["padded_batch_strides"]["status"] == "planned"
    integer = _statuses(dict(fakes.HEADER, ActivationComputeDataType=6))  # an integer accumulator
    assert integer["activation_relu"]["status"] == "planned"
    assert "not in the library's ActivationEnumWhiteList" in integer["activation_gelu"]["reason"]


@pytest.mark.generator
def test_every_value_a_header_enables_gets_a_verdict():
    # every activation of the whitelist, whether or not the client can request it
    wide = dict(fakes.HEADER, ActivationType="all")
    found = _statuses(wide)
    enabled = conditions.library_activations(wide)
    assert {"tanh", "abs", "leakyrelu", "swish", "silu"} <= set(enabled)
    reached = {item["activation"] for item in conditions.bench_activations().values()}
    for value in enabled:
        row = found[f"activation_{value}"]
        assert (row["status"] == "planned") == (value in reached), value
        if value not in reached:
            assert "no --activation_type value that requests" in row["reason"] or (
                "never forwards it" in row["reason"]
            )
    # the generator's swish is not what the client's swish requests (silu)
    assert "requests swish" in found["activation_swish"]["reason"]
    # every bias data type the header lists (0 is f32, 4 f16, 7 bf16, 1 f64)
    types = _statuses(dict(fakes.HEADER, BiasDataTypeList=[0, 4, 7, 1]))
    assert {name for name in types if name.startswith("bias")} == {
        "bias_f32_r",
        "bias_f16_r",
        "bias_bf16_r",
        "bias_f64_r",
    }
    assert types["bias_bf16_r"]["status"] == "planned"
    assert types["bias_f64_r"]["status"] == "excluded"
    assert "none requests a f64_r bias" in types["bias_f64_r"]["reason"]
    # a bias enabled with no listed type, and a source the header fixes
    assert (
        "lists no bias data type"
        in _statuses(dict(fakes.HEADER, BiasDataTypeList=[]))["bias"]["reason"]
    )
    sourced = conditions.conditions(dict(fakes.HEADER, BiasSrc="A"))
    assert dict(next(c for c in sourced if c.name == "bias_f16_r").client)["bias_source"] == "a"
    # a source the client has no name for gets no case
    unnamed = _statuses(dict(fakes.HEADER, BiasSrc="E"))["bias_f16_r"]
    assert unnamed["status"] == "excluded"
    assert unnamed["reason"] == "the client's --bias_source has no value e"
    # a type the client does not list by name is requested as its default, if it is the D type
    double = dict(fakes.HEADER, DestDataType=1, BiasDataTypeList=[1])
    assert _statuses(double)["bias_f64_r"]["status"] == "planned"
    assert _check("bias_f64_r", "--bias_vector", header=double) == []


@pytest.mark.generator
def test_an_activation_the_generator_gains_gets_a_verdict(monkeypatch):
    real = conditions.library_activations
    monkeypatch.setattr(
        conditions,
        "library_activations",
        lambda header: real(header) + ["fresh"] * bool(real(header)),
    )
    row = _statuses(fakes.HEADER)["activation_fresh"]
    assert (
        row["status"] == "excluded"
        and "no --activation_type value that requests fresh" in row["reason"]
    )
    assert "activation_fresh" not in _statuses(fakes.PLAIN_HEADER)


@pytest.mark.generator
@pytest.mark.parametrize(
    "change, name",
    [
        ({"UseScaleAlphaVec": 5}, "alpha_device_scalar"),
        ({"UseScaleAB": "Scalar"}, "scale_ab_scalar"),
        ({"UseScaleAB": "Vector"}, "scale_ab_vector"),
        ({"UseScaleCD": True}, "scale_cd"),
        ({"StridedBatched": False}, "general_batched"),
    ],
)
def test_a_feature_the_header_enables_becomes_a_planned_condition(change, name):
    assert _statuses(fakes.HEADER)[name]["status"] == "excluded"
    assert _statuses(dict(fakes.HEADER, **change))[name]["status"] == "planned"


@pytest.mark.generator
def test_library_modes_are_not_conflated():
    # a general-batch library refuses a strided batch, and every case must be general
    general = dict(fakes.HEADER, StridedBatched=False)
    found = _statuses(general)
    assert found["general_batched"]["status"] == "planned"
    strided = found["padded_batch_strides"]
    assert strided["status"] == "excluded"
    assert "StridedBatched false: StridedBatched refuses a strided batch" in strided["reason"]
    assert found["beta"]["status"] == "planned"  # on the library's mandatory general layout
    assert conditions.mandatory(general) == {"batch_layout": "general"}
    assert conditions.mandatory(fakes.HEADER) == {}
    problems = _check(None, "", header=general)
    assert "batch_layout is strided, not the general of the library's base request" in problems
    assert any("the library refuses the request" in problem for problem in problems)
    assert _check(None, "--batch_mode 1", header=general) == []
    assert _check("beta", "--beta 1 --c_equal_d --batch_mode 1", header=general) == []
    # without beta only a nonzero beta is refused, so C and D are still exercised both ways
    no_beta = _statuses(dict(fakes.HEADER, UseBeta=False))
    assert (
        no_beta["beta"]["evidence"] == no_beta["c_differs_from_d"]["evidence"] == {"UseBeta": False}
    )
    assert no_beta["beta"]["status"] == no_beta["c_differs_from_d"]["status"] == "excluded"
    assert no_beta["c_equals_d"]["status"] == "planned"  # same memory, beta zero
    base = conditions.library_base(dict(fakes.HEADER, UseBeta=False), SIZE, "NN")
    assert base["c_equals_d"] is False and base["beta"] == 0  # apart and beta zero, the base cases


@pytest.mark.generator
def test_kernel_fields_decide_the_workspace_condition_and_are_reported():
    kernels = [
        {"GlobalSplitU": -1, "_WorkspaceSizePerElemC": 4, "AssertStrideAEqual": {1: 64}},
        {"GlobalSplitU": 1, "_WorkspaceSizePerElemC": 4, "AssertAlphaValue": 1},
    ]
    found = _statuses(fakes.HEADER, kernels)
    assert found["workspace"]["status"] == "planned"
    assert found["padded_leading_dimensions"]["kernel_assertions"] == {"AssertStrideAEqual": 1}
    assert found["alpha_host_scalar"]["kernel_assertions"] == {"AssertAlphaValue": 1}


@pytest.mark.generator
def test_a_condition_the_client_cannot_state_is_excluded(monkeypatch):
    _patched(monkeypatch, {"bench": lambda text: text.replace('("beta",', '("gamma",')})
    found = _statuses(fakes.HEADER)
    assert found["beta"]["status"] == found["c_differs_from_d"]["status"] == "excluded"
    assert "no option beta" in found["beta"]["reason"]
    assert found["c_equals_d"]["status"] == "planned"


@pytest.mark.generator
def test_the_catalog_lists_every_library_and_says_why_one_gets_no_case():
    found = conditions.catalog(
        [
            ("a", "NN", fakes.HEADER, [], None),
            ("a", "NT", fakes.HEADER, [], "outside the covered set (outcome unchecked)"),
        ]
    )
    assert found["schema"] == conditions.SCHEMA and set(found["sources"]) == set(conditions.SOURCES)
    covered, uncovered = found["libraries"]
    assert covered["covered"] and not uncovered["covered"]
    assert {row["condition"] for row in covered["conditions"]} == {
        row["condition"] for row in uncovered["conditions"]
    }
    assert not [row for row in uncovered["conditions"] if row["status"] == "planned"]
    beta = next(row for row in uncovered["conditions"] if row["condition"] == "beta")
    assert beta["reason"] == "outside the covered set (outcome unchecked)"
    device = next(
        row for row in uncovered["conditions"] if row["condition"] == "alpha_device_scalar"
    )
    assert "scalar bit" in device["reason"]  # its own evidence is kept
    assert found["counts"]["planned"] == sum(
        r["status"] == "planned" for r in covered["conditions"]
    )
    assert "bias_f32_r" in found["definitions"] and found["client_layout"]["rule"]
