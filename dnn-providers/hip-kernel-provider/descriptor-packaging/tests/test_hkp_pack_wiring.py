"""The CMake wiring of a build without rocKE, driven by real sub-configures.

A synthetic consumer includes `HkpPackaging.cmake` and calls its functions, as
`tests/rocke/test_hkp_python_environment.py` does for the rocKE wheel lifecycle.
Here no rocKE wheel, comgr or private import directory exists, and the supplied
interpreter has no pip: a pack wired with `ENABLE_ROCKE OFF` must need none of
them.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from cmake_harness import PKG, SuppliedPython, consumer_preamble
from pack_helpers import GENERIC_TARGETS_JSON

pytestmark = pytest.mark.quick

# Stands in for hkp_pack.py: records how the pack step launched it.
CONSUMER = """
import json
import os
import sys
from pathlib import Path

argv = sys.argv[1:]
out_root = Path(argv[argv.index('--out-root') + 1])
out_root.mkdir(parents=True, exist_ok=True)
(out_root / 'invocation.json').write_text(json.dumps({
    'python': sys.executable,
    'argv': argv,
    'env': {key: os.environ.get(key) for key in
            ('ROCKE_BACKEND', 'ROCKE_CPP_STRICT', 'ROCKE_COMGR_LIB',
             'HKP_PACK_JOBS', 'PYTHONPATH', 'HKP_OP_SCHEMA_REGISTRY',
             'HKP_OP_SCHEMA_REGISTRY_UNAVAILABLE')},
}), encoding='utf-8')
"""


class _Consumer(SuppliedPython):
    def __init__(self, root, *, cmake, make_program):
        self.cmake = cmake
        self.make_program = make_program
        self.source = root / "source with spaces"
        self.build_dir = root / "build with spaces"
        self.source.mkdir(parents=True)
        super().__init__(root, pip=False)
        (self.source / "consumer.py").write_text(CONSUMER, encoding="utf-8")
        (self.source / "authored").mkdir()
        (self.source / "kpack with spaces" / "rocm_kpack").mkdir(parents=True)

    def wire(self, rocke_keywords, *, prelude="", require_dvc=None):
        """One root, wired with `rocke_keywords` spliced into the call, after
        `prelude`. `require_dvc` sets the build's REQUIRE_DVC_DESCRIPTORS option
        before the call when given."""
        option = (
            ""
            if require_dvc is None
            else f"set(HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS {require_dvc})\n"
        )
        self._write(
            prelude
            + option
            + """set(HKP_TOOL "${CMAKE_CURRENT_SOURCE_DIR}/consumer.py")
hkp_wire_pack_target(
    NAME off
    SOURCE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/authored"
    OUT_ROOT "${CMAKE_CURRENT_BINARY_DIR}/off"
    ARCHES gfx942 HIP_COMPILER unused
    ROCM_KPACK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kpack with spaces"
    """
            + rocke_keywords
            + ")\n"
        )

    def register_tests(self, enable_rocke):
        self._write(
            f"""enable_testing()
set(HIPKERNELPROVIDER_ENABLE_TESTS ON)
set(HIPKERNELPROVIDER_ENABLE_ROCKE {enable_rocke})
hkp_register_tests("" unused "" "" "")
"""
        )

    def _write(self, body):
        (self.source / "CMakeLists.txt").write_text(
            consumer_preamble("HkpPackWiring") + body, encoding="utf-8"
        )

    def configure(self, *definitions, python=None, success=True):
        proc = self.run(
            self.cmake,
            "-S",
            self.source,
            "-B",
            self.build_dir,
            "-G",
            "Ninja",
            f"-DCMAKE_MAKE_PROGRAM={self.make_program}",
            f"-DPython3_EXECUTABLE={python or self.python}",
            *definitions,
            success=success,
        )
        return " ".join((proc.stdout + proc.stderr).split())

    def build(self):
        self.run(self.cmake, "--build", self.build_dir, "--target", "hkp_packaging_off")

    def advance_file_clock(self):
        """Wait until the filesystem clock is past every file the last pack wrote, so an
        input edited next is newer than the pack's stamp. Back-to-back writes can share
        a timestamp on a coarse clock, and ninja then sees nothing to redo."""
        packed = [p for p in (self.build_dir / "off").rglob("*") if p.is_file()]
        newest = max(p.stat().st_mtime_ns for p in packed)
        clock = self.root / "filesystem-clock"
        deadline = time.monotonic() + 10
        while True:
            clock.touch()
            if clock.stat().st_mtime_ns > newest:
                return
            assert time.monotonic() < deadline, "filesystem clock did not advance"
            time.sleep(0.01)

    def invocation(self):
        return json.loads(
            (self.build_dir / "off" / "invocation.json").read_text(encoding="utf-8")
        )

    def registered_commands(self):
        ctest = Path(self.cmake).with_name("ctest" + Path(self.cmake).suffix)
        proc = self.run(ctest, "--show-only=json-v1", "--test-dir", self.build_dir)
        return {t["name"]: t["command"] for t in json.loads(proc.stdout)["tests"]}


@pytest.fixture
def consumer(tmp_path, cmake, cmake_make_program):
    return _Consumer(tmp_path, cmake=cmake, make_program=cmake_make_program)


def test_a_root_without_rocke_packs_under_a_base_interpreter_without_pip(consumer):
    """The pack runs under the supplied interpreter with no rocKE environment, no
    private import directory on PYTHONPATH, and rocke pruned as a disabled kind in
    place of the wheel stamp; each excluded family folder reaches the tool. pip is
    absent, so any rocKE wheel step would fail configure or build."""
    consumer.run(consumer.python, "-m", "pip", "--version", success=False)
    consumer.wire("ENABLE_ROCKE OFF EXCLUDE_FOLDERS rocKE asm PACK_JOBS 2")
    consumer.configure()
    consumer.build()

    record = consumer.invocation()
    assert Path(record["python"]) == consumer.python
    pairs = list(zip(record["argv"], record["argv"][1:]))
    assert ("--disable-kind", "rocke") in pairs
    assert ("--exclude-folder", "rocKE") in pairs
    assert ("--exclude-folder", "asm") in pairs
    assert "--rocke-wheel-stamp" not in record["argv"]
    # The harness strips PYTHONPATH from the build's environment, so any value
    # the pack sees is a prepend the command made.
    assert record["env"] == {
        "ROCKE_BACKEND": None,
        "ROCKE_CPP_STRICT": None,
        "ROCKE_COMGR_LIB": None,
        "HKP_PACK_JOBS": "2",
        "PYTHONPATH": None,
        "HKP_OP_SCHEMA_REGISTRY": None,
        "HKP_OP_SCHEMA_REGISTRY_UNAVAILABLE": None,
    }
    assert "path_list_prepend" not in (consumer.build_dir / "build.ninja").read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize("enable_jitkc", [None, "OFF", "ON"])
def test_jitkc_is_a_disabled_kind_exactly_when_the_build_turns_it_off(
    consumer, enable_jitkc
):
    """HIPKERNELPROVIDER_ENABLE_JITKC OFF (or unset) reaches the packer as
    `--disable-kind jitkc`, beside rocke's."""
    prelude = (
        ""
        if enable_jitkc is None
        else f"set(HIPKERNELPROVIDER_ENABLE_JITKC {enable_jitkc})\n"
    )
    consumer.wire("ENABLE_ROCKE OFF", prelude=prelude)
    consumer.configure()
    consumer.build()

    pairs = list(zip(consumer.invocation()["argv"], consumer.invocation()["argv"][1:]))
    assert ("--disable-kind", "rocke") in pairs
    assert (("--disable-kind", "jitkc") in pairs) == (enable_jitkc != "ON")


_EXTRA_ROOT_PRELUDE = """file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/gen/rownorm")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gen/rownorm.manifest.json" "{}")
"""
_EXTRA_ROOT_KEYWORDS = (
    'EXTRA_ROOTS "jitkc/rownorm=${CMAKE_CURRENT_BINARY_DIR}/gen/rownorm" '
    'DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/gen/rownorm.manifest.json" '
)


def test_an_extra_root_reaches_the_packer_and_its_dependency_repacks(consumer):
    """EXTRA_ROOTS reaches the tool as `--extra-root <folder>=<dir>`, and the pack
    reruns when a DEPENDS file changes: the mounted tree is generated at build time,
    so no configure-time glob sees it."""
    consumer.wire(
        "ENABLE_ROCKE OFF " + _EXTRA_ROOT_KEYWORDS, prelude=_EXTRA_ROOT_PRELUDE
    )
    consumer.configure()
    consumer.build()

    argv = consumer.invocation()["argv"]
    mount = f"jitkc/rownorm={(consumer.build_dir / 'gen' / 'rownorm').as_posix()}"
    assert ("--extra-root", mount) in list(zip(argv, argv[1:]))

    record = consumer.build_dir / "off" / "invocation.json"
    first = record.stat().st_mtime_ns
    consumer.advance_file_clock()
    (consumer.build_dir / "gen" / "rownorm.manifest.json").write_text(
        '{"objects": {}}', encoding="utf-8"
    )
    consumer.build()
    assert record.stat().st_mtime_ns > first


def test_an_extra_root_from_a_relative_path_fails_configure(consumer):
    consumer.wire('ENABLE_ROCKE OFF EXTRA_ROOTS "jitkc/rownorm=gen/rownorm"')

    output = consumer.configure(success=False)

    assert "name the generated tree by absolute path" in output


def test_an_extra_root_without_a_folder_fails_configure(consumer):
    consumer.wire('ENABLE_ROCKE OFF EXTRA_ROOTS "/abs/dir"')

    output = consumer.configure(success=False)

    assert "is not '<folder>=<dir>'" in output


def test_the_input_manifest_records_the_extra_root_set(consumer):
    """The mounted set is part of the input manifest, so a generator that does not
    rerun a command whose line changed still repacks when the set changes. A root
    without extra roots writes no such line."""
    manifest = consumer.build_dir / "hkp-off-inputs.txt"
    consumer.wire("ENABLE_ROCKE OFF")
    consumer.configure()
    assert "# extra root:" not in manifest.read_text(encoding="utf-8")

    consumer.wire(
        "ENABLE_ROCKE OFF " + _EXTRA_ROOT_KEYWORDS, prelude=_EXTRA_ROOT_PRELUDE
    )
    consumer.configure()
    mount = f"jitkc/rownorm={(consumer.build_dir / 'gen' / 'rownorm').as_posix()}"
    assert f"# extra root: {mount}" in manifest.read_text(encoding="utf-8")


_ROOT_STATE = """
get_property(_dormant GLOBAL PROPERTY HKP_PACK_DORMANT_LABELS)
get_property(_probe_ok GLOBAL PROPERTY HKP_PACK_PROBE_OK_off)
if(TARGET hkp_packaging_off)
    set(_target TRUE)
else()
    set(_target FALSE)
endif()
message(STATUS "@dormant=${_dormant}@")
message(STATUS "@probe_ok=${_probe_ok}@")
message(STATUS "@target=${_target}@")
"""


def _wire_root_over(source_root, keywords):
    """`_hkp_wire_root` over `source_root` (a CMake-quoted value), with the product
    root's argument layout: STAGE_FILES, then EXTRA_ROOTS and DEPENDS, then
    ENABLE_ROCKE, which ends DEPENDS."""
    stage = 'STAGE_FILES "${CMAKE_CURRENT_SOURCE_DIR}/m.bin" m.bin'
    return f"""set(HKP_TOOL "${{CMAKE_CURRENT_SOURCE_DIR}}/consumer.py")
_hkp_wire_root(
    NAME off
    SOURCE_ROOT {source_root}
    OUT_ROOT "${{CMAKE_CURRENT_BINARY_DIR}}/off"
    ARCHES "gfx942"
    HIP_COMPILER unused
    ROCM_KPACK_DIR "${{CMAKE_CURRENT_SOURCE_DIR}}/kpack with spaces"
    {stage}
    {keywords}
    ENABLE_ROCKE OFF
    EXCLUDE_FOLDERS)
"""


@pytest.mark.parametrize(
    "source_root",
    ['"${CMAKE_CURRENT_SOURCE_DIR}/authored"', '""'],
    ids=["nothing-to-pack", "empty-source-root"],
)
def test_a_root_with_extra_roots_is_wired_when_its_source_root_packs_nothing(
    consumer, source_root
):
    """The probe never sees the extra roots, so a root whose own content packs
    nothing, or that has no source root at all, is still wired when it has extra
    roots: they reach the tool, the STAGE_FILES pair before them stays whole, and
    DEPENDS ends at ENABLE_ROCKE. An empty source root is replaced by an empty
    stand-in that the probe answers for. Without extra roots the same root is
    dormant."""
    (consumer.source / "m.bin").write_bytes(b"model")

    consumer._write(_wire_root_over(source_root, "") + _ROOT_STATE)
    output = consumer.configure()
    assert _reported(output, "target") == "FALSE"
    assert _reported(output, "dormant") == "off"

    consumer._write(
        _EXTRA_ROOT_PRELUDE
        + _wire_root_over(source_root, _EXTRA_ROOT_KEYWORDS)
        + _ROOT_STATE
    )
    output = consumer.configure()
    assert _reported(output, "target") == "TRUE"
    assert _reported(output, "dormant") == ""
    assert _reported(output, "probe_ok") == "TRUE"
    consumer.build()

    argv = consumer.invocation()["argv"]
    pairs = list(zip(argv, argv[1:]))
    mount = f"jitkc/rownorm={(consumer.build_dir / 'gen' / 'rownorm').as_posix()}"
    assert ("--extra-root", mount) in pairs
    assert (consumer.build_dir / "off" / "m.bin").read_bytes() == b"model"
    source = Path(argv[argv.index("--source-root") + 1])
    if source_root == '""':
        assert source == consumer.build_dir / "hkp-off-empty-source-root"
        assert "packing its extra roots alone" in output
    else:
        assert source == consumer.source / "authored"


@pytest.mark.parametrize("require_dvc", [None, "OFF", "ON"])
def test_the_pack_is_strict_about_dvc_exactly_when_the_build_requires_dvc(
    consumer, require_dvc
):
    """REQUIRE_DVC_DESCRIPTORS reaches the packer as --require-dvc: without it an
    un-pulled model is left out with a warning, with it the pack fails."""
    consumer.wire("ENABLE_ROCKE OFF", require_dvc=require_dvc)
    consumer.configure()
    consumer.build()

    assert ("--require-dvc" in consumer.invocation()["argv"]) == (require_dvc == "ON")


@pytest.mark.parametrize(
    "rocke_keywords",
    [
        'ROCKE_INTERP "x"',
        'ROCKE_INTERP ""',
        "ROCKE_INTERP PACK_JOBS 2",
    ],
    ids=["valued", "empty-value", "no-value"],
)
def test_a_rocke_keyword_on_a_root_without_rocke_fails_configure(
    consumer, rocke_keywords
):
    """Each ROCKE_* keyword names a toolchain the build does not have, however it
    is spelled: with a value, with an empty one, or with none."""
    consumer.wire(f"ENABLE_ROCKE OFF {rocke_keywords}")
    diagnostic = consumer.configure(success=False)
    assert "disables rocKE but was wired with ROCKE_INTERP" in diagnostic


def test_a_root_wired_without_enable_rocke_fails_configure(consumer):
    """Neither mode is reachable by omission."""
    consumer.wire("PACK_JOBS 2")
    diagnostic = consumer.configure(success=False)
    assert "was wired without ENABLE_ROCKE" in diagnostic


_STAGED = "eng/predict_engine/gfx942/m.bin"


def _stage(source):
    """STAGE_FILES for one pair: the consumer's m.bin, under _STAGED in the packed tree."""
    return f'STAGE_FILES "{source}/m.bin" {_STAGED}'


def test_a_staged_file_lands_in_the_packed_tree_and_follows_its_source(consumer):
    """A STAGE_FILES pair is copied into OUT_ROOT by the pack command itself, after the
    packer (which wipes the tree) has run, so it ships beside what was packed. Its source
    is an input: editing it copies it again on the next build."""
    (consumer.source / "m.bin").write_bytes(b"first model")
    consumer.wire("ENABLE_ROCKE OFF " + _stage("${CMAKE_CURRENT_SOURCE_DIR}"))
    consumer.configure()
    consumer.build()

    staged = consumer.build_dir / "off" / _STAGED
    assert staged.read_bytes() == b"first model"
    assert (consumer.build_dir / "off" / "invocation.json").is_file()

    consumer.advance_file_clock()
    (consumer.source / "m.bin").write_bytes(b"second model")
    consumer.build()
    assert staged.read_bytes() == b"second model"


def test_a_dropped_stage_pair_repacks_and_leaves_its_file_out(consumer):
    """Dropping a pair changes the pack's input manifest, which forces a repack; the
    repack wipes OUT_ROOT, so the file is gone rather than left behind from before."""
    (consumer.source / "m.bin").write_bytes(b"model")
    consumer.wire("ENABLE_ROCKE OFF " + _stage("${CMAKE_CURRENT_SOURCE_DIR}"))
    consumer.configure()
    consumer.build()
    staged = consumer.build_dir / "off" / _STAGED
    assert staged.is_file()

    consumer.advance_file_clock()
    consumer.wire("ENABLE_ROCKE OFF")
    consumer.configure()
    consumer.build()
    assert not staged.exists()
    assert (consumer.build_dir / "off" / "invocation.json").is_file()


@pytest.mark.parametrize(
    ("stage_files", "diagnostic"),
    [
        (
            'STAGE_FILES "${CMAKE_CURRENT_SOURCE_DIR}/m.bin"',
            "has an odd STAGE_FILES list",
        ),
        (
            'STAGE_FILES "${CMAKE_CURRENT_SOURCE_DIR}/m.bin" ../m.bin',
            "which is not a path inside OUT_ROOT",
        ),
        (
            'STAGE_FILES "${CMAKE_CURRENT_SOURCE_DIR}/m.bin" /rooted/m.bin',
            "which is not a path inside OUT_ROOT",
        ),
    ],
    ids=["odd-list", "climbs-out", "rooted"],
)
def test_a_stage_pair_that_cannot_land_inside_the_tree_fails_configure(
    consumer, stage_files, diagnostic
):
    """A pair missing its destination, or one that would write outside OUT_ROOT, is a
    configure error rather than a file that silently never ships."""
    (consumer.source / "m.bin").write_bytes(b"model")
    consumer.wire(f"ENABLE_ROCKE OFF {stage_files}")
    assert diagnostic in consumer.configure(success=False)


def _collected_ids(command, *, drop_marker=False):
    """The test ids a registered pytest command selects, listed rather than run."""
    argv = [a for a in command if a != "-v"]
    if drop_marker:
        # The `-m <expression>` after the `-m pytest` that starts the module.
        at = argv.index("-m", argv.index("-m") + 1)
        del argv[at : at + 2]
    proc = subprocess.run(
        [*argv, "--collect-only", "-q"], capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return {line for line in proc.stdout.splitlines() if "::" in line}


@pytest.mark.parametrize("enable_rocke", ["ON", "OFF"])
def test_the_registered_suites_collect_tests_rocke_only_with_rocke(
    consumer, enable_rocke
):
    """The two registered pytest entries split the suite between them -- every test
    in exactly one -- and select the tests under tests/rocke/ if and only if the
    build has rocKE. Configured under this interpreter, which can import pytest as
    hkp_register_tests requires."""
    consumer.register_tests(enable_rocke)
    consumer.configure(python=sys.executable)
    commands = consumer.registered_commands()
    assert set(commands) == {
        "hip-kernel-provider-hkp-pack-quick",
        "hip-kernel-provider-hkp-pack",
    }

    quick = _collected_ids(commands["hip-kernel-provider-hkp-pack-quick"])
    standard = _collected_ids(commands["hip-kernel-provider-hkp-pack"])
    everything = _collected_ids(
        commands["hip-kernel-provider-hkp-pack"], drop_marker=True
    )
    assert quick and standard
    assert not quick & standard
    assert quick | standard == everything

    rocke_ids = {i for i in everything if i.startswith("tests/rocke/")}
    assert bool(rocke_ids) == (enable_rocke == "ON")
    assert {i for i in quick | standard if i.startswith("tests/rocke/")} == rocke_ids


@pytest.mark.parametrize(
    ("enable_rocke", "folders", "expected", "offered"),
    [
        (
            "ON",
            "",
            {"gfx950": ["test_fixture:attention"], "gfx942": []},
            ["test_fixture:attention"],
        ),
        ("OFF", "", {"gfx950": [], "gfx942": []}, []),
        ("ON", "rocKE", {"gfx950": [], "gfx942": []}, []),
    ],
    ids=["rocke-on", "kind-disabled", "folder-excluded"],
)
def test_the_root_probe_answers_under_a_base_interpreter_without_pip(
    consumer, rocke_fixture, enable_rocke, folders, expected, offered
):
    """The configure-time probe that decides dormancy and engine availability runs
    the packer's own selection under the pip-less interpreter, through a path with
    spaces, with the build's filters. The fixture's rocKE kernel is scoped to
    gfx950, so only an unfiltered gfx950 ships its engine, while the offered list
    and the per-arch offer name it for gfx950 whatever arches the build packs; a
    probe that could not run would print no JSON at all."""
    shutil.copytree(rocke_fixture, consumer.source / "authored" / "rocKE" / "attention")
    kinds = "rocke" if enable_rocke == "OFF" else ""
    consumer._write(
        f"""_hkp_root_probe(_shipped _offered _by_arch _ok
    "${{CMAKE_CURRENT_SOURCE_DIR}}/authored" "gfx942" "{folders}" "{kinds}")
{_report("ok", "${_ok}")}
{_report("shipped", "${_shipped}")}
{_report("offered", "${_offered}")}
{_report("by_arch", "${_by_arch}")}
"""
    )
    output = consumer.configure()
    assert _reported(output, "ok") == "TRUE"
    assert json.loads(_reported(output, "shipped")) == {"gfx942": expected["gfx942"]}
    assert _reported(output, "offered") == ";".join(offered)
    by_arch = json.loads(_reported(output, "by_arch"))
    # An arch nothing under the filtered root names is absent: nothing ships for it.
    assert {a: by_arch.get(a, []) for a in expected} == expected


def _report(key, value):
    return f'message(STATUS "@{key}={value}@")'


def _reported(output, key):
    return re.search(rf"@{key}=(.*?)@", output).group(1)


def _cmake_string(text):
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _wildcard_pointwise(empty_arch_fixture, destination):
    """A root of one wildcard-arch KDP holding an embedded_source UKD, so it ships
    for whatever arches a build packs and its engine is `test_fixture:solo`."""
    shutil.copytree(empty_arch_fixture, destination)
    kdp_path = destination / "solo.kdp.json"
    kdp = json.loads(kdp_path.read_text(encoding="utf-8"))
    kdp["arch"] = []
    kdp["kernelDescriptors"][0]["kernel_source"] = {
        "kind": "embedded_source",
        "source_file": "PointwiseAdd.cpp",
        "entry_point": "PointwiseAdd",
    }
    kdp_path.write_text(json.dumps(kdp), encoding="utf-8")


def _wire_root(
    name="off", *, arches="gfx942", enable_rocke="OFF", keywords="", exclude=""
):
    """One `_hkp_wire_root` call over the consumer's authored root, with
    EXCLUDE_FOLDERS last as the function requires."""
    return f"""set(HKP_TOOL "${{CMAKE_CURRENT_SOURCE_DIR}}/consumer.py")
_hkp_wire_root(
    NAME {name}
    SOURCE_ROOT "${{CMAKE_CURRENT_SOURCE_DIR}}/authored"
    OUT_ROOT "${{CMAKE_CURRENT_BINARY_DIR}}/{name}"
    ARCHES "{arches}"
    ENABLE_ROCKE {enable_rocke}
    HIP_COMPILER unused
    ROCM_KPACK_DIR "${{CMAKE_CURRENT_SOURCE_DIR}}/kpack with spaces"
    {keywords}
    EXCLUDE_FOLDERS {exclude})
"""


def test_the_op_schema_registry_follows_its_default_until_overridden(consumer):
    """An unset registry follows the default across reconfigures, as when the
    build is pointed at a different hipDNN; an explicit value survives a later
    change of the default."""
    registries = {name: consumer.root / f"{name}.json" for name in "abcd"}
    for path in registries.values():
        path.write_text("{}", encoding="utf-8")
    consumer._write(
        f"""add_library(hipdnn_flatbuffers_sdk INTERFACE IMPORTED)
set(HIPDNN_FLATBUFFERS_SDK_OP_SCHEMA_REGISTRY "${{HKP_TEST_DEFAULT}}")
_hkp_resolve_op_schema_registry()
{_report("registry", "${HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY}")}
"""
    )

    def registry(definition, name):
        output = consumer.configure(f"-D{definition}={registries[name]}")
        return Path(_reported(output, "registry"))

    assert registry("HKP_TEST_DEFAULT", "a") == registries["a"]
    assert registry("HKP_TEST_DEFAULT", "b") == registries["b"]
    assert registry("HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY", "c") == registries["c"]
    assert registry("HKP_TEST_DEFAULT", "d") == registries["c"]


@pytest.mark.parametrize("first", ["empty", "path"])
def test_a_registry_given_on_the_first_configure_is_kept(consumer, first):
    """A value passed on the very first configure that differs from that configure's
    default was set by the user, even when it is empty: no previous default exists for
    it to equal. It is kept on that configure and on a reconfigure against a different
    default. An empty registry leaves the build without one, and says so."""
    defaults = {name: consumer.root / f"{name}.json" for name in "ab"}
    user = consumer.root / "user.json"
    for path in (*defaults.values(), user):
        path.write_text("{}", encoding="utf-8")
    consumer._write(
        f"""add_library(hipdnn_flatbuffers_sdk INTERFACE IMPORTED)
set(HIPDNN_FLATBUFFERS_SDK_OP_SCHEMA_REGISTRY "${{HKP_TEST_DEFAULT}}")
_hkp_resolve_op_schema_registry()
get_property(_reason GLOBAL PROPERTY HKP_OP_SCHEMA_REGISTRY_UNAVAILABLE)
{_report("registry", "${HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY}")}
{_report("reason", "${_reason}")}
"""
    )
    given = "" if first == "empty" else str(user)

    for output in (
        consumer.configure(
            f"-DHKP_TEST_DEFAULT={defaults['a']}",
            f"-DHIPKERNELPROVIDER_OP_SCHEMA_REGISTRY={given}",
        ),
        consumer.configure(f"-DHKP_TEST_DEFAULT={defaults['b']}"),
    ):
        if first == "empty":
            assert _reported(output, "registry") == ""
            assert "HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY is empty" in _reported(
                output, "reason"
            )
        else:
            assert Path(_reported(output, "registry")) == user
            assert _reported(output, "reason") == ""


def test_flatbuffers_sdk_registry_survives_split_prefix_dependencies(consumer):
    """In a split-prefix install, `find_dependency()` calls inside
    `hipdnn_flatbuffers_sdkConfig.cmake` run another `@PACKAGE_INIT@` and
    overwrite `PACKAGE_PREFIX_DIR`. `HIPDNN_FLATBUFFERS_SDK_OP_SCHEMA_REGISTRY`
    must still resolve under `hipdnn_flatbuffers_sdk`'s own prefix."""
    repo_root = PKG.parents[2]
    fbs_cmake = repo_root / "projects" / "hipdnn" / "flatbuffers_sdk" / "cmake"
    prefix_a = consumer.root / "prefix_a"
    prefix_b = consumer.root / "prefix_b"

    fbs_pkg_dir = prefix_a / "lib" / "cmake" / "hipdnn_flatbuffers_sdk"
    data_pkg_dir = prefix_b / "lib" / "cmake" / "hipdnn_data_sdk"
    fb_pkg_dir = prefix_b / "lib" / "cmake" / "flatbuffers"
    for directory in (
        fbs_pkg_dir,
        data_pkg_dir,
        fb_pkg_dir,
        prefix_a / "share" / "hipdnn_flatbuffers_sdk",
        prefix_b / "share" / "hipdnn_flatbuffers_sdk",
    ):
        directory.mkdir(parents=True, exist_ok=True)

    reg_a = prefix_a / "share" / "hipdnn_flatbuffers_sdk" / "op_schema_registry.json"
    reg_b = prefix_b / "share" / "hipdnn_flatbuffers_sdk" / "op_schema_registry.json"
    reg_a.write_text('{"ops": {}}', encoding="utf-8")
    reg_b.write_text('{"ops": {}}', encoding="utf-8")

    shutil.copy2(
        fbs_cmake / "hipdnn_flatbuffers_version_check.cmake",
        fbs_pkg_dir / "hipdnn_flatbuffers_version_check.cmake",
    )
    (fbs_pkg_dir / "hipdnn_flatbuffers_sdkTargets.cmake").write_text(
        "add_library(hipdnn_flatbuffers_sdk INTERFACE IMPORTED)\n", encoding="utf-8"
    )
    (fb_pkg_dir / "flatbuffersConfig.cmake").write_text(
        'set(flatbuffers_VERSION "25.9.23")\n'
        "if(NOT TARGET flatbuffers::flatbuffers)\n"
        "    add_library(flatbuffers::flatbuffers INTERFACE IMPORTED)\n"
        "endif()\n",
        encoding="utf-8",
    )
    data_cfg_in = consumer.root / "hipdnn_data_sdkConfig.cmake.in"
    data_cfg_in.write_text(
        "@PACKAGE_INIT@\n"
        "if(NOT TARGET hipdnn_data_sdk)\n"
        "    add_library(hipdnn_data_sdk INTERFACE IMPORTED)\n"
        "endif()\n",
        encoding="utf-8",
    )

    stage_script = consumer.root / "stage_packages.cmake"
    stage_script.write_text(
        f"""include(CMakePackageConfigHelpers)
set(HIPDNN_FLATBUFFERS_SDK_SHIPS_OP_SCHEMA_REGISTRY ON)
set(HIP_DNN_FLATBUFFERS_SDK_INSTALL_DATA_DIR "share/hipdnn_flatbuffers_sdk")
set(HIPDNN_FLATBUFFERS_SDK_SKIP_JSON_LIB ON)
set(HIPDNN_FLATBUFFERS_VERSION "25.9.23")
set(HIPDNN_FLATBUFFERS_SDK_DATA_SDK_MIN_VERSION "0.2.0")
configure_package_config_file(
    "{(fbs_cmake / 'hipdnn_flatbuffers_sdkConfig.cmake.in').as_posix()}"
    "{(fbs_pkg_dir / 'hipdnn_flatbuffers_sdkConfig.cmake').as_posix()}"
    INSTALL_DESTINATION "lib/cmake/hipdnn_flatbuffers_sdk"
    PATH_VARS HIP_DNN_FLATBUFFERS_SDK_INSTALL_DATA_DIR
)
configure_package_config_file(
    "{data_cfg_in.as_posix()}"
    "{(data_pkg_dir / 'hipdnn_data_sdkConfig.cmake').as_posix()}"
    INSTALL_DESTINATION "lib/cmake/hipdnn_data_sdk"
)
write_basic_package_version_file(
    "{(data_pkg_dir / 'hipdnn_data_sdkConfigVersion.cmake').as_posix()}"
    VERSION "0.2.1"
    COMPATIBILITY SameMajorVersion
    ARCH_INDEPENDENT
)
""",
        encoding="utf-8",
    )
    consumer.run(consumer.cmake, "-P", stage_script)

    consumer._write(
        f"""find_package(hipdnn_flatbuffers_sdk CONFIG REQUIRED)
_hkp_resolve_op_schema_registry()
{_report("sdk_registry", "${HIPDNN_FLATBUFFERS_SDK_OP_SCHEMA_REGISTRY}")}
{_report("hkp_registry", "${HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY}")}
"""
    )
    output = consumer.configure(
        f"-DCMAKE_PREFIX_PATH={prefix_a.as_posix()};{prefix_b.as_posix()}"
    )
    assert Path(_reported(output, "sdk_registry")).resolve() == reg_a.resolve()
    assert Path(_reported(output, "hkp_registry")).resolve() == reg_a.resolve()


@pytest.mark.parametrize(
    ("option", "expected"),
    [("OFF", "fam"), ("ON", "")],
    ids=["option-off", "option-on"],
)
def test_a_family_folder_is_disabled_exactly_when_its_option_is_off(
    consumer, option, expected
):
    """The family table names a folder and the option that enables it."""
    consumer._write(
        f"""option(HKP_TEST_FAM_OPT "" {option})
set(HKP_DESCRIPTOR_FAMILIES "fam=HKP_TEST_FAM_OPT")
_hkp_disabled_families(_folders)
{_report("folders", "${_folders}")}
"""
    )
    assert _reported(consumer.configure(), "folders") == expected


@pytest.mark.parametrize(
    "entry",
    ["fam=HKP_TEST_FAM_OPT", "fam", "fam=a=b", "=HKP_TEST_FAM_OPT"],
    ids=["undefined-option", "no-option", "two-equals", "no-folder"],
)
def test_a_malformed_family_table_fails_configure(consumer, entry):
    """A family entry that is not `<folder>=<option>`, or whose option nothing
    defines, is an error naming the entry, rather than silently excluding its
    folder."""
    consumer._write(
        f"""set(HKP_DESCRIPTOR_FAMILIES "{entry}")
_hkp_disabled_families(_folders)
"""
    )
    diagnostic = consumer.configure(success=False)
    assert f"HKP_DESCRIPTOR_FAMILIES entry '{entry}'" in diagnostic


def test_a_root_with_nothing_to_pack_is_dormant_and_forwards_every_keyword_when_wired(
    consumer, empty_arch_fixture
):
    """A test root whose only content is in an excluded family folder is a skip end
    to end: no pack target, a dormant label, its stale output removed, and one
    STATUS line naming the folders that exist. With no folder excluded the same root
    is wired, and every keyword reaches the pack: the arch list stays one value and
    PACK_JOBS, which precedes EXCLUDE_FOLDERS, is not swallowed by it."""
    _wildcard_pointwise(
        empty_arch_fixture, consumer.source / "authored" / "fam" / "pointwise"
    )
    state = f"""
get_property(_dormant GLOBAL PROPERTY HKP_PACK_DORMANT_LABELS)
get_property(_shipped GLOBAL PROPERTY HKP_PACK_SHIPPED_ENGINES_off SET)
if(TARGET hkp_packaging_off)
    set(_target TRUE)
else()
    set(_target FALSE)
endif()
{_report("dormant", "${_dormant}")}
{_report("shipped_set", "${_shipped}")}
{_report("target", "${_target}")}
"""
    keywords = "PACK_JOBS 1"
    arches = "gfx942;gfx950"

    stale = consumer.build_dir / "off"
    stale.mkdir(parents=True)
    (stale / "stale.txt").write_text("left by an earlier configuration")
    consumer._write(
        _wire_root(arches=arches, keywords=keywords, exclude="fam other") + state
    )
    output = consumer.configure()
    assert _reported(output, "target") == "FALSE"
    assert _reported(output, "dormant") == "off"
    assert _reported(output, "shipped_set") == "0"
    assert not stale.exists()
    line = re.search(r"hkp: root 'off'.*?(?= -- |$)", output).group(0)
    assert "disabled folder(s) fam excluded" in line
    assert not re.search(r"\bother\b", line)

    consumer._write(_wire_root(arches=arches, keywords=keywords, exclude="") + state)
    output = consumer.configure()
    assert _reported(output, "target") == "TRUE"
    assert _reported(output, "shipped_set") == "1"
    consumer.build()
    record = consumer.invocation()
    pairs = list(zip(record["argv"], record["argv"][1:]))
    assert ("--arches", "gfx942,gfx950") in pairs
    assert record["env"]["HKP_PACK_JOBS"] == "1"


@pytest.mark.parametrize("enable_rocke", ["ON", "OFF"])
def test_the_arch_aware_predicate_reads_the_probe_and_falls_back_to_the_rocke_option(
    consumer, enable_rocke
):
    """gfx950 dense attention is available when the product pack ships it for
    gfx950. A probe that could not answer reads as HIPKERNELPROVIDER_ENABLE_ROCKE,
    since the bundle is rocKE content."""

    def answer(shipped, probe_ok):
        return f"""set(HIPKERNELPROVIDER_ENABLE_ROCKE {enable_rocke})
set_property(GLOBAL PROPERTY HKP_PACK_LABELS product)
set_property(GLOBAL PROPERTY HKP_PACK_ARCHES_product gfx950)
set_property(GLOBAL PROPERTY HKP_PACK_PROBE_OK_product {probe_ok})
set_property(GLOBAL PROPERTY HKP_PACK_SHIPPED_ENGINES_product
    "{_cmake_string(json.dumps(shipped))}")
hkp_product_ships_engine_for_arch(_available "hipkernel:Gfx950AttentionDense" gfx950)
if(_available)
    set(_available TRUE)
else()
    set(_available FALSE)
endif()
{_report("available", "${_available}")}
"""

    def evaluate(shipped, probe_ok):
        consumer._write(answer(shipped, probe_ok))
        return _reported(consumer.configure(), "available")

    assert evaluate({"gfx950": ["x:Other"]}, "TRUE") == "FALSE"
    assert evaluate({"gfx950": ["hipkernel:Gfx950AttentionDense"]}, "TRUE") == "TRUE"
    assert evaluate({}, "FALSE") == ("TRUE" if enable_rocke == "ON" else "FALSE")


@pytest.mark.parametrize("enable_rocke", ["ON", "OFF"])
def test_the_product_shard_arches_are_the_wired_ones_the_pack_ships_an_engine_for(
    consumer, enable_rocke
):
    """The product pack is wired for gfx1201, gfx1100 and gfx1030 but ships no engine for
    gfx1030, so gfx1030 gets no shard and only the other two are answered, in wiring order.
    A probe that could not answer reads as HIPKERNELPROVIDER_ENABLE_ROCKE for every wired
    architecture, and an unwired product root answers none."""

    def answer(shipped, probe_ok, labels="product"):
        return f"""set(HIPKERNELPROVIDER_ENABLE_ROCKE {enable_rocke})
set_property(GLOBAL PROPERTY HKP_PACK_LABELS {labels})
set_property(GLOBAL PROPERTY HKP_PACK_ARCHES_product "gfx1201;gfx1100;gfx1030")
set_property(GLOBAL PROPERTY HKP_PACK_PROBE_OK_product {probe_ok})
set_property(GLOBAL PROPERTY HKP_PACK_SHIPPED_ENGINES_product
    "{_cmake_string(json.dumps(shipped))}")
hkp_product_shard_arches(_arches)
{_report("arches", "${_arches}")}
"""

    def evaluate(shipped, probe_ok, labels="product"):
        consumer._write(answer(shipped, probe_ok, labels))
        return _reported(consumer.configure(), "arches")

    shipped = {"gfx1201": ["x:A"], "gfx1100": ["x:A", "x:B"], "gfx1030": []}
    assert evaluate(shipped, "TRUE") == "gfx1201;gfx1100"
    assert evaluate({"gfx1030": []}, "TRUE") == ""
    assert evaluate({}, "FALSE") == (
        "gfx1201;gfx1100;gfx1030" if enable_rocke == "ON" else ""
    )
    assert evaluate(shipped, "TRUE", labels="other") == ""


def test_the_product_engines_by_arch_ignore_the_wired_arches(consumer):
    """The census binary compiles this answer in, and TheRock packages that binary as
    target-neutral, so it is the packer's per-arch offer in its own order whatever
    architectures `product` is wired for, also for a dormant `product`, and unknown (no
    pairs) when the probe could not answer or `product` was never wired, never a guess.
    """

    def evaluate(
        by_arch, probe_ok, wired="gfx1201;gfx1100", labels="product", dormant="none"
    ):
        consumer._write(
            f"""set_property(GLOBAL PROPERTY HKP_PACK_LABELS {labels})
set_property(GLOBAL PROPERTY HKP_PACK_DORMANT_LABELS {dormant})
set_property(GLOBAL PROPERTY HKP_PACK_ARCHES_product "{wired}")
set_property(GLOBAL PROPERTY HKP_PACK_PROBE_OK_product {probe_ok})
set_property(GLOBAL PROPERTY HKP_PACK_SHIPPED_ENGINES_product "{{}}")
set_property(GLOBAL PROPERTY HKP_PACK_OFFERED_BY_ARCH_product
    "{_cmake_string(json.dumps(by_arch))}")
hkp_product_engines_by_arch(_known _pairs)
if(_known)
    set(_known TRUE)
else()
    set(_known FALSE)
endif()
{_report("known", "${_known}")}
{_report("pairs", "${_pairs}")}
"""
        )
        output = consumer.configure()
        return _reported(output, "known"), _reported(output, "pairs")

    by_arch = {"gfx1030": [], "gfx1100": ["x:A", "x:B"], "gfx1201": ["x:A"]}
    pairs = ("TRUE", "gfx1100=x:A;gfx1100=x:B;gfx1201=x:A")
    assert evaluate(by_arch, "TRUE") == pairs
    assert evaluate(by_arch, "TRUE", wired="gfx1030") == pairs
    assert evaluate(by_arch, "FALSE") == ("FALSE", "")
    assert evaluate(by_arch, "TRUE", labels="other") == ("FALSE", "")
    assert evaluate(by_arch, "TRUE", labels="other", dormant="product") == pairs


def test_a_probe_failure_prints_the_packers_reason_and_wires_the_root(consumer):
    """A root the packer cannot load is still wired, so the pack reports the
    problem, and configure says why the probe could not answer."""
    broken = consumer.source / "authored" / "x"
    broken.mkdir(parents=True)
    (broken / "broken.kdp.json").write_text("{", encoding="utf-8")
    consumer._write(
        _wire_root()
        + f"""if(TARGET hkp_packaging_off)
    {_report("target", "TRUE")}
endif()
"""
    )
    output = consumer.configure()
    assert "could not ask the packer" in output
    assert "malformed descriptor JSON" in output
    assert _reported(output, "target") == "TRUE"


def test_hidden_paths_and_excluded_folders_are_neither_pack_inputs_nor_configure_dependencies(
    consumer, empty_arch_fixture
):
    """Editing a file the packer never reads must not repack or reconfigure: the
    input manifest and the probe's configure dependencies skip hidden paths, the
    excluded family folders and an excluded bundle path (matched case-insensitively,
    as the packer matches it)."""
    authored = consumer.source / "authored"
    _wildcard_pointwise(empty_arch_fixture, authored / "pointwise")
    for hidden in (
        authored / ".hidden",
        authored / "fam",
        authored / "nested" / "bundle",
    ):
        hidden.mkdir(parents=True)
    (authored / ".hidden" / "x.kdp.json").write_text("{", encoding="utf-8")
    (authored / "fam" / "y.kdp.json").write_text("{", encoding="utf-8")
    (authored / "nested" / "bundle" / "z.kdp.json").write_text("{", encoding="utf-8")
    consumer._write(
        _wire_root(exclude="fam NESTED/bundle")
        + f"""get_property(_deps DIRECTORY PROPERTY CMAKE_CONFIGURE_DEPENDS)
{_report("deps", "${_deps}")}
"""
    )
    output = consumer.configure()

    deps = _reported(output, "deps").split(";")
    assert any("/pointwise/" in dep for dep in deps)
    manifest = (consumer.build_dir / "hkp-off-inputs.txt").read_text(encoding="utf-8")
    inputs = manifest.splitlines()
    assert any("/pointwise/" in path for path in inputs)
    for path in [*deps, *inputs]:
        assert "/.hidden/" not in path
        assert "/fam/" not in path
        assert "/nested/bundle/" not in path


@pytest.mark.parametrize("enable_rocke", ["ON", "OFF"])
def test_the_bundle_gate_reads_the_root_not_the_build_arches(
    consumer, rocke_fixture, enable_rocke
):
    """The product root carries a gfx950-only rocKE bundle and the build packs
    gfx90a alone, so the root is dormant, whether rocKE is enabled or not, and the
    arch-aware predicate says no.
    The arch-agnostic gate that decides which host sources compile still says yes
    when rocKE is enabled, and no when its kind is pruned. A probe that could not
    answer reads as the rocKE option."""
    shutil.copytree(rocke_fixture, consumer.source / "authored" / "rocKE" / "attention")

    def gates(force_probe_failure):
        forced = (
            "set_property(GLOBAL PROPERTY HKP_PACK_PROBE_OK_product FALSE)"
            if force_probe_failure
            else ""
        )
        return (
            f"set(HIPKERNELPROVIDER_ENABLE_ROCKE {enable_rocke})\n"
            + _wire_root("product", arches="gfx90a", enable_rocke=enable_rocke)
            + f"""{forced}
hkp_product_offers_engine(_offered "test_fixture:attention")
hkp_product_ships_engine_for_arch(_available "hipkernel:Gfx950AttentionDense" gfx950)
get_property(_dormant GLOBAL PROPERTY HKP_PACK_DORMANT_LABELS)
{_report("dormant", "${_dormant}")}
foreach(_name IN ITEMS offered available)
    if(_${{_name}})
        {_report("${_name}", "TRUE")}
    else()
        {_report("${_name}", "FALSE")}
    endif()
endforeach()
"""
        )

    consumer._write(gates(False))
    output = consumer.configure()
    assert _reported(output, "offered") == ("TRUE" if enable_rocke == "ON" else "FALSE")
    assert _reported(output, "available") == "FALSE"
    # Dormant with rocKE enabled too: the gfx950 bundle is pruned for gfx90a, and a
    # build that names its product root this way gets a STATUS line, not a failure.
    assert _reported(output, "dormant").split(";") == ["product"]

    consumer._write(gates(True))
    output = consumer.configure()
    assert _reported(output, "offered") == ("TRUE" if enable_rocke == "ON" else "FALSE")


@pytest.mark.parametrize("arch", ["gfx90a", "gfx942"])
def test_standalone_test_targets_configure_with_an_arch_pruned_product(consumer, arch):
    """Configure the real test directory, including its dependency and census edges.

    Only the external link targets and test-runner helpers are stand-ins: no HIP
    compiler or SDK is needed to generate these targets without building them.
    """
    provider = PKG.parent
    bundle = (
        provider
        / "src/engines/kernel_ingestor_engine/descriptors/hip/standalone_pointwise"
    )
    shutil.copytree(bundle, consumer.source / "authored" / "standalone")
    kdp_path = consumer.source / "authored/standalone/standalone_pointwise.kdp.json"
    kdp = json.loads(kdp_path.read_text(encoding="utf-8"))
    kdp["arch"] = ["gfx942"]
    kdp_path.write_text(json.dumps(kdp), encoding="utf-8")
    (consumer.source / "hipConfig.cmake").write_text(
        "add_library(hip::host INTERFACE IMPORTED)\n", encoding="utf-8"
    )
    # This parent table is consumed by src/tests too; do not restate its rows.
    source_cmake = (provider / "src/CMakeLists.txt").read_text(encoding="utf-8")
    table = re.search(r"set\(\s*HKP_PINNED_ATTENTION_ENGINES\s[^)]*\)", source_cmake)
    assert table is not None
    consumer._write(
        f"""enable_language(CXX)
enable_testing()
set(hip_DIR "${{CMAKE_CURRENT_SOURCE_DIR}}")
foreach(_target hipdnn_test_sdk hipdnn_plugin_sdk hip_kernel_provider_private
                GTest::gtest GTest::gmock)
    add_library(${{_target}} INTERFACE IMPORTED)
endforeach()
function(clang_tidy_check)
endfunction()
function(add_unit_test_target)
endfunction()
set(PROJECT_SOURCE_DIR "{provider.as_posix()}")
set(HIPDNN_ENABLE_KERNEL_INGESTOR ON)
set(HIPKERNELPROVIDER_ENABLE_TESTS ON)
set(HIPKERNELPROVIDER_TEST_DESCRIPTOR_BUILD_DIR "${{CMAKE_CURRENT_BINARY_DIR}}/test-descriptors")
{table[0]}
"""
        + _wire_root("product", arches=arch)
        + f"""
set_property(GLOBAL APPEND PROPERTY HKP_PACK_DORMANT_LABELS unit)
add_subdirectory("{(provider / 'src/tests').as_posix()}" provider-tests)
hkp_product_offers_engine(_offered "hipkernel:StandalonePointwise")
{_report("offered", "${_offered}")}
get_target_property(_deps hip_kernel_provider_tests MANUALLY_ADDED_DEPENDENCIES)
{_report("deps", "${_deps}")}
"""
    )
    output = consumer.configure()
    assert _reported(output, "offered") == "TRUE"
    assert ("hkp_packaging_product" in _reported(output, "deps").split(";")) == (
        arch == "gfx942"
    )


# A pattern over `pointwise`, as the packer's own tests write one.
_POINTWISE_PATTERN = {
    "nodes": [
        {
            "kind": "op",
            "id": "pointwise",
            "op": "pointwise",
            "operands": {"in_0": "$input_a", "in_1": "$input_b"},
            "results": {"out_0": "$output"},
        }
    ]
}
_POINTWISE_SCHEMA = {
    "operands": [
        {"name": "in_0", "optional": False},
        {"name": "in_1", "optional": False},
    ],
    "results": [{"name": "out_0", "optional": False}],
}


def _graph_match_root(empty_arch_fixture, destination, graph_match):
    """The empty-arch fixture, its UED matching by `graph_match`. It ships
    `test_fixture:solo` for gfx942."""
    shutil.copytree(empty_arch_fixture, destination, dirs_exist_ok=True)
    path = destination / "solo.ued.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["graph_match"] = graph_match
    path.write_text(json.dumps(document), encoding="utf-8")


def _write_registry(path, ops):
    path.write_text(json.dumps({"ops": ops}), encoding="utf-8")


def _probe_authored_root():
    return f"""_hkp_root_probe(_shipped _offered _by_arch _ok
    "${{CMAKE_CURRENT_SOURCE_DIR}}/authored" "gfx942" "" "")
{_report("ok", "${_ok}")}
{_report("shipped", "${_shipped}")}
"""


_NO_REGISTRY = """add_library(hipdnn_flatbuffers_sdk INTERFACE IMPORTED)
_hkp_resolve_op_schema_registry()
get_property(_reason GLOBAL PROPERTY HKP_OP_SCHEMA_REGISTRY_UNAVAILABLE)
"""
_NO_REGISTRY_REASON = (
    "was built with HIPDNN_ENABLE_KERNEL_INGESTOR=OFF (or predates the op-schema "
    "registry). Rebuild it or set HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY."
)


def test_a_hipdnn_without_a_registry_fails_configure_only_for_a_nodes_root(
    consumer, empty_arch_fixture
):
    """Direct resolver and root-probe test without a registry: a native-only
    root never reads the op-schema registry, so the probe succeeds, while a
    root with a `nodes` pattern fails configure with the unavailability reason."""
    authored = consumer.source / "authored"
    _graph_match_root(
        empty_arch_fixture, authored, {"native": "hipkernel.pointwise.graph_match"}
    )
    consumer._write(
        _NO_REGISTRY + _report("reason", "${_reason}") + "\n" + _probe_authored_root()
    )
    output = consumer.configure()
    assert _NO_REGISTRY_REASON in _reported(output, "reason")
    assert _reported(output, "ok") == "TRUE"
    assert json.loads(_reported(output, "shipped"))["gfx942"] == ["test_fixture:solo"]

    _graph_match_root(empty_arch_fixture, authored, _POINTWISE_PATTERN)
    diagnostic = consumer.configure(success=False)
    assert "holds a graph_match `nodes` pattern" in diagnostic
    assert _NO_REGISTRY_REASON in diagnostic


@pytest.mark.parametrize("registry_available", [True, False])
def test_the_pack_step_is_given_the_registry_or_the_reason_there_is_none(
    consumer, registry_available
):
    """The pack runs with the build's registry, never one the caller's environment
    happens to carry, and without a registry it is told why."""
    consumer.env["HKP_OP_SCHEMA_REGISTRY"] = str(consumer.root / "ambient.json")
    registry = consumer.root / "op_schema_registry.json"
    _write_registry(registry, {})
    prelude = "add_library(hipdnn_flatbuffers_sdk INTERFACE IMPORTED)\n"
    if registry_available:
        prelude += (
            f'set(HIPDNN_FLATBUFFERS_SDK_OP_SCHEMA_REGISTRY "{registry.as_posix()}")\n'
        )
    consumer.wire(
        "ENABLE_ROCKE OFF", prelude=prelude + "_hkp_resolve_op_schema_registry()\n"
    )
    consumer.configure()
    consumer.build()

    env = consumer.invocation()["env"]
    if registry_available:
        assert Path(env["HKP_OP_SCHEMA_REGISTRY"]) == registry
        assert env["HKP_OP_SCHEMA_REGISTRY_UNAVAILABLE"] is None
    else:
        assert env["HKP_OP_SCHEMA_REGISTRY"] is None
        assert _NO_REGISTRY_REASON in env["HKP_OP_SCHEMA_REGISTRY_UNAVAILABLE"]


def test_a_registry_without_the_patterns_opcode_fails_the_probe_derive_and_pack(
    consumer, empty_arch_fixture, rocm_kpack_dir
):
    """Probe, derive and pack all resolve a `nodes` pattern against the configured
    registry. The same root answers the probe and derives against a registry that
    holds `pointwise`, so the registry is what fails them."""
    authored = consumer.source / "authored"
    _graph_match_root(empty_arch_fixture, authored, _POINTWISE_PATTERN)
    complete = consumer.root / "complete.json"
    _write_registry(complete, {"pointwise": _POINTWISE_SCHEMA})
    lacking = consumer.root / "lacking.json"
    _write_registry(lacking, {})
    missing = "opcode 'pointwise' is not in the op-schema registry"
    derive = f"""include("{(PKG / "cmake" / "HkpPackagingProbes.cmake").as_posix()}")
_hkp_probe_derive_root(derived "${{CMAKE_CURRENT_SOURCE_DIR}}/authored" gfx942
    "${{CMAKE_CURRENT_BINARY_DIR}}/derived/root" _expect)
{_report("expect", "${_expect}")}
"""

    def registry(path):
        return f"-DHIPKERNELPROVIDER_OP_SCHEMA_REGISTRY={path}"

    consumer._write(_probe_authored_root())
    output = consumer.configure(registry(complete))
    assert _reported(output, "ok") == "TRUE"
    output = consumer.configure(registry(lacking))
    assert _reported(output, "ok") == "FALSE"
    assert missing in output

    consumer._write(derive)
    output = consumer.configure(registry(complete))
    assert _reported(output, "expect").endswith("expect.json")
    diagnostic = consumer.configure(registry(lacking), success=False)
    assert "deriving the probe root failed" in diagnostic
    assert missing in diagnostic

    # The pack tool as the pack step launches it, with the registry in its
    # environment. It runs under the test's own interpreter, which has rocm_kpack.
    command = [
        sys.executable,
        str(PKG / "tools" / "hkp_pack.py"),
        "--source-root",
        str(authored),
        "--out-root",
        str(consumer.root / "out"),
        "--arches",
        "gfx942",
        "--hip-compiler",
        "unused",
        "--generic-targets-json",
        str(GENERIC_TARGETS_JSON),
        "--inter-root",
        str(consumer.root / "inter"),
        "--source-label",
        "wiring",
    ]
    if rocm_kpack_dir:
        command += ["--kpack-python-dir", rocm_kpack_dir]
    proc = subprocess.run(
        command,
        env={**os.environ, "HKP_OP_SCHEMA_REGISTRY": str(lacking)},
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert missing in proc.stderr
