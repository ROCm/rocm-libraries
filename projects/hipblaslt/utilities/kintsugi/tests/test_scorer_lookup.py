# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""What the two scorer loaders share, what each keeps, and one rule for the runtime profile.

The forecast loader (``space.origami.locate``) and the ranking loader
(``advisor.zeroshot.scoring.native_module``) find the module beside ``origami-score`` with one
step and convert a reduction with one table; each then applies its own interface check. The
acceptance check is asked through the MCP about frozen jobs that recorded each profile status.
The modules here are stand-ins, so no scorer is built or needed.
"""

import ast
import importlib.machinery
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from kintsugi import native
from kintsugi.advisor.zeroshot import acceptance, evaluation, freeze, provenance, scoring
from kintsugi.space import origami

from . import zeroshot_fakes as fakes
from .test_mechanized import BAR, HELP, _attested, _record, _replay, _rows, _write

SCORER = Path(__file__).resolve().parents[5] / "shared" / "origami" / "edit_delta" / "score.py.in"


class Module:
    """A stand-in scorer module with every entry point except ``missing``."""

    def __init__(self, path, missing=(), parity=scoring.RANK_PARITY):
        self.__file__ = str(path)
        self.RANK_PARITY = parity
        self._missing = missing

    def __getattr__(self, name):
        if name in self._missing or name.startswith("__"):
            raise AttributeError(name)
        return lambda *args, **kwargs: None


@pytest.fixture
def executable(tmp_path, monkeypatch):
    """An ``origami-score`` in a directory of its own, named by ``KINTSUGI_SCORER``."""
    found = tmp_path.resolve() / "build" / "origami-score"
    found.parent.mkdir()
    found.write_text("#!/bin/sh\n")
    found.chmod(0o755)
    monkeypatch.setenv("KINTSUGI_SCORER", str(found))
    return found


def build(monkeypatch, executable, tag="cpython-312-x86_64-linux-gnu.so", **options):
    """Put an extension file beside ``executable`` and make it load as a stand-in module."""
    path = executable.parent / f"{native.MODULE}.{tag}"
    path.write_bytes(b"")
    module = Module(path, **options)
    monkeypatch.setitem(native._EXTENSIONS, str(path), module)
    return path, module


# --- the shared lookup -----------------------------------------------------------------------


def test_both_loaders_load_the_module_beside_the_executable(executable, monkeypatch):
    path, module = build(monkeypatch, executable)
    (executable.parent / f"{native.MODULE}.later.so").write_bytes(b"")  # first in name order wins
    assert native.extension_file(native.module_directory(executable)) == path
    assert scoring.native_module() == (module, str(path))
    assert origami.locate() is module
    # A link to the executable leads to the directory the module was built into.
    link = executable.parents[1] / "bin" / "origami-score"
    link.parent.mkdir()
    link.symlink_to(executable)
    monkeypatch.setenv("KINTSUGI_SCORER", str(link))
    assert native.module_directory(link) == executable.parent
    assert scoring.native_module(str(link)) == scoring.native_module() == (module, str(path))
    assert origami.locate() is module


def test_each_loader_keeps_its_own_interface_check(executable, monkeypatch):
    # Without a ranking entry point, or of an older binding generation, it gives forecasts only.
    for lacking in ({"missing": ("rank_picks",)}, {"parity": scoring.RANK_PARITY - 1}):
        _, module = build(monkeypatch, executable, **lacking)
        assert origami.locate() is module
        with pytest.raises(ValueError, match="rebuild origami-score from shared/origami$"):
            scoring.native_module()
    # Without a forecast entry point it gives rankings only.
    path, module = build(monkeypatch, executable, missing=("score_kernels",))
    assert scoring.native_module() == (module, str(path))
    with pytest.raises(ValueError, match="score_kernels"):
        origami.locate()


def refusal(monkeypatch, executable, **options):
    """``(path, words)`` of the ranking loader's refusal of a stand-in module."""
    path, module = build(monkeypatch, executable, **options)
    if "RANK_PARITY" in options.get("missing", ()):
        del module.RANK_PARITY
    with pytest.raises(ValueError) as refused:
        scoring.native_module()
    return path, str(refused.value)


def test_the_ranking_loader_says_which_of_its_two_checks_refused_a_module(executable, monkeypatch):
    needed, rebuild = scoring.RANK_PARITY, "rebuild origami-score from shared/origami"
    # An older generation is refused as one, whether or not it has every entry point. A
    # module that states no generation counts as generation 0.
    for options, generation in (
        ({"parity": needed - 1}, needed - 1),
        ({"parity": needed - 1, "missing": ("rank_picks",)}, needed - 1),
        ({"missing": ("RANK_PARITY",)}, 0),
    ):
        path, said = refusal(monkeypatch, executable, **options)
        assert said == (
            f"{path} is binding generation {generation} (RANK_PARITY) and synthesis needs "
            f"generation {needed}: {rebuild}"
        )
    # For a module of this generation that lacks entry points, the refusal names them and
    # compares no generation.
    path, said = refusal(monkeypatch, executable, missing=("rank_latency", "instructions"))
    assert said == f"{path} does not define instructions, rank_latency: {rebuild}"
    for name in scoring.ENTRY_POINTS:
        path, said = refusal(monkeypatch, executable, missing=(name,))
        assert said == f"{path} does not define {name}: {rebuild}"
    # With every entry point, this generation and a later one are loaded.
    for parity in (needed, needed + 1):
        path, module = build(monkeypatch, executable, parity=parity)
        assert scoring.native_module() == (module, str(path))


def test_the_ranking_loader_checks_every_entry_point_the_ranking_calls():
    """``scoring`` holds the scorer module as ``module`` or as a scorer's ``native``."""
    tree = ast.parse(Path(scoring.__file__).read_text(encoding="utf-8"))
    called = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and ast.unparse(node.func.value) in ("module", "self.native")
    }
    assert called == set(scoring.ENTRY_POINTS)


def test_only_the_forecast_loader_takes_a_source_module(executable):
    source = "def score(*args):\n    return {}\n\n\ndef score_kernels(*args):\n    return {}\n"
    (executable.parent / f"{native.MODULE}.py").write_text(source)
    assert all(callable(getattr(origami.locate(), name)) for name in origami.INTERFACE)
    assert native.extension_file(executable.parent, (".so", ".pyd")) is None
    with pytest.raises(ValueError, match=f"no {native.MODULE} module beside"):
        scoring.native_module()


def test_only_the_forecast_loader_takes_a_pyd_and_both_take_an_so_first(executable, monkeypatch):
    pyd, module = build(monkeypatch, executable, tag="cp312-win_amd64.pyd")
    assert origami.locate() is module
    with pytest.raises(ValueError, match=f"no {native.MODULE} module beside"):
        scoring.native_module()
    # An .so beside it is the one loaded, although its name sorts after the .pyd's.
    so, other = build(monkeypatch, executable, tag="later.so")
    assert sorted([so.name, pyd.name]) == [pyd.name, so.name]
    assert origami.locate() is other
    assert scoring.native_module() == (other, str(so))


# The suffix of a build for this interpreter, which both loaders take.
OWN = next((s for s in importlib.machinery.EXTENSION_SUFFIXES if s.endswith(".so")), None)


@pytest.mark.skipif(OWN is None, reason="this interpreter loads no .so extension")
def test_the_build_for_this_interpreter_comes_before_one_for_another(executable, monkeypatch):
    """A directory with builds for two Python versions gives the one this interpreter loads,
    although the other one comes first in name order."""
    other = executable.parent / f"{native.MODULE}.cpython-30-x86_64-linux-gnu.so"
    other.write_bytes(b"")
    path, module = build(monkeypatch, executable, tag=OWN[1:])
    assert sorted([other.name, path.name])[0] == other.name
    assert native.extension_file(native.module_directory(executable)) == path
    assert native.extension_file(executable.parent, (".so", ".pyd")) == path
    assert scoring.native_module() == (module, str(path))
    assert origami.locate() is module


def test_threads_that_ask_for_one_file_together_execute_it_once(tmp_path, monkeypatch):
    """The MCP server asks for the module on worker threads, and the module registers its
    types when it is executed."""
    path = tmp_path.resolve() / f"{native.MODULE}.so"
    path.write_bytes(b"")
    executed = []

    class Loader:
        def __init__(self, name, origin):
            pass

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            executed.append(module)
            time.sleep(0.2)  # so that the other threads ask before this one stores the module

    monkeypatch.setattr(importlib.machinery, "ExtensionFileLoader", Loader)
    monkeypatch.setattr(native, "_EXTENSIONS", {})
    with ThreadPoolExecutor(4) as pool:
        loaded = list(pool.map(lambda _: native.extension(path, native.MODULE), range(4)))
    assert len(executed) == 1 and all(module is executed[0] for module in loaded)


def test_without_the_executable_one_loader_has_no_scorer_and_one_says_why(tmp_path, monkeypatch):
    monkeypatch.setenv("KINTSUGI_SCORER", str(tmp_path / "origami-score"))
    assert origami.locate() is None
    with pytest.raises(ValueError, match="is not installed"):
        scoring.native_module()


def test_the_shared_step_is_in_the_source_identity_of_a_job():
    """The digest a job records, and the coverage cache is keyed by, covers the lookup."""
    assert Path(native.__file__).resolve() in provenance.source_files()


# --- the shared accumulation table -----------------------------------------------------------


def test_the_loaders_convert_a_reduction_with_one_table():
    assert scoring.ACCUMULATION is origami.ACCUMULATION is native.ACCUMULATION
    codes = {name: code for name, code in native.ACCUMULATION.items() if name is not None}
    assert sorted(codes.values()) == [1, 2, 3, 4] and native.ACCUMULATION[None] == 0
    for name, code in native.ACCUMULATION.items():
        assert scoring.runtime_fields({"_GlobalAccumulation": name})["_GlobalAccumulation"] == code
        solution, _, _ = origami.inputs({"solution/_GlobalAccumulation": name})
        assert solution["_GlobalAccumulation"] == code
    # A name outside the table gives no reduction for a ranking and no code for a forecast.
    for name in ("None", "Unlisted"):
        assert scoring.runtime_fields({"_GlobalAccumulation": name})["_GlobalAccumulation"] == 0
        solution, _, _ = origami.inputs({"solution/_GlobalAccumulation": name})
        assert solution["_GlobalAccumulation"] is None


def test_the_table_is_the_one_origami_score_converts_with():
    if not SCORER.is_file():
        pytest.skip(f"requires the Origami source {SCORER}")
    tree = ast.parse(SCORER.read_text(encoding="utf-8"))
    tables = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "ACCUMULATION"
    ]
    assert [ast.literal_eval(table) for table in tables] == [native.ACCUMULATION]


# --- the runtime profile and promotion -------------------------------------------------------


class Profiled:
    """A stand-in scorer module that builds its profile from a device record of ``kind``."""

    def __init__(self, kind):
        self.kind = kind

    def profile(self, arch, device, policy):
        return SimpleNamespace(
            device={"kind": self.kind, "arch": arch, "name": "stand-in"},
            hardware={"N_CU": 4},
            uniform_summation_order=False,
            num_cus=4,
            stream_k_scheduling_mode=0,
            contention_unknown=False,
        )

    def runtime_profile_source(self, arch, device):
        return {"constructor": "stand-in"}


@pytest.fixture
def profiles(monkeypatch):
    """A recorded ``device_profile`` of each status the scorer side gives, by status."""
    monkeypatch.delenv(scoring.DEVICE_ENV, raising=False)
    modules = (Profiled("properties"), Profiled("nominal"), object())
    found = {}
    for module in modules:
        record = scoring.runtime_profile(module, "arch")
        found[record["status"]] = record
    assert sorted(found) == ["matches_runtime", "nominal", "unknown"]
    return found


@pytest.fixture
def session_guard(tmp_path):
    """An active session guard, as a library-free server runs under one."""
    with fakes.session(tmp_path) as active:
        yield active


def replay(agree):
    """The dispatch replay stand-in, on whatever profile the job recorded."""
    answer = _replay(agree)
    return lambda arch, logic_file, shapes, profile=None: answer(arch, logic_file, shapes)


def test_the_profile_gate_passes_alone_only_for_a_reported_profile(profiles):
    alone = acceptance.profile_check(profiles["matches_runtime"], False)
    assert alone["status"] == "pass" and alone["detail"] == profiles["matches_runtime"]["source"]
    others = [profiles["nominal"], profiles["unknown"], {}, {"status": "another"}]
    for profile in others:
        assert acceptance.profile_check(profile, False)["status"] == "unavailable"
        replayed = acceptance.profile_check(profile, True)
        assert replayed["status"] == "pass" and "kernel match passed" in replayed["detail"]
    for status in ("nominal", "unknown"):
        for parity in (False, True):
            detail = acceptance.profile_check(profiles[status], parity)["detail"]
            assert detail.startswith(f"{status} profile")


# The record reads each planned request with the generator's type table. Without it the parity
# check is unavailable and no result is complete.
@pytest.mark.generator
@pytest.mark.parametrize("status", ["matches_runtime", "nominal", "unknown"])
def test_promotion_always_needs_the_replay_whatever_profile_the_job_recorded(
    tmp_path, monkeypatch, session_guard, profiles, status
):
    complete = fakes.complete_provenance

    def recorded(arch, search=None):
        """The fake provenance with the scorer probe a real job records."""
        record = complete(arch, search)
        record["scorer"]["probe"] = fakes.probe(True, profiles[status])(arch=arch)
        return record

    monkeypatch.setattr(fakes, "complete_provenance", recorded)
    server, job, out, plan = _attested(
        tmp_path, monkeypatch, acceptance_criteria=BAR, bench_help=HELP
    )
    frozen = fakes.load(out / freeze.JOB)["provenance"]["scorer"]["probe"]["device_profile"]
    assert frozen == profiles[status]
    monkeypatch.setattr(evaluation, "predict", replay(agree=True))
    receipt = plan["plan_sha256"]
    rows = _write(out, _rows(out, receipt), files=3)
    assert _record(server, job, rows, receipt)["status"] == "checks_passed"

    def check():
        return server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})

    alone = status == "matches_runtime"
    agreed = check()
    assert agreed["passes"], agreed["checks"]
    gate = agreed["checks"]["device_profile"]
    assert agreed["checks"]["kernel_match"]["status"] == gate["status"] == "pass"
    said = frozen["source"] if alone else f"{status} profile; the kernel match passed"
    assert gate["detail"] == said
    # When the replay disagrees with what ran, the same job does not pass, whatever the profile.
    monkeypatch.setattr(evaluation, "predict", replay(agree=False))
    refused = check()
    assert not refused["passes"] and refused["checks"]["kernel_match"]["status"] == "fail"
    assert "kernel_match" in refused["not_passed"]
    assert refused["checks"]["device_profile"]["status"] == ("pass" if alone else "unavailable")
    assert ("device_profile" in refused["not_passed"]) != alone


def test_the_capabilities_say_what_promotion_needs_of_each_profile(
    tmp_path, monkeypatch, session_guard, profiles
):
    monkeypatch.setattr(scoring, "architectures", lambda executable=None: ["arch"])
    monkeypatch.setattr(scoring, "probe_native", fakes.probe(True))
    report = fakes.server(tmp_path).handlers.call("kintsugi_capabilities", {})
    needs = report["modes"]["library"]["needs"]
    said = "The acceptance check after a GPU evaluation always needs a passing CPU replay"
    assert said in needs
    assert "blocks promotion" not in needs and "blocks acceptance" not in needs
    # Each status is named on the side of the profile gate the check puts it on.
    assert needs.count("without one") == 1
    alone, held = needs.split("without one")
    for status, profile in profiles.items():
        passes = acceptance.profile_check(profile, False)["status"] == "pass"
        assert f"'{status}'" in (alone if passes else held), status
