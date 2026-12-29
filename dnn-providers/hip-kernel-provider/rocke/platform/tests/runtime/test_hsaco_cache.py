# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The opt-in code-object cache in front of COMGR (``rocke.runtime.hsaco_cache``).

CPU-only: COMGR is never called. The compile (``comgr._build_hsaco`` and the
fresh-process build), the IR-flavor gate and the compiler identity are
stand-ins; the requests go through the real ``build_hsaco_from_llvm_ir`` and
``build_hsaco_from_llvm_modules``.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from rocke.runtime import comgr, hsaco_cache

ISA = "amdgcn-amd-amdhsa--gfx950"


class FakeCompiler:
    """Counts compiles and returns an ELF-looking object naming its input."""

    def __init__(self) -> None:
        self.calls = []
        self.lock = threading.Lock()

    def __call__(self, texts, *, isa, options) -> tuple[bytes, comgr.ComgrTimings]:
        with self.lock:
            self.calls.append((tuple(texts), isa, tuple(options or ())))
        body = "|".join((*texts, isa, *(options or ()))).encode()
        return b"\x7fELF" + body, comgr.ComgrTimings(bc=1.0)


@pytest.fixture
def compiler(monkeypatch: pytest.MonkeyPatch) -> FakeCompiler:
    fake = FakeCompiler()
    monkeypatch.setattr(comgr, "_build_hsaco", fake)
    monkeypatch.setattr(
        comgr,
        "_build_in_fresh_process",
        lambda text, *, isa, options: fake((text, "<fresh>"), isa=isa, options=options),
    )
    monkeypatch.setattr(comgr, "_resolve_lib", lambda: None)
    monkeypatch.setattr(comgr, "_assert_ir_flavor_matches_lib", lambda ir: None)
    monkeypatch.setattr(hsaco_cache, "compiler_identity", lambda: "compiler-A")
    monkeypatch.delenv(hsaco_cache.SESSION_ENV, raising=False)
    monkeypatch.delenv(hsaco_cache.HSACO_CACHE_ENV, raising=False)
    hsaco_cache.reset_stats()
    return fake


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compiler) -> Path:
    root = tmp_path / "cache"
    monkeypatch.setenv(hsaco_cache.HSACO_CACHE_ENV, str(root))
    return root


def build(ir: str = "IR", **kwargs) -> tuple[bytes, comgr.ComgrTimings]:
    return comgr.build_hsaco_from_llvm_ir(ir, isa=kwargs.pop("isa", ISA), **kwargs)


@pytest.mark.parametrize("value", [None, "", "  "])
def test_off_unless_the_variable_names_a_directory(
    value, compiler, tmp_path, monkeypatch
):
    if value is not None:
        monkeypatch.setenv(hsaco_cache.HSACO_CACHE_ENV, value)
    monkeypatch.chdir(tmp_path)
    first, second = build(), build()
    assert len(compiler.calls) == 2
    assert first == second and first[1].bc == 1.0
    assert hsaco_cache.stats() == hsaco_cache.CacheStats()
    assert list(tmp_path.iterdir()) == []


def test_a_repeated_request_is_a_hit(cache, compiler):
    hsaco, timings = build()
    again, hit_timings = build()
    assert len(compiler.calls) == 1
    assert again == hsaco
    assert timings.bc == 1.0 and hit_timings.total == 0.0
    counted = hsaco_cache.stats()
    assert (counted.requests, counted.hits, counted.misses) == (2, 1, 1)
    assert len(hsaco_cache.entries(cache)) == 1


@pytest.mark.parametrize(
    "variant",
    [
        {"ir": "IR2"},
        {"isa": "amdgcn-amd-amdhsa--gfx942"},
        {"options": ["-O2"]},
        {"options": ["-O3", "-g"]},
        {"fresh_process": True},
    ],
    ids=["ir", "isa", "options", "option-list", "fresh-process"],
)
def test_the_key_separates_each_input(cache, compiler, variant):
    build()
    hsaco, _ = build(**variant)
    assert len(compiler.calls) == 2
    assert hsaco != build()[0]
    assert len(hsaco_cache.entries(cache)) == 2


def test_options_comgr_appends_from_the_environment_are_keyed(
    cache, compiler, monkeypatch
):
    # COMGR adds AMD_COMGR_DRIVER_OPTIONS_APPEND to every compile it runs (an
    # "-O0" there changes the code object), so an object built with it set is
    # never served to a request without it, nor the reverse.
    monkeypatch.setenv("AMD_COMGR_DRIVER_OPTIONS_APPEND", "-O0")
    build()
    monkeypatch.delenv("AMD_COMGR_DRIVER_OPTIONS_APPEND")
    build()
    monkeypatch.setenv("AMD_COMGR_DRIVER_OPTIONS_APPEND", "-O0")
    build()
    assert len(compiler.calls) == 2
    assert len(hsaco_cache.entries(cache)) == 2


def test_the_default_options_are_the_ones_named(cache, compiler):
    build()
    build(options=["-O3"])
    assert len(compiler.calls) == 1


def test_another_compiler_is_never_served(cache, compiler, monkeypatch):
    build()
    monkeypatch.setattr(hsaco_cache, "compiler_identity", lambda: "compiler-B")
    build()
    assert len(compiler.calls) == 2


def test_linked_modules_have_their_own_key(cache, compiler):
    linked = comgr.build_hsaco_from_llvm_modules(["A", "B"], isa=ISA)
    assert comgr.build_hsaco_from_llvm_modules(["A", "B"], isa=ISA) == (
        linked[0],
        comgr.ComgrTimings(),
    )
    comgr.build_hsaco_from_llvm_modules(["B", "A"], isa=ISA)
    build("A")
    assert len(compiler.calls) == 3


IGLP_IR = "call void @llvm.amdgcn.iglp.opt(i32 1)"


def test_in_process_iglp_opt_ir_is_never_cached(cache, compiler):
    # Its code depends on earlier compiles of the process, which the key cannot name.
    build(IGLP_IR)
    build(IGLP_IR)
    comgr.build_hsaco_from_llvm_modules([IGLP_IR, "B"], isa=ISA)
    comgr.build_hsaco_from_llvm_modules([IGLP_IR, "B"], isa=ISA)
    assert len(compiler.calls) == 4
    assert hsaco_cache.entries(cache) == []
    assert hsaco_cache.stats().requests == 0


def test_a_fresh_process_iglp_opt_compile_is_cached(cache, compiler):
    build(IGLP_IR, fresh_process=True)
    build(IGLP_IR, fresh_process=True)
    assert len(compiler.calls) == 1
    assert len(hsaco_cache.entries(cache)) == 1


def _identity_with(monkeypatch, tmp_path, *, size: int, version=(22, 0, 0)) -> str:
    lib_file = tmp_path / "libamd_comgr.so"
    if not lib_file.exists() or lib_file.read_bytes() != b"x" * size:
        lib_file.write_bytes(b"x" * size)
    lib = SimpleNamespace()  # no amd_comgr_get_version: COMGR's version unknown
    info = comgr.CompilerInfo(version, "test", str(lib_file), str(lib_file), None)
    monkeypatch.setattr(comgr, "_resolve_lib", lambda: lib)
    monkeypatch.setattr(comgr, "_require_compiler_info", lambda: info)
    monkeypatch.setattr(comgr, "loaded_compiler_commit", lambda: "c" * 40)
    monkeypatch.setattr(hsaco_cache, "_identity", None)
    return hsaco_cache.compiler_identity()


def test_the_compiler_identity_names_the_loaded_library(tmp_path, monkeypatch):
    base = _identity_with(monkeypatch, tmp_path, size=1)
    # The identity is JSON, where a Windows path's separators are escaped.
    library = json.loads(base)["comgr_file"][0]
    assert os.path.realpath(library).startswith(os.path.realpath(tmp_path))
    assert _identity_with(monkeypatch, tmp_path, size=1) == base
    assert _identity_with(monkeypatch, tmp_path, size=2) != base
    assert _identity_with(monkeypatch, tmp_path, size=1, version=(23, 0, 0)) != base


def test_a_library_replaced_with_its_size_and_time_is_another_compiler(
    tmp_path, monkeypatch
):
    # Another library of the same size moved into place with the old one's
    # modification time (rsync -a, cp -p, an unpacked archive) is not the same
    # compiler.
    base = _identity_with(monkeypatch, tmp_path, size=1)
    lib_file = tmp_path / "libamd_comgr.so"
    old = lib_file.stat()
    other = tmp_path / "other.so"
    other.write_bytes(b"y")
    os.utime(other, ns=(old.st_atime_ns, old.st_mtime_ns))
    os.replace(other, lib_file)
    monkeypatch.setattr(hsaco_cache, "_identity", None)
    assert hsaco_cache.compiler_identity() != base


@pytest.mark.parametrize(
    "damage",
    [
        lambda data: data[:-1],
        lambda data: data[: len(data) // 2],
        lambda data: b"",
        lambda data: data[:-1] + bytes([data[-1] ^ 1]),
        lambda data: data.replace(b"rocke-hsaco-cache/1", b"rocke-hsaco-cache/9"),
    ],
    ids=["one-byte-short", "half-written", "empty", "flipped-byte", "other-format"],
)
def test_a_corrupt_entry_is_a_miss(cache, compiler, damage):
    hsaco, _ = build()
    (entry,) = hsaco_cache.entries(cache)
    entry.write_bytes(damage(entry.read_bytes()))
    assert build()[0] == hsaco
    assert len(compiler.calls) == 2
    assert hsaco_cache.stats().corrupt == 1
    assert build()[0] == hsaco and len(compiler.calls) == 2  # rewritten


def test_concurrent_writers_leave_one_valid_entry(cache, compiler):
    results = []
    start = threading.Barrier(16)

    def request() -> None:
        start.wait()
        results.append(build()[0])

    threads = [threading.Thread(target=request) for _ in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(set(results)) == 1 and len(results) == 16
    (entry,) = hsaco_cache.entries(cache)
    assert sorted(p.name for p in entry.parent.iterdir()) == [entry.name]
    key = entry.stem
    assert hsaco_cache.read_entry(entry, key) == (results[0], False)
    counted = hsaco_cache.stats()
    assert counted.requests == 16 and counted.hits + counted.misses == 16


def test_a_deleted_or_unwritable_directory_is_not_an_error(cache, compiler):
    hsaco, _ = build()
    hsaco_cache.clear(cache)
    cache.rmdir()  # deleted mid-run: a miss, stored again
    assert build()[0] == hsaco
    assert len(hsaco_cache.entries(cache)) == 1
    hsaco_cache.clear(cache)
    cache.rmdir()
    cache.write_bytes(b"")  # a file where the directory was: nothing can be stored
    assert build()[0] == hsaco
    assert build()[0] == hsaco
    assert len(compiler.calls) == 4
    assert hsaco_cache.stats().store_errors == 2


def test_only_a_code_object_is_stored(cache, compiler, monkeypatch):
    monkeypatch.setattr(
        comgr, "_build_hsaco", lambda texts, *, isa, options: (b"stand-in", None)
    )
    build()
    assert hsaco_cache.entries(cache) == []
    assert hsaco_cache.stats().store_errors == 0


def test_a_session_counts_every_process(cache, compiler, monkeypatch):
    monkeypatch.setenv(hsaco_cache.SESSION_ENV, "s1")
    build()
    build()
    log = hsaco_cache.session_log(cache, "s1")
    with open(log, "a", encoding="ascii") as fh:
        fh.write("hit 0.000000 99999\nmiss 2.5 99999\nmis")  # another process
    total = hsaco_cache.session_stats(cache, "s1")
    assert (total.requests, total.hits, total.misses) == (4, 2, 2)
    assert total.processes == 2
    assert total.compile_seconds >= 2.5
    assert hsaco_cache.session_stats(cache, "absent").requests == 0


def test_the_report_plugin_writes_its_session_sum(cache, compiler, monkeypatch):
    from rocke.tests import hsaco_cache_report as report

    stats_dir = cache.parent / "stats"
    monkeypatch.setenv(report.STATS_DIR_ENV, str(stats_dir))
    config = SimpleNamespace(stash=pytest.Stash())
    report.pytest_configure(config)
    session = os.environ[hsaco_cache.SESSION_ENV]
    build()
    build()
    report.pytest_unconfigure(config)
    [written] = stats_dir.glob("*.json")
    assert written.stem == session
    total = json.loads(written.read_text(encoding="utf-8"))
    assert (total["requests"], total["hits"], total["misses"]) == (2, 1, 1)
    assert not hsaco_cache.session_log(cache, session).exists()


def test_an_xdist_worker_logs_under_the_controllers_session(
    cache, compiler, monkeypatch
):
    from rocke.tests import hsaco_cache_report as report

    controller = SimpleNamespace(stash=pytest.Stash())
    report.pytest_configure(controller)
    session = os.environ[hsaco_cache.SESSION_ENV]
    # An xdist worker inherits the id; its configure and unconfigure must keep it
    # and leave the log for the controller to read.
    worker = SimpleNamespace(stash=pytest.Stash(), workerinput={})
    report.pytest_configure(worker)
    assert os.environ[hsaco_cache.SESSION_ENV] == session
    build()
    build()
    report.pytest_unconfigure(worker)
    assert os.environ[hsaco_cache.SESSION_ENV] == session
    assert "requests=2 hits=1 misses=1" in report.summary_line(cache, session)
    report.pytest_unconfigure(controller)
    assert not hsaco_cache.session_log(cache, session).exists()
    assert hsaco_cache.SESSION_ENV not in os.environ


def test_the_fresh_compile_child_runs_uncached(tmp_path, monkeypatch):
    monkeypatch.setenv(hsaco_cache.HSACO_CACHE_ENV, str(tmp_path))
    seen = {}

    def run(cmd, **kwargs):
        seen.update(kwargs["env"])
        raise RuntimeError("stop")

    monkeypatch.setattr(comgr, "_assert_ir_flavor_matches_lib", lambda ir: None)
    monkeypatch.setattr(comgr, "comgr_child_env", lambda: dict(os.environ))
    monkeypatch.setattr("subprocess.run", run)
    with pytest.raises(RuntimeError, match="stop"):
        comgr._build_in_fresh_process("IR", isa=ISA, options=["-O3"])
    assert seen and hsaco_cache.HSACO_CACHE_ENV not in seen


def test_a_compile_that_cannot_load_comgr_reports_the_load_failure(
    tmp_path, monkeypatch
):
    # The loader's own error (every path it tried) reaches the caller, as
    # without the cache; not a later "cannot determine LLVM flavor".
    monkeypatch.setenv(hsaco_cache.HSACO_CACHE_ENV, str(tmp_path))
    monkeypatch.setattr(comgr, "_lib", None)
    monkeypatch.setattr(comgr, "_llvm_version_lib", None)
    monkeypatch.setattr(
        comgr, "_load_lib", lambda: (_ for _ in ()).throw(comgr.ComgrError("tried X"))
    )
    with pytest.raises(comgr.ComgrError, match="tried X"):
        comgr.build_hsaco_from_llvm_ir("IR", isa=ISA)
    assert list(tmp_path.iterdir()) == []


def test_the_command_line_reports_and_clears(cache, compiler, capsys):
    build()
    assert hsaco_cache.main(["stats", "--dir", str(cache)]) == 0
    assert "1 entries" in capsys.readouterr().out
    assert hsaco_cache.main(["clear"]) == 0
    assert hsaco_cache.entries(cache) == []
