# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The zero-shot driver judges ``--out`` where it writes the job, at the directory the path
leads to, which is not the path as written when ``..`` follows a name that does not exist.
CPU fakes only."""

import os
from pathlib import Path

import pytest
from kintsugi.advisor.zeroshot import driver, provenance

from . import zeroshot_fakes as fakes

ARCH = "gfx1201"


def entries(directory):
    """Every entry below ``directory`` with what it holds (None for a directory)."""
    return {
        str(path.relative_to(directory)): path.read_bytes() if path.is_file() else None
        for path in sorted(directory.rglob("*"))
    }


def run(written):
    """The exit status of the driver run with ``--out written``."""
    try:
        return driver.main(["--arch", ARCH, "--out", written])
    except SystemExit as stopped:
        return stopped.code


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    """``jobs``, in the working directory, with an earlier job ``old``, a link ``link`` to
    it, a file ``file`` and an empty directory ``empty``. A build is the fakes'."""
    fakes.install(monkeypatch)
    monkeypatch.setattr(
        provenance, "base", lambda **_: {"server": provenance.server_mode(True, [])}
    )
    found = tmp_path / "jobs"
    (found / "old").mkdir(parents=True)
    (found / "old" / "earlier.txt").write_text("an earlier job\n")
    (found / "link").symlink_to(found / "old")
    (found / "file").write_text("no directory\n")
    (found / "empty").mkdir()
    monkeypatch.chdir(tmp_path)
    return found


@pytest.mark.parametrize("name", ["old", "link"], ids=["a directory", "a link to one"])
def test_out_is_refused_where_it_leads_to_an_earlier_job(jobs, name, capsys):
    before = entries(jobs)
    written = f"jobs/missing/../{name}"  # without "missing" the path as written does not exist
    status = run(written)
    said = capsys.readouterr()
    # Nothing was written into the earlier job, or anywhere beside it.
    assert entries(jobs) == before
    assert status == 2 and not said.out
    assert said.err.endswith(
        f"error: --out {written} leads to {(jobs / 'old').resolve()}, which exists and is "
        "not an empty directory\n"
    )


@pytest.mark.parametrize("name", ["old", "link", "file"])
def test_out_that_exists_as_written_is_refused_in_the_same_words(jobs, name, capsys):
    before = entries(jobs)
    status = run(f"jobs/{name}")
    said = capsys.readouterr()
    assert entries(jobs) == before and status == 2 and not said.out
    assert said.err.endswith(f"error: --out jobs/{name} exists and is not an empty directory\n")


@pytest.mark.parametrize("name", ["new", "empty"], ids=["a new directory", "an empty one"])
def test_out_that_leads_to_no_earlier_job_is_built_there(jobs, name):
    before = entries(jobs / "old")
    assert run(f"jobs/missing/../{name}") == 0
    assert (jobs / name / "zero-shot-job.json").is_file()
    assert not (jobs / "missing").exists() and entries(jobs / "old") == before


unprivileged = pytest.mark.skipif(
    os.geteuid() == 0, reason="the superuser may search and list any directory"
)


@unprivileged
def test_out_the_system_cannot_walk_is_judged_as_written_as_before(jobs):
    """As written, the path goes through a directory that may not be searched. Where the check
    of the path as written ends in the system's error (which depends on the Python version),
    the driver still does, and builds no job where the ".." of the path would lead."""
    written = "jobs/locked/missing/../../fresh"
    locked = jobs / "locked"
    locked.mkdir()
    locked.chmod(0)
    try:
        try:
            Path(written).exists()
        except PermissionError:
            with pytest.raises(PermissionError):
                run(written)
            assert not (jobs / "fresh").exists()
        else:
            assert run(written) == 0 and (jobs / "fresh" / "zero-shot-job.json").is_file()
    finally:
        locked.chmod(0o700)


class Reached(Exception):
    """The driver went past its checks of ``--out`` and asked for the guard of the job."""


@unprivileged
def test_out_that_leads_to_a_directory_that_may_not_be_listed_goes_on_as_before(jobs, monkeypatch):
    """Nothing can be told about such a directory, empty or not, so the driver goes on."""
    sealed = jobs / "sealed"
    sealed.mkdir()
    sealed.chmod(0o300)

    def reached(*args, **options):
        raise Reached

    monkeypatch.setattr(driver, "_guard", reached)
    try:
        with pytest.raises(Reached):
            run("jobs/missing/../sealed")
    finally:
        sealed.chmod(0o700)
    assert not list(sealed.iterdir()) and not (jobs / "missing").exists()
