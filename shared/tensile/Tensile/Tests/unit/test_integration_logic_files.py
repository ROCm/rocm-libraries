################################################################################
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
################################################################################

import contextlib
import os
import shutil
import subprocess
import urllib.error

import pytest

import Tensile.Tests.integration.test_integration as integration_mod


def _git(repo, *args):
    gitExe = shutil.which("git")
    assert gitExe is not None
    subprocess.run(
        [gitExe, "-C", str(repo), *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def test_populate_logic_files_from_worktree(tmp_path):
    repoRoot = tmp_path / "repo"
    logicBase = repoRoot / integration_mod.LOGIC_PREFIX
    for relPath in dict.fromkeys(f for files in integration_mod.TEST_DATA.values() for f in files):
        p = logicBase / relPath
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"yaml:{relPath}\n".encode())

    destDir = tmp_path / "out" / "logic_yaml"
    integration_mod.populateLogicFiles(
        str(destDir),
        repoRoot=str(repoRoot),
        loader=lambda relPath: integration_mod._loadLogicFile(
            relPath, str(repoRoot), downloader=lambda _: pytest.fail("network fallback used")
        ),
    )

    for schedule, files in integration_mod.TEST_DATA.items():
        actual = sorted(os.listdir(destDir / schedule))
        expected = sorted(os.path.basename(f) for f in files)
        assert actual == expected
        for relPath in files:
            content = (destDir / schedule / os.path.basename(relPath)).read_bytes()
            assert content == f"yaml:{relPath}\n".encode()


def test_populate_logic_files_from_sparse_git_checkout(tmp_path):
    repoRoot = tmp_path / "sparse_repo"
    repoRoot.mkdir()
    _git(repoRoot, "init")
    _git(repoRoot, "config", "user.email", "test@example.com")
    _git(repoRoot, "config", "user.name", "Test")

    (repoRoot / "shared" / "tensile").mkdir(parents=True)
    (repoRoot / "shared" / "tensile" / "marker.txt").write_text("tensile\n")

    logicBase = repoRoot / integration_mod.LOGIC_PREFIX
    for relPath in dict.fromkeys(f for files in integration_mod.TEST_DATA.values() for f in files):
        p = logicBase / relPath
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"git-blob:{relPath}\n".encode())

    _git(repoRoot, "add", ".")
    _git(repoRoot, "commit", "-m", "add logic files")

    # Mirror Math CI's sparse checkout: only shared/tensile is present in the worktree.
    _git(repoRoot, "config", "core.sparseCheckout", "true")
    (repoRoot / ".git" / "info" / "sparse-checkout").write_text("shared/tensile\n")
    _git(repoRoot, "read-tree", "-mu", "HEAD")
    assert not (repoRoot / "projects").exists()

    destDir = tmp_path / "logic_yaml"
    integration_mod.populateLogicFiles(
        str(destDir),
        repoRoot=str(repoRoot),
        loader=lambda relPath: integration_mod._loadLogicFile(
            relPath, str(repoRoot), downloader=lambda _: pytest.fail("network fallback used")
        ),
    )

    for schedule, files in integration_mod.TEST_DATA.items():
        for relPath in files:
            content = (destDir / schedule / os.path.basename(relPath)).read_bytes()
            assert content == f"git-blob:{relPath}\n".encode()


def test_populate_logic_files_atomic_on_failure(tmp_path):
    destDir = tmp_path / "logic_yaml"
    calls = []

    def failingLoader(relPath):
        calls.append(relPath)
        if len(calls) == 2:
            raise RuntimeError("simulated fetch failure")
        return b"ok\n"

    with pytest.raises(RuntimeError, match="simulated fetch failure"):
        integration_mod.populateLogicFiles(str(destDir), repoRoot="", loader=failingLoader)

    assert not destDir.exists()
    assert list(tmp_path.iterdir()) == []


def test_populate_logic_files_fetches_each_unique_file_once(tmp_path):
    destDir = tmp_path / "logic_yaml"
    seen = []

    def recordingLoader(relPath):
        seen.append(relPath)
        return f"data:{relPath}\n".encode()

    integration_mod.populateLogicFiles(str(destDir), repoRoot="", loader=recordingLoader)
    assert len(seen) == len(set(seen)) == 4


def test_download_logic_file_retries_transient_error_and_avoids_github_api(monkeypatch):
    assert "api.github.com" not in integration_mod.RAW_LOGIC_BASE_URL
    attempts = []

    class DummyResp:
        def __init__(self, payload):
            self._payload = payload

        def read(self):
            return self._payload

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    def fakeUrlopen(req, timeout=None):
        attempts.append(req.full_url)
        if len(attempts) == 1:
            raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", {}, None)
        return DummyResp(b"logic-yaml\n")

    monkeypatch.setattr(integration_mod.urllib.request, "urlopen", fakeUrlopen)
    monkeypatch.setattr(integration_mod.time, "sleep", lambda _: None)

    data = integration_mod._downloadLogicFile("hip/hip_Cijk_Ailk_Bjlk_CB.yaml")
    assert data == b"logic-yaml\n"
    assert len(attempts) == 2
    assert attempts[0].startswith("https://raw.githubusercontent.com/")


def test_download_logic_file_rejects_non_https():
    with pytest.raises(ValueError, match="Expected https URL"):
        integration_mod._downloadLogicFile("hip/hip_Cijk_Ailk_Bjlk_CB.yaml", baseUrl="file:///etc")


def test_download_logic_file_does_not_retry_404(monkeypatch):
    attempts = []

    def fakeUrlopen(req, timeout=None):
        attempts.append(req.full_url)
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(integration_mod.urllib.request, "urlopen", fakeUrlopen)
    monkeypatch.setattr(integration_mod.time, "sleep", lambda _: pytest.fail("should not sleep on 404"))

    with pytest.raises(RuntimeError, match="HTTP 404"):
        integration_mod._downloadLogicFile("hip/hip_Cijk_Ailk_Bjlk_CB.yaml")
    assert len(attempts) == 1


def test_integration_rejects_empty_logic_dir(tmp_path, monkeypatch):
    logicRoot = tmp_path / "logic_yaml"
    (logicRoot / "quick").mkdir(parents=True)
    buildDir = tmp_path / "build"
    manifestDir = buildDir / "lib" / "library"
    manifestDir.mkdir(parents=True)
    (manifestDir / "TensileManifest.txt").write_text("")

    @contextlib.contextmanager
    def fakeUseGlobalParameters(**kwargs):
        yield kwargs

    monkeypatch.setattr(
        integration_mod.ClientWriter,
        "getBuildClientLibraryScript",
        lambda outputDir, logicDir: ["true"],
    )
    monkeypatch.setattr(integration_mod.subprocess, "run", lambda *args, **kwargs: None)

    with pytest.raises(AssertionError, match="No logic YAML files found"):
        integration_mod.test_integration(
            useGlobalParameters=fakeUseGlobalParameters,
            builddir=str(buildDir),
            getLogicFileDir=str(logicRoot),
            testYamls="quick",
            mergeFiles="mergeFiles",
            libraryFormat="yaml",
            shortNames="shortNames",
            legacyComponents="legacyComponents",
        )


def test_monorepo_worktree_contains_all_required_logic_files(tmp_path):
    repoRoot = integration_mod._findRepoRoot()
    if repoRoot is None:
        pytest.skip("not inside a rocm-libraries checkout")
    destDir = tmp_path / "logic_yaml"
    integration_mod.populateLogicFiles(
        str(destDir),
        repoRoot=repoRoot,
        loader=lambda relPath: integration_mod._loadLogicFile(
            relPath, repoRoot, downloader=lambda _: pytest.fail("network fallback used")
        ),
    )
    for schedule, files in integration_mod.TEST_DATA.items():
        for relPath in files:
            p = destDir / schedule / os.path.basename(relPath)
            assert p.is_file() and p.stat().st_size > 0
            gitBytes = integration_mod._readLogicFileFromGit(repoRoot, relPath)
            if gitBytes is not None:
                assert p.read_bytes() == gitBytes
