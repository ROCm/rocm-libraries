# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""The warning-only check for new memory-token writes, and its inventory.

Pure Python plus a throwaway git repository; no rocisa / HIP needed.
"""

import importlib.util
import pathlib
import subprocess

import pytest

pytestmark = pytest.mark.unit

_SCRIPT = pathlib.Path(__file__).resolve().parents[4] / "scripts" / "check_memtoken_writes.py"
_spec = importlib.util.spec_from_file_location("check_memtoken_writes", _SCRIPT)
hook = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hook)

NEW_PKG = "projects/hipblaslt/tensilelite/tensilelite"


def kinds(source):
    return [(event.line, event.kind, event.name) for event in hook.token_events(source, "x.py")]


@pytest.mark.parametrize("statement, kind, name", [
    ("inst.setMemToken(token)", hook.SET_MEM_TOKEN, "setMemToken"),
    ("token = MemTokenData([0])", hook.MEM_TOKEN_DATA, "MemTokenData"),
    ("token = rocisa.container.MemTokenData([0])", hook.MEM_TOKEN_DATA, "MemTokenData"),
    ("dsLoad(4, dst, src, ds, memToken=token)", hook.TOKEN_ARGUMENT, "memToken"),
    ("self._syncThreads(kernel, memoryToken=[0, 1])", hook.TOKEN_ARGUMENT, "memoryToken"),
    ("self.states.ldsReadTokenIdx = 0", hook.STATE_WRITE, "ldsReadTokenIdx"),
    ("self.states.memTokenLdsDcp['A'] = (0, 1)", hook.STATE_WRITE, "memTokenLdsDcp"),
    ("self.states.dcpTokenGate = True", hook.STATE_WRITE, "dcpTokenGate"),
    ("setattr(self.states, 'lds%sTokenIdx%s' % (kind, side), 1)", hook.STATE_WRITE,
     "lds%sTokenIdx%s"),
    ("x = self.states.memTokenEpilogue", hook.STATE_READ, "memTokenEpilogue"),
    ("x = getattr(self.states, 'ldsTensorTokenIdx' + side)", hook.STATE_READ, "ldsTensorTokenIdx"),
    ("self.resetLdsTokensForTailLoop()", hook.CURSOR, "resetLdsTokensForTailLoop"),
    ("idx = self._nextLdsToken(idx)", hook.CURSOR, "_nextLdsToken"),
])
def test_each_form_is_found(statement, kind, name):
    assert (1, kind, name) in kinds(statement + "\n")


def test_augmented_assignment_is_one_write():
    assert kinds("self.states.ldsWriteTokenIdx += 1\n") == \
        [(1, hook.STATE_WRITE, "ldsWriteTokenIdx")]


def test_a_subscripted_store_is_a_write_and_not_also_a_read():
    assert kinds("self.states.memTokenLdsSplit[0][1] = 3\n") == \
        [(1, hook.STATE_WRITE, "memTokenLdsSplit")]


@pytest.mark.parametrize("source", [
    '"""inst.setMemToken(MemTokenData([0]))"""\n',
    "# self.states.ldsReadTokenIdx = 0\n",
    "dsLoad(4, dst, src, ds, memToken=None)\n",
    "memToken = token\n",
    "def setMemToken(self, mem_token):\n    pass\n",
    "self.tokenizer = 1\nx = self.tokens\n",
    "inst.getMemToken()\n",
])
def test_lookalikes_are_ignored(source):
    assert kinds(source) == []


def _git(repo, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com",
                    "-c", "commit.gpgsign=false", *args],
                   cwd=repo, check=True, capture_output=True)


def _write(repo, rel, text):
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _commit_all(repo, message):
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    _git(tmp_path, "init", "-q", "-b", "base")
    monkeypatch.chdir(tmp_path)
    for var in ("PRE_COMMIT_FROM_REF", "PRE_COMMIT_TO_REF"):
        monkeypatch.delenv(var, raising=False)
    return tmp_path


LEGACY = (
    "def emit(self, inst):\n"
    "    inst.setMemToken(MemTokenData([self.states.ldsReadTokenIdx]))\n"
    "    self.states.ldsReadTokenIdx = self._nextLdsToken(self.states.ldsReadTokenIdx)\n"
    "    return inst\n"
)


def test_only_the_added_write_is_reported_and_the_hook_still_passes(repo, capsys):
    mod = f"{NEW_PKG}/mod.py"
    _write(repo, mod, LEGACY)
    _commit_all(repo, "base")

    _write(repo, mod, LEGACY.replace("    return inst\n",
                                     "    other.setMemToken(MemTokenData([0]))\n    return inst\n"))
    _git(repo, "add", "-A")

    assert hook.main([mod]) == 0
    out = capsys.readouterr().out
    assert f"{mod}:4:5: adds a memory-token write (setMemToken: setMemToken)" in out
    assert f"{mod}:4:23: adds a memory-token write (MemTokenData: MemTokenData)" in out
    assert out.count("adds a memory-token write") == 2
    assert "2 new memory-token write(s)" in out


def test_a_new_read_or_cursor_call_is_not_a_write(repo, capsys):
    mod = f"{NEW_PKG}/mod.py"
    _write(repo, mod, LEGACY)
    _commit_all(repo, "base")

    _write(repo, mod, LEGACY + "\n\ndef peek(self):\n"
                               "    return self._nextLdsToken(self.states.ldsTensorTokenIdx)\n")
    _git(repo, "add", "-A")

    assert hook.main([mod]) == 0
    assert "adds a memory-token write" not in capsys.readouterr().out


def test_tests_and_files_outside_the_package_are_never_checked(repo, capsys):
    test_file = f"{NEW_PKG}/Tests/unit/test_x.py"
    other = "projects/hipblaslt/tensilelite/scripts/tool.py"
    _write(repo, f"{NEW_PKG}/seed.py", "x = 1\n")
    _commit_all(repo, "base")
    _write(repo, test_file, LEGACY)
    _write(repo, other, LEGACY)
    _git(repo, "add", "-A")

    assert hook.main([test_file, other]) == 0
    assert capsys.readouterr().out == ""


def test_ref_mode_checks_the_range_and_reads_the_to_ref(repo, monkeypatch, capsys):
    mod = f"{NEW_PKG}/mod.py"
    _write(repo, mod, "x = 1\n")
    _commit_all(repo, "base")
    _git(repo, "branch", "develop")
    _write(repo, mod, "x = 1\n" + LEGACY)
    _commit_all(repo, "adds writes")
    # A working-tree edit after the commit must not influence a ref-range check.
    _write(repo, mod, "x = 1\n")

    monkeypatch.setenv("PRE_COMMIT_FROM_REF", "develop")
    monkeypatch.setenv("PRE_COMMIT_TO_REF", "HEAD")

    assert hook.main([mod]) == 0
    out = capsys.readouterr().out
    assert f"{mod}:3:5: adds a memory-token write (setMemToken" in out
    assert f"{mod}:4:5: adds a memory-token write (state write: ldsReadTokenIdx)" in out


def test_an_unparseable_file_is_reported_and_passes(repo, capsys):
    mod = f"{NEW_PKG}/mod.py"
    _write(repo, mod, "x = 1\n")
    _commit_all(repo, "base")
    _write(repo, mod, "x = 1\ndef (:\n")
    _git(repo, "add", "-A")

    assert hook.main([mod]) == 0
    assert "cannot parse" in capsys.readouterr().out


def test_inventory_counts_each_file_outside_tests(tmp_path):
    (tmp_path / "Components").mkdir()
    (tmp_path / "Tests").mkdir()
    (tmp_path / "Components" / "a.py").write_text(LEGACY, encoding="utf-8")
    (tmp_path / "b.py").write_text("x = self.states.memTokenEpilogue\n", encoding="utf-8")
    (tmp_path / "c.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "Tests" / "t.py").write_text(LEGACY, encoding="utf-8")

    files = hook.inventory(tmp_path)
    assert sorted(files) == ["Components/a.py", "b.py"]
    table = hook.render_inventory(files)
    assert "| Components/a.py | 1 | 1 | 0 | 1 | 2 | 1 |" in table
    assert "| b.py | 0 | 0 | 0 | 0 | 1 | 0 |" in table
    assert "| total | 1 | 1 | 0 | 1 | 3 | 1 |" in table
