# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""The check that only the GIR frame recorder writes memory tokens, and its inventory.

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
RECORDER = f"{NEW_PKG}/Components/GirFrame/Recorder.py"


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
    ("recorderOf(self).cursor.swap('read')", hook.CURSOR, "swap"),
    ("recorderOf(self).cursor.resetForTailLoop()", hook.CURSOR, "resetForTailLoop"),
    ("idx = recorder.cursor.next(idx)", hook.CURSOR, "next"),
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
    "items.swap(0, 1)\nx = self.next(idx)\n",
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


def test_every_write_of_a_selected_file_fails_the_hook(repo, capsys):
    mod = f"{NEW_PKG}/mod.py"
    _write(repo, mod, LEGACY)
    _commit_all(repo, "base")
    # The writes predate the change, which edits another line; the file is still checked whole.
    _write(repo, mod, LEGACY.replace("return inst", "return None"))

    assert hook.main([mod]) == 1
    out = capsys.readouterr().out
    assert f"{mod}:2:5: writes a memory token outside the GIR frame recorder (setMemToken: setMemToken)" in out
    assert f"{mod}:2:22: writes a memory token outside the GIR frame recorder (MemTokenData: MemTokenData)" in out
    assert f"{mod}:3:5: writes a memory token outside the GIR frame recorder (state write: ldsReadTokenIdx)" in out
    assert out.count("writes a memory token outside") == 3
    assert "3 memory-token write(s) outside Components/GirFrame/Recorder.py" in out


def test_the_recorder_may_write_tokens(repo, capsys):
    _write(repo, RECORDER, LEGACY)

    assert hook.main([RECORDER]) == 0
    assert capsys.readouterr().out == ""


def test_reads_and_cursor_calls_pass(repo, capsys):
    mod = f"{NEW_PKG}/mod.py"
    _write(repo, mod, "def peek(self):\n"
                      "    recorderOf(self).cursor.swap('tensor')\n"
                      "    return self.states.ldsTensorTokenIdx\n")

    assert hook.main([mod]) == 0
    assert capsys.readouterr().out == ""


def test_tests_and_files_outside_the_package_are_never_checked(repo, capsys):
    test_file = f"{NEW_PKG}/Tests/unit/test_x.py"
    other = "projects/hipblaslt/tensilelite/scripts/tool.py"
    _write(repo, test_file, LEGACY)
    _write(repo, other, LEGACY)

    assert hook.main([test_file, other]) == 0
    assert capsys.readouterr().out == ""


def test_ref_mode_reads_the_to_ref(repo, monkeypatch, capsys):
    mod = f"{NEW_PKG}/mod.py"
    _write(repo, mod, "x = 1\n")
    _commit_all(repo, "base")
    _git(repo, "branch", "develop")
    _write(repo, mod, "x = 1\n" + LEGACY)
    _commit_all(repo, "adds writes")
    # A working-tree edit after the commit must not influence a ref-range check.
    _write(repo, mod, "x = 1\n")
    assert hook.main([mod]) == 0
    capsys.readouterr()

    monkeypatch.setenv("PRE_COMMIT_FROM_REF", "develop")
    monkeypatch.setenv("PRE_COMMIT_TO_REF", "HEAD")

    assert hook.main([mod]) == 1
    out = capsys.readouterr().out
    assert f"{mod}:3:5: writes a memory token outside the GIR frame recorder (setMemToken" in out
    assert f"{mod}:4:5: writes a memory token outside the GIR frame recorder (state write: ldsReadTokenIdx)" in out


def test_a_selected_file_that_does_not_exist_is_skipped(repo, monkeypatch, capsys):
    mod = f"{NEW_PKG}/gone.py"
    assert hook.main([mod]) == 0

    _write(repo, f"{NEW_PKG}/seed.py", "x = 1\n")
    _commit_all(repo, "base")
    monkeypatch.setenv("PRE_COMMIT_FROM_REF", "base")
    monkeypatch.setenv("PRE_COMMIT_TO_REF", "HEAD")
    assert hook.main([mod]) == 0
    assert capsys.readouterr().out == ""


def test_an_unparseable_file_fails(repo, capsys):
    mod = f"{NEW_PKG}/mod.py"
    _write(repo, mod, "x = 1\ndef (:\n")

    assert hook.main([mod]) == 1
    assert "cannot parse" in capsys.readouterr().out


def test_inventory_counts_each_file_outside_tests(tmp_path):
    (tmp_path / "Components").mkdir()
    (tmp_path / "Tests").mkdir()
    (tmp_path / "Components" / "a.py").write_text(LEGACY, encoding="utf-8")
    (tmp_path / "b.py").write_text("x = self.states.memTokenEpilogue\n"
                                   "recorderOf(self).cursor.swap('read')\n", encoding="utf-8")
    (tmp_path / "c.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "Tests" / "t.py").write_text(LEGACY, encoding="utf-8")

    files = hook.inventory(tmp_path)
    assert sorted(files) == ["Components/a.py", "b.py"]
    table = hook.render_inventory(files)
    assert "| Components/a.py | 1 | 1 | 0 | 1 | 2 | 0 |" in table
    assert "| b.py | 0 | 0 | 0 | 0 | 1 | 1 |" in table
    assert "| total | 1 | 1 | 0 | 1 | 3 | 1 |" in table


def test_the_package_writes_tokens_only_in_the_recorder():
    files = hook.inventory()
    writes = {path: ["%d: %s %s" % (event.line, event.kind, event.name) for event in events
                     if event.kind in hook.WRITE_KINDS]
              for path, events in files.items() if path not in hook.ALLOWED}
    assert {path: found for path, found in writes.items() if found} == {}
    assert any(event.kind in hook.WRITE_KINDS for event in files["Components/GirFrame/Recorder.py"])
