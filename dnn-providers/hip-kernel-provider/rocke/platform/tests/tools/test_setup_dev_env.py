# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The CI-matched venv setup script: pin parsing, nightly choice, venv reuse,
the runtime pin and the activate hooks, without network or GPU."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import zipfile
from email.message import Message
from pathlib import Path

import pytest
from rocke.tests.lanes import SOURCE_TREE, skip_until


def _script_path() -> Path:
    """Find the script in source and relocated test layouts."""
    test_file = Path(__file__).resolve()
    candidates = [test_file.with_name("setup_dev_env.py")]
    if len(test_file.parents) > 3:  # source tree: rocke/platform/tests/tools/
        candidates.insert(0, test_file.parents[3] / "tools" / "setup_dev_env.py")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    skip_until(
        SOURCE_TREE,
        reason="top-level setup_dev_env.py is absent from this platform-only tree",
    )


@pytest.fixture(scope="module")
def sde():
    spec = importlib.util.spec_from_file_location("setup_dev_env", _script_path())
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module by name
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)


PIN = "11621df52cb7e5790ab7a37515098cde8faed4ab"
LLVM = "6c98155189a4bcf6924a1a36196388e61794309b"
OTHER_LLVM = "f1eda33bf9000000000000000000000000000000"
INDEX = "https://packages.example.invalid/rocm/whl/"


def test_parse_therock_ref_reads_the_value_under_its_key(sde):
    # Another 40-hex pin comes first, so only a match keyed on therock-ref passes.
    text = (
        "outputs:\n"
        "  kpack-ref:\n"
        '    value: "a022846cf553c2b135410a5168f97705f1b9c6ac"\n'
        "  therock-ref:\n"
        '    description: "TheRock commit hash to use"\n'
        f'    value: "{PIN}" # 2026-11-17\n'
    )
    assert sde.parse_therock_ref(text) == PIN
    with pytest.raises(sde.SetupError, match="could not find a 40-hex therock-ref"):
        sde.parse_therock_ref("outputs:\n  kpack-ref:\n    value: x\n")


def test_parse_therock_ref_stops_at_the_next_key(sde):
    """A therock-ref key with no value of its own does not take the next key's."""
    text = (
        "outputs:\n"
        "  therock-ref:\n"
        '    description: "TheRock commit hash to use"\n'
        "  kpack-ref:\n"
        f'    value: "{PIN}"\n'
    )
    with pytest.raises(sde.SetupError, match="could not find a 40-hex therock-ref"):
        sde.parse_therock_ref(text)


def _workflow(*install_lines: str) -> str:
    """CI workflow text with one install step per line of ``install_lines``."""
    steps = "".join(
        f"      - name: Install ROCm wheels\n        run: |\n          {line}\n"
        for line in install_lines
    )
    return f"jobs:\n  build:\n    steps:\n{steps}"


def test_parse_rocm_index_reads_the_index_of_the_rocm_installs(sde):
    text = _workflow(
        f'pip install --index-url "{INDEX}" "rocm[libraries,devel,device-$T]"',
        f'"$PY" -m pip install --index-url {INDEX.rstrip("/")} rocm[libraries]',
        '"$PY" -m pip install --upgrade -r requirements.txt',
    )
    assert sde.parse_rocm_index(text) == INDEX


@pytest.mark.parametrize(
    "lines",
    [
        ['"$PY" -m pip install --upgrade -r requirements.txt'],
        [
            f'pip install --index-url "{INDEX}" "rocm[libraries]"',
            'pip install --index-url "https://other.example.invalid/" "rocm[devel]"',
        ],
    ],
    ids=["none", "two"],
)
def test_parse_rocm_index_refuses_anything_but_one_index(sde, lines):
    with pytest.raises(sde.SetupError, match="expected one --index-url"):
        sde.parse_rocm_index(_workflow(*lines))


@pytest.mark.parametrize("argv, expected", [([], None), (["--venv-root", "x"], "x")])
def test_venv_root_comes_from_the_command_line(sde, monkeypatch, argv, expected):
    """The venvs live under --venv-root, by default ~/rocke-venvs; nothing in the
    environment moves them."""
    roots = []
    monkeypatch.setenv("ROCKE_VENV_ROOT", "ignored")
    monkeypatch.setattr(
        sde, "setup", lambda venv_root: roots.append(venv_root) or venv_root
    )
    monkeypatch.setattr(sys, "argv", ["setup_dev_env.py", *argv])
    assert sde.main() == 0
    assert roots == [Path(expected) if expected else sde.DEFAULT_VENV_ROOT]
    assert sde.DEFAULT_VENV_ROOT == Path.home() / "rocke-venvs"


def test_venv_group_differs_per_python(sde, monkeypatch):
    monkeypatch.setattr(sde, "python_tag", lambda: "cp312")
    cp312 = sde.venv_group("gfx942", LLVM)
    monkeypatch.setattr(sde, "python_tag", lambda: "cp313")
    assert cp312 != sde.venv_group("gfx942", LLVM)
    assert cp312 == "gfx942-6c981551-cp312"


def _stamped_venv(sde, root: Path, python: str, schema: int | None = None) -> Path:
    venv = root / "venv"
    exe = sde.venv_python(venv)
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    stamp_schema = sde.STAMP_SCHEMA if schema is None else schema
    sde.write_stamp(venv, {"schema": stamp_schema, "python": python})
    return venv


def test_claim_venv_reuses_a_complete_venv(sde, tmp_path):
    venv = _stamped_venv(sde, tmp_path, sde.python_tag())
    assert sde.claim_venv(venv)["python"] == sde.python_tag()


def test_claim_venv_removes_only_an_unfinished_install(sde, tmp_path):
    venv = tmp_path / "venv"
    (venv / "lib").mkdir(parents=True)
    assert sde.claim_venv(venv) is None
    assert not venv.exists()


def test_claim_venv_never_deletes_a_venv_stamped_for_another_python(sde, tmp_path):
    # A shared base built by another interpreter belongs to other checkouts and
    # running jobs; a run that cannot use it must leave it alone.
    venv = _stamped_venv(sde, tmp_path, "cp399")
    with pytest.raises(sde.SetupError, match="another setup"):
        sde.claim_venv(venv)
    assert (venv / sde.STAMP).is_file()


def test_claim_venv_refuses_and_keeps_a_base_of_an_older_schema(sde, tmp_path):
    # An older setup's base (schema 1 also installed other packages) is not
    # this setup's environment; it is reported and left for its users.
    venv = _stamped_venv(sde, tmp_path, sde.python_tag(), schema=1)
    with pytest.raises(sde.SetupError, match="stamp 1"):
        sde.claim_venv(venv)
    assert (venv / sde.STAMP).is_file()


@pytest.mark.parametrize("signed", [False, True])
def test_write_hook_is_idempotent(sde, tmp_path, signed):
    script = tmp_path / "activate"
    body = "deactivate () { :; }\nexport PATH\n"
    if signed:
        body += "# SIG # Begin signature block\n# abc\n# SIG # End signature block\n"
    script.write_text(body)
    sde._write_hook(script, ["echo one"])
    first = script.read_text()
    sde._write_hook(script, ["echo one"])
    assert script.read_text() == first
    if signed:
        assert first.index(sde.HOOK_END) < first.index("# SIG # Begin")
        assert first.startswith("deactivate () { :; }\nexport PATH\n")


@pytest.mark.parametrize("original", ["\n", "\r\n"])
def test_write_hook_line_endings(sde, tmp_path, original):
    body = f"deactivate () {{ :; }}{original}export PATH{original}".encode()
    # Without an explicit newline the script keeps its own endings ...
    kept = tmp_path / "Activate.ps1"
    kept.write_bytes(body)
    sde._write_hook(kept, ["echo one", "echo two"])
    sde._write_hook(kept, ["echo one", "echo two"])
    raw = kept.read_bytes()
    assert raw.count(original.encode()) == raw.count(b"\n") == 6
    # ... and the bash activate is forced to LF, repairing a CRLF one: Git
    # Bash cannot parse an activate script with CRLF line endings.
    bash = tmp_path / "activate"
    bash.write_bytes(body)
    sde._write_hook(bash, ["echo one"], newline="\n")
    assert b"\r" not in bash.read_bytes()


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None, reason="needs POSIX bash"
)
def test_bash_hook_restores_previous_values_on_deactivate(sde, tmp_path):
    activate = tmp_path / "activate"
    activate.write_text("deactivate () { :; }\n")
    env = {"ROCKE_COMGR_LIB": "/venv/libamd_comgr.so", "ROCKE_HIP_LIB": "/venv/hip.so"}
    sde._write_hook(activate, sde._bash_hook(env, tmp_path, PIN))
    probe = (
        "export ROCKE_COMGR_LIB=/before/comgr.so; unset ROCKE_HIP_LIB\n"
        f". {activate}\n"
        'echo "on:$ROCKE_COMGR_LIB:$ROCKE_HIP_LIB"\n'
        f". {activate}\n"  # a second activation must not save the venv's values
        "deactivate\n"
        'echo "off:$ROCKE_COMGR_LIB:${ROCKE_HIP_LIB-unset}"\n'
    )
    out = subprocess.run(
        ["bash", "-c", probe], capture_output=True, text=True, check=True
    ).stdout.split()
    assert out == [
        "on:/venv/libamd_comgr.so:/venv/hip.so",
        "off:/before/comgr.so:unset",
    ]


# ---------------------------------------------------------------------------
# The runtime pin. A real venv (no pip) holds a rocm_sdk package with TheRock's
# find_libraries contract: the library path of each shortname it knows, in
# order, skipping the ones it has none for.
# ---------------------------------------------------------------------------

_ROCM_SDK = """
from pathlib import Path

_LIBRARIES = {libraries!r}


def find_libraries(*shortnames):
    return [Path(_LIBRARIES[name]) for name in shortnames if name in _LIBRARIES]
"""


def _venv_with_rocm_sdk(sde, root: Path, libraries: dict[str, str]) -> Path:
    venv = root / "venv"
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True
    )
    package = Path(sde.venv_query(venv, sde._SITE)["site"]) / "rocm_sdk"
    package.mkdir()
    (package / "__init__.py").write_text(
        _ROCM_SDK.format(libraries=libraries), encoding="utf-8"
    )
    return venv


def _runtime_files(root: Path) -> dict[str, str]:
    """A COMGR and a HIP runtime file, keyed by TheRock shortname."""
    lib = root / "lib"
    lib.mkdir()
    files = {
        "amd_comgr": lib / "libamd_comgr.so.3",
        "amdhip64": lib / "libamdhip64.so.7",
    }
    for path in files.values():
        path.write_bytes(b"")
    return {name: str(path) for name, path in files.items()}


def _environment_seen_by(sde, venv: Path, **explicit: str) -> dict[str, str | None]:
    """The two pin variables as a process of ``venv``'s Python sees them, started
    without activation and with only ``explicit`` of them set by the caller."""
    env = {k: v for k, v in os.environ.items() if k not in sde.RUNTIME_PINS}
    env.update(explicit)
    code = (
        "import json, os; "
        f"print(json.dumps({{k: os.environ.get(k) for k in {list(sde.RUNTIME_PINS)!r}}}))"
    )
    out = subprocess.run(
        [str(sde.venv_python(venv)), "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout
    return json.loads(out)


def test_pin_runtime_pins_what_rocm_sdk_finds_for_every_venv_process(sde, tmp_path):
    files = _runtime_files(tmp_path)
    venv = _venv_with_rocm_sdk(sde, tmp_path, files)
    env = sde.pin_runtime(venv, tmp_path, PIN)
    assert env == {
        "ROCKE_COMGR_LIB": files["amd_comgr"],
        "ROCKE_HIP_LIB": files["amdhip64"],
    }
    # Every process of the venv's Python carries the pin, activated or not ...
    assert _environment_seen_by(sde, venv) == env
    # ... and a value the caller sets explicitly still wins.
    explicit = _environment_seen_by(sde, venv, ROCKE_COMGR_LIB="/explicit/comgr.so")
    assert explicit == {**env, "ROCKE_COMGR_LIB": "/explicit/comgr.so"}
    activate = venv / ("Scripts" if sys.platform == "win32" else "bin") / "activate"
    hook = activate.read_text(encoding="utf-8")
    assert sde.HOOK_BEGIN in hook
    assert files["amd_comgr"] in hook and files["amdhip64"] in hook


def test_pin_runtime_refuses_a_rocm_without_both_runtime_libraries(sde, tmp_path):
    files = _runtime_files(tmp_path)
    venv = _venv_with_rocm_sdk(sde, tmp_path, {"amd_comgr": files["amd_comgr"]})
    with pytest.raises(sde.SetupError, match="runtime libraries amd_comgr, amdhip64"):
        sde.pin_runtime(venv, tmp_path, PIN)
    site = Path(sde.venv_query(venv, sde._SITE)["site"])
    assert not (site / sde.PTH).exists()


# ---------------------------------------------------------------------------
# Remote wheels and the nightly choice
# ---------------------------------------------------------------------------


def test_zip64_extra_supplies_large_size_and_offset(sde):
    extra = struct.pack("<HHQQQ", 1, 24, 2**33, 2**32 + 5, 2**34)
    assert sde._zip64_sizes(extra, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF) == (
        2**32 + 5,
        2**34,
    )


def _fake_index(sde, monkeypatch, plat, arch, nightlies, device_nightlies):
    def wheel(dist, ver):
        return sde._WHEEL.match(f"{dist}-{ver}-py3-none-{plat}.whl")

    pages = {
        (INDEX, "rocm-sdk-core"): [wheel("rocm_sdk_core", v) for v in nightlies],
        (INDEX, f"rocm-sdk-device-{arch}"): [
            wheel(f"rocm_sdk_device_{arch}", v) for v in device_nightlies
        ],
    }
    monkeypatch.setattr(sde, "index_wheels", lambda *page: pages[page])


def _refuse_network(sde, monkeypatch):
    def urlopen(request, timeout=None):
        raise AssertionError(f"unexpected download of {request.full_url}")

    monkeypatch.setattr(sde.urllib.request, "urlopen", urlopen)


def test_resolve_nightly_picks_the_newest_build_of_ci_llvm(sde, monkeypatch):
    plat = sde.wheel_platform()
    nightlies = ["10.3.0a20261117", "10.3.0a20261118", "10.3.0a20261119"]
    _fake_index(sde, monkeypatch, plat, "gfx942", nightlies, nightlies)
    _refuse_network(sde, monkeypatch)
    cache = {
        "nightly_llvm": {
            f"{plat}/10.3.0a20261117": LLVM,
            f"{plat}/10.3.0a20261118": LLVM,
            f"{plat}/10.3.0a20261119": OTHER_LLVM,
        }
    }
    res = sde.resolve_nightly(PIN, LLVM, "gfx942", INDEX, cache)
    assert (res.nightly, res.index, res.arch, res.python) == (
        "10.3.0a20261118",
        INDEX,
        "gfx942",
        sde.python_tag(),
    )


def test_resolve_nightly_skips_a_nightly_without_the_arch_device_wheel(
    sde, monkeypatch
):
    # The newer nightly has no gfx942 device wheel: it is passed over without
    # reading its manifest (its LLVM is not cached, and downloads fail here).
    plat = sde.wheel_platform()
    nightlies = ["10.3.0a20261117", "10.3.0a20261118"]
    _fake_index(sde, monkeypatch, plat, "gfx942", nightlies, ["10.3.0a20261117"])
    _refuse_network(sde, monkeypatch)
    cache = {"nightly_llvm": {f"{plat}/10.3.0a20261117": LLVM}}
    assert sde.resolve_nightly(PIN, LLVM, "gfx942", INDEX, cache).nightly == (
        "10.3.0a20261117"
    )


def test_resolve_nightly_refuses_a_different_compiler(sde, monkeypatch):
    plat = sde.wheel_platform()
    nightlies = ["10.3.0a20261118", "10.3.0a20261119"]
    _fake_index(sde, monkeypatch, plat, "gfx942", nightlies, ["10.3.0a20261119"])
    _refuse_network(sde, monkeypatch)
    cache = {"nightly_llvm": {f"{plat}/10.3.0a20261119": OTHER_LLVM}}
    with pytest.raises(sde.SetupError, match="Refusing") as refused:
        sde.resolve_nightly(PIN, LLVM, "gfx942", INDEX, cache)
    message = str(refused.value)
    assert "10.3.0a20261119 (LLVM f1eda33b)" in message
    assert "10.3.0a20261118 (no gfx942 device wheel)" in message


class _Response:
    """Just enough of an ``http.client.HTTPResponse`` for ``_fetch``."""

    def __init__(self, status: int, body: bytes, size: int):
        self.status, self._body, self.reads = status, body, 0
        self.headers = Message()
        self.headers["Content-Length"] = str(size)

    def read(self) -> bytes:
        self.reads += 1
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _serve(sde, monkeypatch, blob: bytes, honor_range: bool = True, status=None):
    """Serve ``blob`` to the script's real fetch path at the urlopen level."""
    responses: list[_Response] = []

    def urlopen(request, timeout=None):
        if status is not None:
            raise sde.urllib.error.HTTPError(
                request.full_url, status, "error", None, None
            )
        if request.get_method() == "HEAD":
            response = _Response(200, b"", len(blob))
        elif not honor_range:
            response = _Response(200, blob, len(blob))
        else:
            spec = request.get_header("Range").split("=")[1]
            first, last = map(int, spec.split("-"))
            response = _Response(206, blob[first : last + 1], len(blob))
        responses.append(response)
        return response

    monkeypatch.setattr(sde.urllib.request, "urlopen", urlopen)
    return responses


def _wheel(sde, manifest: dict) -> bytes:
    """A wheel whose bulk (an incompressible, stored library) dwarfs the manifest
    and the 64 KiB tail the reader fetches to find the central directory."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        library = random.Random(0).randbytes(512 * 1024)
        zf.writestr(
            "_rocm_sdk_core/lib/big.so", library, compress_type=zipfile.ZIP_STORED
        )
        zf.writestr(sde.MANIFEST, json.dumps(manifest))
    return buf.getvalue()


def test_read_wheel_member_extracts_one_file_by_byte_ranges(sde, monkeypatch):
    manifest = {"submodules": [{"submodule_name": "llvm-project", "pin_sha": LLVM}]}
    blob = _wheel(sde, manifest)
    responses = _serve(sde, monkeypatch, blob)
    cache: dict = {}
    assert sde.nightly_llvm(INDEX, "10.3.0a20261118", "linux_x86_64", cache) == LLVM
    # Byte ranges: a small part of the wheel crosses the wire ...
    assert sum(len(response._body) for response in responses) < len(blob) // 4
    # ... and a nightly read once is answered from the cache afterwards.
    reads = len(responses)
    assert sde.nightly_llvm(INDEX, "10.3.0a20261118", "linux_x86_64", cache) == LLVM
    assert len(responses) == reads
    assert sde.longest_member("https://example/x.whl") == len(sde.MANIFEST)


def test_a_server_ignoring_ranges_fails_before_reading_the_body(sde, monkeypatch):
    responses = _serve(sde, monkeypatch, b"PK" * 100, honor_range=False)
    with pytest.raises(sde.SetupError, match="byte-range"):
        sde.read_wheel_member("https://example/x.whl", sde.MANIFEST)
    assert responses[-1].reads == 0


def test_an_http_error_on_a_wheel_is_a_setup_error(sde, monkeypatch):
    _serve(sde, monkeypatch, b"", status=404)
    with pytest.raises(sde.SetupError, match="404"):
        sde.read_wheel_member("https://example/x.whl", sde.MANIFEST)


def test_a_manifest_without_llvm_is_a_setup_error(sde, monkeypatch):
    _serve(sde, monkeypatch, _wheel(sde, {"submodules": []}))
    with pytest.raises(sde.SetupError, match="llvm-project"):
        sde.nightly_llvm(INDEX, "10.3.0a20261118", "linux_x86_64", {})
