# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The client launches and validates an ExternalUID target that is tuned for other hardware.

A tuned logic file becomes two: the target, whose CUCount no device has, and a
stub for any gfx950 that names the target by ExternalUID. The library selects
the target for this device through the stub, so the client must run it,
although the target's own hardware predicate is false here, instead of
reporting WRONG_HARDWARE.
"""

import csv
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Dict, Iterator, List

import pytest

from gpu_test_helpers import GFX_TARGET
from tensilelite import LibraryIO, run
from tensilelite.Common.GlobalParameters import globalParameters

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu,
    pytest.mark.skipif(GFX_TARGET != "gfx950", reason=f"requires gfx950 (found {GFX_TARGET})"),
]

_CONFIG = Path(__file__).parent / "test_data" / "external_target_client_gfx950.yaml"
_ROOT = Path(__file__).resolve().parents[3]
_NO_DEVICE_CU_COUNT = 1


@pytest.fixture(autouse=True)
def _restore_global_parameters() -> Iterator[None]:
    """Restore the settings run.main() changes.

    Returns:
        An iterator that restores them after the test.

    Raises:
        Nothing.
    """
    saved = deepcopy(globalParameters)
    yield
    globalParameters.clear()
    globalParameters.update(saved)


def _option_value(args: List[str], name: str) -> List[str]:
    """Return ``[name, value]`` for the last occurrence of an option in args, or ``[]``.

    Args:
        args: Command-line arguments.
        name: The option, such as ``--cxx-compiler``.

    Returns:
        The option and its value, or an empty list when args lack it.

    Raises:
        Nothing.
    """
    for i in range(len(args) - 2, -1, -1):
        if args[i] == name:
            return [name, args[i + 1]]
    return []


def _write_split_logic(tuned: Path, logicDir: Path) -> None:
    """Write the tuned logic file as a target for other hardware and a stub for gfx950.

    Args:
        tuned: The tuned logic file.
        logicDir: Directory for the two files.

    Returns:
        None.

    Raises:
        OSError: If a file cannot be written.
    """
    logic = LibraryIO.read(str(tuned), customizedLoader=True)
    solution = logic["Solutions"][0]
    logicDir.mkdir()
    target = deepcopy(logic)
    target["CUCount"] = _NO_DEVICE_CU_COUNT
    target["Solutions"] = [solution]
    stub = deepcopy(logic)
    stub["CUCount"] = None
    stub["Solutions"] = [{"SolutionIndex": 0, "ExternalUID": solution["SolutionUID"]}]
    LibraryIO.writeYAML(str(logicDir / "a_target.yaml"), target, explicit_start=False, explicit_end=False)
    LibraryIO.writeYAML(str(logicDir / "b_stub.yaml"), stub, explicit_start=False, explicit_end=False)


def _client_config(template: Path, libraryDir: Path, results: Path, out: Path) -> None:
    """Point the library client's config at another library and log every result row.

    Args:
        template: The config the tuning run's library client used.
        libraryDir: The per-architecture directory of the library to load.
        results: The results file to write.
        out: The config to write.

    Returns:
        None.

    Raises:
        OSError: If a file cannot be read or written.
    """
    lines = []
    for line in template.read_text().splitlines():
        key = line.split("=", 1)[0]
        if key == "code-object":
            continue
        if key == "library-file":
            line = f"library-file={libraryDir / 'TensileLibrary_lazy_gfx950.dat'}"
        elif key == "results-file":
            line = f"results-file={results}"
        elif key == "log-level":
            line = "log-level=Debug"
        lines.append(line)
    lines += [f"code-object={co}" for co in sorted(libraryDir.glob("*.co"))]
    out.write_text("\n".join(lines) + "\n")


def _result_rows(stdout: str) -> List[Dict[str, str]]:
    """Return the client's result rows from its output.

    Args:
        stdout: The client's standard output.

    Returns:
        One dict per row after the ``run,`` header.

    Raises:
        Nothing.
    """
    lines = stdout.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("run,"):
            return list(csv.DictReader([line] + [l for l in lines[i + 1:] if l[:1].isdigit()]))
    return []


def test_client_runs_an_external_target_tuned_for_other_hardware(
    tensile_args: List[str], tmp_path: Path, pytestconfig: pytest.Config
) -> None:
    """The client selects, launches and validates a target that only an ExternalUID stub names here.

    Args:
        tensile_args: The suite's Tensile arguments.
        tmp_path: Directory for the outputs.
        pytestconfig: Supplies ``--prebuilt-client``.

    Returns:
        None.

    Raises:
        AssertionError: If the client does not run the target or its output is wrong.
    """
    client = pytestconfig.getoption("--prebuilt-client")
    if not client:
        pytest.skip("requires --prebuilt-client")

    tune = tmp_path / "tune"
    run.main([str(_CONFIG), str(tune), *tensile_args])
    tuned = sorted((tune / "3_LibraryLogic").glob("*.yaml"))
    templates = sorted((tune / "4_LibraryClient" / "source").glob("ClientParameters*.ini"))
    assert len(tuned) == 1 and len(templates) == 1

    logicDir = tmp_path / "logic"
    _write_split_logic(tuned[0], logicDir)
    library = tmp_path / "library"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(_ROOT), os.environ.get("PYTHONPATH")])))
    subprocess.run(
        [sys.executable, "-m", "tensilelite", "create-library", str(logicDir), str(library), "HIP",
         "--architecture=gfx950", "--code-object-version=default", "--library-format=msgpack",
         "--no-enumerate", *_option_value(tensile_args, "--cxx-compiler")],
        check=True, env=env)
    libraryDir = library / "library" / "gfx950"
    assert len(list(libraryDir.glob("*_CU1_*.co"))) == 1, "the target's code object is not in the library"

    config = tmp_path / "client.ini"
    _client_config(templates[0], libraryDir, tmp_path / "results.csv", config)
    result = subprocess.run(
        [client, "--config-file", str(config), "--best-solution", "--require-selected-solution"],
        capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    rows = _result_rows(result.stdout)
    assert [row["validation"] for row in rows] == ["PASSED"], result.stdout
