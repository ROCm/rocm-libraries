# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Logic files and helpers the parameter-space tests share."""

import contextlib
import io
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import pytest

ARCHITECTURES = ("gfx942", "gfx950", "gfx1201")
FIXTURES = Path(__file__).with_name("fixtures")
GOLDENS = Path(__file__).with_name("goldens")
PROJECT = Path(__file__).resolve().parents[4]
PACKAGE = Path(__file__).resolve().parents[3]
SHIPPED = PROJECT / "library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full"
EQUALITY = SHIPPED / "aquavanjaram/gfx942/Equality"
# The largest shipped logic file, with 8,192 slots, three of them without an exact row.
GRID = (
    SHIPPED
    / "aquavanjaram/gfx942/GridBased/aquavanjaram_Cijk_Ailk_Bjlk_SB_Bias_HAS_SAV_UserArgs.yaml"
)
ROWLESS = (8163, 8189, 8191)
# Slot 43 stores NoReject and names a handwritten kernel.
BYPASS = EQUALITY / "aquavanjaram_Cijk_Ailk_Bljk_F8NH_HHS_BH_Bias_HAS_SAB_SAV_UserArgs.yaml"
BYPASS_SLOT = 43
# Ten of its 82 kernels store DepthU 64 with 1LDSBuffer 0.
HHS = EQUALITY / "aquavanjaram_Cijk_Ailk_Bljk_HHS_BH_Bias_HAS_SAV_UserArgs.yaml"
# Handwritten kernels, and exact rows in an index order the row reader does not support.
RANGE = SHIPPED / "gfx1200/Range/gfx1200_Cijk_Alik_Bljk_BBS_BH_UserArgs.yaml"
# One small shipped file per library type and layout.
SHIPPED_SAMPLES = {
    "Equality-dict": SHIPPED
    / "gfx950/gfx950_id75a3/Equality/gfx950_Cijk_Alik_Bljk_B6BS_MXAE8B32_MXBE8B32_STA_H_UserArgs.yaml",
    "Equality-list": SHIPPED / "gfx1201/Equality/gfx1201_Cijk_Alik_Bljk_I8II_HAI_SAV_UserArgs.yaml",
    "FreeSize-dict": SHIPPED
    / "aquavanjaram/gfx942/FreeSize/aquavanjaram_Cijk_Ailk_Bljk_HHS_BH_Bias_UserArgs.yaml",
    "GridBased-dict": SHIPPED
    / "gfx950/gfx950/GridBased/gfx950_Cijk_Alik_Bjlk_HSS_BH_Bias_AH_SAV.yaml",
    "GridBased-list": SHIPPED
    / "gfx1250/gfx1250/GridBased/gfx1250_Cijk_Alik_Bljk_HHS_BH_Bias_A_UserArgs.yaml",
    "MeshBased-dict": SHIPPED
    / "gfx1250/gfx1250_96cu/HighDensityMesh/gfx1250_Cijk_Alik_Bljk_BSS_BH_BiasS_HAS_SAV_UserArgs.yaml",
    "MLPClassification-dict": SHIPPED
    / "aquavanjaram/gfx942/Experimental/MLPNet/aquavanjaram_Cijk_Ailk_Bjlk_HHS_BH_UserArgs.yaml",
    "Prediction-dict": SHIPPED
    / "gfx950/gfx950/Origami/Origami_nta4/gfx950_Cijk_Alik_Bjlk_HH_F8HS_BH_BiasSH_HAS_SAV_UserArgs.yaml",
    "Prediction-list": SHIPPED
    / "gfx1150/Origami/gfx1150_Cijk_Alik_Bljk_BBS_BH_Bias_HAS_SAV_UserArgs.yaml",
    "Range-dict": SHIPPED
    / "gfx1151/Range/gfx1151_Cijk_Ailk_Bljk_BBS_BH_Bias_HAS_SAV_UserArgs_tuned.yaml",
    "StreamK-dict": SHIPPED / "aquavanjaram/gfx942/StreamK/gfx942_Cijk_Alik_Bljk_S_B_UserArgs.yaml",
}
UPDATE = "KINTSUGI_UPDATE_GOLDENS"
# The six requests whose records fixtures/phase3_queries_gfx942.json holds, in its order.
# Each is a query kind and the options ``space.query.run`` takes for it.
ORACLE_REQUESTS = (
    ("moves", {"field": "solution/1LDSBuffer"}),
    ("moves", {"field": "solution/NumLoadsCoalescedA"}),
    ("moves", {"field": "mi/MIWaveTile"}),
    ("why", {"assignments": ["solution/PrefetchGlobalRead=3"]}),
    ("why", {"assignments": ["mi/MIWaveTile=[2,8]"]}),
    ("why", {"assignments": ["solution/1LDSBuffer=-1"]}),
)


def incumbent_of(path: Path, slot: int = 0):
    """Load an independent kernel from a stored logic slot."""
    from .. import load_logic
    from ..structure import Incumbent, Library, stored_solutions

    logic = load_logic(path)
    entries, defaults, _ = stored_solutions(path)
    library = Library(path, logic.solutions)
    return Incumbent(library, logic.solutions[slot], slot, entries[slot], defaults)


def oracle_queries(logic: Path = FIXTURES / "gfx942.yaml", slot: int = 0) -> list[dict]:
    """The oracle's records for ``ORACLE_REQUESTS``, asked in this process and read back as JSON.

    One oracle answers all six in this process, so the logic file is activated once. Each
    record is serialized as the command line serializes it.
    """
    from ..schema import canonical_json
    from ..space.query import Oracle, moves, settings, why

    with contextlib.redirect_stdout(io.StringIO()):
        oracle = Oracle.open(logic, slot)
        records = [
            (
                moves(oracle, field=options["field"])
                if kind == "moves"
                else why(oracle, settings(options["assignments"]))
            )
            for kind, options in ORACLE_REQUESTS
        ]
    return [json.loads(canonical_json(record)) for record in records]


def shipped(path: Path) -> Path:
    if not path.is_file():
        pytest.skip(f"requires the shipped logic file {path.name}")
    return path


def space_cli(*args, seed: str = "0") -> subprocess.CompletedProcess:
    """Run ``python -m tensilelite.Kintsugi space`` in a fresh process."""
    return subprocess.run(
        [sys.executable, "-B", "-m", "tensilelite.Kintsugi", "space", *map(str, args)],
        cwd=PACKAGE,
        env=dict(os.environ, PYTHONHASHSEED=seed),
        capture_output=True,
        timeout=600,
    )


def measured_witnesses(logic: Path, output: Path) -> dict:
    """Activate a logic file in a fresh process; return its document, time and peak memory."""
    started = time.monotonic()
    result = space_cli("witnesses", "--logic", logic, "-o", output)
    seconds = time.monotonic() - started
    assert result.returncode == 0, result.stderr.decode()
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    return {"document": json.loads(output.read_bytes()), "seconds": seconds, "peak_mb": peak}


def golden(name: str, current: dict) -> dict:
    """The recorded golden, rewritten first when KINTSUGI_UPDATE_GOLDENS is set.

    A golden holds results only, and the caller fails where its results differ from it.
    """
    path = GOLDENS / name
    if os.environ.get(UPDATE):
        path.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))
