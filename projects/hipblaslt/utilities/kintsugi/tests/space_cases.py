# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Logic files and generator runs the parameter-space tests share."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HIPBLASLT = Path(__file__).resolve().parents[3]
UTILITIES = HIPBLASLT / "utilities"
GENERATOR = HIPBLASLT / "tensilelite"
FIXTURES = GENERATOR / "tensilelite/Kintsugi/tests/fixtures"
FIXTURE = FIXTURES / "gfx942.yaml"
# The size groups of this tuning config are a 9-element MI with a joint group, a 4-element
# MI, no MI, and two joint groups.
CONFIG = FIXTURES / "config_gfx942.yaml"
SHIPPED = HIPBLASLT / "library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full"
EQUALITY = SHIPPED / "aquavanjaram/gfx942/Equality"
# The largest shipped logic file, with 8,192 slots and 374,016 exact rows.
GRID = (
    SHIPPED
    / "aquavanjaram/gfx942/GridBased/aquavanjaram_Cijk_Ailk_Bjlk_SB_Bias_HAS_SAV_UserArgs.yaml"
)
# Slot 43 stores NoReject.
BYPASS = EQUALITY / "aquavanjaram_Cijk_Ailk_Bljk_F8NH_HHS_BH_Bias_HAS_SAB_SAV_UserArgs.yaml"
BYPASS_SLOT = 43
# Handwritten kernels, and exact rows in an index order the row reader does not support.
RANGE = SHIPPED / "gfx1200/Range/gfx1200_Cijk_Alik_Bljk_BBS_BH_UserArgs.yaml"
HOSTILE = '</script><script>window.pwned=1</script><img src=x onerror="window.pwned=1">\u2028&'
GPU_NODE = Path("/dev/dxg")


def requires_generator():
    pytest.importorskip(
        "tensilelite.Kintsugi", reason="requires the TensileLite Python environment"
    )
    pytest.importorskip("rocisa", reason="requires the TensileLite rocisa module")


def shipped(path: Path) -> Path:
    if not path.is_file():
        pytest.skip(f"requires the shipped logic file {path.name}")
    return path


def _cpu_only() -> list[str]:
    """A command prefix that hides the paravirtual GPU node from a generator process.

    Importing the generator opens that node where it exists, even with every device
    masked. A browser cannot start without it, so only the generator child is wrapped.
    """
    if not GPU_NODE.exists() or not shutil.which("unshare"):
        return []
    if GPU_NODE.stat().st_rdev == Path("/dev/null").stat().st_rdev:
        return []  # already hidden for this whole test run
    script = f'mount --bind /dev/null {GPU_NODE} 2>/dev/null || true; exec "$@"'
    return ["unshare", "-rm", "sh", "-ec", script, "sh"]


def run(module: str, *args, cwd: Path, seed: str = "0") -> subprocess.CompletedProcess:
    paths = [str(UTILITIES), str(GENERATOR), os.environ.get("PYTHONPATH", "")]
    env = dict(
        os.environ,
        HIP_VISIBLE_DEVICES="-1",
        ROCR_VISIBLE_DEVICES="-1",
        CUDA_VISIBLE_DEVICES="-1",
        PYTHONHASHSEED=seed,
        PYTHONPATH=os.pathsep.join(path for path in paths if path),
    )
    command = [*_cpu_only(), sys.executable, "-B", "-m", module, *map(str, args)]
    return subprocess.run(command, cwd=cwd, env=env, capture_output=True, timeout=600)


def kintsugi(*args, seed: str = "0") -> subprocess.CompletedProcess:
    """Run ``python -m kintsugi`` in a fresh, CPU-only process."""
    return run("kintsugi", *args, cwd=UTILITIES, seed=seed)


def activated(logic: Path, directory: Path) -> dict:
    """The ``kintsugi.space/1`` document of one logic file, from a fresh generator process."""
    output = directory / (logic.stem + ".space.json")
    result = run(
        "tensilelite.Kintsugi", "space", "witnesses", "--logic", logic, "-o", output, cwd=GENERATOR
    )
    assert result.returncode == 0, result.stderr.decode()
    return json.loads(output.read_bytes())


def configured(
    config: Path, directory: Path, *, arch: str, group: int = 0, permutations=()
) -> dict:
    """The ``kintsugi.space/1`` document of one size group of a tuning config, from a fresh
    generator process, with the chosen permutations derived as witnesses."""
    output = directory / f"{config.stem}.{group}.{'-'.join(map(str, permutations))}.space.json"
    chosen = [part for ordinal in permutations for part in ("--permutation", ordinal)]
    result = run(
        "tensilelite.Kintsugi",
        "space",
        "witnesses",
        "--config",
        config,
        "--arch",
        arch,
        "--group",
        group,
        *chosen,
        "-o",
        output,
        cwd=GENERATOR,
    )
    assert result.returncode == 0, result.stderr.decode()
    return json.loads(output.read_bytes())


def exported(directory: Path, *logic: Path, extra=()) -> tuple[bytes, dict]:
    """Export a page with the command line; return its bytes and the command's summary."""
    page = directory / "space.html"
    arguments = [part for path in logic for part in ("--logic", path)]
    result = kintsugi("space", "export", *arguments, "--output", page, "--json", *extra)
    assert result.returncode == 0, result.stderr.decode()
    return page.read_bytes(), json.loads(result.stdout)
