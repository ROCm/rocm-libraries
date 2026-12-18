# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Candidate MatrixInstructions for MI Designer.

Two sources, both independent of the problem size:

* ``enumerate_candidate_mis``: every MI geko's tiling rules allow for an ARCH and
  data type (MFMA allowlist x MIBlockM x wave layout x wave tile, within the
  macro-tile bounds). Whether TensileLite can build a kernel for an MI is not
  checked here.
* Buildable-MI lists (``mi_lists/<arch>/<GEMM name>.yaml``): the subset of those
  candidates for which TensileLite code generation builds at least one kernel
  within the generic (GA) search space's fork-parameter ranges. Produced by
  ``scripts/generate_buildable_mis.py``; MI Designer reads them instead of
  enumerating when ``BUILDABLE_MIS`` is enabled and a list exists for the active
  GEMM type (except for subtile kernels, which the lists do not cover).
"""

from __future__ import annotations

import datetime
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import yaml

from geko.config_generator.constants import (
    HARDWARE_MAP,
    LIST_OF_WAVEs_TO_INCLUDE,
    LSUTHRESHOLD,
    MAX_MT0,
    MAX_MT1,
    MIN_MT0,
    MIN_MT1,
    computeDataTypeSize,
    get_list_of_mt_max_size,
    library_logic_architecture,
    validMFMA,
)

MI = Tuple[int, int, int, int, int, int, int, int, int]

logger = logging.getLogger("GEKO")

MI_LISTS_DIR = Path(__file__).parent / "mi_lists"

# MI Designer warns when a list it uses was generated more than this many days from today
BUILDABLE_LIST_MAX_AGE_DAYS = 7


def utc_today() -> datetime.date:
    """Today's date in UTC: the date a list's Source line records and the one its age is measured against, so
    both mean the same day on every machine."""
    return datetime.datetime.now(datetime.timezone.utc).date()


def allowable_mfmas(
    arch: str, data_type: str, mfma_override: Optional[Sequence[int]] = None
) -> List[List[int]]:
    """MFMA instructions ([M, N, K, B]) MI Designer may use: the ARCH allowlist, or the config's override."""
    if mfma_override is not None:
        return [list(mfma_override)]
    return HARDWARE_MAP[arch]["ONLY_INCLUDE_MIs"][data_type]


def smallest_mfma_dims(allowable: Sequence[Sequence[int]]) -> Tuple[int, int]:
    """(smallest M, smallest N) over the allowed MFMA instructions (512 each when none is smaller)."""
    return min([512] + [m[0] for m in allowable]), min([512] + [m[1] for m in allowable])


def enumerate_candidate_mis(
    arch: str,
    data_type: str,
    search_space: Optional[str] = None,
    mfma_override: Optional[Sequence[int]] = None,
) -> List[MI]:
    """Every MatrixInstruction geko's tiling rules allow, as 9-tuples
    (M, N, K, B, MIBlockM, waveTileM, waveTileN, waveM, waveN).

    For each allowed MFMA and wave layout, wave tiles grow until the macro tile
    leaves [MIN_MT, MAX_MT]; a tile is dropped when its local-split-U LDS use
    exceeds LSUTHRESHOLD or its area exceeds the search space's MT cap.
    """
    allowable = allowable_mfmas(arch, data_type, mfma_override)
    mt_max_size = get_list_of_mt_max_size(search_space)

    # MIBlockM > 1 has not produced winners; raise bm_max to log2(MI[3]) to include it.
    bm_max = 0

    mis: List[MI] = []
    for mfma in reversed(validMFMA[data_type]):
        if mfma not in allowable:
            continue
        for bm in range(bm_max + 1):
            mi_block_m = 2**bm
            for wave in LIST_OF_WAVEs_TO_INCLUDE:
                wave_tile_m = 0
                while True:
                    wave_tile_m += 1
                    wave_tile_n = 0
                    mt0 = mfma[0] * mi_block_m * wave_tile_m * wave[0]
                    if mt0 < MIN_MT0:
                        continue
                    if mt0 > MAX_MT0:
                        break
                    while True:
                        wave_tile_n += 1
                        mt1 = int(mfma[1] / mi_block_m * mfma[3] * wave_tile_n * wave[1])
                        if mt1 < MIN_MT1:
                            continue
                        if mt1 > MAX_MT1:
                            break
                        lsu = max(1, 4 // wave[0] // wave[1])
                        if (
                            lsu > 1
                            and mt0 * mt1 * computeDataTypeSize[data_type] * lsu > LSUTHRESHOLD
                        ):
                            continue
                        if mt0 * mt1 > mt_max_size[data_type]:
                            continue
                        mis.append(
                            (
                                mfma[0],
                                mfma[1],
                                mfma[2],
                                mfma[3],
                                mi_block_m,
                                wave_tile_m,
                                wave_tile_n,
                                wave[0],
                                wave[1],
                            )
                        )
    return mis


def buildable_list_path(arch: str, gemm_name: str) -> Path:
    """Where the buildable-MI list for an ARCH and GEMM type (``GemmConfig.name``) lives.

    Lists are per compiler target (``gfx950_128cu`` shares ``gfx950``'s): code generation
    does not depend on the CU count.
    """
    return MI_LISTS_DIR / library_logic_architecture(arch) / f"{gemm_name}.yaml"


@dataclass
class BuildableList:
    """A buildable-MI list: the buildable MIs in list order, generation date, and ARCH / GEMM headers."""

    mis: List[MI]
    generated: Optional[datetime.date] = None
    arch: Optional[str] = None
    gemm_name: Optional[str] = None


def load_buildable_list(path: Path) -> BuildableList:
    """Read an MI-only buildable list: ``MatrixInstructions`` (list of 9-int MIs), the date in ``Source``
    (``rocm-libraries <commit>, YYYY-MM-DD``), and the ``Architecture`` and ``GemmType`` headers."""
    with open(path) as f:
        data = yaml.safe_load(f)
    entries = data.get("MatrixInstructions") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not all(
        isinstance(e, list) and len(e) == 9 and all(isinstance(x, int) for x in e)
        for e in entries
    ):
        raise ValueError(
            f"{path}: not a buildable-MI list (MatrixInstructions must be a list of 9-element int lists)"
        )
    mis = [tuple(e) for e in entries]
    date = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", str(data.get("Source", "")))
    return BuildableList(
        mis,
        datetime.date.fromisoformat(date.group(1)) if date else None,
        data.get("Architecture"),
        data.get("GemmType"),
    )


def get_candidate_mis(
    arch: str,
    data_type: str,
    search_space: Optional[str],
    override: Optional[Sequence[int]],
    buildable_mis: bool,
    subtile_enabled: bool,
    gemm_config: Any,
) -> List[MI]:
    """MI Designer's candidate MIs.

    With ``buildable_mis`` (the BUILDABLE_MIS option) on, outside subtile kernels, the candidates are
    the MIs of the list for this ARCH and GEMM type that use an allowed MFMA. Otherwise, or when no
    list applies (each case is logged), every MI geko's tiling rules allow (enumerate_candidate_mis).
    """
    if buildable_mis and not subtile_enabled:
        listed = _listed_mis(arch, data_type, override, gemm_config)
        if listed is not None:
            return listed
    return enumerate_candidate_mis(arch, data_type, search_space, override)


def _listed_mis(
    arch: str, data_type: str, override: Optional[Sequence[int]], gemm_config: Any
) -> Optional[List[MI]]:
    """The listed MIs with an allowed MFMA, or None (reason logged) when no list applies."""
    gemm_name, gt = gemm_config.name, gemm_config.gemm_type
    target = library_logic_architecture(arch)
    path = buildable_list_path(arch, gemm_name)
    layout = "".join("T" if str(t).upper() in ("T", "TRUE") else "N" for t in (gt.transA, gt.transB))
    generate = (f"python3 scripts/generate_buildable_mis.py --arch {target} "
                f"--types {gt.data_type}:{gt.dest_data_type}:{gt.compute_data_type} --layouts {layout}")
    if gemm_name != gt.gemm_name:
        logger.warning(" No buildable-MI list applies to %s on %s: lists are generated per GEMM type (%s), and this "
                       "GEMM's name adds more (e.g. an MX format): using every candidate MI.",
                       gemm_name, arch, gt.gemm_name)
        return None
    if not path.exists():
        logger.warning(" No buildable-MI list for %s on %s: using every candidate MI, including ones "
                       "TensileLite cannot build. Generate it (CPU only) with: %s", gemm_name, arch, generate)
        return None
    if override is not None and list(override) not in allowable_mfmas(arch, data_type):
        logger.info(" MFMA override %s is outside the ARCH allowlist, so %s does not cover it: "
                    "using every candidate MI.", override, path.name)
        return None
    buildable = load_buildable_list(path)
    if (buildable.arch, buildable.gemm_name) != (target, gemm_name):
        logger.warning(" Buildable-MI list %s names Architecture %s and GemmType %s, not %s and %s: using every "
                       "candidate MI. Regenerate it (CPU only) with: %s",
                       path, buildable.arch, buildable.gemm_name, target, gemm_name, generate)
        return None
    if not buildable.mis:
        logger.warning(" Buildable-MI list %s lists no MI: using every candidate MI.", path)
        return None
    if buildable.generated is None:
        logger.warning(" Buildable-MI list %s records no generation date (Source line), so it may be stale. "
                       "Regenerate it (CPU only) with: %s", path, generate)
    elif abs((utc_today() - buildable.generated).days) > BUILDABLE_LIST_MAX_AGE_DAYS:
        logger.warning(" Buildable-MI list %s was generated on %s, more than %d days from today: TensileLite or "
                       "geko may have changed since. Regenerate it (CPU only) with: %s",
                       path, buildable.generated, BUILDABLE_LIST_MAX_AGE_DAYS, generate)
    allowable = allowable_mfmas(arch, data_type, override)
    mis = [mi for mi in buildable.mis if list(mi[:4]) in allowable]
    logger.info(" Buildable MatrixInstructions from %s: %s", path, len(mis))
    return mis
