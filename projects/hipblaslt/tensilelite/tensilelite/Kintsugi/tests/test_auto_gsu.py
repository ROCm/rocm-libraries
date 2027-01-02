# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import enum
import importlib
import sys
from copy import deepcopy
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import pytest

from .. import automatic
from ..automatic import AutomaticSplit, UnresolvedSplit


# CUs in one unit that HIP reports, from cus_per_multiProcessorCount in Origami's hardware.cpp.
CUS_PER_UNIT = {"gfx942": 1, "gfx950": 1, "gfx1201": 2, "gfx1151": 2, "gfx1150": 2}


def kernel(tile_rows, tile_columns, depth_u, compute_units=304, architecture="gfx942"):
    """The automatic split of a half-precision kernel, on a 304-CU gfx942 by default."""
    return AutomaticSplit(
        tile_rows, tile_columns, depth_u, compute_units, architecture, "Half", "Half"
    )


def described(origami, launch, sizes):
    """One exact problem as Origami takes it, stated apart from the resolver.

    The device carries capacities and a clock that the resolver does not state. The splits
    of the sweep do not depend on them.
    """
    rows, columns, batch, reduction = sizes
    if launch.transpose_c01:
        rows, columns = columns, rows
    problem = origami.problem_t()
    problem.size = origami.dim3_t(rows, columns, reduction)
    problem.batch = batch
    problem.a_dtype = getattr(origami.data_type_t, launch.a_dtype)
    problem.mi_dtype = getattr(origami.data_type_t, launch.mi_dtype)
    hardware = origami.get_hardware_for_arch(
        arch=getattr(origami.architecture_t, launch.architecture),
        N_CU=launch.compute_units * CUS_PER_UNIT[launch.architecture],
        lds_capacity=64 << 10,
        rf_capacity=512 << 10,
        L2_capacity=4 << 20,
        compute_clock_khz=2_100_000,
    )
    config = origami.config_t()
    config.mt = origami.dim3_t(launch.tile_rows, launch.tile_columns, launch.depth_u)
    config.workspace_size = 2**64 - 1
    tiles = origami.compute_number_of_output_tiles(
        launch.tile_rows, launch.tile_columns, rows, columns, batch
    )
    return problem, hardware, config, tiles


# The gfx942 and gfx1201 tiles are ones that shipped logic stores with GlobalSplitU -1.
KERNELS = [
    *(kernel(128, 96, 128, units) for units in (304, 228, 152, 80, 64, 38, 20)),
    kernel(64, 64, 128),
    kernel(256, 192, 64),
    kernel(16, 16, 1024),
    replace(kernel(16, 96, 256), transpose_c01=True),
    kernel(192, 256, 64, 256, "gfx950"),
    kernel(64, 128, 128, 256, "gfx950"),
    *(kernel(128, 128, 32, units, "gfx1201") for units in (32, 28)),
    kernel(64, 64, 64, 32, "gfx1201"),
    kernel(16, 512, 32, 32, "gfx1201"),
    kernel(512, 16, 16, 28, "gfx1201"),
    kernel(64, 256, 64, 8, "gfx1151"),
    replace(kernel(64, 256, 64, 8, "gfx1151"), a_dtype="Int4", mi_dtype="BFloat16"),
    replace(kernel(64, 256, 64, 8, "gfx1150"), a_dtype="Int4"),
]
SIZES = [
    (1, 1, 1, 1),
    (1, 1, 1, 131072),
    (8, 8, 7, 131072),
    (16, 16, 1, 64),
    (64, 64, 1, 4096),
    (64, 256, 1, 1024),
    (128, 128, 1, 65536),
    (130, 258, 3, 30000),
    (320, 320, 4, 16384),
    (512, 512, 1, 8192),
    (1024, 1024, 1, 1024),
    (1088, 1, 1, 32768),
    (2, 5888, 1, 32768),
    (2048, 2048, 2, 4096),
    (4096, 4096, 1, 512),
    (16384, 256, 1, 2048),
    (256, 16384, 1, 2048),
    (10000, 10000, 1, 100),
    (74240, 1, 1, 2048),
]


def name(launch):
    tile = f"{launch.tile_rows}x{launch.tile_columns}x{launch.depth_u}"
    order = "-transposed" if launch.transpose_c01 else ""
    types = f"{launch.a_dtype}-{launch.mi_dtype}"
    return f"{launch.architecture}-{launch.compute_units}cu-{tile}-{types}{order}"


@pytest.mark.parametrize("launch", KERNELS, ids=name)
def test_split_is_the_grid_origami_selects_per_tile(origami_package, launch):
    """The resolver returns the workgroups per tile of Origami's reduction and grid
    selection."""
    origami = origami_package
    selection = origami.grid_selection_t.k_split_aware
    splits = set()
    for sizes in SIZES:
        problem, hardware, config, tiles = described(origami, launch, sizes)
        split = launch.resolve(*sizes)
        config.reduction_strategy = origami.select_reduction(problem, hardware, config, selection)
        grid = origami.select_grid_size(problem, hardware, config, selection)
        assert split == -(-grid // tiles), sizes
        splits.add(split)
    assert len(splits) > 1


def test_split_is_the_splitting_factor_of_origami_launch_parameters(origami_package):
    """``compute_launch_parameters`` returns the same split for a launch that may split K.
    The package binds it in its extension module only."""
    origami = origami_package
    launch_parameters = importlib.import_module("origami._pyorigami").compute_launch_parameters
    selection = origami.grid_selection_t.k_split_aware
    for launch in KERNELS:
        for sizes in SIZES:
            problem, hardware, config, _ = described(origami, launch, sizes)
            # config_t's default stream_k states a launch that may split K. With 0 Origami
            # launches one workgroup per tile and selects no grid.
            assert config.stream_k > 0
            split = launch_parameters(problem, hardware, config, selection)[4]
            assert launch.resolve(*sizes) == split, (name(launch), sizes)


@pytest.mark.parametrize(
    "tile, sizes, control_x, edited_x, target, launched, selected",
    [
        ((16, 96, 512), (2, 5888, 1, 32768), 63488, 15872, 1, 4, 4),
        ((16, 80, 512), (8, 11264, 1, 16384), 72192, 36096, 1, 2, 2),
        ((16, 112, 256), (16, 117760, 1, 8192), 269312, 538624, 2, 1, 1),
        ((32, 16, 256), (1088, 1, 1, 32768), 69632, 8704, 1, 8, 8),
        ((256, 32, 128), (74240, 1, 1, 2048), 74240, 148480, 2, 1, 1),
        ((32, 16, 256), (2944, 8, 1, 2048), 47104, 23552, 1, 2, 1),
    ],
)
def test_selected_split_beside_measured_launches(
    origami_package, tile, sizes, control_x, edited_x, target, launched, selected
):
    """Six launches measured on a 304-CU gfx942. ``control_x`` is the work items without an
    override and ``edited_x`` with GlobalSplitU overridden to ``target``, so hipBLASLt
    launched ``target * control_x / edited_x`` splits. Origami selects the same split in
    five of them."""
    assert launched * edited_x == target * control_x
    assert kernel(*tile).resolve(*sizes) == selected


@pytest.mark.parametrize("architecture", ["gfx942", "gfx908"])
def test_a_problem_without_tiles_is_not_split(monkeypatch, architecture):
    """Origami is not asked, so neither its package nor a hardware table is needed."""
    monkeypatch.setattr(automatic, "_origami", lambda: None)
    launch = kernel(16, 32, 64, architecture=architecture)
    assert launch.resolve(0, 32, 1, 4096) == 1
    assert launch.resolve(16, 0, 1, 4096) == 1
    assert launch.resolve(16, 32, 0, 4096) == 1
    assert replace(launch, transpose_c01=True).resolve(0, 32, 5, 4096) == 1


def test_no_reduction_batch_and_transposition(origami_package):
    launch = kernel(16, 32, 64)
    assert launch.resolve(16, 32, 1, 0) == 1
    # 20 tiles, 10 with MacroTile0 on the columns, and 25. All three launch 300 workgroups.
    assert launch.resolve(64, 1, 5, 65536) == 15
    assert replace(launch, transpose_c01=True).resolve(64, 1, 5, 65536) == 30
    assert launch.resolve(65, 1, 5, 65536) == 12


@pytest.mark.parametrize(
    "reduction, split",
    [
        (1, 1),
        (960, 1),
        (961, 2),
        (1472, 2),
        (1473, 3),
        (2048, 4),
        (3072, 6),
        (4032, 6),
        (4033, 8),
        (4544, 8),
        (4545, 9),
        (19456, 38),
        (65536, 128),
        (8388608, 304),
    ],
)
def test_a_split_keeps_eight_depth_u_steps(origami_package, reduction, split):
    """One tile on 304 CUs. Origami counts DepthU steps rounded up and keeps eight per split.
    Below 64 steps it picks among 1, 2, 3, 4 and 6 splits. From 64 steps it reduces in
    parallel and takes steps // 8 splits, up to the CU count."""
    assert kernel(16, 32, 64).resolve(16, 32, 1, reduction) == split


def test_the_grid_stays_within_the_cu_count(origami_package):
    launch = kernel(16, 16, 64)
    # 100 tiles split in three use 300 of 304 CUs. 104 tiles fit only twice.
    assert launch.resolve(400, 32, 2, 4096) == 3
    assert launch.resolve(401, 32, 2, 4096) == 2
    wide = kernel(16, 32, 64)
    # Origami reduces in parallel up to a quarter of the CUs in tiles, here 76.
    assert wide.resolve(16 * 76, 32, 1, 65536) == 4
    assert wide.resolve(16 * 77, 32, 1, 65536) == 3
    assert wide.resolve(16 * 152, 32, 1, 65536) == 2
    assert wide.resolve(16 * 153, 32, 1, 65536) == 1
    assert wide.resolve(16 * 304, 32, 1, 65536) == 1
    assert wide.resolve(16 * 305, 32, 1, 65536) == 1


def test_origami_applies_no_launch_limit(origami_package):
    """A synthetic CU count shows that Origami applies no workgroup limit of its own.
    hipBLASLt's launch has one (16777216 workgroups) and would stop these at 16 and 4."""
    launch = kernel(1, 1, 16, 1 << 30)
    assert launch.resolve(1024, 512, 2, 65536) == 512
    assert launch.resolve(2048, 2048, 1, 65536) == 256
    assert launch.resolve((1 << 32) - 1, 1, 1, 65536) == 1
    assert replace(launch, tile_rows=2).resolve((1 << 32) - 1, 1, 1, 65536) == 1


def test_sizes_beyond_a_launch_grid_are_rejected():
    launch = kernel(1, 1, 16, 1 << 30)
    with pytest.raises(UnresolvedSplit, match="below the launch limit"):
        launch.resolve(1 << 32, 1, 1, 65536)
    with pytest.raises(UnresolvedSplit, match="Tile count exceeds the launch limit"):
        launch.resolve(1 << 16, 1 << 16, 1, 65536)
    with pytest.raises(UnresolvedSplit, match="Tile count exceeds the launch limit"):
        kernel(16, 32, 64).resolve(16 << 16, 32 << 16, 1, 4096)


@pytest.mark.parametrize("field", ["tile_rows", "tile_columns", "depth_u", "compute_units"])
def test_zero_divisors_are_rejected(field):
    launch = kernel(16, 32, 64)
    with pytest.raises(UnresolvedSplit, match="must be positive"):
        replace(launch, **{field: 0}).resolve(16, 32, 1, 4096)


def test_sizes_that_are_not_counts_are_rejected():
    launch = kernel(16, 32, 64)
    for sizes in [(16.0, 32, 1, 4096), (16, None, 1, 4096), (16, 32, "1", 4096)]:
        with pytest.raises(UnresolvedSplit, match="Invalid problem size"):
            launch.resolve(*sizes)
    with pytest.raises(UnresolvedSplit, match="below the launch limit"):
        launch.resolve(16, 32, 1, -1)


def test_arguments_origami_cannot_take_are_rejected(origami_package):
    launch = kernel(16, 32, 64)
    with pytest.raises(UnresolvedSplit, match="no hardware table for gfx908"):
        replace(launch, architecture="gfx908").resolve(16, 32, 1, 4096)
    for field in ("a_dtype", "mi_dtype"):
        with pytest.raises(UnresolvedSplit, match="no data type ComplexHalf"):
            replace(launch, **{field: "ComplexHalf"}).resolve(16, 32, 1, 4096)


def test_reported_units_become_origami_compute_units(origami_package):
    """HIP reports work-group processors on gfx1201, and one holds two CUs. One tile with
    1024 DepthU steps is split once per CU, so 32 reported units give 64 splits there and 32
    on gfx942, where a reported unit is one CU."""
    assert kernel(128, 128, 32, 32, "gfx1201").resolve(128, 128, 1, 32768) == 64
    assert kernel(128, 128, 32, 32, "gfx942").resolve(128, 128, 1, 32768) == 32
    origami = origami_package
    for name, held in CUS_PER_UNIT.items():
        architecture = getattr(origami.architecture_t, name)
        assert automatic._hardware(origami, architecture, 8).N_CU == 8 * held


def test_origami_compute_units_convert_back_to_reported_units(origami_package):
    """What a caller that holds Origami's count hands the resolver. 63 CUs are no whole
    number of gfx1201 units, and Origami has no hardware table for gfx908."""
    assert automatic.reported_units("gfx1201", 64) == 32
    assert automatic.reported_units("gfx942", 304) == 304
    assert automatic.reported_units("gfx1201", 63) is None
    assert automatic.reported_units("gfx908", 64) is None
    # Counts that ``resolve`` refuses have no reported count either.
    for refused in (0, -2, 1 << 33):
        assert automatic.reported_units("gfx1201", refused) is None
    origami = origami_package
    for name, held in CUS_PER_UNIT.items():
        reported = automatic.reported_units(name, 8 * held)
        assert reported == 8
        # The resolver then asks Origami about the count the caller started from.
        architecture = getattr(origami.architecture_t, name)
        assert automatic._hardware(origami, architecture, reported).N_CU == 8 * held


@pytest.mark.parametrize(
    "members",
    [{}, {"OCCUPANCY_SIMDS": 4}, {"get_simds_per_cu": lambda architecture: 4}],
    ids=["neither", "no-ratio", "no-occupancy"],
)
def test_a_package_that_cannot_convert_the_cu_count_leaves_the_split_unresolved(
    monkeypatch, members
):
    """A package whose hardware_t lacks get_simds_per_cu or OCCUPANCY_SIMDS. The count is
    never passed unconverted."""

    class Names(enum.Enum):
        gfx942 = 0
        Half = 1

    asked = []
    package = SimpleNamespace(
        architecture_t=Names,
        data_type_t=Names,
        hardware_t=SimpleNamespace(**members),
        problem_t=SimpleNamespace,
        dim3_t=lambda *sizes: sizes,
        get_hardware_for_arch=lambda **device: asked.append(device),
        select_reduction=lambda *launch: asked.append(launch),
        select_grid_size=lambda *launch: asked.append(launch),
    )
    monkeypatch.setattr(automatic, "_origami", lambda: package)
    with pytest.raises(UnresolvedSplit, match="^Origami's Python package is too old to convert"):
        kernel(16, 32, 64).resolve(16, 32, 1, 4096)
    assert automatic.reported_units("gfx942", 304) is None
    assert not asked


def test_data_types_reach_the_selection(origami_package):
    """Origami has its own grid rule for an int4 A with a bf16 or fp16 matrix instruction on
    gfx1151. One tile with 16 DepthU steps on 16 CUs (8 reported units) gets two splits by
    the general rule and one workgroup per CU by that one."""
    launch = kernel(64, 256, 64, 8, "gfx1151")
    assert launch.resolve(64, 256, 1, 1024) == 2
    assert replace(launch, a_dtype="Int4", mi_dtype="BFloat16").resolve(64, 256, 1, 1024) == 16
    assert replace(launch, a_dtype="Int4", mi_dtype="Int8").resolve(64, 256, 1, 1024) == 2


def test_missing_package_leaves_the_split_unresolved(monkeypatch):
    monkeypatch.setattr(automatic, "_origami", lambda: None)
    with pytest.raises(UnresolvedSplit, match="pip install ./bindings/python/rocm-origami"):
        kernel(16, 32, 64).resolve(16, 32, 1, 4096)
    assert automatic.reported_units("gfx942", 304) is None


@pytest.mark.parametrize("module", [None, ModuleType("origami")], ids=["absent", "another"])
def test_only_origami_itself_is_loaded(monkeypatch, module):
    """A missing package and another distribution of the same name are both no package."""
    monkeypatch.setitem(sys.modules, "origami", module)
    automatic._origami.cache_clear()
    try:
        assert automatic._origami() is None
    finally:
        automatic._origami.cache_clear()


def test_a_package_that_fails_to_load_is_no_package(monkeypatch, tmp_path):
    """Origami's package raises what its ROCm setup raises, as for a missing native library."""
    package = tmp_path / "origami"
    package.mkdir()
    (package / "__init__.py").write_text('raise FileNotFoundError("no native Origami")\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "origami", raising=False)
    automatic._origami.cache_clear()
    try:
        assert automatic._origami() is None
        assert automatic.reported_units("gfx942", 304) is None
        with pytest.raises(UnresolvedSplit, match="pip install ./bindings/python/rocm-origami"):
            kernel(16, 32, 64).resolve(16, 32, 1, 4096)
    finally:
        automatic._origami.cache_clear()


def test_binding_uses_serializer_and_never_changes_solution(incumbents):
    solution = deepcopy(incumbents[0])
    solution["GlobalSplitU"] = -1
    solution["_GlobalAccumulation"] = "MultipleBufferSingleKernel"
    original = deepcopy(solution.getAttributes())
    bound = AutomaticSplit(256, 128, 64, 304, "gfx942", "BFloat16", "BFloat16")
    assert AutomaticSplit.bind(solution, 304) == bound
    assert solution.getAttributes() == original
    with pytest.raises(UnresolvedSplit, match="pass --compute-units N"):
        AutomaticSplit.bind(solution, None)
    solution["_GlobalAccumulation"] = "MultipleBuffer"
    assert AutomaticSplit.bind(solution, 304) == bound


def test_binding_reads_transposition_and_types_from_the_problem(incumbents):
    from ...Common.DataType import DataType

    solution = deepcopy(incumbents[1])
    solution["GlobalSplitU"] = -1
    problem = solution["ProblemType"].getAttributes()
    problem.update(Index01A=1, Index01B=0, DataTypeA=DataType("Int4"))
    bound = AutomaticSplit(192, 128, 64, 38, "gfx942", "Int4", "BFloat16", transpose_c01=True)
    assert AutomaticSplit.bind(solution, 38) == bound


def test_binding_reads_a_stored_solution_and_header(incumbents):
    """A logic file stores a solution as a mapping and its problem type as a header of
    numbers, which may leave DataTypeA and MacDataTypeA to DataType."""

    class Stored(dict):
        def getAttributes(self):
            return self

    from ...Common.DataType import DataType

    state = deepcopy(incumbents[0].getAttributes())
    state["GlobalSplitU"] = -1
    header = {
        name: value.value if isinstance(value, DataType) else value
        for name, value in state["ProblemType"].getAttributes().items()
    }
    bound = AutomaticSplit(256, 128, 64, 304, "gfx942", "BFloat16", "BFloat16")
    for missing in ((), ("DataTypeA",), ("DataTypeA", "MacDataTypeA")):
        stated = {name: value for name, value in header.items() if name not in missing}
        assert AutomaticSplit.bind(Stored(state, ProblemType=stated), 304) == bound
    # A mixed 8-bit type names both operands. A is the first of the two.
    mixed = DataType("BFloat8Float8_fnuz").value
    stated = dict(header, DataType=mixed, DataTypeA=mixed, MacDataTypeA=mixed)
    for missing in ((), ("DataTypeA",), ("DataTypeA", "MacDataTypeA")):
        kept = {name: value for name, value in stated.items() if name not in missing}
        split = AutomaticSplit.bind(Stored(state, ProblemType=kept), 304)
        assert (split.a_dtype, split.mi_dtype) == ("BFloat8_fnuz", "BFloat8_fnuz")
    state["ISA"] = list(state["ISA"])
    assert AutomaticSplit.bind(Stored(state, ProblemType=header), 304) == bound
    with pytest.raises(UnresolvedSplit, match="Invalid data type or ISA"):
        AutomaticSplit.bind(Stored(state, ProblemType=dict(header, DataTypeA="?")), 304)
    del state["ISA"]
    with pytest.raises(UnresolvedSplit, match="Invalid data type or ISA"):
        AutomaticSplit.bind(Stored(state, ProblemType=header), 304)


@pytest.mark.parametrize("changes", [{}, {"WorkspaceCheck": [[8, 1], [8, 2]]}])
def test_automatic_split_preserves_independent_workspace_checks(changes):
    original = deepcopy(changes)
    AutomaticSplit.record_changes(changes, stored=-1, resolved=4)
    assert changes == {**original, "AutoGSU": [-1, 4]}


def test_automatic_split_replaces_the_stored_value_in_the_workspace_check():
    changes = {"WorkspaceCheck": [[4, 0, -1], [4, 0, 2]]}
    AutomaticSplit.record_changes(changes, stored=-1, resolved=4)
    assert changes == {"AutoGSU": [-1, 4], "WorkspaceCheck": [[4, 0, 4], [4, 0, 2]]}


@pytest.mark.parametrize(
    "change",
    [
        {"GroupedGemm": True},
        {"IndicesBatch": []},
        {"IndicesSummation": [3, 4]},
        {"FusedA2A": "Enabled"},
    ],
)
def test_incomplete_exact_problem_is_not_resolved(incumbents, change):
    solution = deepcopy(incumbents[0])
    solution["GlobalSplitU"] = -1
    solution["ProblemType"].getAttributes().update(change)
    with pytest.raises(UnresolvedSplit, match="ordinary GEMM"):
        AutomaticSplit.bind(solution, 304)


@pytest.mark.parametrize(
    "change",
    [
        {"TileProcessingStrategy": "StreamK"},
        {"TileProcessingStrategy": "DataParallel"},
        {"DepthU": 0},
        {"WorkGroup": [16, 0, 1]},
        {"WorkGroup": None},
        {"WorkGroup": [16, 16]},
        {"WorkGroup": [65536, 65536, 1]},
        {"WavefrontSize": 0},
        {"NumElementsPerThread": 0, "_GlobalAccumulation": "MultipleBufferSingleKernel"},
    ],
)
def test_unbound_or_persistent_mapping_is_not_resolved(incumbents, change):
    solution = deepcopy(incumbents[0])
    solution.getAttributes().update(change, GlobalSplitU=-1)
    with pytest.raises(UnresolvedSplit):
        AutomaticSplit.bind(solution, 304)
