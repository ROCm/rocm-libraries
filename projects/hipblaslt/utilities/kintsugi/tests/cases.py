# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Small, synthetic planner and scorer documents for CPU tests."""

from copy import deepcopy

from tensilelite.Kintsugi.parameters import tunable_parameters

from ..schema import edit_id, encode, sha256
from ..scoring import ORIGAMI_INPUT
from ..structure import candidate_id

LOGIC = b"Example logic\n"
DIRECTIONAL = next(item for item in tunable_parameters().values() if item.directional)
NON_DIRECTIONAL = next(item for item in tunable_parameters().values() if not item.directional)


def source():
    return dict(
        logic_file="fixtures/logic.yaml",
        logic_sha256=sha256(LOGIC),
        tensilelite_git="b" * 40,
        tensilelite_dirty=False,
        library_type="Equality",
        legality_scope="generator_only",
        edit_id_scheme="logic-row-v1",
    )


def edit(index=0, *, parameter=DIRECTIONAL, before=None, after=None, rows=16, **changes):
    before = parameter.alternative if before is None else before
    after = parameter.neutral if after is None else after
    proposal = dict(
        exact_index=index,
        solution_index=index,
        solution_id="0uExample",
        solution_name="incumbent",
        kernel_name="kernel",
        problem=dict(m=rows, n=64, k=1024, batch=1),
        param=parameter.name,
        direction=parameter.direction(before, after),
        legal=True,
        reject_reasons=[],
        derived_changes={},
        runtime_expressible=True,
        code_object_sha256=None,
        active_signature="a" * 64,
        **{"from": before, "to": after},
    )
    proposal.update(changes)
    return dict(proposal, id=edit_id(proposal, source()))


def candidates(*edits):
    return dict(
        schema="kintsugi.candidates/1",
        arch="gfx1201",
        compute_units=None,
        problem_type=dict(
            DataType="H", DestDataType="H", ComputeDataType="S", TransposeA=False, TransposeB=False
        ),
        source=source(),
        edits=list(edits),
        unresolved=[],
        equivalence=[],
    )


def predictions(plan):
    backend = "origami-analytical"
    return dict(
        schema="kintsugi.predictions/1",
        plan_sha256=sha256(encode(plan)),
        provenance=dict(
            input_sha256=sha256(encode(dict(plan, schema=ORIGAMI_INPUT))),
            logic_sha256=plan["source"]["logic_sha256"],
            tensilelite_git=plan["source"]["tensilelite_git"],
            edit_id_scheme=plan["source"]["edit_id_scheme"],
            hardware={"arch": plan["arch"]},
            requested_backends=[backend],
            origami_source_hash="sha256:" + "a" * 64,
            scorer_source_hash="sha256:" + "b" * 64,
        ),
        backends={backend: dict(kind="analytical")},
        predictions=[
            dict(
                edit_id=proposal["id"],
                backend=backend,
                base_us=10,
                edit_us=11,
                predicted_delta_pct=10,
                status="ok",
                detail="",
            )
            for proposal in plan["edits"]
        ],
    )


# A logic file with two kernels and three exact rows, as TensileLite writes one. The
# first kernel serves rows 0 and 2. Its values are made up; nothing here is derived.
STRUCTURAL_LOGIC = {
    "MinimumRequiredVersion": "5.0.0",
    "ScheduleName": "example",
    "ArchitectureName": "gfx1201",
    "CUCount": 32,
    "DeviceNames": ["Device 0000"],
    "ProblemType": {"DataType": 4, "TransposeA": False, "TransposeB": False},
    "DefaultSolution": {
        "InternalSupportParams": {"SupportCustomWGM": True, "SupportUserGSU": True},
        "PrefetchGlobalRead": 1,
        "PrefetchLocalRead": 1,
        "StaggerU": 32,
        "WorkGroupMapping": 8,
    },
    "Solutions": [
        {
            "SolutionIndex": 0,
            "SolutionUID": "0uExample",
            "KernelNameMin": "kernel",
            "SolutionNameMin": "incumbent",
            "DepthU": 32,
            "GlobalSplitU": 2,
            "LdsNumBytes": 20480,
            "MIWaveGroup": [2, 2],
            "MIWaveTile": [2, 2],
            "MacroTile0": 64,
            "MacroTile1": 64,
            "NumThreads": 128,
            "PrefetchGlobalRead": 2,
            "VectorWidthA": 2,
            "WorkGroup": [32, 4, 1],
            "WorkGroupMappingXCCGroup": -1,
            "_WorkspaceSizePerElemC": 4,
        },
        {
            "SolutionIndex": 1,
            "SolutionUID": "0uOther",
            "KernelNameMin": "kernel",
            "SolutionNameMin": "incumbent",
            "DepthU": 64,
            "GlobalSplitU": 2,
            "MIWaveTile": [1, 1],
            "MacroTile0": 32,
            "MacroTile1": 32,
            "NoReject": True,
        },
    ],
    "IndexOrder": [2, 3, 0, 1],
    "ExactLogic": [
        [[16, 64, 1, 1024], [0, 91.5]],
        [[32, 64, 1, 1024], [1, 70.0]],
        [[4096, 64, 1, 1024], [0, 55.0]],
    ],
    "PerfMetric": "DeviceEfficiency",
    "LibraryType": "Equality",
}
STRUCTURAL_TABLE = [
    ("MIWaveTile", "MIWT", "geometry", "wave_tile", None),
    ("PrefetchGlobalRead", "PGR", "memory", "adjacent", [0, 1, 2, 3]),
    ("PrefetchLocalRead", "PLR", "memory", "adjacent", [0, 1, 2, 3]),
    ("StaggerU", "SU", "scheduling", "adjacent", [0, 2, 4, 8, 16, 32, 64]),
    ("WorkGroupMappingXCCGroup", "WGMXCCG", "dispatch", "none", [-1, 0, 1]),
]
LDS_LIMIT = 65536


def logic_text(document=STRUCTURAL_LOGIC, layout="dict"):
    """The logic as bytes in the block layout of TensileLite's writer."""
    import yaml

    if layout == "list":
        device = {"Architecture": document["ArchitectureName"], "CUCount": document["CUCount"]}
        solutions = [
            deepcopy({**document["DefaultSolution"], **entry}) for entry in document["Solutions"]
        ]
        document = [
            {"MinimumRequiredVersion": document["MinimumRequiredVersion"]},
            document["ScheduleName"],
            device,
            document["DeviceNames"],
            document["ProblemType"],
            solutions,
            document["IndexOrder"],
            document["ExactLogic"],
            None,
            None,
            document["PerfMetric"],
            document["LibraryType"],
        ]
        return yaml.dump(document, Dumper=yaml.SafeDumper, default_flow_style=None).encode()
    return yaml.dump(
        document, Dumper=yaml.SafeDumper, default_flow_style=None, sort_keys=False
    ).encode()


def structural_source(logic):
    return dict(
        source(),
        logic_sha256=sha256(logic),
        logic_format="dict",
        structure_id_scheme="logic-solution-v1",
    )


def structural_candidate(origin, slot, name, stored, target, changes=None, **fields):
    """One value of a parameter, legal with the fields it rewrites or refused with a reason."""
    legal = "reject_reasons" not in fields
    entry = dict(
        id=candidate_id(origin["logic_sha256"], slot, name, stored, target),
        to=target,
        legal=legal,
        reject_reasons=[],
        closure={},
        pinned_reject_reasons=[],
        kernel_changed=True if legal else None,
        lds=dict(used=20480, limit=LDS_LIMIT) if legal else None,
        quantities={},
        changes={name: [stored, target], **(changes or {})} if legal else {},
        removed=[],
    )
    entry.update(fields)
    return entry


def structure(logic=None):
    """A structure plan of the logic above, with the verdicts a generator could give."""
    origin = structural_source(logic_text() if logic is None else logic)

    def value(slot, name, stored, target, changes=None, **fields):
        return structural_candidate(origin, slot, name, stored, target, changes, **fields)

    narrow = value(
        0,
        "MIWaveTile",
        [2, 2],
        [1, 2],
        {"MacroTile0": [64, 32], "VectorWidthA": [2, 1], "LdsNumBytes": [20480, 12288]},
        closure={"VectorWidthA": [2, 1]},
        pinned_reject_reasons=["MIWaveTile0(1) should be multiple of VectorWidthA(2)"],
        quantities={"MacroTile0": 32, "LdsNumBytes": 12288},
        lds=dict(used=12288, limit=LDS_LIMIT),
    )
    wide = value(
        0,
        "MIWaveTile",
        [2, 2],
        [4, 2],
        reject_reasons=["Kernel Uses 81920 > 65536 bytes of LDS"],
        lds=dict(used=81920, limit=LDS_LIMIT),
    )
    deep = value(
        0,
        "PrefetchGlobalRead",
        2,
        3,
        reject_reasons=["PrefetchGlobalRead>=3 Supports only DirectToLdsA and DirectToLdsB"],
    )
    parameters = [
        ("MIWaveTile", [2, 2], [narrow, wide]),
        ("PrefetchGlobalRead", 2, [value(0, "PrefetchGlobalRead", 2, 1), deep]),
        ("PrefetchLocalRead", 1, [value(0, "PrefetchLocalRead", 1, 2)]),
        ("StaggerU", 32, [value(0, "StaggerU", 32, 16, kernel_changed=False)]),
        ("WorkGroupMappingXCCGroup", -1, []),
    ]
    rows = [
        dict(
            exact_index=place,
            solution_index=row[1][0],
            problem=dict(zip(("m", "n", "batch", "k"), row[0])),
        )
        for place, row in enumerate(STRUCTURAL_LOGIC["ExactLogic"])
    ]
    return dict(
        schema="kintsugi.structure/1",
        arch="gfx1201",
        compute_units=32,
        problem_type=dict(
            DataType="H", DestDataType="H", ComputeDataType="S", TransposeA=False, TransposeB=False
        ),
        source=origin,
        rows=rows,
        groups=[
            dict(name="geometry", label="Tile and workgroup geometry"),
            dict(name="memory", label="Memory path"),
            dict(name="scheduling", label="Scheduling"),
            dict(name="dispatch", label="Launch arguments stored in the logic"),
        ],
        quantities=[
            dict(key="MacroTile0", label="Macro tile M", unit="elements", description="Rows."),
            dict(key="LdsNumBytes", label="LDS bytes", unit="bytes", description="LDS."),
        ],
        parameters=[
            dict(
                name=name,
                label=label,
                group=group,
                description=f"{name}.",
                neighbors=policy,
                values=values,
            )
            for name, label, group, policy, values in STRUCTURAL_TABLE
        ],
        solutions=[
            dict(
                solution_index=0,
                solution_id="0uExample",
                rows=[0, 2],
                reason=None,
                quantities=dict(MacroTile0=64, LdsNumBytes=20480),
                lds=dict(used=20480, limit=LDS_LIMIT),
                companions=dict(VectorWidthA=2),
                names_follow_generator=False,
                parameters=[
                    dict(name=name, stored=stored, reason=None, candidates=values)
                    for name, stored, values in parameters
                ],
            ),
            dict(
                solution_index=1,
                solution_id="0uOther",
                rows=[1],
                reason="NoReject suppresses the incumbent's legality checks",
                quantities={},
                lds=None,
                companions={},
                names_follow_generator=False,
                parameters=[],
            ),
        ],
    )


def structural_predictions(plan, answer):
    """Scorer output for a structural scoring plan. ``answer`` maps an edit to (base, edited)
    times, or to the detail of an unsupported answer."""
    document = predictions(plan)
    backend = "formocast"
    document["provenance"]["requested_backends"] = [backend]
    if plan["compute_units"] is not None:
        document["provenance"]["hardware"]["N_CU"] = plan["compute_units"]
    document["backends"] = {backend: dict(kind="simulation")}
    rows = []
    for proposal in plan["edits"]:
        times = answer(proposal)
        row = dict(edit_id=proposal["id"], backend=backend, detail="")
        if isinstance(times, str):
            row.update(
                status="unsupported",
                detail=times,
                base_us=None,
                edit_us=None,
                predicted_delta_pct=None,
            )
        else:
            base, edited = times
            row.update(
                status="ok",
                base_us=base,
                edit_us=edited,
                predicted_delta_pct=100 * ((edited - base) / base),
            )
        rows.append(row)
    document["predictions"] = rows
    return deepcopy(document)
