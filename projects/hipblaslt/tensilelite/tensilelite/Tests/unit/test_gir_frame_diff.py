# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The GIR frame differential's comparator, on the two dumps of a recorded kernel that agree
exactly. Each test breaks one half one way and expects one check to fire."""

import pytest

from tensilelite.Components.GirFrame import FrameDiff
from tensilelite.Components.GirFrame.FrameDiff import compare

pytestmark = pytest.mark.unit

# A kernel written without the loop model: a fill before the loop, then a read of its buffer and a
# fill of the other one, each loop trip swapping both.
_CONTRACT = """contract-begin
gir-frame-contract
gen 0 ring=2 entry=0
incoming dst=1 src=0 gen=0 value=0 relative=1
incoming dst=1 src=1 gen=0 value=1 relative=1
edge src=0 dst=1 back=0
edge src=1 dst=1 back=1
contract-end
"""
_FRONT = """gir-frame-dump side=frontend mode=legacy
kernel name=k num_waves=2 loop_copies=1 steady=-
gens data=0
block label=entry anchor=0 actions=0 succ=label_Loop
block label=label_Loop anchor=1 actions=1,2 succ=label_Loop
edge src=0 dst=1 back=0
edge src=1 dst=1 back=1
action id=0 kind=access.tensor block=entry anchor=0 accesses=1 insts=1 tokens=0
action id=1 kind=access.read block=label_Loop anchor=1 accesses=1 insts=1 tokens=0
action id=2 kind=access.tensor block=label_Loop anchor=1 accesses=1 insts=1 tokens=1
frame block=entry phases=0:0
frame block=label_Loop phases=0:0
frame block=label_Loop phases=0:1
stat tagged=3 untagged_lds=0
""" + _CONTRACT
_BACK = """gir-frame-dump side=backend function=temp num_waves=2 action_tag_count=3
block label=entry anchor=0 anchors=0 actions=0 succ=label_Loop
block label=label_Loop anchor=1 anchors=1 actions=1,2 succ=label_Loop
transition src=0 dst=1 back=0
transition src=1 dst=1 back=1
action id=0 insts=1
action id=1 insts=1
action id=2 insts=1
frame block=entry phases=0:0
frame block=label_Loop phases=0:0
frame block=label_Loop phases=0:1
hazard kind=RAW prod=0 cons=1 gap=1 cross=1 storage=0 prod_block=entry cons_block=label_Loop
hazard kind=RAW prod=2 cons=1 gap=1 cross=1 storage=1 prod_block=label_Loop cons_block=label_Loop
""" + _CONTRACT + """coverage kind=RAW prod=0 cons=1 gap=1 storage=0 paths=1 unfenced=0 fences=label_Loop:0
coverage kind=RAW prod=2 cons=1 gap=1 storage=1 paths=1 unfenced=0 fences=label_Loop:0
raw-fence at=label_Loop:2 tensor=1 action=1
"""


def replaced(text, old, new):
    assert old in text, old
    return text.replace(old, new, 1)


def dropped(text, prefix):
    lines = text.splitlines()
    victim = next(line for line in lines if line.startswith(prefix))
    lines.remove(victim)
    return "\n".join(lines) + "\n", victim


def test_an_agreeing_pair_reports_nothing():
    """A hazard between two frame nodes pairs buffers of different trips, where the tokens name
    the program-order path's buffers: the load of buffer 1 is read a trip later as buffer 0."""
    report = compare(_FRONT, _BACK, "legacy")
    assert not report.findings, str(report)


def test_two_anchors_in_one_physical_block_is_a_structure_error():
    back = replaced(_BACK, "block label=label_Loop anchor=1 anchors=1 ",
                    "block label=label_Loop anchor=1 anchors=1,0 ")
    assert [f.check for f in compare(_FRONT, back).errors()] == ["S"]


def test_a_second_copy_of_one_gir_block_is_a_structure_error():
    back = replaced(_BACK, "transition src=1 dst=1 back=1",
                    "transition src=1 dst=1 back=1\ntransition src=1 dst=1 back=0")
    (error,) = compare(_FRONT, back).errors()
    assert error.check == "S" and "without a back edge" in error.message


def test_a_physical_edge_gir_lacks_is_a_structure_error():
    back = replaced(_BACK, "transition src=0 dst=1 back=0",
                    "transition src=0 dst=1 back=0\ntransition src=1 dst=0 back=0")
    (error,) = compare(_FRONT, back).errors()
    assert error.check == "S" and "1 -> 0" in error.message


def test_a_gir_edge_with_no_physical_transition_is_a_warning():
    back, _ = dropped(_BACK, "transition src=1 dst=1")
    report = compare(_FRONT, back)
    assert not report.errors() and [w.check for w in report.warnings()] == ["S"]


def test_an_action_stamped_but_not_realized_is_a_coverage_error():
    back, _ = dropped(_BACK, "action id=2 ")
    errors = compare(_FRONT, back).errors()
    assert [e.check for e in errors] == ["A"] and "action 2 " in errors[0].message


def test_a_converter_that_lost_a_stamped_instruction_is_a_coverage_error():
    back = replaced(_BACK, "action_tag_count=3", "action_tag_count=2")
    (error,) = compare(_FRONT, back).errors()
    assert error.check == "A" and "counted 2" in error.message


def test_an_untagged_lds_instruction_in_the_region_is_a_coverage_error():
    front = replaced(_FRONT, "stat tagged=3 untagged_lds=0",
                     "stat tagged=3 untagged_lds=1\nuntagged module=loopBody type=DSLoadB128")
    (error,) = compare(front, _BACK).errors()
    assert error.check == "A" and "DSLoadB128" in error.message


def test_a_contract_that_changed_in_transport_is_a_frame_error():
    back = replaced(_BACK, "incoming dst=1 src=1 gen=0 value=1",
                    "incoming dst=1 src=1 gen=0 value=0")
    assert {e.check for e in compare(_FRONT, back).errors()} == {"F"}


def test_an_edge_lost_in_transport_is_a_frame_error():
    back, _ = dropped(_BACK, "edge src=1 dst=1 back=1")
    (error,) = compare(_FRONT, back).errors()
    assert error.check == "F" and "('edge', 1, 1, True)" in error.message


def test_a_block_entered_under_another_frame_is_a_frame_error():
    back, _ = dropped(_BACK, "frame block=label_Loop phases=0:1")
    (error,) = compare(_FRONT, back).errors()
    assert error.check == "F" and "anchor 1" in error.message


def test_no_backend_dump_means_the_gir_passes_never_ran():
    (error,) = compare(_FRONT, "").errors()
    assert error.check == "A" and "never ran" in error.message


def test_a_hazard_within_one_frame_node_between_different_tokens_is_a_token_error():
    back = _BACK.replace("contract-begin",
                         "hazard kind=WAR prod=1 cons=2 gap=0 cross=1 storage=0 "
                         "prod_block=label_Loop cons_block=label_Loop\ncontract-begin", 1)
    (error,) = compare(_FRONT, back, "legacy").errors()
    assert error.check == "Z'" and "WAR 1 -> 2" in error.message and "share none" in error.message


def test_a_cross_agent_hazard_no_barrier_covers_is_a_token_error():
    back = replaced(_BACK, "prod=2 cons=1 gap=1 storage=1 paths=1 unfenced=0 fences=label_Loop:0",
                    "prod=2 cons=1 gap=1 storage=1 paths=1 unfenced=1 fences=-")
    (error,) = compare(_FRONT, back, "legacy").errors()
    assert error.check == "Z'" and "RAW 2 -> 1 on storage 1 reaches its consumer" in error.message


@pytest.mark.parametrize("side", ["frontend", "backend"])
def test_an_anchored_block_one_side_gives_no_frame_is_a_frame_error(side):
    def unframed(text):
        return "".join(line + "\n" for line in text.splitlines()
                       if not line.startswith("frame block=label_Loop"))
    front, back = (unframed(_FRONT), _BACK) if side == "frontend" else (_FRONT, unframed(_BACK))
    assert [f.check for f in compare(front, back).errors()] == ["F"]


def test_the_cli_reports_every_kernel_and_refuses_a_directory_without_dumps(tmp_path, capsys):
    assert FrameDiff.main([str(tmp_path)]) == 2
    (tmp_path / "good.frontend.gfd").write_text(_FRONT)
    (tmp_path / "good.backend.gfd").write_text(_BACK)
    assert FrameDiff.main([str(tmp_path)]) == 0
    (tmp_path / "bad.frontend.gfd").write_text(replaced(_FRONT, "stat tagged=3 ", "stat "))
    (tmp_path / "bad.backend.gfd").write_text(_BACK)
    assert FrameDiff.main([str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "good: 0 error(s)" in out and "bad: 1 error(s)" in out and "D: " in out
