# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Check how read and refusal measurements determine what to trace."""

import contextlib
import io

import pytest

from .. import load_logic
from ..space import gates
from ..space.catalog import build_catalog
from ..space.copies import derive_per_copy, plain_state
from ..space.rules import rule_inventory
from .space_cases import ARCHITECTURES, FIXTURES, SHIPPED, incumbent_of, shipped

# A shipped file whose first kernel calls the layout selection twice and whose second
# kernel, asked for a one-sided automatic prefetch pair, is refused once and retried.
RETRY = SHIPPED / "gfx1250/gfx1250_96cu/Equality/gfx1250_Cijk_Alik_Bljk_BBS_BH_UserArgs.yaml"


def solutions(path):
    with contextlib.redirect_stdout(io.StringIO()):
        logic = load_logic(path)
    return logic.solutions


@pytest.fixture(scope="module")
def reads():
    kernels = []
    for arch in ARCHITECTURES:
        for slot, solution in enumerate(solutions(FIXTURES / f"{arch}.yaml")):
            kernels.append((f"{arch}:{slot}", solution, None))
    retry = solutions(shipped(RETRY))
    kernels.append(("gfx1250:0", retry[0], None))
    kernels.append(("gfx1250:1+retry", retry[1], gates.AUTO_PREFETCH_RETRY))
    return gates.measure_reads(kernels)


def test_g4_tags_identify_the_returned_copy_without_changing_the_derivation(reads):
    assert reads["kernels"] == 6
    assert reads["identified"] == reads["equal"] == reads["kernels"]
    records = {record["kernel"]: record for record in reads["records"]}
    # The retried kernel is the one whose discarded attempt read what the result did not.
    retried = records["gfx1250:1+retry"]
    assert retried["valid"] and retried["differs"]
    assert {"NoReject", "StoreSwapAddr"} <= set(retried["only_discarded"])
    assert [label for label, record in records.items() if record["differs"]] == ["gfx1250:1+retry"]
    assert all(record["copies"] >= 2 for record in records.values())


def test_g4_decision_ships_consumed_reads_from_the_returned_copy(reads):
    assert reads["differing_share"] > gates.G4_DIFFERS
    assert gates.apply_g4(reads) == {
        "consumed_facet": True,
        "read_hint": "returned-copy",
        "generator_hooks": False,
    }


def test_g4_rule_follows_its_thresholds():
    base = {"kernels": 200, "identified": 200, "equal": 200, "differing": 2}
    assert gates.apply_g4(dict(base, differing_share=0.01))["read_hint"] == "union"
    assert gates.apply_g4(dict(base, differing_share=0.011))["read_hint"] == "returned-copy"
    lost = gates.apply_g4(dict(base, identified=199, differing_share=0.0))
    assert lost == {"consumed_facet": False, "read_hint": "union", "generator_hooks": True}
    assert not gates.apply_g4(dict(base, equal=199, differing_share=0.0))["consumed_facet"]


def test_a_per_copy_derivation_matches_a_plain_one(logic_file):
    solution = solutions(logic_file)[0]
    found = derive_per_copy(solution)
    assert found.valid and found.identified
    assert found.state == plain_state(solution)
    assert found.returned <= found.union and "DepthU" in found.returned


@pytest.fixture(scope="module")
def kernels():
    return [
        (arch, build_catalog(arch), incumbent_of(FIXTURES / f"{arch}.yaml"))
        for arch in ARCHITECTURES
    ]


@pytest.fixture(scope="module")
def mapped(kernels):
    return gates.measure_refusals(gates.refusals(kernels))


@pytest.mark.slow
def test_g5_every_sampled_refusal_reproduces_and_maps_to_its_call_site(mapped):
    assert mapped["refusals"] > 500 and mapped["sampled"] == gates.G5_SAMPLE
    assert mapped["reproduced"] == mapped["sampled"]
    assert mapped["by_site"] == mapped["sampled"]
    assert mapped["mapped_share"] == 1.0 and mapped["unexplained"] == []
    # Message templates alone explain too few refusals.
    assert mapped["message_share"] < gates.G5_MAPPED


@pytest.fixture(scope="module")
def influence(kernels):
    return gates.influence(kernels), gates.influence(kernels, couplings=True)


def test_g5_a_normalized_request_is_not_a_move(kernels):
    """DepthU's default probes are refused or normalized, and neither is a move of DepthU."""
    from ..space.probe import default_probes, evaluate

    normalized = 0
    for _, catalog, incumbent in kernels:
        states = {
            value: evaluate(incumbent, {name: value})[0]
            for name, value in default_probes(catalog, incumbent)
            if name == "DepthU"
        }
        assert set(states.values()) <= {"refused", "normalized"}, states
        normalized += "normalized" in states.values()
    assert normalized


@pytest.mark.slow
def test_g5_the_default_star_reaches_depthu_only_as_a_released_companion(influence, kernels):
    """The default star never moves DepthU itself; only released closures re-derive it."""
    from ..space.probe import default_probes, evaluate

    (edges, accepted), _ = influence
    assert "DepthU" not in accepted
    sources = {name for name, key in edges if key == "DepthU"}
    assert sources == {"1LDSBuffer", "MIWaveGroup", "MIWaveTile", "MaxLDS", "PrefetchGlobalRead"}
    # Every accepted probe that changes DepthU is a released move with DepthU in its
    # closure. With every other input held, the star alone misses DepthU.
    fixed_edges, fixed_accepted = set(), set()
    for _, catalog, incumbent in kernels:
        for name, value in default_probes(catalog, incumbent):
            state, verdict, _ = evaluate(incumbent, {name: value})
            if state != "accepted" or not verdict.get("legal"):
                continue
            changed = {*verdict["changes"], *verdict["quantities"], *verdict["closure"]}
            if "DepthU" in changed:
                assert name in sources and "DepthU" in verdict["closure"], (name, value)
            if not verdict["closure"] and (changed or verdict.get("kernel_changed")):
                fixed_accepted.add(name)
                fixed_edges |= {(name, key) for key in changed if key != name}
    found = gates.recovered(gates.KERNEL_QUANTITIES, edges, accepted)
    assert found == dict.fromkeys(gates.KERNEL_QUANTITIES, True)
    fixed = gates.recovered(gates.KERNEL_QUANTITIES, fixed_edges, fixed_accepted)
    assert fixed == {"MacroTile0": True, "MacroTile1": True, "DepthU": False}
    measured = {"message_share": 0.0, "mapped_share": 1.0}
    assert gates.apply_g5(measured, found)["missed_couplings"] == []
    assert gates.apply_g5(measured, fixed)["missed_couplings"] == ["DepthU"]


@pytest.mark.slow
def test_g5_influence_edges_recover_every_kernel_coupling(influence, kernels):
    _, (edges, accepted) = influence
    assert {("MIWaveTile", "MacroTile0"), ("MIWaveGroup", "MacroTile1")} <= edges
    found = gates.recovered(gates.KERNEL_QUANTITIES, edges, accepted)
    assert found == dict.fromkeys(gates.KERNEL_QUANTITIES, True)
    # DepthU is reached by accepted moves of its own, halving or doubling it.
    from ..space.probe import evaluate

    moved = 0
    for _, _, incumbent in kernels:
        for name, value in gates.coupling_probes(incumbent):
            state, verdict, _ = evaluate(incumbent, {name: value})
            if state == "accepted":
                assert verdict["quantities"]["DepthU"] == value
                moved += 1
    assert moved >= len(kernels)


@pytest.mark.slow
def test_g5_decision_records_reject_call_sites(mapped, influence):
    _, (edges, accepted) = influence
    decision = gates.apply_g5(mapped, gates.recovered(gates.KERNEL_QUANTITIES, edges, accepted))
    assert decision == {
        "message_inventory_suffices": False,
        "reject_call_site": True,
        "committed_event_tracing": False,
        "missed_couplings": [],
    }


def test_g5_rule_follows_its_thresholds():
    enough = {"message_share": 0.95, "mapped_share": 0.95}
    assert gates.apply_g5(enough, {"DepthU": True})["message_inventory_suffices"]
    missed = gates.apply_g5(enough, {"DepthU": False})
    assert missed["reject_call_site"] and missed["missed_couplings"] == ["DepthU"]
    short = gates.apply_g5({"message_share": 0.5, "mapped_share": 0.94}, {})
    assert short["reject_call_site"] and short["committed_event_tracing"]


def test_a_reject_call_site_names_one_inventory_entry(logic_file):
    incumbent = incumbent_of(logic_file)
    reasons, sites = gates._sites(incumbent, {"DepthU": 128})
    assert reasons and len(sites) == len(reasons)
    rules = rule_inventory()
    (found,) = gates.site_rules(sites[-1], rules)
    rule = next(rule for rule in rules if rule["id"] == found)
    assert "bytes of LDS" in rule["message"] and rule["kind"] == "reject"
    assert gates.site_rules(("/elsewhere/module.py", 1), rules) == []
    # Callers unpack a site as ``filename, line = site``, so it stays a (str, int) pair.
    for site in sites:
        filename, line = site
        assert isinstance(filename, str) and type(line) is int

    filename, line = sites[-1]
    assert gates.site_rules((filename, 999999), rules) == []
    module = next(
        rule["module"] for rule in rules if rule["id"] in gates.site_rules(sites[-1], rules)
    )
    calls = gates._calls(module)
    assert calls and all(start <= end for start, end, _ in calls)
    # Every line of a multi-line call names that call's rule; a line outside every call
    # names nothing, however close it is to a reject.
    spanning = next(call for call in calls if call[1] > call[0])
    found = {
        tuple(gates.site_rules((filename, at), rules)) for at in range(spanning[0], spanning[1] + 1)
    }
    (only,) = found
    (rule,) = [rule for rule in rules if rule["id"] == only[0]]
    assert rule["line"] == spanning[0] and rule["module"] == module
    covered = {at for start, end, _ in calls for at in range(start, end + 1)}
    outside = next(at for at in range(spanning[0], 0, -1) if at not in covered)
    assert gates.site_rules((filename, outside), rules) == []
    assert gates.site_rules(("", 0), rules) == []
    assert gates.site_rule_ids([sites[-1], ("", 0)], rules) == [
        gates.site_rules(sites[-1], rules),
        [],
    ]


def test_the_refusal_sample_spans_the_pool_without_padding_it():
    assert gates.sample(list(range(10)), 4) == [0, 2, 5, 7]
    assert gates.sample(["first", "last"], 4) == ["first", "last"]


def test_a_reject_with_no_calling_frame_records_an_empty_site():
    from types import SimpleNamespace

    from ...SolutionStructs.Utilities import reject
    from ..derivation_trace import DerivationTrace

    trace = DerivationTrace()
    frame = SimpleNamespace(
        f_code=reject.__code__, f_locals={"args": ("refused",)}, f_back=None, f_globals={}
    )
    trace.write("Valid", frame, False)
    assert trace.reject_reasons == ["refused"]
    assert trace.reject_sites == [("", 0)] == trace.terminal_reject_sites
    filename, line = trace.terminal_reject_sites[0]
    assert (filename, line) == ("", 0)
