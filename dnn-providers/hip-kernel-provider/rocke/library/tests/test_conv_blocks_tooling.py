# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host checks of the conv block benchmark tooling (no device, no compiler).

What a wrong tool would get wrong without anyone noticing: a block that no
longer calls the helper it claims to isolate, a ceiling whose LDS addresses
conflict, a verdict that reads noise as a change (or the reverse), a diff
that calls an unmeasured block "within noise", and a reference that accepts
a wrong output. The timing itself is a developer tool and is not tested here.
"""

from __future__ import annotations

import importlib
import os
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from rocke.analysis.lds import predict_lds_conflicts
from rocke.analysis.lds.model import LdsAccess
from rocke.core.ir_serialize import serialize

from benchmarks.common.conv_blocks import ab, block_kernels, export, harness, stats
from benchmarks.common.conv_blocks.__main__ import _catalog_records, build_parser
from benchmarks.common.conv_blocks.config import (
    DEFAULT_CONFIGS,
    config_from_record,
    geometry,
)
from builders.common import conv_instances

ARCH = "gfx950"


def _ir(kernel) -> str:
    return serialize(kernel)


# ---------------------------------------------------------------------
# Builders and helper coupling
# ---------------------------------------------------------------------


@pytest.mark.parametrize("config", DEFAULT_CONFIGS, ids=lambda c: c.label)
def test_every_block_and_ceiling_builds_with_the_shared_abi(config):
    geo = geometry(config, ARCH)
    for definition in block_kernels.BLOCKS.values():
        for build in (definition.build, definition.build_ceiling):
            kernel = build(geo)
            assert tuple(p.name for p in kernel.params) == block_kernels.ARG_NAMES
            assert kernel.attrs["max_workgroup_size"] == geo.threads


def test_default_configs_are_records_of_the_instance_lists():
    shipped = set()
    for record in _catalog_records(ARCH):
        try:
            shipped.add(config_from_record(record))
        except ValueError:
            continue
    assert shipped, "no implicit_gemm record read from the instance lists"
    missing = [c.label for c in DEFAULT_CONFIGS if c not in shipped]
    assert not missing, f"built-in configs no instance uses: {missing}"


def _resolve(target: str):
    module_name, qualname = target.split(":")
    owner = importlib.import_module(module_name)
    *path, attr = qualname.split(".")
    for name in path:
        owner = getattr(owner, name)
    return owner, attr


@pytest.mark.parametrize("block", sorted(block_kernels.BLOCKS))
def test_block_calls_and_follows_the_helpers_it_names(block, monkeypatch):
    """A build makes the declared number of calls to each named helper, and
    a helper that emits something else changes the block's IR."""
    definition = block_kernels.BLOCKS[block]
    geos = [geometry(c, ARCH) for c in DEFAULT_CONFIGS]
    before = [_ir(definition.build(geo)) for geo in geos]
    for target, expected_calls in definition.helpers:
        owner, attr = _resolve(target)
        original = getattr(owner, attr)
        calls = []

        def wrapped(*args, _original=original, _calls=calls, **kwargs):
            _calls.append(1)
            builder = next(
                a for a in (*args, *kwargs.values()) if hasattr(a, "const_i32")
            )
            # What a changed helper looks like to the block: one more op.
            builder.s_setprio(3)
            return _original(*args, **kwargs)

        used = False
        for geo, unchanged in zip(geos, before):
            calls.clear()
            with monkeypatch.context() as patch:
                patch.setattr(owner, attr, wrapped)
                changed = _ir(definition.build(geo)) != unchanged
            expected = expected_calls(geo)
            assert len(calls) == expected, (block, target, geo.config.label)
            assert changed == (expected > 0), (block, target, geo.config.label)
            used = used or expected > 0
        assert used, f"no built-in config makes {block} call {target}"
    assert [_ir(definition.build(geo)) for geo in geos] == before


def test_lds_floor_addresses_are_conflict_free_in_the_arch_model():
    """Every write and read instruction of the LDS floor, wave by wave, at
    its default stride and at every stride a run races."""
    for config in DEFAULT_CONFIGS:
        geo = geometry(config, ARCH)
        strides = block_kernels.lds_floor_strides(geo)
        assert len(strides) > 1, config.label
        for rows, reads, stride in (
            (rows, reads, stride)
            for rows, reads in ((geo.tile_m, geo.mfmas_m), (geo.tile_n, geo.mfmas_n))
            for stride in (None, *strides)
        ):
            slots, stride, stored = block_kernels.lds_floor_plan(rows, geo, stride)
            assert stored <= slots
            plans = (
                ("ds_write_b128", stored // geo.threads, False),
                ("ds_read_b128", geo.k_atoms * reads, True),
            )
            for opcode, count, is_read in plans:
                for j in range(count):
                    for wave in range(geo.threads // 64):
                        accesses = []
                        for lane in range(64):
                            tid = wave * 64 + lane
                            chunk = j * geo.threads + tid
                            if is_read:
                                rot = (tid + j) % geo.threads
                                chunk = (j * geo.threads + rot) % stored
                            accesses.append(
                                LdsAccess(
                                    access_id=lane,
                                    lane=lane,
                                    lds_byte_address=chunk * stride % slots * 16,
                                    access_width_bytes=16,
                                )
                            )
                        result = predict_lds_conflicts(
                            target=ARCH, opcode=opcode, wave_size=64, accesses=accesses
                        )
                        kinds = {a.classification.value for a in result.accesses}
                        assert kinds == {"normal"}, (config.label, opcode, j, wave)


def test_lds_floor_strides_change_only_the_addresses():
    geo = geometry(DEFAULT_CONFIGS[2], ARCH)
    kernels = [
        block_kernels.build_lds_floor(geo, s)
        for s in block_kernels.lds_floor_strides(geo)
    ]
    assert len({_ir(k) for k in kernels}) == len(kernels)
    assert {tuple(p.name for p in k.params) for k in kernels} == {
        block_kernels.ARG_NAMES
    }
    with pytest.raises(NotImplementedError):
        block_kernels.lds_floor_plan(geo.tile_m, geo, 3)  # shares a factor
    variants = block_kernels.BLOCKS["lds_handoff"].ceiling_variants(geo)
    assert list(variants.values()) == list(block_kernels.lds_floor_strides(geo))


def test_store_floor_widths_are_distinct_floors():
    for config in DEFAULT_CONFIGS:
        geo = geometry(config, ARCH)
        widths = block_kernels.store_floor_widths(geo)
        assert widths[0] == 16 and len(widths) > 1, config.label
        irs = {_ir(block_kernels.build_store_floor(geo, w)) for w in widths}
        assert len(irs) == len(widths), config.label
        variants = block_kernels.BLOCKS["epilogue_store"].ceiling_variants(geo)
        assert list(variants.values()) == list(widths)


def test_the_ceiling_is_the_fastest_variant_that_passes_its_check(
    tmp_path, monkeypatch
):
    """The race keeps the variant fastest against the block; a faster one
    whose numeric check fails is never the ceiling."""
    from benchmarks.common.conv_blocks import run as run_mod

    times = {"block": 100.0, "stride5": 104.0, "stride7": 90.0, "stride11": 99.0}

    class FakeBench:
        def __init__(self, block, geo, arms, seed=0):
            self.labels = [a.label for a in arms]

        def calibrate(self, arm, target_ms):
            return None

        def check(self, arm):
            return {"pass": arm.label != "stride7"}

        def measure(self, rounds, sample_ms):
            return [
                {"round": r, "pos": i, "arm": label, "us": times[label] * (1 + r)}
                for r in range(24)
                for i, label in enumerate(self.labels)
            ]

        def close(self):
            return None

    monkeypatch.setattr(harness, "Bench", FakeBench)
    (tmp_path / "k.hsaco").write_bytes(b"")
    entry = {"kind": "lds_floor", "kernel_name": "k", "hsaco": "k.hsaco"}
    entry.update(signature=[], ir_sha256="x", status="ok")
    candidates = [dict(entry, variant=t) for t in ("stride5", "stride7", "stride11")]
    block_arm = run_mod._arm("block", dict(entry, kind="lds_handoff"), tmp_path, {})
    chosen, race = run_mod._fastest_ceiling(
        "lds_handoff",
        None,
        block_arm,
        candidates,
        ({"tree": {}}, tmp_path),
        target_ms=1.0,
        sample_ms=1.0,
        seed=0,
    )
    assert chosen["variant"] == "stride11"
    assert race["stride7"]["check"] is False
    assert race["stride5"]["over_block"] == pytest.approx(1.04)


# ---------------------------------------------------------------------
# References
# ---------------------------------------------------------------------


def _workload(block, geo):
    return harness.plan_workload(block, geo, reps=16, wgs=(2, 2))


def test_tile_load_reference_accepts_the_tile_and_rejects_one_flipped_bit():
    geo = geometry(DEFAULT_CONFIGS[0], ARCH)
    wl = _workload("tile_load", geo)
    a, b = harness.host_inputs("tile_load", geo, wl, seed=3)
    tail = wl.K - geo.tile_k
    good = np.concatenate([a[:, tail:].ravel(), b[:, tail:].ravel()]).view(np.uint8)
    assert good.nbytes == harness.output_bytes("tile_load", geo, wl)
    assert harness.check_output("tile_load", geo, wl, a, b, good.copy())["pass"]
    bad = good.copy()
    bad[5] ^= 1
    result = harness.check_output("tile_load", geo, wl, a, b, bad)
    assert not result["pass"] and result["mismatches"] == 1


def test_checksum_reference_follows_the_inputs_and_the_repetitions():
    geo = geometry(DEFAULT_CONFIGS[2], ARCH)
    wl = _workload("lds_handoff", geo)
    a, b = harness.host_inputs("lds_handoff", geo, wl, seed=4)
    # One thread per workgroup carries the whole sum; the rest carry zero.
    want_a = harness._chunk_sums(a, geo.tile_m).astype(np.uint64)
    want_b = harness._chunk_sums(b, geo.tile_n).astype(np.uint64)
    total = (
        wl.reps * geo.spec.warp_n * want_a[:, None, :]
        + wl.reps * geo.spec.warp_m * want_b[None, :, :]
    ).astype(np.uint32)
    out = np.zeros((wl.grid[1], wl.grid[0], wl.threads, 4), dtype=np.uint32)
    out[:, :, 0, :] = total
    assert harness.check_output("lds_floor", geo, wl, a, b, out.view(np.uint8))["pass"]
    out[0, 0, 0, 0] += 1
    assert not harness.check_output("lds_floor", geo, wl, a, b, out.view(np.uint8))[
        "pass"
    ]


def test_lds_handoff_reference_tells_which_lane_read_which_fragment():
    """The block's check is per thread: fragments read into the wrong lanes
    leave every workgroup's sum unchanged and must still fail."""
    for config in DEFAULT_CONFIGS:
        geo = geometry(config, ARCH)
        wl = _workload("lds_handoff", geo)
        a, b = harness.host_inputs("lds_handoff", geo, wl, seed=6)
        sums = []
        for tile_rows, warps, idx, mfmas, rows, per_lane, x in (
            (geo.tile_m, geo.spec.warp_m, 0, geo.mfmas_m, geo.atom.m, 8, a),
            (geo.tile_n, geo.spec.warp_n, 1, geo.mfmas_n, geo.atom.n, 8, b),
        ):
            # Lane by lane, as the MFMA phase reads it: row ``lane mod
            # rows`` of each atom, eight elements from ``(lane div rows) * 8``.
            per_thread = np.zeros((x.shape[0] // tile_rows, wl.threads, 4), np.uint64)
            for tid in range(wl.threads):
                warp, lane = divmod(tid, 64)
                w = (warp // geo.spec.warp_n, warp % geo.spec.warp_n)[idx]
                for kk in range(geo.k_atoms):
                    col = (lane // rows) * per_lane + kk * geo.atom.k
                    for i in range(mfmas):
                        row = w * (tile_rows // warps) + i * rows + lane % rows
                        frag = x.reshape(-1, tile_rows, x.shape[1])[
                            :, row, col : col + per_lane
                        ]
                        per_thread[:, tid] += np.ascontiguousarray(frag).view(np.uint32)
            sums.append(per_thread)
        out = (wl.reps * (sums[0][:, None] + sums[1][None, :])).astype(np.uint32)
        assert harness.check_output("lds_handoff", geo, wl, a, b, out.view(np.uint8))[
            "pass"
        ], config.label
        # Two lanes of one wave that read each other's fragments.
        swapped = out.copy()
        swapped[:, :, [0, 1]] = swapped[:, :, [1, 0]]
        for kind, passes in (("lds_handoff", False), ("lds_floor", True)):
            result = harness.check_output(kind, geo, wl, a, b, swapped.view(np.uint8))
            assert result["pass"] == passes, (config.label, kind)


def test_mfma_references_are_the_products():
    geo = geometry(DEFAULT_CONFIGS[0], ARCH)
    wl = _workload("mfma_inner", geo)
    a, b = harness.host_inputs("mfma_inner", geo, wl, seed=5)
    av = a.view(np.float16).astype(np.float64)
    bv = b.view(np.float16).astype(np.float64)
    assert set(np.unique(av)) <= {-1.0, 0.0, 1.0}
    product = (wl.reps * (av @ bv.T)).astype(np.float32)
    assert harness.check_output("mfma_inner", geo, wl, a, b, product.view(np.uint8))[
        "pass"
    ]
    # The peak kernel stores one accumulator at every atom position of a warp.
    assert geo.mfmas_m * geo.mfmas_n > 1
    assert not harness.check_output("mfma_peak", geo, wl, a, b, product.view(np.uint8))[
        "pass"
    ]


# ---------------------------------------------------------------------
# Statistics and verdicts
# ---------------------------------------------------------------------


def _rounds(times: dict[str, float], rounds: int = 24, wobble: float = 0.0):
    """Synthetic measurements: arm times in microseconds, with a per-round
    drift every arm shares and an optional alternating wobble."""
    out = []
    for r in range(rounds):
        drift = 1.0 + 0.05 * (r % 5)
        for pos, (arm, us) in enumerate(times.items()):
            sign = 1 if (r + pos) % 2 else -1
            out.append(
                {
                    "round": r,
                    "pos": pos,
                    "arm": arm,
                    "us": us * drift * (1 + sign * wobble),
                }
            )
    return out


def test_ratio_to_ceiling_cancels_a_drift_both_arms_share():
    summary = stats.ratio_summary(
        _rounds({"block": 200.0, "ceiling": 150.0}), "ceiling", "block"
    )
    assert summary["median"] == pytest.approx(0.75)
    assert summary["lo"] == pytest.approx(0.75) and summary["hi"] == pytest.approx(0.75)
    assert summary["spread"] == pytest.approx(0.0, abs=1e-12)
    assert summary["rounds"] == 24
    assert stats.ratio_summary([], "ceiling", "block") is None


@pytest.mark.parametrize(
    "head, control, wobble, rounds, expected",
    [
        (90.0, 100.0, 0.0, 24, "faster"),
        (110.0, 100.0, 0.0, 24, "slower"),
        (100.4, 100.0, 0.0, 24, "within noise"),
        # 1.5% off, inside a control band of 1.8%.
        (101.5, 101.8, 0.0, 24, "within noise"),
        # Two loads of one binary disagree by 3%: a change inside that band
        # cannot be judged, one well outside it still can.
        (98.5, 103.0, 0.0, 24, "too noisy"),
        (90.0, 103.0, 0.0, 24, "faster"),
        # A change of 1.2% with a per-round wobble of 2%: its interval straddles
        # the band of 1%, so the change is measured but not confirmed.
        (101.2, 100.0, 0.02, 24, "too noisy"),
        # The same wobble around a change inside the band.
        (100.4, 100.0, 0.02, 24, "within noise"),
        (90.0, 100.0, 0.0, 8, "too noisy"),
    ],
)
def test_ab_verdict(head, control, wobble, rounds, expected):
    meas = _rounds(
        {"base": 100.0, "block": head, "control": control}, rounds=rounds, wobble=wobble
    )
    change = stats.ratio_summary(meas, "block", "base")
    ctl = stats.ratio_summary(meas, "control", "base")
    verdict, band = stats.ab_verdict(change, ctl)
    assert verdict == expected
    assert band >= 0.01
    assert stats.ab_verdict(None, ctl)[0] == "too noisy"


def _summary(median, half_width, rounds=24):
    return {
        "median": median,
        "lo": median - half_width,
        "hi": median + half_width,
        "spread": half_width,
        "rounds": rounds,
    }


def test_diff_verdict():
    base = _summary(0.80, 0.002)
    assert stats.diff_verdict(base, _summary(0.90, 0.002))[0] == "faster"
    assert stats.diff_verdict(base, _summary(0.70, 0.002))[0] == "slower"
    verdict, change = stats.diff_verdict(base, _summary(0.803, 0.002))
    assert verdict == "within noise" and change == pytest.approx(0.803 / 0.80)
    # Not separated, and one run could not have shown a difference this small.
    assert stats.diff_verdict(base, _summary(0.81, 0.02))[0] == "too noisy"
    assert stats.diff_verdict(base, _summary(0.803, 0.002, rounds=6))[0] == "too noisy"
    # A wide interval does not hide a difference larger than itself.
    assert stats.diff_verdict(base, _summary(0.95, 0.02))[0] == "faster"
    assert stats.diff_verdict(None, base)[0] == "too noisy"


def test_a_change_beyond_the_band_is_never_within_noise():
    """A median change larger than the noise band, with an interval that
    still reaches into the band, is unconfirmed: never "within noise"."""
    control = _summary(1.0, 0.017)
    verdict, band = stats.ab_verdict(_summary(1.03, 0.015), control)
    assert band == pytest.approx(0.017)
    assert verdict == "too noisy"
    assert stats.ab_verdict(_summary(0.97, 0.015), control)[0] == "too noisy"
    assert stats.ab_verdict(_summary(1.005, 0.003), control)[0] == "within noise"
    base = _summary(0.80, 0.006)
    verdict, change = stats.diff_verdict(base, _summary(0.80 * 1.02, 0.006))
    assert verdict == "too noisy" and change == pytest.approx(1.02)
    assert stats.diff_verdict(base, _summary(0.80 * 1.005, 0.006))[0] == (
        "within noise"
    )


def _row(block, ratio, status="ok", sha="a"):
    return {
        "block": block,
        "label": "cfg",
        "status": status,
        "ratio_to_ceiling": ratio,
        "arms": {"block": {"ir_sha256": sha}},
    }


def test_diff_rows_never_calls_an_unmeasured_block_within_noise():
    base = [
        _row("tile_load", _summary(0.80, 0.002)),
        _row("lds_handoff", _summary(0.90, 0.002)),
        _row("mfma_inner", None, status="check_failed"),
        _row("epilogue_store", _summary(0.70, 0.002)),
    ]
    head = [
        _row("tile_load", _summary(0.801, 0.002)),
        _row("lds_handoff", _summary(0.60, 0.002), sha="b"),
        _row("mfma_inner", _summary(0.95, 0.002)),
    ]
    by_block = {e["block"]: e for e in stats.diff_rows(base, head)}
    assert by_block["tile_load"]["verdict"] == "within noise"
    assert by_block["tile_load"]["same_code"] is True
    assert by_block["lds_handoff"]["verdict"] == "slower"
    assert by_block["lds_handoff"]["same_code"] is False
    assert by_block["mfma_inner"]["verdict"].startswith("not compared")
    assert by_block["epilogue_store"]["verdict"] == "only in base"
    assert all(v in stats.VERDICTS for v in ("faster", "slower"))


# ---------------------------------------------------------------------
# Whole-kernel A/B
# ---------------------------------------------------------------------


def test_default_ab_shape_grows_the_main_loop_and_stays_admitted():
    instance = next(
        i
        for i in conv_instances.catalog_instances(ARCH, "fwd")
        if i.algorithm == "implicit_gemm"
    )
    small = conv_instances.smallest_shapes(instance)[-1]
    shape = ab.default_shape(instance, conv_instances)
    assert shape == ab.default_shape(instance, conv_instances)
    assert conv_instances.admits(instance, shape)[0]
    # The filter geometry is the instance's own; only extents grew.
    assert (shape.Y, shape.X, shape.stride_h, shape.pad_h) == (
        small.Y,
        small.X,
        small.stride_h,
        small.pad_h,
    )
    assert shape.Y * shape.X * shape.cpg >= ab.MAIN_LOOP_REDUCTION
    assert ab._macs(shape) >= ab.TARGET_MACS > ab._macs(small)


def test_default_ab_shape_stops_where_the_instance_refuses():
    """Growth keeps only admitted steps: an instance that admits nothing
    larger is timed on its smallest shape."""
    instance = conv_instances.catalog_instances(ARCH, "fwd")[0]
    small = conv_instances.smallest_shapes(instance)[-1]

    class Frozen:
        smallest_shapes = staticmethod(conv_instances.smallest_shapes)

        @staticmethod
        def admits(_instance, shape):
            return shape == small, "frozen"

    assert ab.default_shape(instance, Frozen) == small


def test_exported_kernargs_name_their_buffers():
    bases = {"x": ab._SENTINEL_BASE + ab._SENTINEL_SPAN, "y": ab._SENTINEL_BASE * 2}
    assert ab._spell(bases["x"] + 48, bases) == {"ptr": "x", "offset": 48}
    assert ab._spell(4096, bases) == 4096
    plan = {
        "instance": "i",
        "label": "l",
        "arch": ARCH,
        "shape": {"N": 1},
        "inputs": ["x", "w"],
        "output": {"name": "y", "dtype": "fp16", "shape": [1]},
    }
    assert ab._same_plan(plan, dict(plan)) == ""
    assert "shape differs" in ab._same_plan(plan, {**plan, "shape": {"N": 2}})


def _checks(**sha):
    """check_pre / check_post records whose outputs hash as given
    (``head_pre="a"``...)."""
    return tuple(
        {
            label: {"pass": True, "output_sha256": sha.get(f"{label}_{stage}", "a")}
            for label in ("base", "head", "control")
        }
        for stage in ("pre", "post")
    )


def test_ab_gate_is_bitwise_when_the_code_is_the_same():
    assert ab.bitwise_gate(*_checks(), same_code=True)[0]
    # Same kernels, another output: the head did not run what the base ran.
    assert not ab.bitwise_gate(*_checks(head_post="b"), same_code=True)[0]
    assert not ab.bitwise_gate(*_checks(head_pre="b", head_post="b"), True)[0]
    # A change of code may change the bits; the reference check gates it.
    assert ab.bitwise_gate(*_checks(head_pre="b", head_post="b"), False)[0]
    # A base that does not repeat its own bits cannot demand them of the head.
    passed, found = ab.bitwise_gate(*_checks(control_post="c"), same_code=True)
    assert passed and "not deterministic" in found


def test_ab_reports_how_far_the_head_output_is_from_the_base():
    base = np.array([[2.0, -4.0], [1.0, 1.0]])
    assert ab.mutual_difference(base, base) == {
        "max_relative": 0.0,
        "mean_relative": 0.0,
    }
    diff = ab.mutual_difference(base + np.array([[0.0, 0.4], [0.0, 0.0]]), base)
    assert diff["max_relative"] == pytest.approx(0.1)
    assert diff["mean_relative"] == pytest.approx(0.1 / 2.0)


# ---------------------------------------------------------------------
# Base worktree
# ---------------------------------------------------------------------


def _git(cwd, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


@pytest.fixture
def tiny_repo(tmp_path, monkeypatch):
    """A one-commit repository with the rocke layout, as this package's
    tree, and a private temporary directory for the base worktrees."""
    if shutil.which("git") is None:
        pytest.skip("needs git")
    repo = tmp_path / "repo"
    rocke = repo / "rocke"
    (rocke / "platform" / "python" / "rocke").mkdir(parents=True)
    (rocke / "library" / "kernels").mkdir(parents=True)
    (rocke / "library" / "kernels" / "__init__.py").write_text("")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(export, "rocke_root_of", lambda path=None: rocke.resolve())
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    return repo, temp


def _registered(repo):
    return [
        Path(line.split(" ", 1)[1]).resolve()
        for line in _git(repo, "worktree", "list", "--porcelain").splitlines()
        if line.startswith("worktree ")
    ]


def test_base_worktree_removes_a_worktree_left_locked(tiny_repo):
    """An interrupted ``git worktree add`` leaves the worktree locked; the
    base worktree is unregistered and deleted all the same."""
    repo, temp = tiny_repo
    with export.base_worktree("HEAD") as tree:
        assert (tree / "library" / "kernels").is_dir()
        checkout = tree.parent
        _git(repo, "worktree", "lock", "--reason", "initializing", str(checkout))
    assert _registered(repo) == [repo.resolve()]
    assert list(temp.iterdir()) == []


def test_base_worktree_is_removed_when_the_tool_is_terminated(tiny_repo):
    """SIGTERM inside the block still removes the worktree, and the
    process's own SIGTERM handler is back afterwards."""
    repo, temp = tiny_repo
    seen = []

    def outer(signum, _frame):
        seen.append(signum)

    previous = signal.signal(signal.SIGTERM, outer)
    try:
        with pytest.raises(SystemExit), export.base_worktree("HEAD"):
            signal.raise_signal(signal.SIGTERM)
        assert signal.getsignal(signal.SIGTERM) is outer
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert seen == []
    assert _registered(repo) == [repo.resolve()]
    assert list(temp.iterdir()) == []


def test_base_worktree_lets_git_finish_adding_when_interrupted(tiny_repo, monkeypatch):
    """An interrupt while git adds the worktree waits for git instead of
    killing it (its checkout would go on writing into the directory being
    deleted), then removes the worktree and raises."""
    repo, temp = tiny_repo
    killed = []

    class Interrupted(subprocess.Popen):
        def __init__(self, args, *rest, **kwargs):
            super().__init__(args, *rest, **kwargs)
            self.interrupt = "add" in args

        def _first_wait(self):
            if self.interrupt:
                self.interrupt = False
                raise KeyboardInterrupt

        def wait(self, timeout=None):
            self._first_wait()
            return super().wait(timeout)

        def communicate(self, *args, **kwargs):
            self._first_wait()
            return super().communicate(*args, **kwargs)

        def kill(self):
            killed.append(self.args)
            super().kill()

    monkeypatch.setattr(subprocess, "Popen", Interrupted)
    with pytest.raises(KeyboardInterrupt), export.base_worktree("HEAD"):
        pytest.fail("the block ran although adding the worktree was interrupted")
    assert killed == []
    assert _registered(repo) == [repo.resolve()]
    assert list(temp.iterdir()) == []


# ---------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------


def test_command_line_shapes():
    parser = build_parser()
    args = parser.parse_args(
        ["run", "--block", "tile_load", "--base", "HEAD~1", "-o", "out"]
    )
    assert args.block == ["tile_load"] and args.base == "HEAD~1"
    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--base", "x", "--base-tree", "y", "-o", "out"])
    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--block", "no_such_block", "-o", "out"])
    args = parser.parse_args(["diff", "a", "b"])
    assert str(args.base_dir) == "a" and str(args.head_dir) == "b"
    args = parser.parse_args(
        [
            "ab",
            "--instance",
            "gfx950/fwd/implicit_gemm/fp16/0",
            "--base",
            "R",
            "-o",
            "o",
        ]
    )
    assert args.head is None and args.shape is None and args.rounds >= stats.MIN_ROUNDS
    with pytest.raises(SystemExit):
        parser.parse_args(["ab", "--instance", "x", "-o", "o"])


class _HostArm:
    """An A/B arm whose "device" output is ``values`` (no GPU): what
    ``ab._gate`` reads back after its launch."""

    def __init__(self, label, manifest, values):
        import ctypes
        from types import SimpleNamespace

        from rocke.numeric import storage

        host = np.ascontiguousarray(storage.encode(values, manifest["output"]["dtype"]))
        self.label, self.manifest = label, manifest
        self.ptrs = {manifest["output"]["name"]: 0}
        self._rt = SimpleNamespace(
            sync=lambda: None,
            memcpy_d2h=lambda dst, ptr, n: ctypes.memmove(dst, host.ctypes.data, n),
        )

    def reset(self, poison):
        pass

    def launch_fn(self):
        return lambda: None


def _exported(inst, shape):
    """The manifest fields of ``inst`` on ``shape`` that the gate reads, as
    the export writes them, and its built kernel."""
    built = conv_instances.build(inst, shape)
    plan = built.plan
    out = conv_instances.output_buffer(built)
    manifest = {
        "direction": inst.direction,
        "dtype": inst.dtype,
        "output": {
            "name": out,
            "dtype": conv_instances.output_dtype(built),
            "shape": list(ab._operand_shapes(shape)[out]),
        },
        "zeroed": sorted(set(plan.zero_outputs) | set(plan.zero_workspaces)),
        "split_k": plan.split_k,
    }
    return manifest, built


def test_ab_gate_holds_every_element_to_its_bound():
    # An output 1% off everywhere is within the peak-relative 5e-2 the gate
    # used to apply; the per-element bound of the arm's plan fails it.
    inst = next(
        i
        for i in conv_instances.instances()
        if i.id.startswith("gfx950/fwd/implicit_gemm/bf16/")
    )
    shape = conv_instances.smallest_shape(inst)
    manifest, built = _exported(inst, shape)
    inputs = conv_instances.make_inputs(inst, shape)
    ref = conv_instances.reference(inst, shape, inputs)
    bound = ab.arm_bound(manifest, conv_instances, shape, inputs, ref)
    # The bound read from the manifest is the harness's on the real plan.
    np.testing.assert_array_equal(bound, conv_instances.error_bound(built, inputs, ref))
    good = ab._gate(_HostArm("head", manifest, ref), conv_instances, ref, bound)
    assert good["pass"] and good["judged"] == "per-element bound"
    off = ab._gate(_HostArm("head", manifest, 1.01 * ref), conv_instances, ref, bound)
    assert not off["pass"] and "over their error bound" in off["why"]
    loose = ab._gate(_HostArm("head", manifest, 1.01 * ref), conv_instances, ref, None)
    assert loose["pass"] and loose["judged"] == "peak-relative"


def test_an_export_says_the_cpp_fallbacks_once(tmp_path, monkeypatch, capsys):
    # Without the C++ engine every kernel falls back: one note, not a
    # warning per kernel before the table.
    from rocke.core import backend

    monkeypatch.delenv("ROCKE_CPP_QUIET_FALLBACK", raising=False)

    def export_one(definition, config, arch, role, kind, *_):
        backend._record_fallback(f"{kind}_{role}", "BackendError: no C++ engine")
        return {"block": definition.name, "role": role, "status": "ok"}

    monkeypatch.setattr(export, "_export_one", export_one)
    manifest = export.export_arms(
        DEFAULT_CONFIGS[:1], ["tile_load", "mfma_inner"], "gfx950", tmp_path
    )
    shown = capsys.readouterr().err.splitlines()
    assert len(shown) == 1 and "fell back" not in shown[0]
    assert shown[0].startswith("conv_blocks: 4 of the 4 kernels were lowered by")
    assert "the first reason: BackendError: no C++ engine" in shown[0]
    assert manifest["cpp_fallbacks"]["count"] == 4
    assert "ROCKE_CPP_QUIET_FALLBACK" not in os.environ
