# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit tests for adversarial suite infrastructure, subprocess relay, and naming rules."""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

_SDPA_ROOT = Path(__file__).resolve().parent.parent
_AOTRITON_DIR = _SDPA_ROOT / "aotriton"
for _p in (str(_SDPA_ROOT), str(_AOTRITON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import reconcile  # noqa: E402
import conformance_contract as contract  # noqa: E402
from adversarial import (
    _ref,
    _subprocess,
    conftest as adv_conftest,
    guard_page,
)  # noqa: E402


def test_subprocess_json_relay_forwards_records(monkeypatch):
    captured = []

    class FakePlugin:
        @staticmethod
        def record_subprocess_call(rec):
            captured.append(rec)

    monkeypatch.setitem(sys.modules, "hipdnn_aotriton_plugin", FakePlugin)

    records = [
        {
            "direction": "fwd",
            "kind": "hipdnn",
            "detail": "ENG_A",
            "ranked": ["ENG_A", "ENG_B"],
            "kernel": "kern-1",
            "candidates": {"ENG_A": 4},
        },
        {"direction": "bwd", "kind": "declined", "detail": "unsupported"},
        {"direction": "bwd", "kind": "error", "detail": "ENG_X"},
    ]

    def fake_run(
        cmd, env=None, capture_output=False, text=False, timeout=None, cwd=None
    ):
        res_idx = cmd.index("--result-json") + 1
        Path(cmd[res_idx]).write_text(json.dumps(records))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(_subprocess.subprocess, "run", fake_run)
    _subprocess.run_in_subprocess("mod:fn", fake_mode=False)
    assert captured == records


@pytest.mark.parametrize(
    "rc,stderr",
    [
        (-6, ""),
        (-11, ""),
        (134, ""),
        (139, ""),
        (1, "Memory access fault by GPU node-0 at 0xdeadbeef"),
        (
            1,
            "torch.AcceleratorError: CUDA error: an illegal memory access was encountered",
        ),
        (1, "Search for `hipErrorIllegalAddress' in docs"),
        (
            1,
            "torch.AcceleratorError: CUDA error: unspecified launch failure",
        ),
        (1, "Search for `hipErrorLaunchFailure' in docs"),
    ],
)
def test_subprocess_fault_classification(monkeypatch, rc, stderr):
    def fake_run(
        cmd, env=None, capture_output=False, text=False, timeout=None, cwd=None
    ):
        return subprocess.CompletedProcess(cmd, rc, stdout="", stderr=stderr)

    monkeypatch.setattr(_subprocess.subprocess, "run", fake_run)
    with pytest.raises(AssertionError, match="GPU memory access fault"):
        _subprocess.run_in_subprocess("mod:fn", fake_mode=False)


def test_subprocess_timeout_classification(monkeypatch):
    def fake_run(
        cmd, env=None, capture_output=False, text=False, timeout=None, cwd=None
    ):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout or 120)

    monkeypatch.setattr(_subprocess.subprocess, "run", fake_run)
    with pytest.raises(AssertionError, match="timed out"):
        _subprocess.run_in_subprocess("mod:fn", fake_mode=False, timeout=5)


def test_subprocess_decline_classification(monkeypatch):
    records = [{"direction": "bwd", "kind": "declined", "detail": "unsupported shape"}]

    def fake_run(
        cmd, env=None, capture_output=False, text=False, timeout=None, cwd=None
    ):
        res_idx = cmd.index("--result-json") + 1
        Path(cmd[res_idx]).write_text(json.dumps(records))
        return subprocess.CompletedProcess(
            cmd, _subprocess.DECLINE_EXIT_CODE, stdout="", stderr=""
        )

    monkeypatch.setattr(_subprocess.subprocess, "run", fake_run)
    with pytest.raises(
        pytest.skip.Exception, match=r"^declined: bwd unsupported shape$"
    ):
        _subprocess.run_in_subprocess("mod:fn", fake_mode=False)


def test_guard_page_fake_mode_never_loads_libamdhip64(monkeypatch):
    cdll_calls = []

    def fail_cdll(name, *args, **kwargs):
        cdll_calls.append(name)
        raise AssertionError(f"unexpected ctypes.CDLL({name!r}) in fake/CPU mode")

    monkeypatch.setattr(ctypes, "CDLL", fail_cdll)
    monkeypatch.setattr(guard_page, "_HIP_LIB", None)

    t = torch.arange(8, dtype=torch.float32)
    copied = guard_page.fake_guarded_copy(t)
    assert torch.equal(copied, t)
    assert cdll_calls == []


def test_adversarial_filename_convention_and_directions():
    adv_dir = _SDPA_ROOT / "adversarial"
    modules = sorted(p.name for p in adv_dir.glob("test_*.py"))
    fwd = [m for m in modules if m.startswith("test_fwd_")]
    bwd = [m for m in modules if m.startswith("test_bwd_")]

    assert len(modules) == 11, f"expected 11 adversarial modules, found {modules}"
    assert len(fwd) == 5, f"expected 5 test_fwd_*.py modules, found {fwd}"
    assert len(bwd) == 6, f"expected 6 test_bwd_*.py modules, found {bwd}"
    assert set(modules) == set(fwd) | set(
        bwd
    ), f"every adversarial/test_*.py must start with test_fwd_ or test_bwd_: {modules}"

    for m in fwd:
        assert reconcile.direction_of(f"adversarial/{m}::test_case") == "fwd"
    for m in bwd:
        assert reconcile.direction_of(f"adversarial/{m}::test_case") == "bwd"


def test_subprocess_child_env_strips_parent_vars(monkeypatch):
    for var in (
        contract.INFLIGHT_DIR_ENV,
        contract.PASS_SLUG_ENV,
        contract.REPRO_CAPTURE_ENV,
    ):
        monkeypatch.setenv(var, "/tmp/parent-val")
    env = _subprocess._child_env()
    for var in (
        contract.INFLIGHT_DIR_ENV,
        contract.PASS_SLUG_ENV,
        contract.REPRO_CAPTURE_ENV,
    ):
        assert var not in env
    assert env["HSA_DISABLE_COREDUMP_ON_EXCEPTION"] == "1"
    pp = env["PYTHONPATH"].split(os.pathsep)
    assert str(_SDPA_ROOT) in pp
    assert str(_AOTRITON_DIR) in pp


def test_subprocess_main_bind_backend_first_and_kernel_log(monkeypatch, tmp_path):
    import importlib.machinery
    import types

    import_order = []
    res_path = tmp_path / "res.json"
    mod_name = "fake_adv_entry_mod"
    fake_entry_mod = types.ModuleType(mod_name)
    fake_entry_mod.run = lambda payload: None
    monkeypatch.setitem(sys.modules, mod_name, fake_entry_mod)

    class FakeEngineDeclined(Exception):
        def __init__(self, direction, reason):
            super().__init__(reason)
            self.direction = direction
            self.reason = reason

    fake_frontend = types.ModuleType("hipdnn_frontend")
    fake_sdpa = types.ModuleType("hipdnn_sdpa")
    fake_sdpa.EngineDeclined = FakeEngineDeclined
    fake_sdpa.sdpa_fwd = lambda *a, **kw: "ENG_A"
    fake_sdpa.sdpa_bwd = lambda *a, **kw: "ENG_B"
    fake_sdpa.last_call = lambda d: None
    fake_sdpa.missing_bindings = lambda: []
    fake_sdpa.install_kernel_log = lambda: True

    fake_plugin = types.ModuleType("hipdnn_aotriton_plugin")
    fake_frontend.__spec__ = importlib.machinery.ModuleSpec("hipdnn_frontend", None)
    fake_sdpa.__spec__ = importlib.machinery.ModuleSpec("hipdnn_sdpa", None)
    fake_plugin.__spec__ = importlib.machinery.ModuleSpec(
        "hipdnn_aotriton_plugin", None
    )
    fake_plugin._mapped_backends = lambda: ["/opt/rocm/lib/libhipdnn_backend.so"]
    fake_plugin.backend_problem = lambda mapped, prefix: None

    orig_import = __import__

    def tracking_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in ("hipdnn_frontend", "hipdnn_sdpa"):
            import_order.append(name)
        return orig_import(name, globals, locals, fromlist, level)

    monkeypatch.setitem(sys.modules, "hipdnn_frontend", fake_frontend)
    monkeypatch.setitem(sys.modules, "hipdnn_sdpa", fake_sdpa)
    monkeypatch.setitem(sys.modules, "hipdnn_aotriton_plugin", fake_plugin)
    monkeypatch.setenv(contract.PREFIX_ENV, "/opt/rocm")
    monkeypatch.setenv(contract.KERNEL_LOG_ENV, "1")
    monkeypatch.setattr("builtins.__import__", tracking_import)

    rc = _subprocess._main(
        ["--entry", f"{mod_name}:run", "--result-json", str(res_path)]
    )
    assert rc == 0
    assert import_order[:2] == ["hipdnn_frontend", "hipdnn_sdpa"]

    # KERNEL_LOG_ENV=1 failure raises RuntimeError
    fake_sdpa.install_kernel_log = lambda: False
    with pytest.raises(RuntimeError, match="install_kernel_log"):
        _subprocess._main(
            ["--entry", f"{mod_name}:run", "--result-json", str(res_path)]
        )
    fake_sdpa.install_kernel_log = lambda: True

    # backend_problem raises RuntimeError
    fake_plugin.backend_problem = lambda mapped, prefix: "wrong prefix"
    with pytest.raises(RuntimeError, match="wrong prefix"):
        _subprocess._main(
            ["--entry", f"{mod_name}:run", "--result-json", str(res_path)]
        )
    fake_plugin.backend_problem = lambda mapped, prefix: None

    # missing_bindings raises RuntimeError
    fake_sdpa.missing_bindings = lambda: ["sdpa_missing"]
    with pytest.raises(RuntimeError, match="sdpa_missing"):
        _subprocess._main(
            ["--entry", f"{mod_name}:run", "--result-json", str(res_path)]
        )


def test_subprocess_child_wrappers_pinning_and_reference_pin(monkeypatch, tmp_path):
    import types

    class FakeEngineDeclined(Exception):
        def __init__(self, direction, reason):
            super().__init__(reason)
            self.direction = direction
            self.reason = reason

    seen_engines = []
    fake_sdpa = types.ModuleType("hipdnn_sdpa")
    fake_sdpa.EngineDeclined = FakeEngineDeclined
    fake_sdpa.sdpa_fwd = lambda *a, engine=None, **kw: (
        seen_engines.append(engine),
        engine or "AUTO",
    )[1]
    fake_sdpa.sdpa_bwd = lambda *a, engine=None, **kw: engine or "AUTO_BWD"
    fake_sdpa.last_call = lambda d: None
    monkeypatch.setitem(sys.modules, "hipdnn_sdpa", fake_sdpa)

    records = []
    res_path = tmp_path / "wrap_res.json"
    _subprocess._install_child_wrappers(records, res_path)

    monkeypatch.setenv(contract.ENGINE_ENV["fwd"], "ENG_PIN")
    assert fake_sdpa.sdpa_fwd() == "ENG_PIN"
    assert seen_engines == ["ENG_PIN"]
    assert records[-1]["kind"] == "hipdnn"
    assert records[-1]["detail"] == "ENG_PIN"

    monkeypatch.setenv(contract.ENGINE_ENV["fwd"], contract.REFERENCE_PIN)
    with pytest.raises(FakeEngineDeclined, match="pinned reference"):
        fake_sdpa.sdpa_fwd()
    assert records[-1] == {
        "direction": "fwd",
        "kind": "declined",
        "detail": "pinned reference",
    }


def test_band_keep_sem005_and_unbounded_right():
    with pytest.raises(ValueError, match="SEM-005"):
        _ref.band_keep(_ref.Mask(alignment="tl", left=0, right=-1), 4, 4, "cpu")

    keep_neg1 = _ref.band_keep(
        _ref.Mask(alignment="tl", left=None, right=-1), 4, 4, "cpu"
    )
    keep_none = _ref.band_keep(
        _ref.Mask(alignment="tl", left=None, right=None), 4, 4, "cpu"
    )
    assert torch.equal(keep_neg1, torch.ones((4, 4), dtype=torch.bool))
    assert torch.equal(keep_neg1, keep_none)

    keep_left_neg1 = _ref.band_keep(
        _ref.Mask(alignment="tl", left=-1, right=0), 4, 4, "cpu"
    )
    keep_left_none = _ref.band_keep(
        _ref.Mask(alignment="tl", left=None, right=0), 4, 4, "cpu"
    )
    assert torch.equal(keep_left_neg1, keep_left_none)

    with pytest.raises(ValueError, match="mask.left=-2"):
        _ref.band_keep(_ref.Mask(alignment="tl", left=-2, right=0), 4, 4, "cpu")
    with pytest.raises(ValueError, match="mask.right=-2"):
        _ref.band_keep(_ref.Mask(alignment="tl", left=None, right=-2), 4, 4, "cpu")


@pytest.mark.parametrize(
    "initial_records,expected_detail",
    [
        ([{"direction": "bwd", "kind": "hipdnn", "detail": ""}], "crash_eng_bwd"),
        (
            [{"direction": "bwd", "kind": "hipdnn", "detail": "pinned_bwd"}],
            "pinned_bwd",
        ),
        ([], "crash_eng_bwd"),
    ],
)
def test_subprocess_inflight_marker_backfill_on_crash(
    monkeypatch, initial_records, expected_detail
):
    relayed = []
    monkeypatch.setattr(_subprocess, "relay_records", relayed.extend)

    def fake_run(cmd, env, capture_output, text, timeout, cwd):
        res_idx = cmd.index("--result-json") + 1
        Path(cmd[res_idx]).write_text(json.dumps(initial_records))
        inflight_dir = Path(env[contract.INFLIGHT_DIR_ENV])
        (inflight_dir / "main.json").write_text(
            json.dumps(
                {
                    "direction": "bwd",
                    "engine": "crash_eng_bwd",
                    "bwd_engines": ["crash_eng_bwd", "fallback_eng"],
                    "kernel": "kernel_abc",
                }
            )
        )
        return _subprocess.subprocess.CompletedProcess(cmd, -11, "", "SIGSEGV")

    monkeypatch.setattr(_subprocess.subprocess, "run", fake_run)
    with pytest.raises(AssertionError, match="GPU memory access fault"):
        _subprocess.run_in_subprocess("mod:fn", fake_mode=False)

    assert len(relayed) == 1
    assert relayed[0] == {
        "direction": "bwd",
        "kind": "hipdnn",
        "detail": expected_detail,
        "ranked": ["crash_eng_bwd", "fallback_eng"],
        "kernel": "kernel_abc",
    }


def test_subprocess_decline_does_not_backfill_from_inflight_marker(monkeypatch):
    relayed = []
    monkeypatch.setattr(_subprocess, "relay_records", relayed.extend)

    def fake_run(cmd, env, capture_output, text, timeout, cwd):
        res_idx = cmd.index("--result-json") + 1
        Path(cmd[res_idx]).write_text(
            json.dumps(
                [
                    {
                        "direction": "bwd",
                        "kind": "declined",
                        "detail": "unsupported shape",
                    }
                ]
            )
        )
        inflight_dir = Path(env[contract.INFLIGHT_DIR_ENV])
        (inflight_dir / "main.json").write_text(
            json.dumps(
                {
                    "direction": "bwd",
                    "engine": "stale_eng",
                    "bwd_engines": ["stale_eng"],
                    "kernel": "stale_kern",
                }
            )
        )
        return _subprocess.subprocess.CompletedProcess(
            cmd, _subprocess.DECLINE_EXIT_CODE, "", ""
        )

    monkeypatch.setattr(_subprocess.subprocess, "run", fake_run)
    with pytest.raises(pytest.skip.Exception, match="declined: bwd unsupported shape"):
        _subprocess.run_in_subprocess("mod:fn", fake_mode=False)

    assert relayed == [
        {"direction": "bwd", "kind": "declined", "detail": "unsupported shape"}
    ]


def test_assert_fwd_matches_ref_detects_corrupted_output():
    torch.manual_seed(0)
    q = torch.randn((1, 2, 8, 16), dtype=torch.float16)
    k = torch.randn((1, 2, 8, 16), dtype=torch.float16)
    v = torch.randn((1, 2, 8, 16), dtype=torch.float16)
    scale = 1.0 / (16**0.5)
    o, lse = _ref.reference_attention(q, k, v, scale)
    o_fp16 = o.to(torch.float16)
    stats = lse[..., None]

    _ref.assert_fwd_matches_ref(q, k, v, o=o_fp16, stats=stats, scale=scale)

    corrupt_o = o_fp16.clone()
    corrupt_o[0, 0, 0, 0] += 1.0
    with pytest.raises(AssertionError):
        _ref.assert_fwd_matches_ref(q, k, v, o=corrupt_o, stats=stats, scale=scale)


def test_load_hip_initializes_torch_cuda_and_uses_mapped_libamdhip64(monkeypatch):
    import builtins
    import io
    from unittest.mock import MagicMock

    events = []
    mapped_path = (
        "/opt/venv/lib/python3.11/site-packages/_rocm_sdk_core/lib/libamdhip64.so"
    )
    fake_maps = (
        "7f0000000000-7f0000001000 r-xp 00000000 08:01 123 /usr/lib/libc.so.6\n"
        f"7f0000100000-7f0000200000 r-xp 00000000 08:01 456 {mapped_path}\n"
    )
    real_open = builtins.open

    def fake_open(path, *args, **kwargs):
        if path == "/proc/self/maps":
            events.append("open_maps")
            return io.StringIO(fake_maps)
        return real_open(path, *args, **kwargs)

    def fake_cuda_init():
        events.append("cuda_init")

    cdll_calls = []
    fake_lib = MagicMock()

    def fake_cdll(name, *args, **kwargs):
        events.append(("cdll", name))
        cdll_calls.append(name)
        return fake_lib

    monkeypatch.setattr(builtins, "open", fake_open)
    monkeypatch.setattr(torch.cuda, "init", fake_cuda_init)
    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)
    monkeypatch.setattr(guard_page, "_HIP_LIB", None)

    lib = guard_page._load_hip()

    assert lib is fake_lib
    assert guard_page._HIP_LIB is fake_lib
    assert cdll_calls == [mapped_path]
    assert events == ["cuda_init", "open_maps", ("cdll", mapped_path)]


def test_subprocess_direction_synthesizes_error_on_pre_call_failure_and_timeout(
    monkeypatch,
):
    with pytest.raises(ValueError, match="direction"):
        _subprocess.run_in_subprocess("mod:fn", direction="invalid")

    relayed = []
    monkeypatch.setattr(_subprocess, "relay_records", relayed.extend)
    monkeypatch.setattr(
        _subprocess.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 1, "", "boom"),
    )
    with pytest.raises(AssertionError, match="failed"):
        _subprocess.run_in_subprocess("mod:fn", fake_mode=False, direction="bwd")
    assert relayed == [{"direction": "bwd", "kind": "error", "detail": ""}]

    relayed.clear()

    def raise_timeout(*a, **kw):
        raise subprocess.TimeoutExpired(a[0], 5)

    monkeypatch.setattr(_subprocess.subprocess, "run", raise_timeout)
    with pytest.raises(AssertionError, match="timed out"):
        _subprocess.run_in_subprocess(
            "mod:fn", fake_mode=False, timeout=5, direction="bwd"
        )
    assert relayed == [{"direction": "bwd", "kind": "error", "detail": ""}]


def test_subprocess_inflight_marker_pin_direction_fallback(monkeypatch):
    relayed = []
    monkeypatch.setattr(_subprocess, "relay_records", relayed.extend)

    def fake_run(cmd, env, **kwargs):
        inflight = Path(env[contract.INFLIGHT_DIR_ENV]) / "main"
        inflight.mkdir(parents=True, exist_ok=True)
        (inflight / "main.json").write_text(
            json.dumps({"direction": "bwd", "pin_bwd": "PINNED_ENG", "stage": "plan"})
        )
        return subprocess.CompletedProcess(cmd, -11, "", "")

    monkeypatch.setattr(_subprocess.subprocess, "run", fake_run)
    with pytest.raises(AssertionError, match="GPU memory access fault"):
        _subprocess.run_in_subprocess("mod:fn", fake_mode=False, direction="bwd")
    assert relayed == [{"direction": "bwd", "kind": "hipdnn", "detail": "PINNED_ENG"}]


@pytest.mark.parametrize(
    ("rc", "stderr"),
    [
        (-7, ""),
        (135, ""),
        (1, "hsa_status_error_memory_fault: bad addr"),
        (1, "HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION"),
        (1, "page not present or supervisor privilege on GPU"),
    ],
)
def test_is_fault_sigbus_and_case_insensitive_rocr_markers(rc, stderr):
    assert _subprocess.is_fault(rc, stderr) is True


def test_subprocess_pre_call_oom_raises_runtime_error_without_error_record(monkeypatch):
    relayed = []
    monkeypatch.setattr(_subprocess, "relay_records", relayed.extend)
    monkeypatch.setattr(
        _subprocess.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(
            a[0], 1, "", "torch.OutOfMemoryError: HIP out of memory"
        ),
    )
    with pytest.raises(RuntimeError, match="hipErrorOutOfMemory"):
        _subprocess.run_in_subprocess("mod:fn", fake_mode=False, direction="bwd")
    assert relayed == []


def test_find_loaded_libhip_deduplicates_and_prefers_torch(monkeypatch):
    import builtins
    import io

    torch_root = str(Path(torch.__file__).resolve().parent.parent)
    torch_hip = f"{torch_root}/_rocm_sdk_core/lib/libamdhip64.so.6"
    sys_hip = "/opt/rocm/lib/libamdhip64.so.6"
    other_hip = "/usr/local/lib/libamdhip64.so"

    def with_maps(lines):
        real_open = builtins.open
        monkeypatch.setattr(
            builtins,
            "open",
            lambda p, *a, **kw: (
                io.StringIO("\n".join(lines) + "\n")
                if p == "/proc/self/maps"
                else real_open(p, *a, **kw)
            ),
        )

    with_maps(
        [
            f"7f00-7f01 r-xp 0 0 0 {sys_hip}",
            f"7f01-7f02 r-xp 0 0 0 {torch_hip}",
            f"7f02-7f03 r-xp 0 0 0 {torch_hip} (deleted)",
        ]
    )
    assert guard_page._find_loaded_libhip() == os.path.realpath(torch_hip)

    with_maps(
        [
            f"7f00-7f01 r-xp 0 0 0 {sys_hip}",
            f"7f01-7f02 r-xp 0 0 0 {other_hip}",
        ]
    )
    with pytest.raises(RuntimeError, match="multiple libamdhip64.so"):
        guard_page._find_loaded_libhip()


def test_guarded_copy_16b_alignment_math(monkeypatch):
    allocs = []
    views = []

    class FakeBuf:
        def __init__(self, nbytes, *, device=None):
            allocs.append(nbytes)
            self.base_ptr = 0x10000
            self.mapped_size = max(nbytes, 4096)
            self.mapped_end = self.base_ptr + self.mapped_size

    class FakeView:
        def copy_(self, src):
            pass

    def fake_tensor_view(ptr, shape, dtype, strides_bytes, device, owner):
        views.append((ptr, shape, owner))
        return FakeView()

    monkeypatch.setattr(guard_page, "GuardedBuffer", FakeBuf)
    monkeypatch.setattr(guard_page, "_tensor_view", fake_tensor_view)

    class FakeTensor:
        is_cuda = True
        dtype = torch.float16
        device = torch.device("cpu")
        shape = (17,)

        def numel(self):
            return 17

        def element_size(self):
            return 2

        def is_contiguous(self):
            return True

    guard_page.guarded_copy(FakeTensor())
    # span_bytes = 34 -> alloc_bytes = 34 + 15 = 49, ptr aligned to 16 bytes
    assert allocs == [49]
    ptr, shape, buf = views[0]
    assert shape == (17,)
    assert ptr % 16 == 0
    assert ptr >= buf.base_ptr
    assert ptr + 34 <= buf.mapped_end

    with pytest.raises(ValueError, match="power of two"):
        guard_page.guarded_copy(FakeTensor(), align=3)


def test_assert_fwd_matches_ref_dead_rows_validation():
    # Bottom-right causal with sq=3, sk=2 -> row 0 is dead (0 visible keys).
    q = torch.randn(1, 1, 3, 4, dtype=torch.float32)
    k = torch.randn(1, 1, 2, 4, dtype=torch.float32)
    v = torch.randn(1, 1, 2, 4, dtype=torch.float32)
    mask = _ref.Mask("br", None, 0)
    ref_o, ref_lse = _ref.reference_attention(q, k, v, 0.5, mask=mask)
    ref_stats = ref_lse[..., None]

    # Valid: dead row O == 0 and stats == +inf or -inf.
    _ref.assert_fwd_matches_ref(
        q,
        k,
        v,
        o=ref_o.clone(),
        stats=ref_stats.clone(),
        scale=0.5,
        mask=mask,
        allow_dead_rows=True,
    )
    neg_inf_stats = ref_stats.clone()
    neg_inf_stats[0, 0, 0, 0] = float("-inf")
    _ref.assert_fwd_matches_ref(
        q,
        k,
        v,
        o=ref_o.clone(),
        stats=neg_inf_stats,
        scale=0.5,
        mask=mask,
        allow_dead_rows=True,
    )

    # Invalid: finite garbage in dead-row stats.
    bad_stats = ref_stats.clone()
    bad_stats[0, 0, 0, 0] = 0.0
    with pytest.raises(AssertionError, match="stats must be \\+/-inf"):
        _ref.assert_fwd_matches_ref(
            q,
            k,
            v,
            o=ref_o.clone(),
            stats=bad_stats,
            scale=0.5,
            mask=mask,
            allow_dead_rows=True,
        )

    # Invalid: non-zero dead-row O.
    bad_o = ref_o.clone()
    bad_o[0, 0, 0, 0] = 1e-3
    with pytest.raises(AssertionError, match="O non-zero on dead rows"):
        _ref.assert_fwd_matches_ref(
            q,
            k,
            v,
            o=bad_o,
            stats=ref_stats.clone(),
            scale=0.5,
            mask=mask,
            allow_dead_rows=True,
        )


def test_check_hip_oom_matches_subprocess_marker():
    with pytest.raises(RuntimeError, match="hipErrorOutOfMemory") as exc_info:
        guard_page._check_hip(2, "hipMemCreate")
    assert _subprocess._is_oom_stderr(str(exc_info.value))


# ---------------------------------------------------------------------------
# adversarial/conftest.py & adversarial/_subprocess.py:_main
# ---------------------------------------------------------------------------


def test_conftest_is_fake_mode():
    assert adv_conftest.is_fake_mode(None) is False

    class FakeConfig:
        def __init__(self, val):
            self.val = val

        def getoption(self, name, default=None):
            assert name == "fake"
            return self.val

    assert adv_conftest.is_fake_mode(FakeConfig("always-decline")) is True
    assert adv_conftest.is_fake_mode(FakeConfig("never")) is False
    assert adv_conftest.is_fake_mode(FakeConfig(None)) is False

    class BadConfig:
        def getoption(self, name, default=None):
            raise ValueError("unknown option")

    assert adv_conftest.is_fake_mode(BadConfig()) is False


def test_conftest_sdpa_device(monkeypatch):
    class FakeConfig:
        def __init__(self, fake_val):
            self._fake_val = fake_val

        def getoption(self, name, default=None):
            return self._fake_val

    class FakeRequest:
        def __init__(self, fake_val, gpu_id_val=None, lookup_error=False):
            self.config = FakeConfig(fake_val)
            self._gpu_id_val = gpu_id_val
            self._lookup_error = lookup_error

        def _get_fixturestack(self):
            return []

        def getfixturevalue(self, name):
            if self._lookup_error:
                raise pytest.FixtureLookupError(name, self)
            return self._gpu_id_val

    import inspect

    sdpa_device_fn = adv_conftest.sdpa_device.__wrapped__
    # sdpa_device must depend on vmm_guard_canary so the canary faults in a child
    # before the parent pytest worker ever opens a HIP context.
    assert "vmm_guard_canary" in inspect.signature(sdpa_device_fn).parameters

    # Fake mode returns CPU regardless of CUDA availability.
    assert sdpa_device_fn(FakeRequest("always-decline"), None) == torch.device("cpu")

    # Non-fake without CUDA skips.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(pytest.skip.Exception):
        sdpa_device_fn(FakeRequest(None), None)

    # Non-fake with CUDA and explicit gpu_id fixture.
    set_calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", set_calls.append)
    dev = sdpa_device_fn(FakeRequest(None, gpu_id_val=2), None)
    assert dev == torch.device("cuda", 2)
    assert set_calls == [2]

    # Non-fake with CUDA and missing gpu_id falls back to current_device().
    set_calls.clear()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 5)
    dev_fallback = sdpa_device_fn(FakeRequest(None, lookup_error=True), None)
    assert dev_fallback == torch.device("cuda", 5)
    assert set_calls == [5]


def test_conftest_vmm_guard_canary(monkeypatch):
    class FakeConfig:
        def __init__(self, fake_val):
            self._fake_val = fake_val

        def getoption(self, name, default=None):
            return self._fake_val

    class FakeRequest:
        def __init__(self, fake_val, gpu_id_val=None, lookup_error=False):
            self.config = FakeConfig(fake_val)
            self._gpu_id_val = gpu_id_val
            self._lookup_error = lookup_error

        def _get_fixturestack(self):
            return []

        def getfixturevalue(self, name):
            if self._lookup_error:
                raise pytest.FixtureLookupError(name, self)
            return self._gpu_id_val

    canary_fn = adv_conftest.vmm_guard_canary.__wrapped__

    # Canary must never touch torch.cuda in the parent worker process.
    def fail_parent_cuda(*args, **kwargs):
        raise AssertionError("vmm_guard_canary must not call torch.cuda in parent")

    monkeypatch.setattr(torch.cuda, "is_available", fail_parent_cuda)
    monkeypatch.setattr(torch.cuda, "current_device", fail_parent_cuda)
    monkeypatch.setattr(torch.cuda, "set_device", fail_parent_cuda)

    run_calls = []

    def fail_if_called(*args, **kwargs):
        run_calls.append((args, kwargs))
        raise AssertionError("subprocess.run should not be called")

    monkeypatch.setattr(adv_conftest.subprocess, "run", fail_if_called)
    canary_fn(FakeRequest("always-decline"))
    assert run_calls == []

    # With gpu_id fixture, passes set_device(gpu_id) and _child_env() without parent CUDA calls.
    seen_cmds = []
    seen_envs = []
    monkeypatch.setattr(
        adv_conftest,
        "_child_env",
        lambda: {"HIP_VISIBLE_DEVICES": "3", "SENTINEL": "1"},
    )

    def fake_fault_run(cmd, env, capture_output, text, timeout, cwd):
        seen_cmds.append(cmd)
        seen_envs.append(env)
        return subprocess.CompletedProcess(cmd, -11, "", "Memory access fault")

    monkeypatch.setattr(adv_conftest.subprocess, "run", fake_fault_run)
    canary_fn(FakeRequest(None, gpu_id_val=3))
    assert len(seen_cmds) == 1
    assert "torch.cuda.set_device(3)" in seen_cmds[0][-1]
    assert seen_envs[0]["HIP_VISIBLE_DEVICES"] == "3"

    # Without gpu_id fixture, resolves current_device() inside the child subprocess.
    seen_cmds.clear()
    canary_fn(FakeRequest(None, lookup_error=True))
    assert len(seen_cmds) == 1
    assert "torch.cuda.set_device(torch.cuda.current_device())" in seen_cmds[0][-1]

    # Child exit _NO_CUDA_EXIT_CODE (no GPU) returns cleanly so sdpa_device can skip.
    monkeypatch.setattr(
        adv_conftest.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, adv_conftest._NO_CUDA_EXIT_CODE, "", ""
        ),
    )
    canary_fn(FakeRequest(None, lookup_error=True))

    # Non-fault exit raises RuntimeError with stderr diagnostic.
    monkeypatch.setattr(
        adv_conftest.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", "no fault triggered"),
    )
    with pytest.raises(RuntimeError, match="failed to fault") as exc_info:
        canary_fn(FakeRequest(None, gpu_id_val=1))
    assert "no fault triggered" in str(exc_info.value)

    # TimeoutExpired with both bytes and str stdout/stderr raises RuntimeError cleanly.
    for out_val, err_val in (
        (b"bytes-out", b"bytes-err"),
        ("str-out", "str-err"),
    ):

        def fake_timeout(cmd, **kw):
            raise subprocess.TimeoutExpired(cmd, 120, output=out_val, stderr=err_val)

        monkeypatch.setattr(adv_conftest.subprocess, "run", fake_timeout)
        with pytest.raises(RuntimeError, match="timed out") as t_exc:
            canary_fn(FakeRequest(None, gpu_id_val=1))
        msg = str(t_exc.value)
        want_out = out_val.decode() if isinstance(out_val, bytes) else out_val
        want_err = err_val.decode() if isinstance(err_val, bytes) else err_val
        assert want_out in msg and want_err in msg


def test_subprocess_main_payload_device_and_decline_exit(monkeypatch, tmp_path):
    import importlib.machinery
    import types

    monkeypatch.delenv(contract.PREFIX_ENV, raising=False)
    monkeypatch.delenv(contract.KERNEL_LOG_ENV, raising=False)
    monkeypatch.delenv(contract.ENGINE_ENV["fwd"], raising=False)
    monkeypatch.delenv(contract.ENGINE_ENV["bwd"], raising=False)

    class FakeEngineDeclined(Exception):
        def __init__(self, direction, reason):
            super().__init__(reason)
            self.direction = direction
            self.reason = reason

    fake_sdpa = types.ModuleType("hipdnn_sdpa")
    fake_sdpa.__spec__ = importlib.machinery.ModuleSpec("hipdnn_sdpa", None)
    fake_sdpa.EngineDeclined = FakeEngineDeclined
    fake_sdpa.sdpa_fwd = lambda *a, **kw: "AUTO_FWD"
    fake_sdpa.sdpa_bwd = lambda *a, **kw: "AUTO_BWD"
    fake_sdpa.last_call = lambda d: None
    monkeypatch.setitem(sys.modules, "hipdnn_sdpa", fake_sdpa)

    set_device_args = []
    monkeypatch.setattr(torch.cuda, "set_device", set_device_args.append)

    received_payloads = []
    mod_name = "_fake_main_payload_mod"
    fake_mod = types.ModuleType(mod_name)

    def run_ok(payload):
        received_payloads.append(payload)

    def run_decline(payload):
        sys.modules["hipdnn_sdpa"].sdpa_bwd()

    fake_mod.run_ok = run_ok
    fake_mod.run_decline = run_decline
    monkeypatch.setitem(sys.modules, mod_name, fake_mod)

    payload_path = tmp_path / "payload.json"
    payload_path.write_text(json.dumps({"device": "cuda:1", "k": "v"}))
    res_path = tmp_path / "result.json"

    rc_ok = _subprocess._main(
        [
            "--entry",
            f"{mod_name}:run_ok",
            "--result-json",
            str(res_path),
            "--payload-json",
            str(payload_path),
        ]
    )
    assert rc_ok == 0
    assert len(set_device_args) == 1
    assert isinstance(set_device_args[0], torch.device)
    assert set_device_args[0] == torch.device("cuda:1")
    assert received_payloads == [{"device": "cuda:1", "k": "v"}]
    assert json.loads(res_path.read_text()) == []

    fake_sdpa_decline = types.ModuleType("hipdnn_sdpa")
    fake_sdpa_decline.__spec__ = importlib.machinery.ModuleSpec("hipdnn_sdpa", None)
    fake_sdpa_decline.EngineDeclined = FakeEngineDeclined
    fake_sdpa_decline.sdpa_fwd = lambda *a, **kw: "AUTO_FWD"

    def _decline_bwd(*a, **kw):
        raise FakeEngineDeclined("bwd", "unsupported")

    fake_sdpa_decline.sdpa_bwd = _decline_bwd
    fake_sdpa_decline.last_call = lambda d: None
    monkeypatch.setitem(sys.modules, "hipdnn_sdpa", fake_sdpa_decline)

    res_decline_path = tmp_path / "result_decline.json"
    rc_decline = _subprocess._main(
        [
            "--entry",
            f"{mod_name}:run_decline",
            "--result-json",
            str(res_decline_path),
            "--payload-json",
            str(payload_path),
        ]
    )
    assert rc_decline == _subprocess.DECLINE_EXIT_CODE == 86
    assert res_decline_path.exists()
    assert json.loads(res_decline_path.read_text()) == [
        {"direction": "bwd", "kind": "declined", "detail": "unsupported"}
    ]


# ---------------------------------------------------------------------------
# adversarial/guard_page.py
# ---------------------------------------------------------------------------


def _make_fake_hip_lib(*, gran=4096, dev_id=2, fail_on=None):
    calls = []

    class FakeHipLib:
        def hipGetDevice(self, dev_ptr):
            calls.append(("hipGetDevice",))
            dev_ptr._obj.value = dev_id
            return 0

        def hipMemGetAllocationGranularity(self, gran_ptr, prop_ptr, kind):
            calls.append(("hipMemGetAllocationGranularity", kind))
            gran_ptr._obj.value = gran
            return 0

        def hipMemAddressReserve(self, ptr_ptr, total_size, align, addr, flags):
            calls.append(("hipMemAddressReserve", int(total_size)))
            if fail_on == "hipMemAddressReserve":
                return 1
            ptr_ptr._obj.value = 0x200000
            return 0

        def hipMemCreate(self, handle_ptr, mapped_size, prop_ptr, flags):
            prop = prop_ptr._obj
            calls.append(
                (
                    "hipMemCreate",
                    int(mapped_size),
                    prop.location.id,
                    prop.type,
                )
            )
            if fail_on == "hipMemCreate":
                return 2
            handle_ptr._obj.value = 0xCAFE
            return 0

        def hipMemMap(self, base_ptr, mapped_size, offset, handle, flags):
            calls.append(
                (
                    "hipMemMap",
                    int(base_ptr.value),
                    int(mapped_size),
                    int(offset),
                    int(handle.value),
                    int(flags),
                )
            )
            if fail_on == "hipMemMap":
                return 1
            return 0

        def hipMemSetAccess(self, base_ptr, mapped_size, desc_ptr, count):
            desc = desc_ptr._obj
            calls.append(
                (
                    "hipMemSetAccess",
                    int(base_ptr.value),
                    int(mapped_size),
                    desc.location.id,
                    desc.flags,
                    int(count),
                )
            )
            if fail_on == "hipMemSetAccess":
                return 1
            return 0

        def hipMemUnmap(self, base_ptr, mapped_size):
            calls.append(("hipMemUnmap", int(base_ptr.value), int(mapped_size)))
            return 0

        def hipMemRelease(self, handle):
            calls.append(("hipMemRelease", int(handle.value)))
            return 0

        def hipMemAddressFree(self, base_ptr, total_size):
            calls.append(("hipMemAddressFree", int(base_ptr.value), int(total_size)))
            return 0

    return FakeHipLib(), calls


def test_guard_page_vmm_lifecycle_and_idempotent_close(monkeypatch):
    fake_lib, calls = _make_fake_hip_lib(gran=4096, dev_id=2)
    monkeypatch.setattr(guard_page, "_HIP_LIB", fake_lib)

    with guard_page.GuardedBuffer(5000, guard_pages=4, device=None) as buf:
        assert buf.mapped_size == 8192
        assert buf.base_ptr == 0x200000
        assert buf.mapped_end == 0x200000 + 8192
        assert ("hipGetDevice",) in calls
        assert ("hipMemAddressReserve", 8192 + 4 * 4096) in calls
        assert (
            "hipMemCreate",
            8192,
            2,
            guard_page._HIP_MEM_ALLOCATION_TYPE_PINNED,
        ) in calls
        assert ("hipMemMap", 0x200000, 8192, 0, 0xCAFE, 0) in calls
        assert (
            "hipMemSetAccess",
            0x200000,
            8192,
            2,
            guard_page._HIP_MEM_ACCESS_FLAGS_PROT_READ_WRITE,
            1,
        ) in calls

    close_calls = [
        c[0]
        for c in calls
        if c[0] in ("hipMemUnmap", "hipMemRelease", "hipMemAddressFree")
    ]
    assert close_calls == ["hipMemUnmap", "hipMemRelease", "hipMemAddressFree"]

    # Second close() is idempotent: zero additional HIP calls.
    before_len = len(calls)
    buf.close()
    assert len(calls) == before_len


@pytest.mark.parametrize(
    "fail_on,expected_cleanup",
    [
        ("hipMemCreate", ["hipMemAddressFree"]),
        ("hipMemMap", ["hipMemRelease", "hipMemAddressFree"]),
        ("hipMemSetAccess", ["hipMemUnmap", "hipMemRelease", "hipMemAddressFree"]),
    ],
)
def test_guard_page_partial_init_cleanup(monkeypatch, fail_on, expected_cleanup):
    fake_lib, calls = _make_fake_hip_lib(gran=4096, dev_id=1, fail_on=fail_on)
    monkeypatch.setattr(guard_page, "_HIP_LIB", fake_lib)

    with pytest.raises(RuntimeError):
        guard_page.GuardedBuffer(1024, guard_pages=2, device=torch.device("cuda", 1))

    assert not any(c[0] == "hipGetDevice" for c in calls)
    cleanup = [
        c[0]
        for c in calls
        if c[0] in ("hipMemUnmap", "hipMemRelease", "hipMemAddressFree")
    ]
    assert cleanup == expected_cleanup


def test_guard_page_guarded_copy_non_contiguous_and_input_errors(monkeypatch):
    allocs = []
    views = []

    class FakeBuf:
        def __init__(self, nbytes, *, device=None):
            allocs.append(nbytes)
            self.base_ptr = 0x10000
            self.mapped_size = max(nbytes, 4096)
            self.mapped_end = self.base_ptr + self.mapped_size

    class FakeView:
        def copy_(self, src):
            pass

    def fake_tensor_view(ptr, shape, dtype, strides_bytes, device, owner):
        views.append((ptr, shape, strides_bytes, owner))
        return FakeView()

    monkeypatch.setattr(guard_page, "GuardedBuffer", FakeBuf)
    monkeypatch.setattr(guard_page, "_tensor_view", fake_tensor_view)

    class FakeNonContigTensor:
        is_cuda = True
        dtype = torch.float16
        device = torch.device("cuda", 0)
        shape = (2, 3, 4)

        def numel(self):
            return 24

        def element_size(self):
            return 2

        def is_contiguous(self):
            return False

        def stride(self):
            return (24, 1, 6)

    guard_page.guarded_copy(FakeNonContigTensor())
    # max_offset = (2-1)*24 + (3-1)*1 + (4-1)*6 = 44 -> span_bytes = 45*2 = 90
    # 90 % 16 != 0 -> alloc_bytes = 90 + 15 = 105
    assert allocs == [105]
    ptr, shape, strides_bytes, buf = views[0]
    assert shape == (2, 3, 4)
    assert strides_bytes == (48, 2, 12)
    assert ptr == (buf.mapped_end - 90) & ~15
    assert ptr % 16 == 0
    assert ptr >= buf.base_ptr
    assert ptr + 90 <= buf.mapped_end

    # CPU tensor and empty tensor raise ValueError.
    with pytest.raises(ValueError, match="CUDA/HIP tensor"):
        guard_page.guarded_copy(torch.zeros(4, dtype=torch.float16))

    class FakeEmptyCudaTensor:
        is_cuda = True

        def numel(self):
            return 0

    with pytest.raises(ValueError, match="non-empty"):
        guard_page.guarded_copy(FakeEmptyCudaTensor())


def test_check_hip_non_oom_error():
    with pytest.raises(RuntimeError, match="hipError_t=1") as exc_info:
        guard_page._check_hip(1, "hipMemMap")
    assert "hipErrorOutOfMemory" not in str(exc_info.value)


# ---------------------------------------------------------------------------
# adversarial/_ref.py
# ---------------------------------------------------------------------------


def _autograd_attention(q, k, v, do, scale, bias=None, mask=None):
    qf = q.detach().to(torch.float32).requires_grad_(True)
    kf = k.detach().to(torch.float32).requires_grad_(True)
    vf = v.detach().to(torch.float32).requires_grad_(True)
    bf = None
    params = [qf, kf, vf]
    if bias is not None:
        bf = bias.detach().to(torch.float32).requires_grad_(True)
        params.append(bf)

    hq, hk = qf.shape[1], kf.shape[1]
    group = hq // hk
    kf_exp = kf.repeat_interleave(group, dim=1) if group > 1 else kf
    vf_exp = vf.repeat_interleave(group, dim=1) if group > 1 else vf

    scores = (qf @ kf_exp.transpose(-1, -2)) * scale
    if bf is not None:
        scores = scores + bf
    if mask is not None:
        visible = _ref.band_keep(mask, qf.shape[2], kf_exp.shape[2], q.device)
        scores = scores.masked_fill(~visible, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    o = probs @ vf_exp
    grads = torch.autograd.grad(o, params, grad_outputs=do.to(torch.float32))
    dq, dk, dv = grads[0], grads[1], grads[2]
    db = grads[3] if bf is not None else None
    return o.detach(), lse.detach(), dq.detach(), dk.detach(), dv.detach(), db


@pytest.mark.parametrize("hq,hk", [(2, 2), (4, 2)])
@pytest.mark.parametrize(
    "bias_shape",
    [None, (), (5,), (3, 5), "hq_3_5", (1, 3, 1), (2, 1, 3, 5)],
)
def test_manual_fp32_attention_fwd_bwd_mha_gqa_and_broadcast_biases(hq, hk, bias_shape):
    torch.manual_seed(17)
    b, sq, sk, d = 2, 3, 5, 4
    resolved_shape = (hq, sq, sk) if bias_shape == "hq_3_5" else bias_shape
    q = torch.randn(b, hq, sq, d, dtype=torch.float32)
    k = torch.randn(b, hk, sk, d, dtype=torch.float32)
    v = torch.randn(b, hk, sk, d, dtype=torch.float32)
    do = torch.randn(b, hq, sq, d, dtype=torch.float32)
    bias = (
        torch.randn(resolved_shape, dtype=torch.float32)
        if resolved_shape is not None
        else None
    )
    scale = 0.5

    o, lse, dq, dk, dv, db = _ref.manual_fp32_attention_fwd_bwd(
        q, k, v, do, scale, bias=bias
    )
    ref_o, ref_lse, ref_dq, ref_dk, ref_dv, ref_db = _autograd_attention(
        q, k, v, do, scale, bias=bias
    )

    assert dk.shape == (b, hk, sk, d)
    assert dv.shape == (b, hk, sk, d)
    torch.testing.assert_close(o, ref_o, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(lse, ref_lse, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dq, ref_dq, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dk, ref_dk, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dv, ref_dv, atol=1e-5, rtol=1e-5)
    if bias is None:
        assert db is None
    else:
        assert db is not None and db.shape == bias.shape
        torch.testing.assert_close(db, ref_db, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("hq,hk", [(2, 2), (4, 2)])
def test_manual_fp32_attention_fwd_bwd_rejects_5d_bias(hq, hk):
    q = torch.randn(1, hq, 2, 4, dtype=torch.float32)
    k = torch.randn(1, hk, 2, 4, dtype=torch.float32)
    v = torch.randn(1, hk, 2, 4, dtype=torch.float32)
    do = torch.randn(1, hq, 2, 4, dtype=torch.float32)
    bias_5d = torch.zeros(1, 1, 1, 2, 2, dtype=torch.float32)
    with pytest.raises(ValueError, match="at most 4 dimensions"):
        _ref.manual_fp32_attention_fwd_bwd(q, k, v, do, 0.5, bias=bias_5d)


def test_manual_fp32_attention_fwd_bwd_dead_rows():
    torch.manual_seed(23)
    # 1. Partial dead rows via bottom-right causal (Sq=5, Sk=3 -> rows 0, 1 dead).
    q = torch.randn(1, 2, 5, 4, dtype=torch.float32)
    k = torch.randn(1, 2, 3, 4, dtype=torch.float32)
    v = torch.randn(1, 2, 3, 4, dtype=torch.float32)
    do = torch.randn(1, 2, 5, 4, dtype=torch.float32)
    mask = _ref.Mask("br", None, 0)

    o, lse, dq, dk, dv, db = _ref.manual_fp32_attention_fwd_bwd(
        q, k, v, do, 0.5, mask=mask
    )
    assert db is None
    assert torch.isfinite(o).all()
    assert torch.isfinite(dq).all()
    assert torch.isfinite(dk).all()
    assert torch.isfinite(dv).all()
    assert torch.all(o[:, :, :2, :] == 0)
    assert torch.all(lse[:, :, :2] == float("inf"))
    assert torch.all(dq[:, :, :2, :] == 0)
    assert torch.isfinite(lse[:, :, 2:]).all()

    # Live slice matches autograd on the live rows (bottom-right causal on last 3 rows == tl causal).
    live_o, live_lse, live_dq, live_dk, live_dv, _ = _autograd_attention(
        q[:, :, 2:, :], k, v, do[:, :, 2:, :], 0.5, mask=_ref.Mask("tl", None, 0)
    )
    torch.testing.assert_close(o[:, :, 2:, :], live_o, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(lse[:, :, 2:], live_lse, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dq[:, :, 2:, :], live_dq, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dk, live_dk, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dv, live_dv, atol=1e-5, rtol=1e-5)

    # 2. Partial dead rows via -inf bias on row 0.
    q2 = torch.randn(1, 2, 3, 4, dtype=torch.float32)
    k2 = torch.randn(1, 2, 4, 4, dtype=torch.float32)
    v2 = torch.randn(1, 2, 4, 4, dtype=torch.float32)
    do2 = torch.randn(1, 2, 3, 4, dtype=torch.float32)
    bias2 = torch.zeros(1, 2, 3, 4, dtype=torch.float32)
    bias2[:, :, 0, :] = float("-inf")
    o2, lse2, dq2, dk2, dv2, db2 = _ref.manual_fp32_attention_fwd_bwd(
        q2, k2, v2, do2, 0.5, bias=bias2
    )
    assert db2 is not None and torch.isfinite(db2).all()
    assert torch.all(o2[:, :, 0, :] == 0)
    assert torch.all(lse2[:, :, 0] == float("inf"))
    assert torch.all(dq2[:, :, 0, :] == 0)
    assert torch.all(db2[:, :, 0, :] == 0)
    assert torch.isfinite(lse2[:, :, 1:]).all()

    live2 = _autograd_attention(
        q2[:, :, 1:, :], k2, v2, do2[:, :, 1:, :], 0.5, bias=bias2[:, :, 1:, :]
    )
    torch.testing.assert_close(o2[:, :, 1:, :], live2[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(lse2[:, :, 1:], live2[1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dq2[:, :, 1:, :], live2[2], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dk2, live2[3], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dv2, live2[4], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(db2[:, :, 1:, :], live2[5], atol=1e-5, rtol=1e-5)

    # 3. Wholly-dead plane.
    bias_all_dead = torch.full((1, 2, 3, 4), float("-inf"), dtype=torch.float32)
    o3, lse3, dq3, dk3, dv3, db3 = _ref.manual_fp32_attention_fwd_bwd(
        q2, k2, v2, do2, 0.5, bias=bias_all_dead
    )
    assert torch.all(o3 == 0)
    assert torch.all(lse3 == float("inf"))
    assert torch.all(dq3 == 0)
    assert torch.all(dk3 == 0)
    assert torch.all(dv3 == 0)
    assert db3 is not None and torch.all(db3 == 0)


def test_reference_forward_into_dense_and_varlen():
    torch.manual_seed(31)
    # Dense with <4-D and 4-D bias.
    q = torch.randn(2, 2, 3, 4, dtype=torch.float32)
    k = torch.randn(2, 2, 4, 4, dtype=torch.float32)
    v = torch.randn(2, 2, 4, 4, dtype=torch.float32)
    for bias in (
        torch.randn(3, 4, dtype=torch.float32),
        torch.randn(2, 1, 3, 4, dtype=torch.float32),
    ):
        o = torch.empty_like(q)
        stats = torch.empty(2, 2, 3, 1, dtype=torch.float32)
        _ref.reference_forward_into(q, k, v, o=o, stats=stats, scale=0.5, bias=bias)
        ref_o, ref_lse = _ref.reference_attention(q, k, v, 0.5, bias=bias)
        torch.testing.assert_close(o, ref_o, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(stats, ref_lse[..., None], atol=1e-6, rtol=1e-6)

    # Padded varlen (pos_q=None, pos_kv=None).
    seq_q = torch.tensor([2, 3], dtype=torch.int32)
    seq_k = torch.tensor([3, 2], dtype=torch.int32)
    padded_varlen = _ref._FallbackVarlen(
        seq_len_q=seq_q,
        seq_len_kv=seq_k,
        pos_q=None,
        pos_kv=None,
        max_sq=3,
        max_sk=4,
    )
    for bias in (
        torch.randn(3, 4, dtype=torch.float32),
        torch.randn(2, 1, 3, 4, dtype=torch.float32),
    ):
        o_pad = torch.zeros_like(q)
        stats_pad = torch.zeros(2, 2, 3, 1, dtype=torch.float32)
        _ref.reference_forward_into(
            q,
            k,
            v,
            o=o_pad,
            stats=stats_pad,
            scale=0.5,
            bias=bias,
            varlen=padded_varlen,
        )
        for z, (sq, sk) in enumerate(zip(seq_q.tolist(), seq_k.tolist())):
            bz = bias[:sq, :sk] if bias.ndim == 2 else bias[z : z + 1, :, :sq, :sk]
            ro, rlse = _ref.reference_attention(
                q[z : z + 1, :, :sq],
                k[z : z + 1, :, :sk],
                v[z : z + 1, :, :sk],
                0.5,
                bias=bz,
            )
            torch.testing.assert_close(
                o_pad[z : z + 1, :, :sq], ro, atol=1e-6, rtol=1e-6
            )
            torch.testing.assert_close(
                stats_pad[z : z + 1, :, :sq], rlse[..., None], atol=1e-6, rtol=1e-6
            )

    # Packed varlen (pos_q / pos_kv set).
    total_q, total_k = 5, 5
    q_pack = torch.randn(1, 2, total_q, 4, dtype=torch.float32)
    k_pack = torch.randn(1, 2, total_k, 4, dtype=torch.float32)
    v_pack = torch.randn(1, 2, total_k, 4, dtype=torch.float32)
    pos_q = torch.tensor([0, 2], dtype=torch.int32)
    pos_k = torch.tensor([0, 3], dtype=torch.int32)
    packed_varlen = _ref._FallbackVarlen(
        seq_len_q=seq_q,
        seq_len_kv=seq_k,
        pos_q=pos_q,
        pos_kv=pos_k,
        max_sq=3,
        max_sk=3,
    )
    for bias in (
        torch.randn(3, 3, dtype=torch.float32),
        torch.randn(1, 2, 3, 3, dtype=torch.float32),
    ):
        o_pack = torch.zeros_like(q_pack)
        stats_pack = torch.zeros(1, 2, total_q, 1, dtype=torch.float32)
        _ref.reference_forward_into(
            q_pack,
            k_pack,
            v_pack,
            o=o_pack,
            stats=stats_pack,
            scale=0.5,
            bias=bias,
            varlen=packed_varlen,
        )
        for z, (sq, sk) in enumerate(zip(seq_q.tolist(), seq_k.tolist())):
            pq, pk = int(pos_q[z]), int(pos_k[z])
            bz = bias[:sq, :sk] if bias.ndim == 2 else bias[:, :, :sq, :sk]
            ro, rlse = _ref.reference_attention(
                q_pack[:, :, pq : pq + sq],
                k_pack[:, :, pk : pk + sk],
                v_pack[:, :, pk : pk + sk],
                0.5,
                bias=bz,
            )
            torch.testing.assert_close(
                o_pack[:, :, pq : pq + sq], ro, atol=1e-6, rtol=1e-6
            )
            torch.testing.assert_close(
                stats_pack[:, :, pq : pq + sq], rlse[..., None], atol=1e-6, rtol=1e-6
            )


def test_fwd_with_ref_fallback(monkeypatch):
    import types

    recorded = []

    class FakePlugin:
        @staticmethod
        def record(direction, kind, reason):
            recorded.append((direction, kind, reason))

    monkeypatch.setitem(sys.modules, "hipdnn_aotriton_plugin", FakePlugin)

    class FakeEngineDeclined(Exception):
        def __init__(self, direction, reason):
            super().__init__(reason)
            self.direction = direction
            self.reason = reason

    torch.manual_seed(41)
    q = torch.randn(1, 2, 3, 4, dtype=torch.float32)
    k = torch.randn(1, 2, 3, 4, dtype=torch.float32)
    v = torch.randn(1, 2, 3, 4, dtype=torch.float32)

    # Success path returns engine name and does not call plugin.record.
    fake_sdpa_ok = types.SimpleNamespace(
        EngineDeclined=FakeEngineDeclined,
        sdpa_fwd=lambda *a, **kw: "ENG_OK",
    )
    monkeypatch.setattr(_ref, "hipdnn_sdpa", fake_sdpa_ok)
    o = torch.empty_like(q)
    stats = torch.empty(1, 2, 3, 1, dtype=torch.float32)
    assert _ref.fwd_with_ref_fallback(q, k, v, o=o, stats=stats, scale=0.5) == "ENG_OK"
    assert recorded == []

    # EngineDeclined path populates o/stats via reference_forward_into and records fwd:ref.
    def raise_decline(*a, **kw):
        raise FakeEngineDeclined("fwd", "unsupported dtype")

    fake_sdpa_dec = types.SimpleNamespace(
        EngineDeclined=FakeEngineDeclined,
        sdpa_fwd=raise_decline,
    )
    monkeypatch.setattr(_ref, "hipdnn_sdpa", fake_sdpa_dec)
    o_dec = torch.empty_like(q)
    stats_dec = torch.empty(1, 2, 3, 1, dtype=torch.float32)
    assert (
        _ref.fwd_with_ref_fallback(q, k, v, o=o_dec, stats=stats_dec, scale=0.5) is None
    )
    assert recorded == [("fwd", "ref", "unsupported dtype")]
    ref_o, ref_lse = _ref.reference_attention(q, k, v, 0.5)
    torch.testing.assert_close(o_dec, ref_o, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(stats_dec, ref_lse[..., None], atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# _install_child_wrappers errors/last_call & run_in_subprocess fake_mode
# ---------------------------------------------------------------------------


def test_subprocess_child_wrappers_errors_and_last_call(monkeypatch, tmp_path):
    import types

    monkeypatch.delenv(contract.ENGINE_ENV["fwd"], raising=False)
    monkeypatch.delenv(contract.ENGINE_ENV["bwd"], raising=False)

    class FakeEngineDeclined(Exception):
        def __init__(self, direction, reason):
            super().__init__(reason)
            self.direction = direction
            self.reason = reason

    class FakeCall:
        def __init__(self, engine, ranked=None, kernel=None, candidates=None):
            self.engine = engine
            self.ranked = ranked
            self.kernel = kernel
            self.candidates = candidates

    fake_sdpa = types.ModuleType("hipdnn_sdpa")
    fake_sdpa.EngineDeclined = FakeEngineDeclined

    def ok_fwd(*a, engine=None, **kw):
        return engine or "ENG_WIN"

    def decline_bwd(*a, **kw):
        raise FakeEngineDeclined("bwd", "no kernel")

    def boom_fwd(*a, **kw):
        err = RuntimeError("kernel failed")
        setattr(
            err,
            contract.CALL_ERROR_ATTR,
            FakeCall(
                "ENG_ERR",
                ranked=["ENG_ERR", "ENG_ALT"],
                kernel="k_bad",
                candidates={"ENG_ERR": "rejected"},
            ),
        )
        raise err

    fake_sdpa.sdpa_fwd = ok_fwd
    fake_sdpa.sdpa_bwd = decline_bwd
    fake_sdpa.last_call = lambda d: FakeCall(
        "ENG_WIN",
        ranked=["ENG_WIN", "ENG_BACKUP"],
        kernel="k_good",
        candidates={"ENG_WIN": "selected"},
    )
    monkeypatch.setitem(sys.modules, "hipdnn_sdpa", fake_sdpa)

    records = []
    res_path = tmp_path / "wrap_full.json"
    _subprocess._install_child_wrappers(records, res_path)

    # 1. Success with non-None last_call populates ranked/kernel/candidates.
    assert fake_sdpa.sdpa_fwd() == "ENG_WIN"
    expected_ok = {
        "direction": "fwd",
        "kind": "hipdnn",
        "detail": "ENG_WIN",
        "ranked": ["ENG_WIN", "ENG_BACKUP"],
        "kernel": "k_good",
        "candidates": {"ENG_WIN": "selected"},
    }
    assert records[-1] == expected_ok
    assert json.loads(res_path.read_text())[-1] == expected_ok

    # 2. Inner EngineDeclined records declined.
    with pytest.raises(FakeEngineDeclined, match="no kernel"):
        fake_sdpa.sdpa_bwd()
    expected_dec = {"direction": "bwd", "kind": "declined", "detail": "no kernel"}
    assert records[-1] == expected_dec
    assert json.loads(res_path.read_text())[-1] == expected_dec

    # 3. Generic Exception with CALL_ERROR_ATTR records error metadata.
    fake_sdpa2 = types.ModuleType("hipdnn_sdpa")
    fake_sdpa2.EngineDeclined = FakeEngineDeclined
    fake_sdpa2.sdpa_fwd = boom_fwd
    fake_sdpa2.sdpa_bwd = decline_bwd
    fake_sdpa2.last_call = lambda d: None
    monkeypatch.setitem(sys.modules, "hipdnn_sdpa", fake_sdpa2)

    err_records = []
    err_res_path = tmp_path / "wrap_err.json"
    _subprocess._install_child_wrappers(err_records, err_res_path)
    with pytest.raises(RuntimeError, match="kernel failed"):
        fake_sdpa2.sdpa_fwd()
    expected_err = {
        "direction": "fwd",
        "kind": "error",
        "detail": "ENG_ERR",
        "ranked": ["ENG_ERR", "ENG_ALT"],
        "kernel": "k_bad",
        "candidates": {"ENG_ERR": "rejected"},
    }
    assert err_records[-1] == expected_err
    assert json.loads(err_res_path.read_text())[-1] == expected_err


def test_run_in_subprocess_fake_mode_pass_and_decline_skip(monkeypatch):
    import types

    monkeypatch.setattr(
        _subprocess.subprocess,
        "run",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("subprocess.run must not be called in fake_mode")
        ),
    )

    class FakeEngineDeclined(Exception):
        def __init__(self, direction, reason):
            super().__init__(reason)
            self.direction = direction
            self.reason = reason

    fake_sdpa = types.ModuleType("hipdnn_sdpa")
    fake_sdpa.EngineDeclined = FakeEngineDeclined
    monkeypatch.setitem(sys.modules, "hipdnn_sdpa", fake_sdpa)

    seen = []
    mod_name = "_fake_inproc_entry"
    fake_mod = types.ModuleType(mod_name)
    fake_mod.pass_fn = lambda payload: seen.append(payload)
    fake_mod.decline_fn = lambda payload: (_ for _ in ()).throw(
        FakeEngineDeclined("fwd", "fake declined")
    )
    monkeypatch.setitem(sys.modules, mod_name, fake_mod)

    _subprocess.run_in_subprocess(
        f"{mod_name}:pass_fn", fake_mode=True, payload={"x": 1}
    )
    assert seen == [{"x": 1}]

    with pytest.raises(pytest.skip.Exception, match="declined: fwd fake declined"):
        _subprocess.run_in_subprocess(f"{mod_name}:decline_fn", fake_mode=True)
