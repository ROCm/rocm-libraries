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
from adversarial import _ref, _subprocess, guard_page  # noqa: E402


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
