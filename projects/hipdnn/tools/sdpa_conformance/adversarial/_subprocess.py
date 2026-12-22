# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Subprocess isolation and JSON telemetry relay for guard-page adversarial tests."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import pytest

FAULT_RETURN_CODES = (-6, -7, -11, 134, 135, 139)
GPU_FAULT_MARKERS = (
    "Memory access fault by GPU",
    "hipErrorIllegalAddress",
    "illegal memory access was encountered",
    "hipErrorLaunchFailure",
    "unspecified launch failure",
    "HSA_STATUS_ERROR_MEMORY_FAULT",
    "HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION",
    "Page not present or supervisor privilege",
)
GPU_FAULT_MARKER = GPU_FAULT_MARKERS[0]
DECLINE_EXIT_CODE = 86

_SDPA_ROOT = Path(__file__).resolve().parent.parent
_AOTRITON_DIR = _SDPA_ROOT / "aotriton"
if (
    importlib.util.find_spec("conformance_contract") is None
    and str(_AOTRITON_DIR) not in sys.path
):
    sys.path.append(str(_AOTRITON_DIR))

import conformance_contract as contract  # noqa: E402

_STRIP_ENV_VARS = (
    contract.INFLIGHT_DIR_ENV,
    contract.PASS_SLUG_ENV,
    contract.REPRO_CAPTURE_ENV,
)


def is_fault(returncode: int, stderr: str = "") -> bool:
    """Return True if a child exit code or stderr indicates a GPU/signal fault."""
    text = (stderr or "").lower()
    return returncode in FAULT_RETURN_CODES or (
        returncode != 0 and any(m.lower() in text for m in GPU_FAULT_MARKERS)
    )


_OOM_MARKERS = ("out of memory", "hipErrorOutOfMemory", "OutOfMemoryError")


def _is_oom_stderr(stderr: str) -> bool:
    text = (stderr or "").lower()
    return any(m.lower() in text for m in _OOM_MARKERS)


def _resolve_entry(entry_point: str):
    mod_name, _, attr_name = entry_point.partition(":")
    if not mod_name or not attr_name:
        raise ValueError(f"entry_point must be 'module:func', got {entry_point!r}")
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr_name)


def relay_records(records: list[dict[str, Any]]) -> None:
    """Relay ``SubprocessCallRecord`` dicts to ``hipdnn_aotriton_plugin`` if loaded."""
    if not records:
        return
    plugin = sys.modules.get("hipdnn_aotriton_plugin")
    if plugin is None:
        try:
            import hipdnn_aotriton_plugin as plugin  # type: ignore[no-redef]
        except ImportError:
            return
    fn = getattr(plugin, "record_subprocess_call", None)
    if fn is None:
        return
    for rec in records:
        fn(rec)


def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    for var in _STRIP_ENV_VARS:
        env.pop(var, None)
    env["HSA_DISABLE_COREDUMP_ON_EXCEPTION"] = "1"
    existing_pp = env.get("PYTHONPATH", "")
    pp_parts = [str(_SDPA_ROOT), str(_AOTRITON_DIR)]
    if existing_pp:
        pp_parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)
    return env


def run_in_subprocess(
    entry_point: str,
    *,
    fake_mode: bool = False,
    payload: dict[str, Any] | None = None,
    timeout: int = 120,
    direction: str | None = None,
) -> None:
    """Execute ``entry_point`` (``'module:func'``) in an isolated GPU child, or in-process under fake mode."""
    if direction is not None and direction not in ("fwd", "bwd"):
        raise ValueError(f"direction must be 'fwd' or 'bwd', got {direction!r}")
    if fake_mode:
        import hipdnn_sdpa

        fn = _resolve_entry(entry_point)
        try:
            fn(payload or {})
        except hipdnn_sdpa.EngineDeclined as exc:
            pytest.skip(f"declined: {exc.direction} {exc.reason}")
        return

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", prefix="sdpa_adv_res_", delete=False
    ) as res_f:
        result_path = Path(res_f.name)

    payload_path: Path | None = None
    if payload is not None:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", prefix="sdpa_adv_pay_", delete=False
        ) as pay_f:
            json.dump(payload, pay_f)
            payload_path = Path(pay_f.name)

    cmd = [
        sys.executable,
        "-m",
        "adversarial._subprocess",
        "--entry",
        entry_point,
        "--result-json",
        str(result_path),
    ]
    if payload_path is not None:
        cmd.extend(["--payload-json", str(payload_path)])

    inflight_dir = Path(tempfile.mkdtemp(prefix="sdpa_adv_inflight_"))
    env = _child_env()
    env[contract.INFLIGHT_DIR_ENV] = str(inflight_dir)

    records: list[dict[str, Any]] = []
    proc: subprocess.CompletedProcess[str] | None = None
    is_pre_call_oom = False
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(_SDPA_ROOT),
        )
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(
            f"adversarial subprocess {entry_point} timed out after {timeout}s"
        ) from exc
    finally:
        if result_path.exists():
            raw = result_path.read_text().strip()
            if raw:
                try:
                    loaded = json.loads(raw)
                    if isinstance(loaded, list):
                        records = loaded
                except json.JSONDecodeError:
                    pass
            result_path.unlink(missing_ok=True)
        if proc is None or proc.returncode not in (0, DECLINE_EXIT_CODE):
            for marker_file in sorted(inflight_dir.rglob("*.json")):
                try:
                    marker = json.loads(marker_file.read_text())
                except (OSError, json.JSONDecodeError):
                    continue
                if not isinstance(marker, dict):
                    continue
                m_dir = marker.get("direction")
                eng = marker.get("engine") or (
                    marker.get(f"pin_{m_dir}", "") if m_dir else ""
                )
                if not records:
                    if m_dir in ("fwd", "bwd"):
                        m_ranked = marker.get(f"{m_dir}_engines")
                        if eng or m_ranked:
                            synth: dict[str, Any] = {
                                "direction": m_dir,
                                "kind": "hipdnn",
                                "detail": eng,
                            }
                            if m_ranked:
                                synth["ranked"] = list(m_ranked)
                            if marker.get("kernel"):
                                synth["kernel"] = marker["kernel"]
                            records.append(synth)
                else:
                    target = next(
                        (
                            r
                            for r in reversed(records)
                            if not m_dir or r.get("direction") == m_dir
                        ),
                        records[-1],
                    )
                    if not target.get("detail") and eng:
                        target["detail"] = eng
                    m_ranked = marker.get(f"{target['direction']}_engines")
                    if not target.get("ranked") and m_ranked:
                        target["ranked"] = list(m_ranked)
                    m_kernel = marker.get("kernel")
                    if not target.get("kernel") and m_kernel:
                        target["kernel"] = m_kernel
                break
            is_pre_call_oom = (
                (not records)
                and proc is not None
                and proc.returncode not in (0, DECLINE_EXIT_CODE)
                and not is_fault(proc.returncode, proc.stderr or "")
                and _is_oom_stderr(proc.stderr or "")
            )
            if (
                not is_pre_call_oom
                and direction in ("fwd", "bwd")
                and not any(r.get("direction") == direction for r in records)
            ):
                records.append({"direction": direction, "kind": "error", "detail": ""})
        if records:
            relay_records(records)
        shutil.rmtree(inflight_dir, ignore_errors=True)
        if payload_path is not None:
            payload_path.unlink(missing_ok=True)
    assert proc is not None
    rc = proc.returncode
    stderr = proc.stderr or ""
    stdout = proc.stdout or ""
    if is_pre_call_oom:
        exc = RuntimeError(
            f"hipErrorOutOfMemory in adversarial subprocess {entry_point}: {stderr[-1000:]}"
        )
        exc._sdpa_pre_call_oom = True
        raise exc
    if is_fault(rc, stderr):
        raise AssertionError(
            f"GPU memory access fault in {entry_point} (rc={rc}):\n{stderr[-2000:]}"
        )
    if rc == DECLINE_EXIT_CODE:
        declined = next(
            (r for r in reversed(records) if r.get("kind") == "declined"),
            None,
        )
        direction = (declined or {}).get("direction", "bwd")
        reason = (declined or {}).get("detail", "engine declined")
        pytest.skip(f"declined: {direction} {reason}")
    if rc != 0:
        raise AssertionError(
            f"adversarial subprocess {entry_point} failed (rc={rc}):\n"
            f"--- stderr ---\n{stderr[-2000:]}\n--- stdout ---\n{stdout[-1000:]}"
        )


def _install_child_wrappers(records: list[dict[str, Any]], result_path: Path) -> None:
    """Wrap ``hipdnn_sdpa.sdpa_fwd`` / ``sdpa_bwd`` in the child to flush ``SubprocessCallRecord``s."""
    import hipdnn_sdpa

    def _flush() -> None:
        result_path.write_text(json.dumps(records))

    for direction in ("fwd", "bwd"):
        name = f"sdpa_{direction}"
        inner = getattr(hipdnn_sdpa, name)

        def make_wrapper(d: str, fn):
            def wrapper(*args, **kwargs):
                if kwargs.get("engine") is None:
                    pin = os.environ.get(contract.ENGINE_ENV[d])
                    if pin:
                        if d == "fwd" and pin == contract.REFERENCE_PIN:
                            records.append(
                                {
                                    "direction": "fwd",
                                    "kind": "declined",
                                    "detail": "pinned reference",
                                }
                            )
                            _flush()
                            raise hipdnn_sdpa.EngineDeclined("fwd", "pinned reference")
                        kwargs["engine"] = pin
                # Pre-record intent before calling hipDNN in case of immediate GPU fault.
                pre_idx = len(records)
                records.append(
                    {
                        "direction": d,
                        "kind": "hipdnn",
                        "detail": kwargs.get("engine") or "",
                    }
                )
                _flush()
                try:
                    engine = fn(*args, **kwargs)
                except hipdnn_sdpa.EngineDeclined as exc:
                    records[pre_idx] = {
                        "direction": d,
                        "kind": "declined",
                        "detail": exc.reason,
                    }
                    _flush()
                    raise
                except Exception as exc:
                    call = getattr(exc, contract.CALL_ERROR_ATTR, None)
                    rec: dict[str, Any] = {
                        "direction": d,
                        "kind": "error",
                        "detail": call.engine if call else "",
                    }
                    if call and call.ranked:
                        rec["ranked"] = list(call.ranked)
                    if call and call.kernel:
                        rec["kernel"] = call.kernel
                    candidates = getattr(call, "candidates", None)
                    if candidates:
                        rec["candidates"] = dict(candidates)
                    records[pre_idx] = rec
                    _flush()
                    raise
                call = hipdnn_sdpa.last_call(d)
                rec = {"direction": d, "kind": "hipdnn", "detail": engine}
                if call and call.ranked:
                    rec["ranked"] = list(call.ranked)
                if call and call.kernel:
                    rec["kernel"] = call.kernel
                candidates = getattr(call, "candidates", None)
                if candidates:
                    rec["candidates"] = dict(candidates)
                records[pre_idx] = rec
                _flush()
                return engine

            return wrapper

        setattr(hipdnn_sdpa, name, make_wrapper(direction, inner))


def _main(argv: list[str] | None = None) -> int:
    import importlib.util

    parser = argparse.ArgumentParser()
    parser.add_argument("--entry", required=True)
    parser.add_argument("--result-json", required=True, type=Path)
    parser.add_argument("--payload-json", type=Path, default=None)
    args = parser.parse_args(argv)

    payload: dict[str, Any] = {}
    if args.payload_json is not None and args.payload_json.exists():
        payload = json.loads(args.payload_json.read_text())

    records: list[dict[str, Any]] = []
    if (
        importlib.util.find_spec("hipdnn_sdpa") is None
        and str(_SDPA_ROOT) not in sys.path
    ):
        sys.path.append(str(_SDPA_ROOT))
    if (
        importlib.util.find_spec("conformance_contract") is None
        and str(_AOTRITON_DIR) not in sys.path
    ):
        sys.path.append(str(_AOTRITON_DIR))

    if prefix := os.environ.get(contract.PREFIX_ENV):
        import hipdnn_frontend  # noqa: F401
        import hipdnn_sdpa

        missing = hipdnn_sdpa.missing_bindings()
        if missing:
            raise RuntimeError(
                "hipdnn_frontend at PREFIX_ENV lacks bindings hipdnn_sdpa calls: "
                + ", ".join(missing)
            )
        import hipdnn_aotriton_plugin

        mapped = hipdnn_aotriton_plugin._mapped_backends()
        problem = hipdnn_aotriton_plugin.backend_problem(mapped, prefix)
        if problem:
            raise RuntimeError(f"hipDNN backend check failed: {problem}")
    else:
        import hipdnn_sdpa

    if os.environ.get(contract.KERNEL_LOG_ENV) == "1":
        if not hipdnn_sdpa.install_kernel_log():
            raise RuntimeError("hipdnn_sdpa.install_kernel_log() failed")
    _install_child_wrappers(records, args.result_json)

    dev_spec = payload.get("device") if isinstance(payload, dict) else None
    if isinstance(dev_spec, str) and dev_spec.startswith("cuda:"):
        import torch

        dev = torch.device(dev_spec)
        if dev.index is not None:
            torch.cuda.set_device(dev)

    fn = _resolve_entry(args.entry)
    try:
        fn(payload)
    except hipdnn_sdpa.EngineDeclined:
        args.result_json.write_text(json.dumps(records))
        return DECLINE_EXIT_CODE
    args.result_json.write_text(json.dumps(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
