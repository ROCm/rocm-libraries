#!/usr/bin/env python3
"""External PyTorch/AITER arm plugin for ``bench_dense_qkla_vs_aiter.py``.

Kept outside ``rocke/`` so the rocKE tree remains torch-free
(``rocke-no-torch``). Run this script directly to benchmark the rocKE arms and
both AITER asm FMHA v3 arms in one process on one HIP stream, or pass it to
``bench_dense_qkla_vs_aiter.py --extra-arms-script``.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from importlib import metadata as importlib_metadata
from pathlib import Path

import numpy as np

AITER_ARMS = {"aiter_shipped": {}, "aiter_rtne": {"how_v3_bf16_cvt": 0}}
ARM_NAMES = tuple(AITER_ARMS)


def _command_output(cmd: list[str], *, cwd: Path | None = None) -> str | None:
    try:
        return subprocess.check_output(
            cmd, cwd=cwd, text=True, stderr=subprocess.STDOUT, timeout=12
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _package_version(package: str) -> str | None:
    try:
        return importlib_metadata.version(package)
    except importlib_metadata.PackageNotFoundError:
        return None


def provenance() -> dict:
    import aiter
    import torch

    root = Path(aiter.__file__).resolve().parent.parent
    return {
        "aiter_version": _package_version("amd-aiter"),
        "aiter_commit": _command_output(["git", "rev-parse", "HEAD"], cwd=root),
        "aiter_dirty": bool(
            _command_output(["git", "status", "--porcelain"], cwd=root)
        ),
        "torch_version": torch.__version__,
        "torch_hip": getattr(torch.version, "hip", None),
    }


def prepare(q_bits, k_bits, v_bits, *, scale: float, stream: int):
    import torch
    from aiter.ops.mha import flash_attn_func

    torch_stream = torch.cuda.ExternalStream(stream)

    def as_torch(bits):
        return torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16).cuda()

    tq, tk, tv = (as_torch(x) for x in (q_bits, k_bits, v_bits))
    torch.cuda.synchronize()
    last = {}
    launch = {}
    for name, extra in AITER_ARMS.items():

        def call(name=name, extra=extra):
            with torch.cuda.stream(torch_stream):
                last[name] = flash_attn_func(
                    tq, tk, tv, softmax_scale=scale, causal=True, **extra
                )

        launch[name] = call

    def download_bf16(name: str) -> np.ndarray:
        return last[name].view(torch.int16).cpu().numpy().view(np.uint16)

    calls = {
        n: {"causal": True, "softmax_scale": scale, **extra}
        for n, extra in AITER_ARMS.items()
    }
    return launch, download_bf16, calls


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve()
    harness = (
        here.parent.parent
        / "rocke"
        / "library"
        / "benchmarks"
        / "gfx942"
        / "attention"
        / "prefill"
        / "bench_dense_qkla_vs_aiter.py"
    )
    spec = importlib.util.spec_from_file_location("bench_dense_qkla_vs_aiter", harness)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load rocKE harness: {harness}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    extra_argv = list(sys.argv[1:] if argv is None else argv)
    return mod.main(["--extra-arms-script", str(here), *extra_argv])


if __name__ == "__main__":
    raise SystemExit(main())
