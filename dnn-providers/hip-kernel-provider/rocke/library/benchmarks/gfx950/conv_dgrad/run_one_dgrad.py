# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Build, launch and time ONE dgrad implicit-GEMM config.

The dgrad LDS-layout case study's capture command runs this driver. The sweep
driver (``benchmarks.common.benchmark_implicit_gemm_conv``) is the wrong tool for a
trace: it compiles thousands of kernels and rocprofv3 would have to decode every
dispatch. Here exactly one kernel runs, so ``--kernel-regex`` matches one thing.
Dgrad only -- it builds ``DgradConvSpec`` and nothing else, so it does not serve
the wgrad case study.

Deliberately does NO numeric verification. torch's HIP runtime and rocke's fight
over the process HIP context, and timings come out multiples wrong when a verify
and a timing loop share a process -- verify in a separate run (the sweep driver's
``--verify``, or library/tests/test_conv_dgrad_correctness.py).

``--print-name-only`` builds and compiles but never touches the GPU queue, which
is how you get the ``--kernel-regex`` for a capture without perturbing it.

Usage (from ``rocke/``, with ``PYTHONPATH=$(pwd)/platform/python:$(pwd)/library``):
    python3 -m benchmarks.gfx950.conv_dgrad.run_one_dgrad --kouter on --stride 2
    python3 -m benchmarks.gfx950.conv_dgrad.run_one_dgrad --tile-m 128 --print-name-only
    # the flat k_dg loop at stride 1:
    python3 -m benchmarks.gfx950.conv_dgrad.run_one_dgrad --tap-outer off

    ROCPROF_TRACE_DECODER_LIB=<dir with librocprof-trace-decoder.so> \\
    python3 platform/dsl_docs/optimization/utilities/tools/wavescope/\\
capture_wavescope_trace.py --output-dir ./att_out \\
        --kernel-regex "rocke_trace_dgrad.*kouter" \\
        -- python3 -m benchmarks.gfx950.conv_dgrad.run_one_dgrad \\
           --kouter on --stride 2 --warmup 1 --iters 2
"""

import argparse
import ctypes
import struct
import sys

_DEFAULT_CMD = (
    "./MIOpenDriver convbfp16 -n 8 -c 128 -H 32 -W 32 -k 128 -y 3 -x 3 "
    "-p 1 -q 1 -u 1 -v 1 -l 1 -j 1 -g 1 -F 2 -in_layout=NHWC"
)


def _parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arch", default="gfx950")
    ap.add_argument("--dtype", default="bf16", choices=("fp16", "bf16", "fp32", "tf32"))
    ap.add_argument(
        "--miopen-cmd",
        default=_DEFAULT_CMD,
        help="MIOpenDriver command string; there are no per-dimension flags. "
        "Only the shape is read -- the -F direction field is ignored and this "
        "driver always builds backward-data.",
    )
    ap.add_argument(
        "--stride",
        type=int,
        default=None,
        help="override -u/-v in --miopen-cmd. stride > 1 takes the tilde "
        "sub-GEMM decomposition, which is a different kernel shape entirely.",
    )
    # Defaults are the geometry dgrad dispatch shipped (64x64x64 tile, 2x2
    # waves) before the grouped-convolution dispatcher went forward-only.
    ap.add_argument("--tile-m", type=int, default=64)
    ap.add_argument("--tile-n", type=int, default=64)
    ap.add_argument("--tile-k", type=int, default=64)
    ap.add_argument("--warp-m", type=int, default=2)
    ap.add_argument("--warp-n", type=int, default=2)
    ap.add_argument("--warp-tile-mn", type=int, default=32)
    ap.add_argument("--pipeline", default="mem")
    ap.add_argument("--epilogue", default="cshuffle")
    ap.add_argument(
        "--split-k",
        type=int,
        default=1,
        help="fixed split-K degree; 1 disables it. -1 (auto) is rejected: the "
        "shipped dgrad candidate pins split_k=1 and the CK auto formula keys "
        "on wgrad's lopsided reduction shape, so there is no dgrad auto "
        "dispatch for a single-config trace to reproduce.",
    )
    ap.add_argument(
        "--kouter",
        choices=("auto", "on", "off"),
        default="auto",
        help="K-outer B tile layout. auto (the default) asks "
        "DgradConvSpec.default_lds_k_outer, the same predicate library dispatch "
        "and the sweep driver call, so a plain run traces the kernel that would "
        "actually ship for this shape. on/off set the field directly on the "
        "spec this driver builds -- what "
        "library/tests/test_conv_dgrad_correctness.py does to A/B the two "
        "layouts in-process -- which is how you get an M-outer baseline to "
        "trace against. Neither dispatch nor the sweep driver takes an "
        "override.",
    )
    ap.add_argument(
        "--tap-outer",
        choices=("auto", "on", "off"),
        default="auto",
        help="DgradConvSpec.tap_outer_k: the stride-1 K loop with the filter "
        "tap outer and the output-channel chunk inner. auto (the default) "
        "takes it where the AOT cache offers its tap-outer binary (stride 1, "
        "dilation 1, wave64, kpg a multiple of tile_k); on/off force the "
        "field (the validator rejects 'on' outside those rules).",
    )
    ap.add_argument(
        "--uniform-k",
        choices=("auto", "on", "off"),
        default="auto",
        help="DgradConvSpec.uniform_k_decode. auto (the default) follows "
        "the AOT cache: on where DgradConvSpec.default_uniform_k_decode says so "
        "and the tap-outer loop is off (the two loops are exclusive).",
    )
    ap.add_argument(
        "--lds-k-pad",
        type=int,
        default=None,
        help="M-outer LDS row pad; default: DgradConvSpec.default_lds_k_pad "
        "(the pad the AOT cache builds)",
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        help="after timing, compare dX against an fp64 torch reference "
        "(max|err| / max|ref|)",
    )
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--name", default="rocke_trace_dgrad")
    ap.add_argument(
        "--print-name-only",
        action="store_true",
        help="build and compile, print the kernel name, exit without launching",
    )
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = _parse_args(argv)

    # build_implicit_gemm_conv_dgrad resolves -1 onto an internal
    # dataclasses.replace copy and hands back only a KernelDef, so a spec left
    # at -1 here would pack sub-GEMM records with split_k=1 K-padding while the
    # kernel divides the record's gemm_k_padded by the resolved degree, report
    # needs_atomic False for what is really an atomic kernel (dX never
    # re-zeroed between iterations), and launch with grid z == -1.
    if a.split_k < 1:
        print(
            f"--split-k must be >= 1; auto (-1) is not supported by this "
            f"driver (got {a.split_k})",
            file=sys.stderr,
        )
        return 2

    import torch
    from benchmarks.common.benchmark_implicit_gemm_conv import parse_miopen_cmd
    from kernels.conv.aot_jobs import conv_data_spec, storage_dtype
    from kernels.common.conv_args import ConvArgs
    from kernels.common.conv_implicit_gemm_dgrad import (
        DgradConvSpec,
        build_implicit_gemm_conv_dgrad,
        is_valid_dgrad_spec,
        pack_sub_gemm_buffer,
    )
    from rocke import compile_kernel
    from rocke.core.arch import ArchTarget
    from kernels.common.conv_abi import conv_args_signature
    from rocke.runtime import synchronize_and_release, time_launches
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    cmd = a.miopen_cmd
    if a.stride is not None:
        import re

        cmd = re.sub(r"-u \d+", f"-u {a.stride}", cmd)
        cmd = re.sub(r"-v \d+", f"-v {a.stride}", cmd)
    p, _dt, _fwd = parse_miopen_cmd(cmd)
    # TF32 is an operand mode: fp32 storage everywhere, the TF32 atom.
    sdt = storage_dtype(a.dtype)

    tgt = ArchTarget.from_gfx(a.arch)
    family = "wmma" if tgt.wave_size == 32 else "mma"
    atom = tgt.mma.select_largest_k(
        family=family,
        a_dtype=a.dtype,
        b_dtype=a.dtype,
        c_dtype="fp32",
        m=a.warp_tile_mn,
        n=a.warp_tile_mn,
        k_max=a.tile_k,
    )
    if atom is None:
        print(
            f"no {family} atom for {a.warp_tile_mn} k_max={a.tile_k}", file=sys.stderr
        )
        return 2

    vec_a, vec_b, vec_c = DgradConvSpec.default_vector_sizes(p.cpg, p.kpg, sdt)
    # auto reproduces the shipped dispatch decision; on/off force the field so
    # the two layouts can be traced on one config. The predicate declines on an
    # odd channel run, so forcing "on" there traces a kernel dispatch would
    # never select -- deliberate for an A/B, wrong for a "what ships?" capture.
    lds_k_outer = (
        DgradConvSpec.default_lds_k_outer(
            arch=a.arch,
            dtype_b=sdt,
            warp_tile_n=a.warp_tile_mn,
            cpg=p.cpg,
            wave_size=tgt.wave_size,
            pipeline=a.pipeline,
            tf32=a.dtype == "tf32",
            tile_n=a.tile_n,
        )
        if a.kouter == "auto"
        else a.kouter == "on"
    )
    # The K loop of the AOT binary that serves the problem: tap-outer on the
    # stride-1 binary (kernels/conv/aot_jobs.py, _dgrad_tap_outer_variants),
    # uniform decode on the tilde binary.
    stride1 = (p.sH, p.sW, p.dH, p.dW) == (1, 1, 1, 1)
    tap_outer = (
        stride1 and tgt.wave_size == 64 and p.kpg % a.tile_k == 0
        if a.tap_outer == "auto"
        else a.tap_outer == "on"
    )
    uniform_k = (
        not tap_outer
        and DgradConvSpec.default_uniform_k_decode(
            arch=a.arch, wave_size=tgt.wave_size, pipeline=a.pipeline
        )
        if a.uniform_k == "auto"
        else a.uniform_k == "on"
    )
    spec = DgradConvSpec(
        problem=p,
        name=a.name,
        data=conv_data_spec(a.dtype),
        tile_m=a.tile_m,
        tile_n=a.tile_n,
        tile_k=a.tile_k,
        warp_m=a.warp_m,
        warp_n=a.warp_n,
        warp_tile_m=a.warp_tile_mn,
        warp_tile_n=a.warp_tile_mn,
        warp_tile_k=atom.k,
        wave_size=tgt.wave_size,
        pipeline=a.pipeline,
        epilogue=a.epilogue,
        split_k=a.split_k,
        lds_k_outer=lds_k_outer,
        tap_outer_k=tap_outer,
        uniform_k_decode=uniform_k,
        vector_size_a=vec_a,
        vector_size_b=vec_b,
        vector_size_c=vec_c,
        # The row pad the AOT cache builds for this configuration.
        lds_k_pad=(
            a.lds_k_pad
            if a.lds_k_pad is not None
            else DgradConvSpec.default_lds_k_pad(
                arch=a.arch,
                tile_k=a.tile_k,
                dtype_a=a.dtype,
                dtype_b=a.dtype,
                lds_k_outer=lds_k_outer,
                wave_size=tgt.wave_size,
                pipeline=a.pipeline,
            )
        ),
    )
    ok, why = is_valid_dgrad_spec(spec, a.arch)
    if not ok:
        print(f"invalid spec: {why}", file=sys.stderr)
        return 2
    spec.validate()

    kernel = build_implicit_gemm_conv_dgrad(spec, arch=a.arch)
    artifact = compile_kernel(kernel, arch=a.arch)
    sub_gemms = spec.compute_sub_gemms()
    print(f"KERNEL_NAME {artifact.kernel_name}", flush=True)
    print(
        f"config tile={a.tile_m}x{a.tile_n}x{a.tile_k} warp={a.warp_m}x{a.warp_n} "
        f"atom={a.warp_tile_mn}x{a.warp_tile_mn}x{atom.k} {a.pipeline}/{a.epilogue} "
        f"spk={a.split_k} kouter={'on' if lds_k_outer else 'off'}"
        f"{' (auto)' if a.kouter == 'auto' else ''} "
        f"tap_outer={'on' if tap_outer else 'off'} "
        f"uniform_k={'on' if uniform_k else 'off'} "
        f"folded_record={'on' if spec.folds_sub_gemm_record else 'off'} "
        f"sub_gemms={len(sub_gemms)} "
        f"needs_atomic={spec.needs_atomic}",
        flush=True,
    )
    if a.print_name_only:
        return 0

    torch_dtype = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }[sdt]
    torch.manual_seed(42)
    dY_t = torch.empty(p.N, p.Ho, p.Wo, p.K).uniform_(-1, 1).to(torch_dtype)
    W_t = torch.empty(p.K, p.Y, p.X, p.cpg).uniform_(-1, 1).to(torch_dtype)
    dX_t = torch.empty(p.N, p.Hi, p.Wi, p.C, dtype=torch_dtype)

    def u8(t):
        return (ctypes.c_uint8 * t.nbytes).from_buffer(
            t.detach().contiguous().view(torch.uint8).reshape(-1).numpy()
        )

    rt = Runtime()
    dY_dev = rt.alloc(dY_t.nbytes)
    W_dev = rt.alloc(W_t.nbytes)
    dX_dev = rt.alloc(dX_t.nbytes)
    rt.memcpy_h2d(dY_dev, u8(dY_t), dY_t.nbytes)
    rt.memcpy_h2d(W_dev, u8(W_t), W_t.nbytes)
    rt.memset(dX_dev, 0, dX_t.nbytes)

    buf_i32 = pack_sub_gemm_buffer(sub_gemms, spec.tile_m, spec.tile_n)
    buf_bytes = struct.pack(f"{len(buf_i32)}i", *buf_i32)
    sgbuf_dev = rt.alloc(len(buf_bytes))
    rt.memcpy_h2d(
        sgbuf_dev,
        (ctypes.c_uint8 * len(buf_bytes)).from_buffer_copy(buf_bytes),
        len(buf_bytes),
    )

    # The tilde record buffer is part of the dgrad AOT ABI, not an extension.
    ext_sig = conv_args_signature(sdt, direction="dgrad")
    values = ConvArgs.from_problem(
        p, direction="dgrad", tile_m=spec.tile_m, tile_n=spec.tile_n
    ).to_launch_values(
        int(dY_dev),
        int(W_dev),
        int(dX_dev),
        dY_t.nbytes,
        W_t.nbytes,
        dX_t.nbytes,
        sub_gemm_buf=int(sgbuf_dev),
        num_sub_gemms=len(sub_gemms),
    )
    # Conv group rides blockIdx.y; the tilde sub-GEMM geometry is
    # channel-independent so block_end is per-group.
    grid = (sub_gemms[-1].block_end, max(int(p.groups), 1), a.split_k)
    launcher = KernelLauncher(
        hsaco=artifact.hsaco, kernel_name=artifact.kernel_name, signature=ext_sig
    )
    cfg = LaunchConfig(grid=grid, block=(spec.launch_block_size, 1, 1), stream=0)

    if spec.needs_atomic:

        def timed():
            rt.memset(dX_dev, 0, dX_t.nbytes)
            launcher(values, config=cfg)

    else:

        def timed():
            launcher(values, config=cfg)

    ms = time_launches(timed, warmup=a.warmup, iters=a.iters, stream=0)
    synchronize_and_release(0)
    print(
        f"grid={grid} block={spec.launch_block_size} ms={ms:.4f} "
        f"tflops={(float(p.flops) / ms) * 1e-9:.1f}",
        flush=True,
    )

    if a.verify:
        # The timed launches leave dX as one full result (an atomic kernel
        # re-zeroes it before each launch).
        out = torch.empty_like(dX_t)
        rt.memcpy_d2h(u8(out), dX_dev, out.nbytes)
        ref = torch.nn.grad.conv2d_input(
            (p.N, p.C, p.Hi, p.Wi),
            W_t.double().permute(0, 3, 1, 2).contiguous(),
            dY_t.double().permute(0, 3, 1, 2).contiguous(),
            stride=(p.sH, p.sW),
            padding=(p.pH, p.pW),
            dilation=(p.dH, p.dW),
            groups=p.groups,
        ).permute(0, 2, 3, 1)
        err = (out.double() - ref).abs().max().item()
        peak = ref.abs().max().item()
        print(f"VERIFY max_err={err:.3e} peak={peak:.3e} rel={err / peak:.3e}")

    for d in (sgbuf_dev, dY_dev, W_dev, dX_dev):
        rt.free(d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
