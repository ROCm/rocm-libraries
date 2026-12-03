# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Run an LDS isolation micro-probe on the GPU.

`build_probe` (in :mod:`rocke.tiling.lds_conflict`) makes the probe kernel and needs no runtime.
`run_probe` compiles it, launches it, and checks the result on the device. It imports the HIP
runtime, so it lives in `probes/`, the only place in `rocke.tiling` that may import the runtime
(rule R8). `lds_conflict.run_probe` still resolves here through a lazy module attribute.
"""

from __future__ import annotations

from ..lds_conflict import (
    ProbeDescs,
    _NP_DTYPE,
    arch_lds,
    build_probe,
)


def run_probe(
    descs: ProbeDescs,
    mode,
    *,
    arch,
    dtype,
    tile_free,
    tile_k,
    n_waves,
    warp_free,
    lds_pad,
    lds_swizzle,
    block_lanes,
    n_iter=64,
    grid_ctas=512,
    verify=True,
    force_vw=0,
    n_reads=1,
):
    """Compile, launch and verify a probe on the real GPU. `n_reads` (read mode) emits that many live
    wave reads to distinct output slices; take `(n=2)-(n=1)` to isolate one read -- and check
    SQ_INSTS_LDS actually scales with it, or the reads were merged and the slope is invalid. Returns a dict incl. max_abs_diff
    (None when the config masks lanes so a full-band compare would false-flag untouched cells).

    `dtype` is the probe's element type (an `ir.Type`, e.g. F16). It drives the kernel, the launch
    signature AND the host verification buffers -- it is NOT defaulted, because the element size sets
    the dword packing and therefore the bank map: probing f16 while the kernel is f32 measures a
    DIFFERENT conflict. Must match the dtype the analysis (`store_datum`/`addr_map`) was built with.

    `block_lanes` is the launch block size. A block NARROWER than the arch's wave masks lanes, so the
    full-band verify would false-flag untouched cells -- it is skipped and `max_abs_diff` returns None.
    That is a deliberate, narrow escape hatch; a full-wave probe always verifies."""
    import numpy as np

    a = arch_lds(arch)
    from rocke.helpers.compile import compile_kernel
    from rocke.helpers.spec import SignatureBuilder
    from rocke.runtime.hip_module import Runtime, get_device_arch
    from rocke.runtime.host_buffers import as_u8_buffer
    from rocke.runtime.launcher import (
        DeviceMem,
        KernelLauncher,
        LaunchConfig,
        synchronize_and_release,
    )

    host_arch = get_device_arch(0)
    if host_arch != arch:
        raise RuntimeError(
            f"probe requested arch {arch!r} but this host's GPU is {host_arch!r}. Hardware\n"
            f"measurement can only ever be done on the arch you are standing on -- run the probe on\n"
            f"a {arch} host, or analyze {arch} in SIMULATE mode (model only, no counters)."
        )
    if dtype.name not in _NP_DTYPE:
        raise ValueError(
            f"run_probe has no exact host verification dtype for {dtype.name!r}; supported: "
            f"{sorted(_NP_DTYPE)}. Add one (and check the round-trip is exact) before probing it."
        )
    np_dtype = _NP_DTYPE[dtype.name]
    kernel = build_probe(
        descs,
        mode,
        tile_free=tile_free,
        tile_k=tile_k,
        n_waves=n_waves,
        warp_free=warp_free,
        lds_pad=lds_pad,
        n_iter=n_iter,
        force_vw=force_vw,
        lds_swizzle=lds_swizzle,
        dtype=dtype,
        wave_size=a.WAVE,
        n_reads=n_reads,
    )
    art = compile_kernel(kernel, arch=arch)
    sig = (
        SignatureBuilder()
        .ptr("IN", dtype.name)
        .ptr("OUT", dtype.name)
        .scalar("N", "i32")
        .build()
    )
    launcher = KernelLauncher(
        hsaco=art.hsaco, kernel_name=art.kernel_name, signature=sig
    )

    coop_free = tile_free // n_waves
    rng = np.random.default_rng(0)
    in_h = rng.integers(-5, 6, size=(coop_free, tile_k)).astype(np_dtype)
    out_h = (
        np.zeros((coop_free, tile_k), dtype=np_dtype)
        if mode == "store"
        else np.zeros((tile_k * n_reads, warp_free), dtype=np_dtype)
    )

    rt = Runtime()
    in_d, out_d = DeviceMem(in_h.nbytes), DeviceMem(out_h.nbytes)
    rt.memcpy_h2d(in_d.ptr(), as_u8_buffer(in_h), in_h.nbytes)
    rt.memcpy_h2d(out_d.ptr(), as_u8_buffer(out_h), out_h.nbytes)
    launcher(
        {"IN": in_d, "OUT": out_d, "N": n_iter},
        config=LaunchConfig(grid=(grid_ctas, 1, 1), block=(block_lanes, 1, 1)),
    )
    synchronize_and_release()
    rt.memcpy_d2h(as_u8_buffer(out_h), out_d.ptr(), out_h.nbytes)

    diff = None
    if verify and block_lanes == a.WAVE:
        if mode == "store":
            diff = float(
                np.abs(out_h.astype(np.float32) - in_h.astype(np.float32)).max()
            )
        elif mode == "read":
            # The read probe stores ONE coop band (coop_free wide) while the wave reads warp_free wide,
            # so only the first coop_free columns correspond to LDS this probe actually wrote -- beyond
            # them is stale LDS and comparing it would false-flag. LDS holds (K, free) and the final
            # store writes the read back in that same order, so the golden is the band TRANSPOSED.
            # Verified bit-exact on gfx90a before this check was added; without it a read probe's
            # counters would be unverified, which the cardinal rule forbids.
            # EVERY slice: with n_reads>1 the extra reads are the whole basis of the slope, and a
            # read that got merged or eliminated would read back as the zeroed buffer -- trivially
            # detectable here, and invisible if only slice 0 is compared.
            if warp_free < coop_free:
                raise ValueError(
                    f"warp_free {warp_free} < coop_free {coop_free}: the golden's "
                    f"verified region is wider than the output window."
                )
            gold = in_h.T.astype(np.float32)
            diff = 0.0
            for i in range(n_reads):
                sl = out_h[i * tile_k : (i + 1) * tile_k, :coop_free].astype(np.float32)
                diff = max(diff, float(np.abs(sl - gold).max()))
    return {
        "mode": mode,
        "pad": lds_pad,
        "force_vw": force_vw,
        "lds_swizzle": bool(lds_swizzle),
        "block_lanes": block_lanes,
        "kernel": kernel.name,
        "max_abs_diff": diff,
        # n_reads is returned so the caller can CHECK the slope's validity condition in code
        # (SQ_INSTS_LDS must scale with it) instead of being told to eyeball it.
        "n_reads": n_reads,
    }
