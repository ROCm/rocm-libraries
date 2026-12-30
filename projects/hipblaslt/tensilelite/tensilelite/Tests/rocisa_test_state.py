# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""State-isolation helpers for tests that select a rocisa target ISA."""

from contextlib import contextmanager


def _is_empty_isa_info(info):
    return not (info.asmCaps or info.archCaps or info.regCaps or info.asmBugs)


def _isa_info_snapshot(info):
    return (
        dict(info.asmCaps),
        dict(info.archCaps),
        dict(info.regCaps),
        dict(info.asmBugs),
    )


def _restore_isa_info_maps(info, snapshot):
    asm_caps, arch_caps, reg_caps, asm_bugs = snapshot
    if isinstance(info.asmCaps, dict) and info.asmCaps != asm_caps:
        info.asmCaps.clear()
        info.asmCaps.update(asm_caps)
    if isinstance(info.archCaps, dict) and info.archCaps != arch_caps:
        info.archCaps.clear()
        info.archCaps.update(arch_caps)
    if isinstance(info.regCaps, dict) and info.regCaps != reg_caps:
        info.regCaps.clear()
        info.regCaps.update(reg_caps)
    if isinstance(info.asmBugs, dict) and info.asmBugs != asm_bugs:
        info.asmBugs.clear()
        info.asmBugs.update(asm_bugs)


def drop_empty_rocisa_cache_entries():
    """Remove any empty ``IsaInfo`` entries left by cold ``operator[]`` lookups.

    Genuinely probed entries (with populated capability maps) are preserved.
    """
    from rocisa import rocIsa

    ri = rocIsa.getInstance()
    if not (hasattr(ri, "getData") and hasattr(ri, "setData")):
        return
    data = ri.getData()
    non_empty = {k: v for k, v in data.items() if not _is_empty_isa_info(v)}
    if len(non_empty) != len(data):
        ri.setData(non_empty)


@contextmanager
def preserve_rocisa_kernel_state():
    """Restore rocisa's active kernel, register tracking, and options after a test scope.

    ``rocIsa.init`` intentionally retains genuinely probed per-ISA capability
    entries so tests do not re-probe the compiler (and ``shared_isa_info_map``
    stays consistent with its Python-side LRU cache), whereas ``rocIsa.setKernel``
    changes the thread's instruction spelling and clears register-name tracking.
    Cold capability lookups (``getAsmCaps`` / ``getIsaInfo`` before ``init``)
    insert empty ``IsaInfo`` entries via ``std::map::operator[]`` that would
    make later ``rocIsa.init`` calls return early without probing; any newly
    inserted empty entries are dropped and any pre-existing entries removed or
    replaced via ``setData`` are restored on exit. Newly added non-empty
    entries are treated as valid compiler-probe cache entries and retained;
    tests must not inject synthetic entries for new keys via ``setData``.

    ``outputNoComment`` is process-wide. The stinkytofu adaptor returns the
    live options object from ``getOutputOptions()``, so a library emit that
    flips the flag would otherwise strip ``//`` comments from every later
    ``str()`` in the same pytest process.
    """
    from rocisa import rocIsa

    ri = rocIsa.getInstance()
    previous_kernel = ri.getKernel()
    previous_vgpr_idx = dict(ri.getVgprIdx())
    previous_vgpr_msb = ri.getVgprMsb()
    previous_force_scaled_wmma = ri.getForceScaledWMMA()
    previous_no_comment = ri.getOutputOptions().outputNoComment
    has_data_api = hasattr(ri, "getData") and hasattr(ri, "setData")
    previous_data = (
        {tuple(k): (k, v, _isa_info_snapshot(v)) for k, v in ri.getData().items()}
        if has_data_api
        else None
    )
    try:
        yield
    finally:
        opts = ri.getOutputOptions()
        opts.outputNoComment = previous_no_comment
        ri.setOutputOptions(opts)
        ri.setForceScaledWMMA(previous_force_scaled_wmma)
        previous_isa = getattr(previous_kernel, "isa", None)
        if previous_isa is None:
            # The StinkyTofu adaptor represents "never pinned" with isa=None.
            ri.setKernelInfo(previous_kernel)
        else:
            ri.setKernel(tuple(previous_isa), previous_kernel.wavefrontSize)
        # Native rocisa clears this map in setKernel; the StinkyTofu adaptor
        # exposes the live dict and currently does not. Clear handles both.
        ri.getVgprIdx().clear()
        for name, idx in previous_vgpr_idx.items():
            ri.setVgprIdx(name, idx)
        ri.setVgprMsb(previous_vgpr_msb)
        if has_data_api:
            current_data = {tuple(k): (k, v) for k, v in ri.getData().items()}
            needs_restore = False
            for isa, (_pk, _pv, prev_snap) in previous_data.items():
                pair = current_data.get(isa)
                if pair is None or _isa_info_snapshot(pair[1]) != prev_snap:
                    needs_restore = True
                    break
            if not needs_restore:
                for isa, (_ck, cv) in current_data.items():
                    if isa not in previous_data and _is_empty_isa_info(cv):
                        needs_restore = True
                        break
            if needs_restore:
                restored = {}
                for pk, pv, prev_snap in previous_data.values():
                    if _isa_info_snapshot(pv) != prev_snap:
                        _restore_isa_info_maps(pv, prev_snap)
                    restored[pk] = pv
                for isa, (ck, cv) in current_data.items():
                    if isa not in previous_data and not _is_empty_isa_info(cv):
                        restored[ck] = cv
                ri.setData(restored)
