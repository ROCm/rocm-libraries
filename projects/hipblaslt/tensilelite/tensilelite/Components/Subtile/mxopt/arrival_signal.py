# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Elect the last split independently for each wave's output slice."""


from tensilelite.Components.Subtile import mxopt


def arrival_signal_guards(writer, emit, fallback, fresh=False):
    if fresh:
        mxopt.common.common_splitk128_fresh_store_guards(writer, emit, fallback)
        return
    mxopt.common.common_splitk128_loaded_store_guards(writer, emit, fallback)


def arrival_signal_ticket(emit, value, scalar, count, kernel):
    scope = " sc0 sc1"
    if mxopt.enabled(kernel, "partial-store-scope"):
        scope = mxopt.partial_store_scope.partial_store_scope_bits(kernel, arrival=True)
    emit(f"v_readfirstlane_b32 s{scalar[12]}, v[vgprSerial]")
    emit(f"s_lshr_b32 s{scalar[12]}, s{scalar[12]}, 6")
    emit(f"s_lshl_b32 s{scalar[7]}, s{scalar[6]}, 2")
    emit(f"s_add_u32 s{scalar[7]}, s{scalar[7]}, s{scalar[12]}")
    emit(f"s_lshl_b32 s{scalar[7]}, s{scalar[7]}, 2")
    emit(f"s_mov_b64 s[{scalar[8]}:{scalar[9]}], s[sgprAddressFlags:sgprAddressFlags+1]")
    emit(f"s_mov_b32 s{scalar[10]}, 0xfffff000")
    emit(f"s_mov_b32 s{scalar[11]}, Srd127_96")
    emit(f"v_mov_b32 v{value+count-2}, 1")
    emit("s_mov_b64 exec, 1")
    emit(f"buffer_atomic_add v{value+count-2}, off, s[{scalar[8]}:{scalar[11]}], s{scalar[7]} offset:0{scope}")
    emit("s_waitcnt vmcnt(0)")
    emit("s_mov_b64 exec, -1")
    emit(f"v_readfirstlane_b32 s{scalar[12]}, v{value+count-2}")


def arrival_signal_reset(emit, value, scalar, count, kernel):
    scope = " sc0 sc1"
    if mxopt.enabled(kernel, "partial-store-scope"):
        scope = mxopt.partial_store_scope.partial_store_scope_bits(kernel)
    emit(f"v_mov_b32 v{value+count-2}, 0")
    emit("s_mov_b64 exec, 1")
    emit(f"buffer_store_dword v{value+count-2}, off, s[{scalar[8]}:{scalar[11]}], s{scalar[7]} offset:0{scope}")
    emit("s_mov_b64 exec, -1")
