# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
import os
import torch
GUARD_KEEP=[]
def guard_copy(t, pad):
    """hazsweep: copy t into a buffer whose last byte + pad + 1 is the first byte of a reserved but UNMAPPED virtual range
    (hipMemAddressReserve + hipMemCreate/hipMemMap of only the leading part), so any read more than pad bytes past the
    end of t faults ("Memory access fault"). pad = 0: the tensor ends exactly at the unmapped boundary."""
    import ctypes
    hip = ctypes.CDLL('libamdhip64.so')
    class Loc(ctypes.Structure): _fields_ = [('type', ctypes.c_int), ('id', ctypes.c_int)]
    class Prop(ctypes.Structure):
        _fields_ = [('type', ctypes.c_int), ('requestedHandleType', ctypes.c_int), ('location', Loc), ('win32HandleMetaData', ctypes.c_void_p),
                    ('compressionType', ctypes.c_ubyte), ('gpuDirectRDMACapable', ctypes.c_ubyte), ('usage', ctypes.c_ushort), ('reserved', ctypes.c_ubyte * 4)]
    class Desc(ctypes.Structure): _fields_ = [('location', Loc), ('flags', ctypes.c_int)]
    dev = torch.cuda.current_device()
    prop = Prop(); prop.type = 1; prop.location = Loc(1, dev)   # hipMemAllocationTypePinned, hipMemLocationTypeDevice
    gran = ctypes.c_size_t(); assert hip.hipMemGetAllocationGranularity(ctypes.byref(gran), ctypes.byref(prop), 0) == 0
    G = gran.value; n = t.numel() * t.element_size(); size = -(-(n + pad) // G) * G
    res = ctypes.c_void_p(); assert hip.hipMemAddressReserve(ctypes.byref(res), ctypes.c_size_t(size + 128 * G), ctypes.c_size_t(0), ctypes.c_void_p(0), ctypes.c_ulonglong(0)) == 0
    ptr = ctypes.c_void_p(res.value + 64 * G)   # unmapped reserved ranges on both sides of the mapping
    h = ctypes.c_void_p(); assert hip.hipMemCreate(ctypes.byref(h), ctypes.c_size_t(size), ctypes.byref(prop), ctypes.c_ulonglong(0)) == 0
    assert hip.hipMemMap(ptr, ctypes.c_size_t(size), ctypes.c_size_t(0), h, ctypes.c_ulonglong(0)) == 0
    desc = Desc(Loc(1, dev), 3)   # read/write
    assert hip.hipMemSetAccess(ptr, ctypes.c_size_t(size), ctypes.byref(desc), ctypes.c_size_t(1)) == 0
    class Arr:
        def __init__(s, p, nb): s.__cuda_array_interface__ = {'shape': (nb,), 'typestr': '|u1', 'data': (p, False), 'version': 2}
    # RT_GUARD_HEAD=1: the tensor starts pad bytes after the mapped start (reads BEFORE the tensor fault)
    start = ptr.value + pad if os.environ.get('RT_GUARD_HEAD') else ptr.value + size - pad - n
    g = torch.as_tensor(Arr(start, n), device='cuda')
    assert g.data_ptr() == start
    g.copy_(t.contiguous().view(torch.uint8).flatten()); torch.cuda.synchronize()
    GUARD_KEEP.append((ptr, h, g))
    print('GUARD', f'{n} bytes at {start:#x}, mapped end {ptr.value + size:#x}, pad {pad}, granularity {G}', flush=True)
    return g.view(t.dtype).view(t.shape)
