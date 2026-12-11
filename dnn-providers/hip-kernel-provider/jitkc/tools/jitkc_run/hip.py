# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The HIP runtime through ctypes: device buffers, module load/launch, events, and a gated stream for
staged timing.

Which libamdhip64: the one already mapped in this process if any (torch loads its own; two HIP
runtimes in one process must never happen), else $ROCM_PATH/lib, then /opt/rocm/lib. Nothing here is imported before validation is complete, so a bad request never touches HIP.
"""
import ctypes
import os
import re

vp, cp = ctypes.c_void_p, ctypes.c_char_p
H2D, D2H = 1, 2
HIP_LAUNCH_PARAM_BUFFER_POINTER, HIP_LAUNCH_PARAM_BUFFER_SIZE, HIP_LAUNCH_PARAM_END = (
    1,
    2,
    3,
)
HIP_STREAM_WAIT_VALUE_GTE = 0
HIP_HOST_MALLOC_MAPPED = 0x2


class HipError(RuntimeError):
    pass


def loaded_modules():
    """Paths of the shared libraries loaded in this process (Linux: /proc/self/maps; Windows: the module list)."""
    if os.name == "nt":
        from ctypes import wintypes

        psapi, k32 = ctypes.WinDLL("psapi"), ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        # Declared: ctypes passes an undeclared int argument as a C int, too small for a handle.
        psapi.EnumProcessModules.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.HMODULE),
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        psapi.GetModuleFileNameExW.argtypes = [
            wintypes.HANDLE,
            wintypes.HMODULE,
            wintypes.LPWSTR,
            wintypes.DWORD,
        ]
        proc = k32.GetCurrentProcess()
        mods, need = (wintypes.HMODULE * 4096)(), wintypes.DWORD()
        if not psapi.EnumProcessModules(
            proc, mods, ctypes.sizeof(mods), ctypes.byref(need)
        ):
            return []
        out, buf = [], ctypes.create_unicode_buffer(32768)
        for m in mods[: need.value // ctypes.sizeof(wintypes.HMODULE)]:
            if psapi.GetModuleFileNameExW(proc, wintypes.HMODULE(m), buf, len(buf)):
                out.append(buf.value)
        return out
    out = []
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                p = line.split()
                if len(p) >= 6:
                    out.append(p[-1])
    except OSError:
        pass
    return out


def _is_hip(path):
    n = os.path.basename(path).lower()
    return (
        n.startswith("amdhip64") and n.endswith(".dll")
        if os.name == "nt"
        else "libamdhip64.so" in path
    )


def _loaded_hip():
    return next((p for p in loaded_modules() if _is_hip(p)), None)


def library_path():
    p = _loaded_hip()
    if p:
        return p
    roots = [os.environ.get("ROCM_PATH"), "/opt/rocm"]
    for r in roots:
        if os.name == "nt":  # amdhip64_<major>.dll in <sdk>/bin
            for d in (os.path.join(r, "bin"),) if r else ():
                hits = sorted(
                    n for n in (os.listdir(d) if os.path.isdir(d) else []) if _is_hip(n)
                )
                if hits:
                    return os.path.join(d, hits[-1])
        elif r and os.path.exists(os.path.join(r, "lib", "libamdhip64.so")):
            return os.path.join(r, "lib", "libamdhip64.so")
    raise HipError(
        "the HIP runtime (%s) not found (set ROCM_PATH)"
        % ("amdhip64_*.dll" if os.name == "nt" else "libamdhip64.so")
    )


class Hip:
    def __init__(self, device=0):
        self.path = library_path()
        H = self.lib = ctypes.CDLL(self.path)
        sig = {
            "hipInit": ([ctypes.c_uint], ctypes.c_int),
            "hipGetDeviceCount": ([ctypes.POINTER(ctypes.c_int)], ctypes.c_int),
            "hipSetDevice": ([ctypes.c_int], ctypes.c_int),
            "hipGetErrorString": ([ctypes.c_int], cp),
            "hipMalloc": ([ctypes.POINTER(vp), ctypes.c_size_t], ctypes.c_int),
            "hipFree": ([vp], ctypes.c_int),
            "hipMemcpy": ([vp, vp, ctypes.c_size_t, ctypes.c_int], ctypes.c_int),
            "hipMemset": ([vp, ctypes.c_int, ctypes.c_size_t], ctypes.c_int),
            "hipDeviceSynchronize": ([], ctypes.c_int),
            "hipModuleLoadData": ([ctypes.POINTER(vp), vp], ctypes.c_int),
            "hipModuleUnload": ([vp], ctypes.c_int),
            "hipModuleGetFunction": ([ctypes.POINTER(vp), vp, cp], ctypes.c_int),
            "hipModuleLaunchKernel": (
                [vp] + [ctypes.c_uint32] * 6 + [ctypes.c_uint32, vp, vp, vp],
                ctypes.c_int,
            ),
            "hipEventCreate": ([ctypes.POINTER(vp)], ctypes.c_int),
            "hipEventDestroy": ([vp], ctypes.c_int),
            "hipEventRecord": ([vp, vp], ctypes.c_int),
            "hipEventSynchronize": ([vp], ctypes.c_int),
            "hipEventElapsedTime": (
                [ctypes.POINTER(ctypes.c_float), vp, vp],
                ctypes.c_int,
            ),
            "hipStreamCreate": ([ctypes.POINTER(vp)], ctypes.c_int),
            "hipStreamDestroy": ([vp], ctypes.c_int),
            "hipStreamSynchronize": ([vp], ctypes.c_int),
            "hipStreamWaitValue32": (
                [vp, vp, ctypes.c_uint32, ctypes.c_uint, ctypes.c_uint32],
                ctypes.c_int,
            ),
            "hipHostMalloc": (
                [ctypes.POINTER(vp), ctypes.c_size_t, ctypes.c_uint],
                ctypes.c_int,
            ),
            "hipHostFree": ([vp], ctypes.c_int),
            "hipHostGetDevicePointer": (
                [ctypes.POINTER(vp), vp, ctypes.c_uint],
                ctypes.c_int,
            ),
            "hipGetDevicePropertiesR0600": ([vp, ctypes.c_int], ctypes.c_int),
        }
        for n, (a, r) in sig.items():
            fn = getattr(H, n)
            fn.argtypes, fn.restype = a, r
        self.ok(H.hipInit(0), "hipInit")
        n = ctypes.c_int()
        self.ok(H.hipGetDeviceCount(ctypes.byref(n)), "hipGetDeviceCount")
        if n.value <= device:
            raise HipError("no HIP device %d (%d visible)" % (device, n.value))
        self.ok(H.hipSetDevice(device), "hipSetDevice")
        self.device = device
        self.arch, self.arch_full = self._arch(device)
        self._live = []

    def ok(self, rc, what):
        if rc != 0:
            raise HipError(
                "%s: hipError %d (%s)"
                % (what, rc, (self.lib.hipGetErrorString(rc) or b"").decode())
            )

    def _arch(self, device):
        """gcnArchName from hipDeviceProp_tR0600 (found by pattern, not by a hard-coded struct offset)."""
        buf = ctypes.create_string_buffer(8192)
        self.ok(
            self.lib.hipGetDevicePropertiesR0600(buf, device), "hipGetDeviceProperties"
        )
        m = re.search(rb"(gfx[0-9a-f]+)((?::[a-zA-Z0-9+-]+)*)\x00", buf.raw)
        if not m:
            return None, None
        return m.group(1).decode(), (m.group(1) + m.group(2)).decode()

    # ---- memory
    def malloc(self, n):
        p = vp()
        self.ok(self.lib.hipMalloc(ctypes.byref(p), max(1, n)), "hipMalloc(%d)" % n)
        self._live.append(p.value)
        return p.value

    def free(self, p):
        if p in self._live:
            self._live.remove(p)
            self.lib.hipFree(vp(p))

    def free_all(self):
        for p in list(self._live):
            self.free(p)

    def upload(self, dev, data):
        b = bytes(data)
        self.ok(
            self.lib.hipMemcpy(vp(dev), ctypes.c_char_p(b), len(b), H2D),
            "hipMemcpy H2D",
        )

    def download(self, dev, n):
        buf = ctypes.create_string_buffer(n)
        self.ok(self.lib.hipMemcpy(buf, vp(dev), n, D2H), "hipMemcpy D2H")
        return buf.raw

    def memset(self, dev, byte, n):
        self.ok(self.lib.hipMemset(vp(dev), byte, n), "hipMemset")

    def sync(self):
        self.ok(self.lib.hipDeviceSynchronize(), "hipDeviceSynchronize")

    # ---- modules
    def load(self, code_object, symbol):
        mod, fn = vp(), vp()
        co = ctypes.create_string_buffer(code_object, len(code_object))
        self.ok(self.lib.hipModuleLoadData(ctypes.byref(mod), co), "hipModuleLoadData")
        self.ok(
            self.lib.hipModuleGetFunction(ctypes.byref(fn), mod, symbol.encode()),
            "hipModuleGetFunction " + symbol,
        )
        return Launch(self, mod, fn)

    # ---- events / streams
    def event(self):
        e = vp()
        self.ok(self.lib.hipEventCreate(ctypes.byref(e)), "hipEventCreate")
        return e

    def elapsed_ms(self, a, b):
        self.ok(self.lib.hipEventSynchronize(b), "hipEventSynchronize")
        ms = ctypes.c_float()
        self.ok(
            self.lib.hipEventElapsedTime(ctypes.byref(ms), a, b), "hipEventElapsedTime"
        )
        return ms.value

    def stream(self):
        s = vp()
        self.ok(self.lib.hipStreamCreate(ctypes.byref(s)), "hipStreamCreate")
        return s


class Launch:
    """A loaded kernel plus one bound kernarg buffer, grid and block."""

    def __init__(self, hip, mod, fn):
        self.hip, self.mod, self.fn = hip, mod, fn
        self.cfg = None

    def bind(self, kernargs, grid, block, lds):
        self.kargs = ctypes.create_string_buffer(kernargs, max(1, len(kernargs)))
        self.ksize = ctypes.c_size_t(len(kernargs))
        self.grid, self.block, self.lds = grid, block, lds
        self.cfg = (vp * 5)(
            HIP_LAUNCH_PARAM_BUFFER_POINTER,
            ctypes.cast(self.kargs, vp),
            HIP_LAUNCH_PARAM_BUFFER_SIZE,
            ctypes.cast(ctypes.pointer(self.ksize), vp),
            HIP_LAUNCH_PARAM_END,
        )
        return self

    def __call__(self, stream=None):
        rc = self.hip.lib.hipModuleLaunchKernel(
            self.fn,
            *self.grid,
            *self.block,
            self.lds,
            stream,
            None,
            ctypes.cast(self.cfg, vp)
        )
        if rc != 0:
            self.hip.ok(rc, "hipModuleLaunchKernel")

    def unload(self):
        if self.mod:
            self.hip.lib.hipModuleUnload(self.mod)
            self.mod = None
