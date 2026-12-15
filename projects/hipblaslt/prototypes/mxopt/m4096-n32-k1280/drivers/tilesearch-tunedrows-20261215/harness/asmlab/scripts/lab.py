# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""asmlab replay: launch captured kernels (or edited .s rebuilds of them) on fresh buffers.

A capture directory comes from capture.sh: shim dumps (caps/<seq>/meta.json, kernarg.bin,
buf*.pre.bin, co/*.co) plus roles.json (X, SX, W, SW, Y pointers of the production call),
ref.pt (FP32 reference of the dequantized operands) and out.pt (production output).

Replay rebuilds the launch from the captured kernarg bytes:
  * every kernarg word pointing into W or SW is redirected to one of S rotating slot copies
    (>= 400 MiB of distinct weight values, as the accepted graph timer);
  * words pointing into Y go to a fresh torch.empty per call (graph pool, like hipb_mm);
  * every other pointer word (X, SX, workspace, StreamK flags, FlyDSL partials/counters)
    goes to one replay-owned copy of its captured allocation, initialised from the captured
    pre-launch bytes (so zeroed flags/counters start zero).
The launch uses the captured API (hipExtModuleLaunchKernel / hipModuleLaunchKernel), grid,
block, dynamic LDS and flags.
"""
from __future__ import annotations

import ctypes
import glob
import hashlib
import json
import os
import re
import struct
import subprocess
from pathlib import Path

import torch

ROT_ROLES = ("W", "SW")
SHARED_ROLES = ("X", "SX")
_SHARED_INPUTS: dict = {}  # s4096: content-keyed input sets shared across captures
BUILD_DIR = Path(os.environ.get("ASMLAB_BUILD", "/workspace/results/build"))
LLVM = "/opt/rocm/llvm/bin"

_hip = ctypes.CDLL("libamdhip64.so")
_hip.hipModuleLoad.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
_hip.hipModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
_hip.hipModuleLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
_hip.hipExtModuleLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint32] * 6 + [
    ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_uint32]
_hip.hipGetErrorString.restype = ctypes.c_char_p


def _chk(err, what):
    if err:
        raise RuntimeError(f"{what}: {_hip.hipGetErrorString(err).decode()} ({err})")


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- code objects

def unbundle(co: Path) -> Path:
    """gfx950 ELF of a captured code object (raw ELF, offload bundle or compressed bundle)."""
    data = co.read_bytes()
    if data[:4] == b"\x7fELF":
        return co
    out = co.with_suffix(".gfx950.elf")
    if not out.exists():
        targets = subprocess.run([f"{LLVM}/clang-offload-bundler", "--list", "--type=o",
                                  f"--input={co}"], capture_output=True, text=True, check=True)
        tgt = next(t for t in targets.stdout.split() if "gfx950" in t)
        subprocess.run([f"{LLVM}/clang-offload-bundler", "--unbundle", "--type=o",
                        f"--input={co}", f"--output={out}", f"--targets={tgt}"], check=True)
    return out


def code_object_version(elf: Path) -> int:
    abi = elf.read_bytes()[8]
    return {2: 4, 3: 5, 4: 6}.get(abi, 5)


def kernel_name_of(asm: Path) -> list[str]:
    return re.findall(r"^\s*\.amdhsa_kernel\s+(\S+)", asm.read_text(), re.M)


def assemble(asm: Path, cov: int, extra: tuple[str, ...] = ()) -> Path:
    """clang -x assembler ... -> ld.lld -shared; cached by source hash."""
    src = asm.read_bytes()
    has_cov = re.search(rb"^\s*\.amdhsa_code_object_version", src, re.M)
    tid = re.search(rb'^\s*\.amdgcn_target\s+"([^"]+)"', src, re.M)
    triple = "amdgcn-amd-amdhsa"
    if tid:  # e.g. "amdgcn-amd-amdhsa-unknown-gfx950" (LLVM output) or "amdgcn-amd-amdhsa--gfx950"
        triple = tid.group(1).decode().rsplit("-", 1)[0].rstrip("-")
    flags = ["-x", "assembler", "-target", triple, "-mcpu=gfx950", *extra]
    if not has_cov:
        flags.append(f"-mcode-object-version={cov}")
    key = hashlib.sha256(src + " ".join(flags).encode()).hexdigest()[:16]
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    out = BUILD_DIR / f"{asm.stem}.{key}.hsaco"
    if not out.exists():
        obj = out.with_suffix(".o")
        subprocess.run([f"{LLVM}/clang", *flags, "-c", str(asm), "-o", str(obj)], check=True)
        subprocess.run([f"{LLVM}/ld.lld", "-shared", str(obj), "-o", str(out)], check=True)
    return out


# ---------------------------------------------------------------- captures

class Capture:
    def __init__(self, path: str | Path, cap: str | None = None):
        self.dir = Path(path)
        self.inputs = None
        self.roles = json.loads((self.dir / "roles.json").read_text())
        self.alloc_trace = self.roles.pop("_alloc_trace", [])
        self.info = json.loads((self.dir / "info.json").read_text())
        self.ref = torch.load(self.dir / "ref.pt").cuda()
        self.golden = torch.load(self.dir / "out.pt").cuda()
        caps = sorted(glob.glob(str(self.dir / "caps" / "*")), key=lambda p: int(Path(p).name))
        if cap is not None:
            caps = [str(self.dir / "caps" / cap)]
        y = self.roles["Y"]["ptr"]
        chosen = None
        for c in caps:  # the last captured launch whose kernargs reference Y
            ka = Path(c, "kernarg.bin").read_bytes()
            words = struct.unpack_from(f"<{len(ka) // 8}Q", ka)
            if any(y <= w < y + self.roles["Y"]["nbytes"] for w in words):
                chosen = c
        assert chosen, f"{self.dir}: no captured launch writes Y"
        self.cap = Path(chosen)
        self.meta = json.loads((self.cap / "meta.json").read_text())
        self.kernarg = (self.cap / "kernarg.bin").read_bytes()
        self.co = Path(self.meta["code_object"])
        if not self.co.exists():  # capture directory moved
            self.co = self.dir / "co" / self.co.name
        self.elf = unbundle(self.co)
        # classify pointer words
        self.words = []  # (offset, kind, key, delta)
        bufs = self.meta["buffers"]
        for off in range(0, len(self.kernarg) - 7, 8):
            (w,) = struct.unpack_from("<Q", self.kernarg, off)
            role = next((r for r, v in self.roles.items()
                         if (r in ROT_ROLES + SHARED_ROLES + ("Y",) or v.get("temporary"))
                         and v["ptr"] <= w < v["ptr"] + v["nbytes"]), None)
            if role:
                self.words.append((off, "role", role, w - self.roles[role]["ptr"]))
                continue
            b = next((i for i, v in enumerate(bufs) if v["base"] <= w < v["base"] + v["size"]), None)
            if b is not None:
                self.words.append((off, "buf", b, w - bufs[b]["base"]))

    def buf_bytes(self, i: int) -> torch.Tensor:
        raw = (self.cap / f"buf{i}.pre.bin").read_bytes()
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8)

    def role_bytes(self, role: str) -> torch.Tensor:
        r = self.roles[role]
        for i, b in enumerate(self.meta["buffers"]):
            if b["base"] <= r["ptr"] < b["base"] + b["size"]:
                o = r["ptr"] - b["base"]
                return self.buf_bytes(i)[o:o + r["nbytes"]].clone()
        raise KeyError(role)

    def describe(self) -> dict:
        return {"dir": str(self.dir), "cap": self.cap.name, "kernel": self.meta["name"],
                "api": self.meta["api"], "grid": self.meta["grid"], "block": self.meta["block"],
                "shmem": self.meta["shmem"], "code_object": str(self.co),
                "code_object_sha256": sha256(self.co), "info": self.info,
                "pointer_words": [(o, k, str(key), d) for o, k, key, d in self.words]}


# ---------------------------------------------------------------- variants

class Variant:
    """One launchable kernel: a capture plus an optional replacement code object/.s.

    neg="scale": built-in negative control, the weight-scale bytes of every slot are
    rotated by one byte (a wrong scale layout); the strict check must fail.
    """

    def __init__(self, label: str, cap: Capture, code: str | None = None, neg: str | None = None,
                 nslots: int = 1, asm_flags: tuple[str, ...] = ()):
        self.label, self.cap, self.neg = label, cap, neg
        if code is None:
            self.hsaco, self.source = cap.elf, None
        elif code.endswith(".s"):
            self.source = Path(code)
            self.hsaco = assemble(self.source, code_object_version(cap.elf), asm_flags)
        else:
            self.hsaco, self.source = Path(code), None  # loaded as is (ELF or bundle)
        names = [cap.meta["name"]]
        if self.source is not None:
            names = kernel_name_of(self.source)
            if cap.meta["name"] in names:
                names = [cap.meta["name"]]
            assert len(names) == 1, f"{code}: kernels {names}"
        self.kernel = names[0]
        mod = ctypes.c_void_p()
        _chk(_hip.hipModuleLoad(ctypes.byref(mod), str(self.hsaco).encode()), f"load {self.hsaco}")
        fn = ctypes.c_void_p()
        _chk(_hip.hipModuleGetFunction(ctypes.byref(fn), mod, self.kernel.encode()), "getfunction")
        self.mod, self.fn = mod, fn
        # buffers
        self.bufs = {}
        pad = int(os.environ.get("ASMLAB_BUF_PAD", "0"))  # diagnostic: placement sensitivity
        for _, kind, key, _ in cap.words:
            if kind == "buf" and key not in self.bufs:
                host = cap.buf_bytes(key)
                dev = torch.zeros(len(host) + pad, dtype=torch.uint8, device="cuda")
                dev[pad:].copy_(host)
                self.bufs[key] = dev[pad:]
        # Read-only inputs (X, SX and the rotating W, SW copies) are allocated once per capture
        # and shared by all its variants, so an A/B of two code objects reads the same memory.
        # s4096: captures whose input roles are byte-identical (all row-major hipb_mm captures of
        # this shape) also share one set of device inputs, so A/Bs across captures (different
        # kernels/kernargs) read the same X/SX/W/SW memory (round5/variance rule).
        if getattr(cap, "inputs", None) is None or len(cap.inputs[1]) != nslots:
            key = (nslots,) + tuple(
                (r, cap.roles[r]["nbytes"], hashlib.sha256(cap.role_bytes(r).numpy().tobytes()).hexdigest())
                for r in (*SHARED_ROLES, *ROT_ROLES) if r in cap.roles)
            if key not in _SHARED_INPUTS:
                shared = {r: cap.role_bytes(r).cuda() for r in SHARED_ROLES if r in cap.roles}
                slots = [{r: cap.role_bytes(r).cuda() for r in ROT_ROLES if r in cap.roles}
                         for _ in range(nslots)]
                _SHARED_INPUTS[key] = (shared, slots)
            cap.inputs = _SHARED_INPUTS[key]
        self.shared = dict(cap.inputs[0])
        self.slots = [dict(s) for s in cap.inputs[1]]
        if neg == "scale":
            for s in self.slots:
                s["SW"] = torch.roll(s["SW"], 1)
        self.temps = os.environ.get("ASMLAB_TEMPS", "percall")
        assert self.temps in ("percall", "reused"), self.temps
        self.reused_tmps = {k: torch.empty(r["nbytes"], dtype=torch.uint8, device="cuda")
                            for k, r in cap.roles.items() if r.get("temporary")}
        self.template = bytearray(cap.kernarg)
        self.y = cap.roles["Y"]
        # replay params-captured launches with kernelParams (ASMLAB_EXTRA_LAUNCH=1: extra buffer)
        self.params_launch = not os.environ.get("ASMLAB_EXTRA_LAUNCH")

    def info(self) -> dict:
        d = {"label": self.label, "kernel": self.kernel, "hsaco": str(self.hsaco),
             "hsaco_sha256": sha256(self.hsaco), "neg": self.neg, "temps": self.temps, "capture": self.cap.describe()}
        d["input_ptrs"] = {k: v.data_ptr() for k, v in {**self.shared, **self.slots[0]}.items()}  # s4096
        if self.source:
            d.update(source=str(self.source), source_sha256=sha256(self.source))
        return d

    def kernarg(self, slot: int, y: torch.Tensor, tmps: dict) -> bytes:
        ka = bytearray(self.template)
        s = self.slots[slot]
        for off, kind, key, delta in self.cap.words:
            if kind == "buf":
                v = self.bufs[key].data_ptr() + delta
            elif key == "Y":
                v = y.data_ptr() + delta
            elif key in tmps:
                v = tmps[key].data_ptr() + delta
            elif key in self.shared:
                v = self.shared[key].data_ptr() + delta
            else:
                v = s[key].data_ptr() + delta
            struct.pack_into("<Q", ka, off, v)
        return bytes(ka)

    def launch(self, slot: int = 0) -> torch.Tensor:
        y = torch.empty(self.y["nbytes"], dtype=torch.uint8, device="cuda")
        # per-call temporaries, allocated after Y and released after the launch (as production)
        # temps="reused": one persistent buffer per temporary (diagnostic; FlyDSL 4.9 vs 5.35 us)
        if self.temps == "reused":
            tmps = self.reused_tmps
        else:
            tmps = {k: torch.empty(r["nbytes"], dtype=torch.uint8, device="cuda")
                    for k, r in self.cap.roles.items() if r.get("temporary")}
        ka = self.kernarg(slot, y, tmps)
        buf = ctypes.create_string_buffer(ka, len(ka))
        size = ctypes.c_size_t(len(ka))
        extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buf), 2, ctypes.addressof(size), 3)
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        m = self.cap.meta
        g, b = m["grid"], m["block"]
        if os.environ.get("ASMLAB_GRID"):  # launch-grid override (close128 XCD-local variants use 160)
            g = [int(os.environ["ASMLAB_GRID"]), 1, 1]
        if m.get("params_launch") and m.get("args") and self.params_launch:
            # same path as the capture: kernelParams (one pointer per explicit argument)
            base = ctypes.addressof(buf)
            params = (ctypes.c_void_p * len(m["args"]))(*[base + o for o, _ in m["args"]])
            self._keep = (buf, params)
            err = _hip.hipModuleLaunchKernel(self.fn, g[0], g[1], g[2], b[0], b[1], b[2],
                                             m["shmem"], stream, params, None)
        elif m["api"] == "ext":
            err = _hip.hipExtModuleLaunchKernel(self.fn, g[0] * b[0], g[1] * b[1], g[2] * b[2],
                                                b[0], b[1], b[2], m["shmem"], stream, None,
                                                extra, None, None, m["flags"])
        else:
            err = _hip.hipModuleLaunchKernel(self.fn, g[0], g[1], g[2], b[0], b[1], b[2],
                                             m["shmem"], stream, None, extra)
        _chk(err, f"launch {self.label}")
        shape, stride = self.y["shape"], self.y["stride"]
        return y.view(torch.bfloat16).as_strided(shape, stride)

    def bind(self, roles_fn, nslots: int):
        """Diagnostic: use another process-local fixture's tensors (e.g. the --real call's
        X, SX and rotating W, SW) instead of the captured copies."""
        which = os.environ.get("ASMLAB_BIND", "X,SX,W,SW").split(",")
        r0 = roles_fn(0)
        self.shared.update({k: r0[k] for k in SHARED_ROLES if k in which})
        for i, s in enumerate(self.slots):
            s.update({k: roles_fn(i)[k] for k in ROT_ROLES if k in which})

    def calls(self):
        return [lambda i=i: self.launch(i) for i in range(len(self.slots))]
