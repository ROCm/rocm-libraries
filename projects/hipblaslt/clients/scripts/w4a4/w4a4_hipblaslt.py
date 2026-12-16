# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""int4 x int4 (W4A4) GEMM through the hipBLASLt C API, via ctypes and torch tensors.

D[M, N] (fp16, row-major) = fp16(float(sum_k Qa[m, k] * Qw[n, k]) * sa[m] * sw[n])

Qa: activations, signed int4 [M, K] packed as uint8 [M, K/2] (element 2j in the low nibble of byte j).
Qw: weights, same packing, [N, K/2]. sa [M] and sw [N] are fp32.

hipBLASLt mapping (column-major): A = weights (HIP_R_4I, K x N, op T), B = activations
(HIP_R_4I, K x M, op N), D = N x M column-major = [M, N] row-major. The weight scale is the
A outer vector, the token scale the B outer vector (HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F).
"""
import ctypes
import os

import torch

HIP_R_16F, HIP_R_4I, HIP_R_32F = 2, 16, 0
HIPBLAS_COMPUTE_32F, HIPBLAS_COMPUTE_32I = 2, 9
HIPBLAS_OP_N, HIPBLAS_OP_T = 111, 112
DESC_TRANSA, DESC_TRANSB = 0, 1
DESC_A_SCALE_POINTER, DESC_B_SCALE_POINTER = 5, 6
DESC_A_SCALE_MODE, DESC_B_SCALE_MODE = 31, 32
SCALE_OUTER_VEC_32F = 3
PREF_MAX_WORKSPACE_BYTES = 1
DESC_A_INT4_ENCODING_EXT = 107
HIP_R_32I = 10


class W4A4Error(RuntimeError):
    """status: hipblasStatus_t of the failing call, None if the heuristic found no solution."""

    def __init__(self, msg, status=None):
        super().__init__(msg)
        self.status = status


class _Algo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint8 * 16), ("max_workspace_bytes", ctypes.c_size_t)]


class _Heur(ctypes.Structure):
    _fields_ = [
        ("algo", _Algo),
        ("workspaceSize", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("wavesCount", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


def _lib():
    path = os.environ.get("HIPBLASLT_LIB", "libhipblaslt.so")
    return ctypes.CDLL(path)


class W4A4Gemm:
    """One planned GEMM shape; call run() repeatedly (benchmarks) or once (tests)."""

    def __init__(self, m, n, k, compute=HIPBLAS_COMPUTE_32I, workspace_bytes=32 << 20,
                 algo_index=0, max_algos=16, lda=None, ldb=None, scale_type=HIP_R_32F,
                 a_scale_mode=SCALE_OUTER_VEC_32F, int4_encoding=None, algo=None):
        """lda / ldb: row strides (in int4 elements) of the weights / activations, default k."""
        self.m, self.n, self.k = m, n, k
        self.lda, self.ldb = lda or k, ldb or k
        L = self.L = _lib()
        vp = ctypes.c_void_p
        self.handle = vp()
        self._ck(L.hipblasLtCreate(ctypes.byref(self.handle)), "create")
        self.desc = vp()
        self._ck(L.hipblasLtMatmulDescCreate(ctypes.byref(self.desc), compute, scale_type), "desc")
        self._set(DESC_TRANSA, ctypes.c_int32(HIPBLAS_OP_T))
        self._set(DESC_TRANSB, ctypes.c_int32(HIPBLAS_OP_N))
        self._set(DESC_A_SCALE_MODE, ctypes.c_int32(a_scale_mode))
        if int4_encoding is not None:
            self._set(DESC_A_INT4_ENCODING_EXT, ctypes.c_int32(int4_encoding))
        self._set(DESC_B_SCALE_MODE, ctypes.c_int32(SCALE_OUTER_VEC_32F))
        # BLAS view: M_blas = n (weights), N_blas = m (tokens).
        self.la, self.lb, self.lc = vp(), vp(), vp()
        self._ck(L.hipblasLtMatrixLayoutCreate(ctypes.byref(self.la), HIP_R_4I,
                                               ctypes.c_uint64(k), ctypes.c_uint64(n), ctypes.c_int64(self.lda)), "la")
        self._ck(L.hipblasLtMatrixLayoutCreate(ctypes.byref(self.lb), HIP_R_4I,
                                               ctypes.c_uint64(k), ctypes.c_uint64(m), ctypes.c_int64(self.ldb)), "lb")
        self._ck(L.hipblasLtMatrixLayoutCreate(ctypes.byref(self.lc), HIP_R_16F,
                                               ctypes.c_uint64(n), ctypes.c_uint64(m), ctypes.c_int64(n)), "lc")
        self.ws = torch.empty(workspace_bytes, dtype=torch.uint8, device="cuda")
        # Scale pointers are part of the descriptor; set placeholders so the heuristic sees
        # the vector scale mode, then the real pointers in run().
        self._sw = torch.ones(n, dtype=torch.float32, device="cuda")
        self._sa = torch.ones(m, dtype=torch.float32, device="cuda")
        self._set_ptr(DESC_A_SCALE_POINTER, self._sw)
        self._set_ptr(DESC_B_SCALE_POINTER, self._sa)
        self.alpha = ctypes.c_float(1.0)
        self.beta = ctypes.c_float(0.0)
        if algo is not None:  # forced algo (e.g. planned for another shape): no heuristic
            self.algo, self.heur, self.num_algos = algo, None, 1
            return
        pref = vp()
        self._ck(L.hipblasLtMatmulPreferenceCreate(ctypes.byref(pref)), "pref")
        wsb = ctypes.c_uint64(workspace_bytes)
        self._ck(L.hipblasLtMatmulPreferenceSetAttribute(pref, PREF_MAX_WORKSPACE_BYTES,
                                                         ctypes.byref(wsb), ctypes.sizeof(wsb)), "prefattr")
        heur = (_Heur * max_algos)()
        cnt = ctypes.c_int(0)
        self._ck(L.hipblasLtMatmulAlgoGetHeuristic(self.handle, self.desc, self.la, self.lb, self.lc,
                                                   self.lc, pref, max_algos, heur, ctypes.byref(cnt)),
                 "heuristic")
        L.hipblasLtMatmulPreferenceDestroy(pref)
        if cnt.value == 0:
            raise W4A4Error(f"no W4A4 solution for m={m} n={n} k={k}")
        self.num_algos = cnt.value
        self.heur = heur
        self.algo = heur[min(algo_index, cnt.value - 1)].algo

    def solution_index(self, i=None):
        """Library solution index of heuristic candidate i (default: the one run() uses)."""
        a = self.algo if i is None else self.heur[i].algo
        return int.from_bytes(bytes(a.data[0:4]), "little", signed=True)

    def _ck(self, st, what):
        if st != 0:
            raise W4A4Error(f"hipBLASLt {what} failed: status {st}", st)

    def _set(self, attr, val):
        self._ck(self.L.hipblasLtMatmulDescSetAttribute(self.desc, attr, ctypes.byref(val),
                                                        ctypes.sizeof(val)), f"attr {attr}")

    def _set_ptr(self, attr, t):
        p = ctypes.c_void_p(t.data_ptr())
        self._set(attr, p)

    def run(self, qa_packed, sa, qw_packed, sw, out=None, alpha=1.0, beta=0.0):
        """qa_packed uint8 [m, k/2], sa fp32 [m], qw_packed uint8 [n, k/2], sw fp32 [n].

        D = alpha * (acc * sa * sw) + beta * C with C = D = out (in place)."""
        m, n, k = self.m, self.n, self.k
        # [rows, k/2] views whose row stride (bytes) is ld/2; the bytes past k/2 are not read.
        assert qa_packed.shape == (m, k // 2) and qw_packed.shape == (n, k // 2)
        assert qa_packed.stride() == (self.ldb // 2, 1) and qw_packed.stride() == (self.lda // 2, 1)
        if out is None:
            out = torch.empty(m, n, dtype=torch.float16, device="cuda")
        self._set_ptr(DESC_A_SCALE_POINTER, sw)
        self._set_ptr(DESC_B_SCALE_POINTER, sa)
        self.alpha.value, self.beta.value = alpha, beta
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        self._ck(self.L.hipblasLtMatmul(self.handle, self.desc, ctypes.byref(self.alpha),
                                        ctypes.c_void_p(qw_packed.data_ptr()), self.la,
                                        ctypes.c_void_p(qa_packed.data_ptr()), self.lb,
                                        ctypes.byref(self.beta),
                                        ctypes.c_void_p(out.data_ptr()), self.lc,
                                        ctypes.c_void_p(out.data_ptr()), self.lc,
                                        ctypes.byref(self.algo),
                                        ctypes.c_void_p(self.ws.data_ptr()), ctypes.c_size_t(self.ws.numel()),
                                        stream), "matmul")
        return out

    def close(self):
        L = self.L
        for l in (self.la, self.lb, self.lc):
            L.hipblasLtMatrixLayoutDestroy(l)
        L.hipblasLtMatmulDescDestroy(self.desc)
        L.hipblasLtDestroy(self.handle)
